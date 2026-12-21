""""Bud" pattern (as described by ScalpingTheBull), long and short.

Long version
------------
1. **Top**: bar j makes a local high, strictly above the previous ``left`` highs.
2. **Bud**: the following bars all stay *strictly* below that high (at least ``min_bars``).
3. **Trigger**: the first bar t whose high exceeds the top. Entry = buy-stop at the top,
   or the open of bar t if it gaps above it.

Short is the exact mirror (local low, bars staying above it, break below). It is
implemented by mirroring prices (high <-> -low), so both sides share one code path.

Everything recorded for an event is known *before* the entry, i.e. uses bars <= t-1,
plus the open of bar t. Feature distances are in ATR(t-1) units, signed so that
"positive = in favour of the trade" for both sides.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from ..indicators.trend import ema
from ..indicators.volatility import atr as atr_fn


@dataclass
class BudConfig:
    left: int = 5               # the top must exceed this many previous highs
    min_bars: int = 3           # minimum bud length (bars after the top, before the trigger)
    max_bars: int = 300         # longest bud considered (lookback window)
    ema_spans: tuple = (5, 10, 60, 223)
    atr_period: int = 14
    near_atr: float = 0.25      # a bud bar is "near the top" if its high is within this distance

    @classmethod
    def from_dict(cls, d: dict | None) -> "BudConfig":
        d = dict(d or {})
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"Unknown bud parameters: {sorted(unknown)}")
        if "ema_spans" in d:
            d["ema_spans"] = tuple(d["ema_spans"])
        return cls(**d)


def mirror(df: pd.DataFrame) -> pd.DataFrame:
    """Price-mirrored copy: a short trade on df is a long trade on mirror(df)."""
    return pd.DataFrame(
        {"open": -df["open"], "high": -df["low"], "low": -df["high"], "close": -df["close"], "volume": df["volume"]},
        index=df.index,
    )


def _arrays(df: pd.DataFrame, cfg: BudConfig) -> dict:
    a = {k: df[k].to_numpy(float) for k in ("open", "high", "low", "close")}
    a["atr"] = atr_fn(df, cfg.atr_period).to_numpy(float)  # ATR is mirror-invariant
    for s in cfg.ema_spans:
        a[f"ema{s}"] = ema(df["close"], s).to_numpy(float)
    return a


def detect_buds(df: pd.DataFrame, config: BudConfig | dict | None = None, sides=("long", "short")) -> pd.DataFrame:
    """One row per trigger, with entry information and point-in-time features."""
    cfg = config if isinstance(config, BudConfig) else BudConfig.from_dict(config)
    out = []
    for side in sides:
        d = df if side == "long" else mirror(df)
        ev = _detect_long(d, cfg)
        if len(ev):
            ev.insert(0, "side", side)
            if side == "short":  # back to real prices
                ev["level"] = -ev["level"]
                ev["entry_price"] = -ev["entry_price"]
            out.append(ev)
    if not out:
        return pd.DataFrame()
    return pd.concat(out).sort_values(["idx", "side"]).reset_index(drop=True)


def _detect_long(df: pd.DataFrame, cfg: BudConfig) -> pd.DataFrame:
    a = _arrays(df, cfg)
    H, L, O, C, A = a["high"], a["low"], a["open"], a["close"], a["atr"]
    n, W = len(df), cfg.max_bars
    if n < cfg.left + cfg.min_bars + 3:
        return pd.DataFrame()

    # For each bar t: the LAST bar j in [t-W, t-1] holding the window maximum.
    Hp = np.concatenate([np.full(W, -np.inf), H])
    win = sliding_window_view(Hp, W)[:n]               # win[t] = H[t-W .. t-1]
    last_arg = W - 1 - np.argmax(win[:, ::-1], axis=1)
    j_all = np.arange(n) - W + last_arg
    top_all = win[np.arange(n), last_arg]
    nb_all = np.arange(n) - 1 - j_all

    # local-max condition on the left of j
    Lp = np.concatenate([np.full(cfg.left, np.inf), H])
    left_max = sliding_window_view(Lp, cfg.left)[:n].max(axis=1)  # left_max[j] = max H[j-left .. j-1]
    left_max = np.where(np.arange(n) < cfg.left, np.inf, left_max)

    cand = np.flatnonzero(
        (j_all >= 0) & (nb_all >= cfg.min_bars) & (H > top_all) & np.isfinite(top_all)
    )
    rows = []
    e = {s: a[f"ema{s}"] for s in cfg.ema_spans}
    fast = cfg.ema_spans[:2]
    mid, slow = cfg.ema_spans[2], cfg.ema_spans[3]
    for t in cand:
        j = j_all[t]
        if not H[j] > left_max[j]:
            continue
        atr = A[t - 1]
        if not np.isfinite(atr) or atr <= 0:
            continue
        top = H[j]
        cs = slice(j + 1, t)  # bud bars
        bh, bl, bc = H[cs], L[cs], C[cs]
        entry = max(O[t], top)
        f1, f2 = e[fast[0]], e[fast[1]]
        fmax_j, fmin_j = max(f1[j], f2[j]), min(f1[j], f2[j])
        p = t - 1
        rows.append({
            "idx": t,
            "time": df.index[t],
            "top_time": df.index[j],
            "level": top,
            "entry_price": entry,
            "gap_entry": bool(O[t] > top),
            "atr": atr,
            "atr_pct": atr / abs(C[p]),
            # --- shape ---
            "n_bars": t - 1 - j,
            "depth_atr": (top - bl.min()) / atr,             # how far price pulled back
            "range_atr": (bh.max() - bl.min()) / atr,        # tightness of the bud
            "gap_to_top_atr": (top - bh.max()) / atr,        # closest approach without touching
            "n_near_top": int((bh >= top - cfg.near_atr * atr).sum()),
            "top_range_atr": (H[j] - L[j]) / atr,
            "top_body_atr": (C[j] - O[j]) / atr,
            # --- EMAs around the top candle ---
            "top_cross_fast": bool(np.isfinite(fmin_j) and L[j] <= fmin_j and C[j] > fmax_j),
            "top_close_above_fast": bool(np.isfinite(fmax_j) and C[j] > fmax_j),
            # --- EMAs during the bud ---
            "bud_frac_close_above_ema_fast2": float(np.mean(bc > f2[cs])),
            "bud_frac_lean_on_fast2": float(np.mean((bl <= f2[cs]) & (bc >= f2[cs]))),
            "bud_min_vs_ema_mid_atr": float(np.min(bl - e[mid][cs]) / atr),
            # --- context at t-1 ---
            "dist_ema_mid_atr": (C[p] - e[mid][p]) / atr,
            "dist_ema_slow_atr": (C[p] - e[slow][p]) / atr,
            "ema_mid_slope_atr": (e[mid][p] - e[mid][p - 10]) / atr if p >= 10 else np.nan,
            "ema_stack_aligned": bool(f1[p] > f2[p] > e[mid][p] > e[slow][p]),
            "hour_utc": df.index[t].hour,
            "weekday": df.index[t].weekday(),
        })
    return pd.DataFrame(rows)
