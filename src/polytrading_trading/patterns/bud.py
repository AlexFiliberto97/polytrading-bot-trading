""""Bud" pattern (as described by ScalpingTheBull), long and short.

Long version
------------
1. **Top**: a bar whose high is strictly above the previous ``left`` highs (default 1:
   simply higher than the previous candle).
2. **Live level**: the top stays "live" as long as no later candle *reaches* its high
   (a later high >= top kills it; a higher candle becomes the new top). Several tops can be
   live at once, stacked above each other (e.g. lower highs in a down-move).
   With ``right_rule="inside"`` the later candles must also stay above the top candle's low
   (both shadows inside its range: mother bar + inside bars).
3. **Trigger**: the first candle whose high exceeds a live top that has at least ``min_bars``
   candles after it. Entry = buy-stop at the top, or the open if the candle gaps above it.
   If one candle breaks several qualifying tops, the event is the first one crossed
   (the lowest), which is where the stop order would fill.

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

from ..indicators.trend import ema
from ..indicators.volatility import atr as atr_fn


@dataclass
class BudConfig:
    left: int = 1               # the top must exceed this many previous highs
    min_bars: int = 3           # minimum bud length (bars after the top, before the trigger)
    max_bars: int | None = None # optional cap on bud length
    right_rule: str = "upper"   # "upper": later highs stay below the top; "inside": also lows above its low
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


def find_triggers(H: np.ndarray, L: np.ndarray, cfg: BudConfig) -> list[tuple[int, int]]:
    """(top index j, trigger index t) pairs, scanning bars in order with a stack of live tops.

    Only uses bars <= t to decide about bar t (no look-ahead).
    """
    if cfg.min_bars < 1:
        raise ValueError("min_bars must be >= 1")
    if cfg.right_rule not in ("upper", "inside"):
        raise ValueError("right_rule must be 'upper' or 'inside'")
    stack: list[int] = []  # live tops, highs strictly decreasing from bottom to top of stack
    out = []
    for t in range(len(H)):
        h = H[t]
        chosen = None
        while stack and H[stack[-1]] <= h:  # reached (>=) -> no longer live; popped lowest first
            j = stack.pop()
            if chosen is not None or h <= H[j]:
                continue
            nb = t - 1 - j
            if nb < cfg.min_bars or (cfg.max_bars is not None and nb > cfg.max_bars):
                continue
            if j < cfg.left or not H[j] > H[j - cfg.left:j].max():
                continue
            if cfg.right_rule == "inside" and nb > 0 and not L[j + 1:t].min() > L[j]:
                continue
            chosen = j
        if chosen is not None:
            out.append((chosen, t))
        stack.append(t)
    return out


def _detect_long(df: pd.DataFrame, cfg: BudConfig) -> pd.DataFrame:
    a = _arrays(df, cfg)
    H, L, O, C, A = a["high"], a["low"], a["open"], a["close"], a["atr"]
    pairs = find_triggers(H, L, cfg)
    rows = []
    e = {s: a[f"ema{s}"] for s in cfg.ema_spans}
    fast = cfg.ema_spans[:2]
    mid, slow = cfg.ema_spans[2], cfg.ema_spans[3]
    for j, t in pairs:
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
        k = j - 1
        while k >= 0 and H[k] < top and j - k <= 5000:
            k -= 1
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
            "left_strength": j - 1 - k,                      # bars before the top that are lower (capped 5000)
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
