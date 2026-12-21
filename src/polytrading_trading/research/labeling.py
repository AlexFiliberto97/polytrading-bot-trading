"""Trade outcome labels: take-profit / stop-loss / time limit ("triple barrier").

Conventions (deliberately conservative):
- Barriers are set from the entry price with ATR known before entry:
  TP = entry + tp_atr * ATR, SL = entry - sl_atr * ATR (long; mirrored for short).
- Entry bar: the intrabar order is unknown, so only its close is checked: beyond SL -> stop,
  beyond TP -> target (exit at that close). Same rule for both, so no side is favoured.
- Later bars: if both barriers are inside the same bar, it is a stop.
- Gaps through a barrier exit at the open (worse than the barrier for stops).
- Time limit: exit at the close of bar entry + max_bars.
- Trades without enough future data are dropped (outcome "open").

r_mult is the result in units of the initial risk (sl_atr * ATR). Fees are applied later.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..patterns.bud import mirror

TP, SL, TIME = "tp", "sl", "time"


def triple_barrier(
    df: pd.DataFrame, events: pd.DataFrame, tp_atr: float = 2.0, sl_atr: float = 1.0, max_bars: int = 48
) -> pd.DataFrame:
    """events needs columns: idx, side ('long'/'short'), entry_price, atr. Returns events + outcome columns."""
    parts = []
    for side, ev in events.groupby("side", sort=False):
        d = df if side == "long" else mirror(df)
        entry = ev["entry_price"].to_numpy(float) * (1 if side == "long" else -1)
        res = _label_long(d, ev["idx"].to_numpy(int), entry, ev["atr"].to_numpy(float), tp_atr, sl_atr, max_bars)
        parts.append(pd.concat([ev.reset_index(drop=True), res], axis=1))
    out = pd.concat(parts).sort_values("idx").reset_index(drop=True)
    out = out[out["outcome"] != "open"].reset_index(drop=True)
    out["tp_atr"], out["sl_atr"], out["max_bars"] = tp_atr, sl_atr, max_bars
    return out


def _label_long(df, idx, entry, atr, tp_atr, sl_atr, max_bars) -> pd.DataFrame:
    O, H, L, C = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    n = len(df)
    k = len(idx)
    outcome = np.empty(k, dtype=object)
    exit_idx = np.full(k, -1)
    exit_px = np.full(k, np.nan)
    mfe = np.full(k, np.nan)
    mae = np.full(k, np.nan)
    for e in range(k):
        t, px, a = idx[e], entry[e], atr[e]
        tp, sl = px + tp_atr * a, px - sl_atr * a
        if t + max_bars >= n:
            outcome[e] = "open"
            continue
        # Entry bar: the intrabar order is unknown, so only its close is used (same rule for TP and SL).
        hi, lo = max(C[t], px), min(C[t], px)
        res = None
        if C[t] <= sl:
            res = (SL, t, C[t])
        elif C[t] >= tp:
            res = (TP, t, C[t])
        else:
            for b in range(t + 1, t + max_bars + 1):
                hit_sl, hit_tp = L[b] <= sl, H[b] >= tp
                if hit_sl:
                    res = (SL, b, min(O[b], sl))
                    lo = min(lo, L[b])
                    hi = max(hi, min(H[b], tp) if hit_tp else H[b])
                    break
                hi, lo = max(hi, H[b]), min(lo, L[b])
                if hit_tp:
                    res = (TP, b, max(O[b], tp))
                    break
            if res is None:
                b = t + max_bars
                res = (TIME, b, C[b])
        outcome[e], exit_idx[e], exit_px[e] = res
        mfe[e] = (hi - px) / a
        mae[e] = (px - lo) / a
    risk = sl_atr * atr
    sign_px = np.where(entry >= 0, 1.0, -1.0)  # mirrored (short) prices are negative
    return pd.DataFrame({
        "outcome": outcome,
        "exit_idx": exit_idx,
        "bars_held": exit_idx - idx,
        "exit_price": exit_px * sign_px,
        "r_mult": (exit_px - entry) / risk,
        "ret_pct": (exit_px - entry) / np.abs(entry),
        "mfe_atr": mfe,
        "mae_atr": mae,
    })


def random_entries(df: pd.DataFrame, n: int, sides=("long", "short"), atr_period: int = 14,
                   warmup: int = 300, seed: int = 0, exclude: np.ndarray | None = None) -> pd.DataFrame:
    """Baseline: entries at the open of random bars, ATR of the previous bar."""
    from ..indicators.volatility import atr as atr_fn

    rng = np.random.default_rng(seed)
    A = atr_fn(df, atr_period).to_numpy(float)
    ok = np.flatnonzero(np.isfinite(np.roll(A, 1)) & (np.arange(len(df)) >= warmup))
    if exclude is not None:
        ok = np.setdiff1d(ok, exclude)
    rows = []
    for side in sides:
        pick = np.sort(rng.choice(ok, size=min(n, len(ok)), replace=False))
        rows.append(pd.DataFrame({
            "side": side, "idx": pick, "time": df.index[pick],
            "entry_price": df["open"].to_numpy(float)[pick], "atr": A[pick - 1],
        }))
    return pd.concat(rows).reset_index(drop=True)
