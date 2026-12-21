"""Summary statistics for labelled trades."""

from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_FEES = (0.0, 0.0002, 0.001, 0.0025)  # per side: none, maker-ish, typical taker, Bybit EU base taker


def net_r(trades: pd.DataFrame, fee: float) -> pd.Series:
    """R multiple after paying `fee` (fraction) on entry and on exit."""
    risk = trades["sl_atr"] * trades["atr"]
    cost = fee * (trades["entry_price"].abs() + trades["exit_price"].abs())
    return trades["r_mult"] - cost / risk


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z**2 / n
    c = p + z**2 / (2 * n)
    m = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return ((c - m) / d, (c + m) / d)


def summarize(trades: pd.DataFrame, fees=DEFAULT_FEES) -> dict:
    n = len(trades)
    if n == 0:
        return {"n": 0}
    wins = int((trades["outcome"] == "tp").sum())
    lo, hi = wilson(wins, n)
    r = trades["r_mult"]
    se = r.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    out = {
        "n": n,
        "win_rate": wins / n,
        "win_lo": lo,
        "win_hi": hi,
        "sl_rate": float((trades["outcome"] == "sl").mean()),
        "time_rate": float((trades["outcome"] == "time").mean()),
        "mean_r": r.mean(),
        "mean_r_lo": r.mean() - 1.96 * se,
        "mean_r_hi": r.mean() + 1.96 * se,
        "avg_bars": trades["bars_held"].mean(),
        "avg_mfe_atr": trades["mfe_atr"].mean(),
        "atr_pct": float((trades["atr"] / trades["entry_price"].abs()).mean() * 100),
        "entry_bar_exits": float(trades["exit_on_entry_bar"].mean()) if "exit_on_entry_bar" in trades else np.nan,
    }
    for f in fees:
        out[f"net_r_fee{f * 100:g}%"] = net_r(trades, f).mean()
    return out


def table(trades: pd.DataFrame, by=None, fees=DEFAULT_FEES) -> pd.DataFrame:
    if by is None:
        return pd.DataFrame([summarize(trades, fees)], index=["all"])
    rows = {k: summarize(g, fees) for k, g in trades.groupby(by, observed=True)}
    return pd.DataFrame(rows).T


def compare(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """Difference in mean R between two trade sets (a - b) with a normal-approximation z score."""
    ra, rb = a["r_mult"], b["r_mult"]
    diff = ra.mean() - rb.mean()
    se = np.sqrt(ra.var(ddof=1) / len(ra) + rb.var(ddof=1) / len(rb))
    wa, wb = (a["outcome"] == "tp").mean(), (b["outcome"] == "tp").mean()
    return {"mean_r_diff": diff, "z": diff / se if se > 0 else np.nan, "win_rate_diff": wa - wb}
