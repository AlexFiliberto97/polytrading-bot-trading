"""Trend indicators. Every value at bar t uses only bars <= t."""

from __future__ import annotations

import pandas as pd


def ema(series: pd.Series, span: int) -> pd.Series:
    """Exponential moving average (standard, alpha = 2 / (span + 1)), NaN until `span` bars exist."""
    return series.ewm(span=span, adjust=False, min_periods=span).mean().rename(f"ema_{span}")


def emas(df: pd.DataFrame, spans=(5, 10, 60, 223), col: str = "close") -> pd.DataFrame:
    return pd.concat([ema(df[col], s) for s in spans], axis=1)
