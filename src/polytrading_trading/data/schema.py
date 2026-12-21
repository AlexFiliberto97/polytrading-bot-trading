"""Canonical OHLCV format used everywhere in the project.

A frame is valid when:
- the index is a tz-aware UTC DatetimeIndex named ``timestamp`` (candle open time),
  sorted and without duplicates;
- it has float columns ``open, high, low, close, volume`` (extra columns are kept);
- high >= max(open, close) and low <= min(open, close).
"""

from __future__ import annotations

import pandas as pd

OHLCV_COLUMNS = ["open", "high", "low", "close", "volume"]


class OHLCVError(ValueError):
    pass


def to_ohlcv(df: pd.DataFrame, ts_col: str | None = None, unit: str | None = None) -> pd.DataFrame:
    """Normalise any frame with OHLCV columns to the canonical format.

    ``ts_col``: column holding timestamps (if not already the index).
    ``unit``: e.g. "ms" when timestamps are epoch milliseconds.
    """
    out = df.copy()
    out.columns = [str(c).lower() for c in out.columns]
    if ts_col is not None:
        ts = out.pop(ts_col.lower())
        idx = pd.to_datetime(ts, unit=unit, utc=True) if unit else pd.to_datetime(ts, utc=True)
        out.index = pd.DatetimeIndex(idx)
    elif not isinstance(out.index, pd.DatetimeIndex):
        raise OHLCVError("Pass ts_col or provide a DatetimeIndex")
    if out.index.tz is None:
        out.index = out.index.tz_localize("UTC")
    else:
        out.index = out.index.tz_convert("UTC")
    out.index.name = "timestamp"
    missing = [c for c in OHLCV_COLUMNS if c not in out.columns]
    if missing:
        raise OHLCVError(f"Missing columns: {missing}")
    out[OHLCV_COLUMNS] = out[OHLCV_COLUMNS].astype("float64")
    out = out[~out.index.duplicated(keep="last")].sort_index()
    validate_ohlcv(out)
    return out


def validate_ohlcv(df: pd.DataFrame) -> None:
    if not isinstance(df.index, pd.DatetimeIndex) or df.index.tz is None:
        raise OHLCVError("Index must be a tz-aware DatetimeIndex")
    if not df.index.is_monotonic_increasing or df.index.has_duplicates:
        raise OHLCVError("Index must be sorted and unique")
    missing = [c for c in OHLCV_COLUMNS if c not in df.columns]
    if missing:
        raise OHLCVError(f"Missing columns: {missing}")
    if df[OHLCV_COLUMNS].isna().any().any():
        raise OHLCVError("NaN values in OHLCV columns")
    tol = 1e-9 * df["close"].abs().max()
    bad = (df["high"] + tol < df[["open", "close"]].max(axis=1)) | (
        df["low"] - tol > df[["open", "close"]].min(axis=1)
    )
    if bad.any():
        raise OHLCVError(f"{int(bad.sum())} candles have inconsistent high/low, first at {df.index[bad][0]}")


def find_gaps(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Return the missing-candle gaps (start, end, n_missing)."""
    step = pd.Timedelta(timeframe_to_ms(timeframe), unit="ms")
    d = df.index.to_series().diff()
    gaps = d[d > step]
    return pd.DataFrame(
        {"after": gaps.index - gaps.values, "before": gaps.index, "n_missing": (gaps / step - 1).astype(int)}
    ).reset_index(drop=True)


def timeframe_to_ms(timeframe: str) -> int:
    units = {"m": 60_000, "h": 3_600_000, "d": 86_400_000, "w": 604_800_000}
    return int(timeframe[:-1]) * units[timeframe[-1]]


def to_utc(ts) -> pd.Timestamp:
    """Any date-like (string, datetime, Timestamp, naive or tz-aware) -> tz-aware UTC Timestamp."""
    t = pd.Timestamp(ts)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
