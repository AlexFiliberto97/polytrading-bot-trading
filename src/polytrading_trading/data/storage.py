"""Local parquet storage: data/<exchange>/<market_type>/<SYMBOL>/<timeframe>.parquet"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .schema import to_ohlcv, validate_ohlcv


def symbol_slug(symbol: str) -> str:
    return symbol.replace("/", "").replace(":", "_").upper()


def ohlcv_path(root: str | Path, exchange: str, market_type: str, symbol: str, timeframe: str) -> Path:
    return Path(root) / exchange / market_type / symbol_slug(symbol) / f"{timeframe}.parquet"


def save_ohlcv(df: pd.DataFrame, path: str | Path) -> Path:
    validate_ohlcv(df)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    return path


def load_ohlcv(path: str | Path) -> pd.DataFrame:
    return to_ohlcv(pd.read_parquet(path))


def update_ohlcv(root, exchange, market_type, symbol, timeframe, since, fetcher=None) -> pd.DataFrame:
    """Download only what is missing after the last stored candle and append it."""
    from .fetch import fetch_ohlcv

    fetcher = fetcher or fetch_ohlcv
    path = ohlcv_path(root, exchange, market_type, symbol, timeframe)
    if path.exists():
        old = load_ohlcv(path)
        start = old.index[-1] if len(old) else pd.Timestamp(since, tz="UTC")
    else:
        old, start = None, pd.Timestamp(since, tz="UTC")
    new = fetcher(symbol=symbol, timeframe=timeframe, since=start, exchange_id=exchange, market_type=market_type)
    df = new if old is None else to_ohlcv(pd.concat([old, new]))
    save_ohlcv(df, path)
    return df
