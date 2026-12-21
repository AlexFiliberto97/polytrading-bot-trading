"""Download OHLCV candles from any ccxt exchange (default: Bybit spot)."""

from __future__ import annotations

import logging
import time

import pandas as pd

from .schema import timeframe_to_ms, to_ohlcv

log = logging.getLogger(__name__)


def make_exchange(exchange_id: str = "bybit", market_type: str = "spot"):
    import ccxt  # imported lazily so the rest of the package works without it

    cls = getattr(ccxt, exchange_id)
    return cls({"enableRateLimit": True, "options": {"defaultType": market_type}})


def fetch_ohlcv(
    symbol: str = "BTC/USDT",
    timeframe: str = "5m",
    since: str | pd.Timestamp | None = None,
    until: str | pd.Timestamp | None = None,
    exchange_id: str = "bybit",
    market_type: str = "spot",
    batch_limit: int = 1000,
    exchange=None,
    max_retries: int = 5,
) -> pd.DataFrame:
    """Fetch candles in [since, until) paging forward. Returns the canonical OHLCV frame.

    The last candle is dropped if it is still open (not closed yet).
    """
    ex = exchange or make_exchange(exchange_id, market_type)
    tf_ms = timeframe_to_ms(timeframe)
    now_ms = int(time.time() * 1000)
    since_ms = int(pd.Timestamp(since, tz="UTC").value // 1_000_000) if since else now_ms - 1000 * tf_ms
    until_ms = int(pd.Timestamp(until, tz="UTC").value // 1_000_000) if until else now_ms

    rows: list[list] = []
    cursor = since_ms
    while cursor < until_ms:
        for attempt in range(max_retries):
            try:
                batch = ex.fetch_ohlcv(symbol, timeframe, since=cursor, limit=batch_limit)
                break
            except Exception as e:  # network hiccups, rate limits
                wait = 2**attempt
                log.warning("fetch failed (%s), retry in %ss", e, wait)
                time.sleep(wait)
        else:
            raise RuntimeError(f"Giving up fetching {symbol} {timeframe} at {cursor}")
        if not batch:
            break
        rows.extend(b for b in batch if b[0] < until_ms)
        last = batch[-1][0]
        if last < cursor:  # defensive: exchange returned older data
            break
        cursor = last + tf_ms
        log.info("%s %s: %d candles, up to %s", symbol, timeframe, len(rows), pd.Timestamp(last, unit="ms", tz="UTC"))

    if not rows:
        return to_ohlcv(pd.DataFrame(columns=["ts", "open", "high", "low", "close", "volume"]), ts_col="ts", unit="ms")
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
    df = df[df["ts"] + tf_ms <= now_ms]  # drop the still-open candle
    return to_ohlcv(df, ts_col="ts", unit="ms")
