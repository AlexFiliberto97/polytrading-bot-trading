"""Offline tests of the downloader with a fake ccxt exchange."""

import pandas as pd

from polytrading_trading.data.fetch import fetch_ohlcv
from polytrading_trading.data.storage import load_ohlcv, ohlcv_path, update_ohlcv

STEP = 300_000  # 5m in ms
START = 1735689600000  # 2025-01-01


class FakeExchange:
    def __init__(self, n=2500):
        self.rows = [[START + i * STEP, 100 + i, 101 + i, 99 + i, 100.5 + i, 1.0] for i in range(n)]
        self.calls = 0

    def fetch_ohlcv(self, symbol, timeframe, since=None, limit=1000):
        self.calls += 1
        return [r for r in self.rows if r[0] >= since][:limit]


def test_paging_and_timestamps():
    ex = FakeExchange()
    until = pd.Timestamp(START + 2400 * STEP, unit="ms", tz="UTC")
    for since in ("2025-01-01", pd.Timestamp("2025-01-01", tz="UTC"), pd.Timestamp("2025-01-01")):
        df = fetch_ohlcv(since=since, until=until, exchange=ex)
        assert len(df) == 2400 and df.index[0] == pd.Timestamp("2025-01-01", tz="UTC")
        assert df.index.to_series().diff().dropna().eq(pd.Timedelta("5min")).all()


def test_update_appends(tmp_path):
    ex = FakeExchange()
    first = lambda **kw: fetch_ohlcv(**kw, exchange=FakeExchange(1200), until=pd.Timestamp(START + 1200 * STEP, unit="ms", tz="UTC"))
    update_ohlcv(tmp_path, "fake", "spot", "BTC/USDT", "5m", "2025-01-01", fetcher=first)
    second = lambda **kw: fetch_ohlcv(**kw, exchange=ex, until=pd.Timestamp(START + 2000 * STEP, unit="ms", tz="UTC"))
    df = update_ohlcv(tmp_path, "fake", "spot", "BTC/USDT", "5m", "2025-01-01", fetcher=second)
    assert len(df) == 2000
    assert len(load_ohlcv(ohlcv_path(tmp_path, "fake", "spot", "BTC/USDT", "5m"))) == 2000
