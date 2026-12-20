import pandas as pd
import pytest

from polytrading_trading.data.schema import OHLCVError, find_gaps, to_ohlcv
from polytrading_trading.data.synthetic import synthetic_ohlcv
from polytrading_trading.data.storage import load_ohlcv, save_ohlcv


def test_to_ohlcv_from_ccxt_rows():
    rows = [[1735689600000, 1, 2, 0.5, 1.5, 10], [1735689900000, 1.5, 2, 1, 1.2, 5]]
    df = to_ohlcv(pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"]), ts_col="ts", unit="ms")
    assert str(df.index.tz) == "UTC" and list(df.columns) == ["open", "high", "low", "close", "volume"]


def test_rejects_bad_candle():
    idx = pd.date_range("2025-01-01", periods=1, freq="5min", tz="UTC")
    with pytest.raises(OHLCVError):
        to_ohlcv(pd.DataFrame({"open": [1], "high": [0.5], "low": [0.4], "close": [1], "volume": [1]}, index=idx))


def test_roundtrip_and_gaps(tmp_path):
    df = synthetic_ohlcv(n=500, seed=3)
    p = save_ohlcv(df, tmp_path / "x.parquet")
    back = load_ohlcv(p)
    pd.testing.assert_frame_equal(df, back, check_freq=False)
    holed = df.drop(df.index[100:103])
    g = find_gaps(holed, "5m")
    assert len(g) == 1 and g.loc[0, "n_missing"] == 3
