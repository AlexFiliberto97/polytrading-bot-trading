import numpy as np
import pandas as pd
import pytest

from polytrading_trading.data.synthetic import synthetic_ohlcv
from polytrading_trading.data.schema import to_ohlcv
from polytrading_trading.features.levels import LevelConfig, compute_levels, find_pivots


@pytest.fixture(scope="module")
def df():
    return synthetic_ohlcv(n=4000, seed=1)


def test_no_lookahead(df):
    """Features at bar t must be identical whether or not future bars exist."""
    full = compute_levels(df).features
    for cut in (1500, 2700, 3999):
        part = compute_levels(df.iloc[: cut + 1]).features
        pd.testing.assert_frame_equal(full.iloc[: cut + 1], part)


def test_pivots_simple():
    highs = [1, 2, 3, 10, 3, 2, 1, 2, 3]
    lows = [h - 0.5 for h in highs]
    idx = pd.date_range("2025-01-01", periods=len(highs), freq="5min", tz="UTC")
    d = to_ohlcv(pd.DataFrame({"open": lows, "high": highs, "low": lows, "close": lows, "volume": 1.0}, index=idx))
    ph, pl = find_pivots(d, 2, 2)
    assert list(np.flatnonzero(ph)) == [3]


def test_touch_bounce_break_counts():
    """Hand-made path: level at 100, two bounces from above, then a break down."""
    a = 1.0  # we make every bar's range ~1 so ATR ~ 1
    closes = (
        [110, 108, 106, 104, 102, 100.5, 100, 99.8, 100.2, 101, 103, 105, 107]  # first low ~99.3 -> pivot
        + [105, 103, 101, 100.3, 102, 104, 106, 108]   # touch + bounce
        + [106, 104, 102, 100.4, 102.5, 105, 107]      # touch + bounce
        + [105, 103, 101, 99, 97, 95, 93, 91]          # break down
    )
    pre = [110.0] * 30
    closes = pre + closes
    c = np.array(closes, float)
    o = np.concatenate([[c[0]], c[:-1]])
    h = np.maximum(o, c) + 0.5 * a
    lo = np.minimum(o, c) - 0.5 * a
    idx = pd.date_range("2025-01-01", periods=len(c), freq="5min", tz="UTC")
    d = to_ohlcv(pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": 1.0}, index=idx))
    cfg = LevelConfig(atr_period=5, pivot_left=3, pivot_right=3, merge_atr=1.0, bounce_atr=1.0, reaction_window=6)
    res = compute_levels(d, cfg)
    lv = res.levels.loc[(res.levels["center"] - 99.5).abs().idxmin()]
    assert lv["origin"] == "low"
    assert lv["bounces"] >= 2
    assert lv["breaks"] >= 1
    assert lv["current_role"] == "resistance"


def test_feature_columns_and_sanity(df):
    res = compute_levels(df)
    f = res.features
    assert len(f) == len(df)
    assert {"lvl_sup_dist_atr", "lvl_res_dist_atr", "lvl_n_active"} <= set(f.columns)
    valid = f.dropna(subset=["lvl_sup_dist_atr"])
    # nearest support center is below close -> its distance from zone top can be negative only inside the zone
    assert (valid["lvl_sup_dist_atr"] > -LevelConfig().max_zone_atr - 1e-9).all()
    assert (res.levels["zone_high"] >= res.levels["zone_low"]).all()
    assert set(res.events["event"]) <= {"created", "pivot_merge", "touch", "bounce", "hold_no_bounce", "break", "retired"}
