import numpy as np
import pandas as pd

from polytrading_trading.data.schema import to_ohlcv
from polytrading_trading.data.synthetic import synthetic_ohlcv
from polytrading_trading.patterns.bud import BudConfig, detect_buds, mirror
from polytrading_trading.research.labeling import random_entries, triple_barrier


def _frame(highs, lows=None, closes=None):
    h = np.array(highs, float)
    lo = h - 1 if lows is None else np.array(lows, float)
    c = (h + lo) / 2 if closes is None else np.array(closes, float)
    o = np.concatenate([[c[0]], c[:-1]])
    o = np.clip(o, lo, h)
    idx = pd.date_range("2025-01-01", periods=len(h), freq="5min", tz="UTC")
    return to_ohlcv(pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": 1.0}, index=idx))


def test_detects_simple_long_bud():
    base = [100.0] * 30
    highs = base + [101, 102, 103, 110, 108, 107, 108.5, 109, 112, 113]
    df = _frame(highs)
    ev = detect_buds(df, BudConfig(left=3, min_bars=3, atr_period=5), sides=("long",))
    row = ev[ev["level"] == 110].iloc[0]
    assert row["n_bars"] == 4
    assert df.index[row["idx"]] == df.index[len(base) + 8]  # first bar above 110
    assert row["entry_price"] >= 110


def test_short_is_mirror_of_long():
    df = synthetic_ohlcv(n=3000, seed=5)
    short = detect_buds(df, sides=("short",))
    long_on_mirror = detect_buds(mirror(df), sides=("long",))
    assert list(short["idx"]) == list(long_on_mirror["idx"])
    np.testing.assert_allclose(short["level"].to_numpy(), -long_on_mirror["level"].to_numpy())


def test_bud_no_lookahead():
    df = synthetic_ohlcv(n=4000, seed=2)
    full = detect_buds(df)
    cut = 2500
    part = detect_buds(df.iloc[: cut + 1])
    a = full[full["idx"] <= cut].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, part.reset_index(drop=True))


def test_triple_barrier_hand_case():
    # entry at 100 with ATR 1: TP 102, SL 99
    highs = [100.5] * 20 + [100.2, 101.0, 102.5]
    lows = [99.5] * 20 + [99.6, 100.1, 101.0]
    closes = [100.0] * 20 + [100.0, 100.8, 102.2]
    df = _frame(highs, lows, closes)
    ev = pd.DataFrame({"side": ["long"], "idx": [20], "entry_price": [100.0], "atr": [1.0]})
    tr = triple_barrier(df, ev, tp_atr=2, sl_atr=1, max_bars=2)
    assert tr.loc[0, "outcome"] == "tp" and tr.loc[0, "r_mult"] == 2.0
    # same bar hits both -> stop
    highs2 = highs[:21] + [102.5, 100]
    lows2 = lows[:21] + [98.5, 99]
    closes2 = closes[:21] + [100, 99.5]
    tr2 = triple_barrier(_frame(highs2, lows2, closes2), ev, tp_atr=2, sl_atr=1, max_bars=2)
    assert tr2.loc[0, "outcome"] == "sl" and tr2.loc[0, "r_mult"] == -1.0


def test_random_baseline_is_flat_on_random_walk():
    rng = np.random.default_rng(0)
    n = 40000
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, n)))
    o = np.concatenate([[100], c[:-1]])
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.001, n)))
    lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.001, n)))
    idx = pd.date_range("2025-01-01", periods=n, freq="5min", tz="UTC")
    df = to_ohlcv(pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": 1.0}, index=idx))
    tr = triple_barrier(df, random_entries(df, 8000, seed=3), 2, 1, 48)
    r = tr["r_mult"]
    assert abs(r.mean()) < 3 * r.std() / np.sqrt(len(r)) + 0.02  # no free edge from the labeling rules


def test_entry_bar_exit_is_at_the_barrier_not_the_close():
    # entry at 100, ATR 1 -> TP 102; the entry candle closes at 106 (far beyond TP)
    highs = [100.5] * 20 + [106.5, 107, 107]
    lows = [99.5] * 20 + [99.8, 105, 105]
    closes = [100.0] * 20 + [106.0, 106, 106]
    df = _frame(highs, lows, closes)
    ev = pd.DataFrame({"side": ["long"], "idx": [20], "entry_price": [100.0], "atr": [1.0]})
    tr = triple_barrier(df, ev, tp_atr=2, sl_atr=1, max_bars=2)
    assert tr.loc[0, "outcome"] == "tp" and tr.loc[0, "r_mult"] == 2.0 and tr.loc[0, "exit_on_entry_bar"]


def test_entry_at_close_starts_on_next_bar():
    highs = [100.5] * 20 + [106.5, 106.2, 108.5]
    lows = [99.5] * 20 + [99.8, 105.5, 106]
    closes = [100.0] * 20 + [106.0, 106, 108]
    df = _frame(highs, lows, closes)
    ev = pd.DataFrame({"side": ["long"], "idx": [20], "entry_price": [106.0], "atr": [1.0]})
    tr = triple_barrier(df, ev, tp_atr=2, sl_atr=1, max_bars=2, entry_at_close=True)
    assert tr.loc[0, "outcome"] == "tp" and tr.loc[0, "bars_held"] == 2 and tr.loc[0, "r_mult"] == 2.0


def test_lower_high_in_downmove_is_a_top_and_nearest_level_triggers_first():
    from polytrading_trading.patterns.bud import find_triggers
    # big top at 120, then a lower high at 110 followed by 4 lower candles, then a candle to 112
    H = np.array([100, 105, 120, 115, 108, 110, 107, 106, 105, 104, 112], float)
    L = H - 2
    pairs = find_triggers(H, L, BudConfig(left=1, min_bars=3))
    assert pairs == [(5, 10)]  # 110 broken by the last candle; 120 still live


def test_reaching_the_top_kills_it():
    from polytrading_trading.patterns.bud import find_triggers
    H = np.array([100, 110, 105, 110, 104, 103, 102, 111], float)  # bar 3 touches 110 exactly
    pairs = find_triggers(H, H - 2, BudConfig(left=1, min_bars=3))
    assert pairs == [(3, 7)]  # bar 1 is dead; bar 3 (equal high, but > bar 2) is the live top


def test_inside_rule_requires_lows_above_the_top_candle_low():
    from polytrading_trading.patterns.bud import find_triggers
    H = np.array([100, 110, 108, 107, 108, 112], float)
    L_inside = np.array([98, 100, 101, 102, 101, 105], float)
    L_broken = np.array([98, 100, 101, 99, 101, 105], float)  # bar 3 goes below the top candle's low
    assert find_triggers(H, L_inside, BudConfig(min_bars=3, right_rule="inside")) == [(1, 5)]
    assert find_triggers(H, L_broken, BudConfig(min_bars=3, right_rule="inside")) == []
    assert find_triggers(H, L_broken, BudConfig(min_bars=3, right_rule="upper")) == [(1, 5)]
