"""Synthetic OHLCV generator, for tests and for developing without market access.

Random walk with stochastic volatility plus a few "magnet" price levels that
price tends to react to, so the level detector has something to find.
It is NOT market data: never draw conclusions about strategies from it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import timeframe_to_ms, to_ohlcv


def synthetic_ohlcv(
    n: int = 20_000,
    timeframe: str = "5m",
    start: str = "2025-01-01",
    price0: float = 60_000.0,
    seed: int = 0,
    n_magnets: int = 8,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    steps_per_candle = 10
    m = n * steps_per_candle
    # stochastic volatility (log-AR(1))
    logv = np.empty(m)
    logv[0] = np.log(0.0004)
    eps_v = rng.normal(0, 0.02, m)
    for i in range(1, m):
        logv[i] = logv[i - 1] + 0.001 * (np.log(0.0004) - logv[i - 1]) + eps_v[i]
    vol = np.exp(logv)
    magnets = price0 * np.exp(rng.uniform(-0.25, 0.25, n_magnets))

    p = np.empty(m)
    p[0] = price0
    shocks = rng.standard_normal(m)
    for i in range(1, m):
        r = vol[i] * shocks[i]
        # repel from the nearest magnet when very close (creates bounces)
        d = (p[i - 1] - magnets) / magnets
        k = np.argmin(np.abs(d))
        if abs(d[k]) < 0.002 and rng.random() < 0.7:
            r += np.sign(d[k]) * vol[i] * 0.8
        p[i] = p[i - 1] * np.exp(r)

    p = p.reshape(n, steps_per_candle)
    prev_close = np.concatenate([[price0], p[:-1, -1]])
    o = prev_close
    c = p[:, -1]
    h = np.maximum(p.max(axis=1), o)
    lo = np.minimum(p.min(axis=1), o)
    volume = rng.lognormal(3, 0.6, n) * (1 + 50 * np.abs(c / o - 1))
    ts = pd.Timestamp(start, tz="UTC") + pd.to_timedelta(np.arange(n) * timeframe_to_ms(timeframe), unit="ms")
    df = pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": volume}, index=ts)
    return to_ohlcv(df)
