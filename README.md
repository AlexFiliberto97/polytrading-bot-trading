# polytrading-bot-trading

Trading module of the **polytrading-bot** framework. Current scope: crypto, starting
with BTC/USDT 5m, but everything works on any asset/timeframe with OHLCV data.

## Status

| Area | State |
|---|---|
| OHLCV schema, validation, gap check | done |
| Download via ccxt (default Bybit spot) + parquet storage, incremental update | written, **not yet tested live** (no exchange access from the dev sandbox) |
| Synthetic data generator (tests / offline dev) | done |
| ATR | done |
| Support / resistance levels (point-in-time) + per-bar ML features | done, tested incl. no-look-ahead test |
| Backtest engine, other indicators (book chapters), ML pipeline | next |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest                                                # 7 tests
python scripts/fetch_data.py                          # BTC/USDT 5m from Bybit, see config/default.yaml
python scripts/build_levels.py                        # levels + features + chart in out/
python scripts/build_levels.py --synthetic            # same, on fake data (no download)
python scripts/build_levels.py --csv my_data.csv      # any CSV with timestamp + OHLCV
```

## Layout

```
config/default.yaml           all parameters (data source, level hyperparameters)
src/polytrading_trading/
  data/schema.py              canonical OHLCV frame (UTC index, float columns, checks)
  data/fetch.py               ccxt downloader with paging + retries
  data/storage.py             data/<exchange>/<market>/<SYMBOL>/<tf>.parquet
  data/synthetic.py           fake prices for tests (never judge strategies on it)
  indicators/volatility.py    true range, ATR (Wilder)
  features/levels.py          support/resistance engine
  features/plot.py            chart of candles + zones
scripts/                      CLI entry points
tests/
```

## Support / resistance: definitions

All distances are in **ATR multiples**, so parameters transfer across assets and timeframes.

- **Pivot**: bar whose high (low) beats `pivot_left` bars before and `pivot_right` bars after.
  It becomes known only `pivot_right` bars later; that is when it enters the system.
- **Level** = zone around one or more pivots. A new pivot within `merge_atr` of a level joins it.
  Zone = pivot prices ± `zone_pad_atr` (this is the *touch tolerance*), max `max_zone_atr` wide.
- **Touch**: price enters the zone after being outside (consecutive bars inside = one touch).
- **Hold**: the touch ends with a close on the same side it came from.
- **Bounce**: a hold followed, within `reaction_window` bars, by a move ≥ `bounce_atr` away.
- **Break**: the touch ends on the opposite side → role flips (support ↔ resistance).
- **Retired** after `max_breaks` breaks, when price is `max_dist_atr` away, or after `max_age_bars`.

### Outputs (`out/<name>/`)

- `levels.parquet` – one row per level: zone, times, n_pivots, touches, holds, bounces, breaks,
  avg/max reaction, avg touch volume, current role, heuristic score.
- `level_events.parquet` – every created / pivot_merge / touch / bounce / hold_no_bounce / break / retired.
- `level_features.parquet` – **one row per candle, known at that candle's close** (ML input):
  for the nearest support (`lvl_sup_*`) and resistance (`lvl_res_*`): distance, width, touches,
  holds, bounces, breaks, n_pivots, age, bars since touch, bounce rate, avg reaction, score;
  plus `lvl_n_active`, `lvl_n_near`, `lvl_in_zone`.

`tests/test_levels.py::test_no_lookahead` recomputes features on truncated data and checks they
match: any change to the engine must keep this test green.

## Notes / TODO

- Hyperparameters: tune only on training data, or compute features with 2–3 parameter sets
  (fast/slow levels) and let the model choose.
- Two levels can drift close to each other over time; a periodic level-merge step is a TODO.
- Exchange: Bybit EU (MiCA) is spot only, 0.25% taker fee at base tier, and may list BTC/USDC or
  BTC/EUR rather than BTC/USDT. Data for research can come from the deepest BTCUSDT market;
  execution venue is decided later. Check the symbol before going live.
