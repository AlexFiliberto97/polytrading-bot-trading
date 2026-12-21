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
| EMA | done |
| "Bud" pattern detector (long + mirrored short) with point-in-time features | done, tested incl. no-look-ahead |
| Triple-barrier labeling, random-entry baseline, statistics report | done |
| Backtest engine, other indicators (book chapters), ML pipeline | next |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest                                                # 12 tests
python scripts/fetch_data.py                          # BTC/USDT 5m from Bybit, see config/default.yaml
python scripts/build_levels.py                        # levels + features + chart in out/
python scripts/build_levels.py --synthetic            # same, on fake data (no download)
python scripts/build_levels.py --csv my_data.csv      # any CSV with timestamp + OHLCV
python scripts/study_bud.py                           # statistical study of the "bud" pattern
```

If Bybit refuses the download from your country, set `exchange: binance` in `config/default.yaml`
(research data can come from the deepest BTCUSDT market; execution is a separate decision).

## "Bud" pattern study (`scripts/study_bud.py`)

- **Pattern** (long; short is the mirror): a top = candle with a high above the previous `left`
  candle(s) (default 1). It stays *live* until a later candle reaches its high; several tops can be
  live at once (stack). Trigger = first candle breaking a live top that has at least `min_bars`
  candles after it; entry with a stop order at the top (or at the open on a gap).
  `right_rule: inside` also requires the later candles' lows to stay above the top candle's low.
  `left_strength` (how many earlier candles the top exceeds) measures how "big" the high is.
- **Features** per event (known before entry): bud length, depth, tightness, closest approach to the
  top, candles near the top, whether the top candle broke EMA 5/10, how the bud leaned on the EMAs,
  distance from EMA 60/223, EMA stack alignment, hour, weekday.
- **Outcome**: TP / SL in ATR and a time limit (`--tp --sl --max-bars`). Conservative: the entry bar
  only counts its close, and a bar touching both barriers is a stop.
- **Baseline**: random entries with identical rules. The pattern is only interesting if it beats it.
- **Fees**: results shown gross and net of 0 / 0.02 / 0.1 / 0.25 % per side.
- **Research / holdout**: by default only the first 70 % of the data is analysed. Run `--holdout`
  once, at the end, to check that conclusions survive on unseen data.
- Output in `out/bud/<name>/`: `report.md`, `trades.parquet` (one row per trade with all features,
  ready for ML), `baseline.parquet`, `by_length.png`.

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
  indicators/trend.py         EMA
  patterns/bud.py             bud pattern detector
  research/labeling.py        triple-barrier outcomes, random baseline
  research/stats.py           win rate (Wilson CI), mean R, fees, comparisons
  research/plots.py           research charts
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
