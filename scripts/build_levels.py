"""Compute support/resistance levels + per-bar features and save them.

    python scripts/build_levels.py                     # data from config/default.yaml
    python scripts/build_levels.py --csv my_btc.csv    # any CSV with timestamp,open,high,low,close,volume
    python scripts/build_levels.py --synthetic         # no data needed (fake prices, for testing)

Outputs in out/<name>/: levels.parquet, level_events.parquet,
level_features.parquet, level_config.json, levels.png
"""

import argparse
from pathlib import Path

import pandas as pd

from polytrading_trading.config import load_config
from polytrading_trading.data.schema import to_ohlcv
from polytrading_trading.data.storage import load_ohlcv, ohlcv_path, symbol_slug
from polytrading_trading.data.synthetic import synthetic_ohlcv
from polytrading_trading.features.levels import LevelConfig, compute_levels
from polytrading_trading.features.plot import plot_levels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--csv", help="CSV with a timestamp column (ISO or epoch ms) and OHLCV columns")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default="out")
    ap.add_argument("--plot-bars", type=int, default=600)
    args = ap.parse_args()

    cfg = load_config(args.config)
    d = cfg["data"]
    if args.synthetic:
        df, name = synthetic_ohlcv(n=30_000, seed=7), "SYNTHETIC_DATA_not_real_market"
    elif args.csv:
        raw = pd.read_csv(args.csv)
        ts_col = next(c for c in raw.columns if c.lower() in ("timestamp", "time", "date", "datetime", "open_time", "ts"))
        unit = "ms" if pd.api.types.is_numeric_dtype(raw[ts_col]) else None
        df, name = to_ohlcv(raw, ts_col=ts_col, unit=unit), Path(args.csv).stem
    else:
        df = load_ohlcv(ohlcv_path(d["root"], d["exchange"], d["market_type"], d["symbol"], d["timeframe"]))
        name = f"{d['exchange']}_{symbol_slug(d['symbol'])}_{d['timeframe']}"

    level_cfg = LevelConfig.from_dict(cfg.get("levels"))
    res = compute_levels(df, level_cfg)
    out = Path(args.out) / name
    res.save(out)
    plot_levels(df, res, last_n=args.plot_bars, path=str(out / "levels.png"), title=name)
    print(f"{len(res.levels)} levels ({int(res.levels.active.sum())} active), {len(res.events)} events -> {out}")
    print(res.events["event"].value_counts().to_string())


if __name__ == "__main__":
    main()
