"""Download / update OHLCV data as configured.

    python scripts/fetch_data.py                       # uses config/default.yaml
    python scripts/fetch_data.py --symbol ETH/USDT --timeframe 1h
"""

import argparse
import logging

from polytrading_trading.config import load_config
from polytrading_trading.data.schema import find_gaps
from polytrading_trading.data.storage import ohlcv_path, update_ohlcv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--exchange")
    ap.add_argument("--market-type")
    ap.add_argument("--symbol")
    ap.add_argument("--timeframe")
    ap.add_argument("--since")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    c = load_config(args.config)["data"]
    for k in ("exchange", "market_type", "symbol", "timeframe", "since"):
        v = getattr(args, k)
        if v:
            c[k] = v
    df = update_ohlcv(c["root"], c["exchange"], c["market_type"], c["symbol"], c["timeframe"], c["since"])
    path = ohlcv_path(c["root"], c["exchange"], c["market_type"], c["symbol"], c["timeframe"])
    print(f"{len(df)} candles {df.index[0]} -> {df.index[-1]} saved to {path}")
    gaps = find_gaps(df, c["timeframe"])
    if len(gaps):
        print(f"warning: {len(gaps)} gaps, {int(gaps.n_missing.sum())} missing candles")


if __name__ == "__main__":
    main()
