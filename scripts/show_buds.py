"""Draw random examples of detected bud trades, to check visually what the code selects.

    python scripts/show_buds.py                              # 12 random examples, both sides
    python scripts/show_buds.py --side long --min-len 20     # long buds of 20+ candles
    python scripts/show_buds.py --outcome sl --pages 3       # 3 pages of losing trades
    python scripts/show_buds.py --min-strength 100           # only tops above the previous 100 candles
    python scripts/show_buds.py --right-rule inside --symbol SOL/USDT

Only the research period is sampled (holdout stays untouched). Output: out/bud_examples/<name>/page_N.png
"""

import argparse
from pathlib import Path

import numpy as np

from polytrading_trading.config import load_config
from polytrading_trading.indicators.volatility import atr as atr_fn
from polytrading_trading.patterns.bud import BudConfig, detect_buds
from polytrading_trading.research.labeling import triple_barrier
from polytrading_trading.research.plots import plot_event_grid
from study_bud import load_data, resample_ohlcv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--csv")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--symbol")
    ap.add_argument("--exchange")
    ap.add_argument("--timeframe")
    ap.add_argument("--resample")
    ap.add_argument("--right-rule", choices=["upper", "inside"])
    ap.add_argument("--min-bars", type=int, help="bud.min_bars used for detection")
    ap.add_argument("--entry", choices=["stop", "close"], default="stop")
    ap.add_argument("--tp", type=float, default=2.0)
    ap.add_argument("--sl", type=float, default=1.0)
    ap.add_argument("--max-bars", type=int, default=48)
    ap.add_argument("--side", choices=["long", "short"], default="long")
    ap.add_argument("--min-len", type=int, default=0, help="only buds with at least this many candles")
    ap.add_argument("--max-len", type=int, default=10**9)
    ap.add_argument("--min-strength", type=int, default=0, help="only tops exceeding at least N earlier candles")
    ap.add_argument("--outcome", choices=["tp", "sl", "time"])
    ap.add_argument("--n", type=int, default=12, help="examples per page")
    ap.add_argument("--pages", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--research-frac", type=float, default=0.7)
    ap.add_argument("--out", default="out/bud_examples")
    args = ap.parse_args()

    cfg = load_config(args.config)
    for k in ("symbol", "exchange", "timeframe"):
        if getattr(args, k):
            cfg["data"][k] = getattr(args, k)
    b = cfg.setdefault("bud", {})
    if args.right_rule:
        b["right_rule"] = args.right_rule
    if args.min_bars:
        b["min_bars"] = args.min_bars
    df, name = load_data(args, cfg)
    if args.resample:
        df = resample_ohlcv(df, args.resample)
        name += f"_{args.resample}"
    bud_cfg = BudConfig.from_dict(b)
    df_research = df.iloc[: int(len(df) * args.research_frac)]

    ev = detect_buds(df_research, bud_cfg, sides=(args.side,))
    ev = ev[(ev["n_bars"] >= args.min_len) & (ev["n_bars"] <= args.max_len) & (ev["left_strength"] >= args.min_strength)]
    if args.side:
        ev = ev[ev["side"] == args.side]
    if args.entry == "close":
        ev = ev.copy()
        ev["entry_price"] = df_research["close"].to_numpy(float)[ev["idx"].to_numpy()]
        ev["atr"] = atr_fn(df_research, bud_cfg.atr_period).to_numpy(float)[ev["idx"].to_numpy()]
    tr = triple_barrier(df_research, ev, args.tp, args.sl, args.max_bars, entry_at_close=args.entry == "close")
    if args.outcome:
        tr = tr[tr["outcome"] == args.outcome]
    if tr.empty:
        print("No trades match the filters.")
        return
    rng = np.random.default_rng(args.seed)
    pick = rng.choice(len(tr), size=min(len(tr), args.n * args.pages), replace=False)
    sample = tr.iloc[np.sort(pick)]
    out = Path(args.out) / f"{name}_{bud_cfg.right_rule}_n{bud_cfg.min_bars}"
    out.mkdir(parents=True, exist_ok=True)
    for p in range(args.pages):
        chunk = sample.iloc[p * args.n:(p + 1) * args.n]
        if chunk.empty:
            break
        path = out / f"page_{p + 1}.png"
        plot_event_grid(df_research, chunk, path, ema_spans=bud_cfg.ema_spans, title=f"{name} - {len(tr)} matching trades, random sample")
        print(path)


if __name__ == "__main__":
    main()
