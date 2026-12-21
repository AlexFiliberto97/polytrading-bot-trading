"""Statistical study of the "bud" pattern.

    python scripts/study_bud.py                         # data from config/default.yaml
    python scripts/study_bud.py --csv my_btc.csv
    python scripts/study_bud.py --synthetic             # fake data: should show NO edge
    python scripts/study_bud.py --tp 2 --sl 1 --max-bars 48
    python scripts/study_bud.py --entry close           # enter at the trigger candle's close (no intrabar ambiguity)
    python scripts/study_bud.py --resample 1h           # build 15m / 1h / 4h candles from the stored data
    python scripts/study_bud.py --symbol SOL/USDT        # any symbol already downloaded with fetch_data.py
    python scripts/study_bud.py --holdout               # ONLY at the very end: also evaluates the last 30%

Writes out/bud/<name>/: report.md, trades.parquet, baseline.parquet, by_length.png
By default only the first 70% of the data (research set) is analysed.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from polytrading_trading.config import load_config
from polytrading_trading.data.schema import to_ohlcv
from polytrading_trading.data.storage import load_ohlcv, ohlcv_path, symbol_slug
from polytrading_trading.indicators.volatility import atr as atr_fn
from polytrading_trading.data.synthetic import synthetic_ohlcv
from polytrading_trading.patterns.bud import BudConfig, detect_buds
from polytrading_trading.research.labeling import random_entries, triple_barrier
from polytrading_trading.research.plots import plot_buckets
from polytrading_trading.research.stats import compare, table

COLS = ["n", "win_rate", "win_lo", "win_hi", "mean_r", "mean_r_lo", "mean_r_hi",
        "net_r_fee0.02%", "net_r_fee0.1%", "net_r_fee0.25%", "avg_bars", "entry_bar_exits", "atr_pct"]


def load_data(args, cfg):
    d = cfg["data"]
    if args.synthetic:
        return synthetic_ohlcv(n=120_000, seed=11), "SYNTHETIC_DATA_not_real_market"
    if args.csv:
        raw = pd.read_csv(args.csv)
        ts = next(c for c in raw.columns if c.lower() in ("timestamp", "time", "date", "datetime", "open_time", "ts"))
        unit = "ms" if pd.api.types.is_numeric_dtype(raw[ts]) else None
        return to_ohlcv(raw, ts_col=ts, unit=unit), Path(args.csv).stem
    p = ohlcv_path(d["root"], d["exchange"], d["market_type"], d["symbol"], d["timeframe"])
    return load_ohlcv(p), f"{d['exchange']}_{symbol_slug(d['symbol'])}_{d['timeframe']}"


def resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    return df.resample(rule, label="left", closed="left").agg(agg).dropna()


def add_buckets(t: pd.DataFrame) -> pd.DataFrame:
    t = t.copy()
    t["length"] = pd.cut(t["n_bars"], [2, 5, 10, 20, 50, 10_000], labels=["3-5", "6-10", "11-20", "21-50", "51+"])
    t["top_left_strength"] = pd.cut(t["left_strength"], [-1, 5, 20, 100, 500, 10**9],
                                    labels=["<=5", "6-20", "21-100", "101-500", "500+"])
    t["top_breaks_fast_emas"] = t["top_cross_fast"].map({True: "yes", False: "no"})
    t["trend"] = np.select(
        [t["dist_ema_slow_atr"] > 0, t["dist_ema_slow_atr"] <= 0], ["with (beyond EMA223)", "against"], "n/a"
    )
    t["ema_stack"] = t["ema_stack_aligned"].map({True: "aligned", False: "not aligned"})
    t["tightness"] = pd.qcut(t["range_atr"], 3, labels=["tight", "mid", "wide"], duplicates="drop")
    t["closest_approach"] = pd.qcut(t["gap_to_top_atr"], 3, labels=["very close", "mid", "far"], duplicates="drop")
    t["year"] = t["time"].dt.year
    return t


def mfe_table(t: pd.DataFrame, b: pd.DataFrame) -> str:
    rows = {}
    for label, d in (("bud", t), ("random", b)):
        for side, g in d[d["outcome"] == "sl"].groupby("side"):
            m = g["mfe_atr"]
            rows[f"{label} / {side}"] = {"stopped trades": len(g), "MFE >= 0.5": (m >= 0.5).mean(),
                                         "MFE >= 1": (m >= 1).mean(), "MFE >= 1.5": (m >= 1.5).mean(),
                                         "median MFE": m.median()}
    return pd.DataFrame(rows).T.to_markdown(floatfmt=".3f")


def fmt(df: pd.DataFrame) -> str:
    cols = [c for c in COLS if c in df.columns]
    d = df[cols].astype(float).copy()
    d["n"] = d["n"].astype(int)
    return d.to_markdown(floatfmt=".3f")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--csv")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--tp", type=float, default=2.0, help="take profit, ATR multiples")
    ap.add_argument("--sl", type=float, default=1.0, help="stop loss, ATR multiples")
    ap.add_argument("--max-bars", type=int, default=48, help="time limit in bars")
    ap.add_argument("--symbol", help="override data.symbol from the config")
    ap.add_argument("--exchange", help="override data.exchange from the config")
    ap.add_argument("--timeframe", help="override data.timeframe from the config")
    ap.add_argument("--right-rule", choices=["upper", "inside"], help="override bud.right_rule")
    ap.add_argument("--min-bars", type=int, help="override bud.min_bars")
    ap.add_argument("--sides", nargs="+", choices=["long", "short"], default=["long"],
                    help="which sides to study (default: long only)")
    ap.add_argument("--entry", choices=["stop", "close"], default="stop",
                    help="stop: stop order at the level; close: market order at the trigger candle's close")
    ap.add_argument("--resample", help="e.g. 15min, 1h, 4h: aggregate the candles before the study")
    ap.add_argument("--holdout", action="store_true", help="also evaluate the last 30%% (use once, at the end)")
    ap.add_argument("--research-frac", type=float, default=0.7)
    ap.add_argument("--out", default="out/bud")
    args = ap.parse_args()

    cfg = load_config(args.config)
    for k in ("symbol", "exchange", "timeframe"):
        if getattr(args, k):
            cfg["data"][k] = getattr(args, k)
    df, name = load_data(args, cfg)
    if args.resample:
        df = resample_ohlcv(df, args.resample)
        name += f"_resampled_{args.resample}"
    if args.right_rule:
        cfg.setdefault("bud", {})["right_rule"] = args.right_rule
    if args.min_bars:
        cfg.setdefault("bud", {})["min_bars"] = args.min_bars
    b = cfg.get("bud", {})
    name += f"_{b.get('right_rule', 'upper')}_n{b.get('min_bars', 3)}"
    name += f"_entry-{args.entry}_tp{args.tp:g}_sl{args.sl:g}_t{args.max_bars}"
    bud_cfg = BudConfig.from_dict(cfg.get("bud"))
    split = df.index[int(len(df) * args.research_frac)]

    events = detect_buds(df, bud_cfg, sides=tuple(args.sides))
    at_close = args.entry == "close"
    if at_close:  # market order at the trigger candle's close, ATR known at that close
        events["entry_price"] = df["close"].to_numpy(float)[events["idx"].to_numpy()]
        events["atr"] = atr_fn(df, bud_cfg.atr_period).to_numpy(float)[events["idx"].to_numpy()]
    trades = add_buckets(triple_barrier(df, events, args.tp, args.sl, args.max_bars, entry_at_close=at_close))
    rnd = random_entries(df, min(max(5 * len(events), 5000), 50_000), sides=tuple(args.sides), seed=1, at_close=at_close)
    base = triple_barrier(df, rnd, args.tp, args.sl, args.max_bars, entry_at_close=at_close)
    base["year"] = base["time"].dt.year

    periods = [("RESEARCH", trades["time"] < split, base["time"] < split)]
    if args.holdout:
        periods.append(("HOLDOUT", trades["time"] >= split, base["time"] >= split))

    out = Path(args.out) / name
    out.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# Bud pattern study: {name}",
        "",
        f"Data: {df.index[0]} -> {df.index[-1]} ({len(df)} bars). Research/holdout split at {split}.",
        f"Trade rules: entry = {'market order at the trigger candle close' if at_close else 'stop order at the level'}; "
        f"TP {args.tp} ATR, SL {args.sl} ATR, time limit {args.max_bars} bars. "
        f"Bud: top > previous {bud_cfg.left} high(s), >= {bud_cfg.min_bars} candles never reaching it, "
        f"right rule '{bud_cfg.right_rule}', EMAs {bud_cfg.ema_spans}.",
        "",
        "Columns: win_rate = share of trades reaching TP (with 95% CI); mean_r = average result in units of risk "
        "(gross, 95% CI); net_r_feeX% = mean R after paying X% per side; entry_bar_exits = share of trades "
        "closed on the entry candle; atr_pct = average ATR as % of price (fee drag in R = 2 x fee / (SL x atr_pct)). "
        f"With these barriers a coin flip wins about {args.sl / (args.tp + args.sl):.0%} of the time.",
    ]
    for label, mt, mb in periods:
        t, b = trades[mt], base[mb]
        lines += ["", f"## {label} period", "", "### Bud vs random entries (same rules)", ""]
        both = pd.concat([table(t, "side").assign(set="bud"), table(b, "side").assign(set="random")])
        both.index = [f"{s} / {i}" for s, i in zip(both["set"], both.index)]
        lines.append(fmt(both))
        c = compare(t, b)
        lines += ["", f"Bud minus random: mean R {c['mean_r_diff']:+.3f} (z = {c['z']:.2f}), "
                      f"win rate {c['win_rate_diff']:+.3f}. |z| < 2 means no evidence of a difference.", ""]
        for by, title in [
            (["side", "length"], "By bud length"),
            (["side", "top_left_strength"], "How many earlier candles the top exceeds (how 'big' a high it is)"),
            (["side", "top_breaks_fast_emas"], "Top candle breaks fast EMAs (5 & 10)"),
            (["side", "trend"], "Trend context"),
            (["side", "ema_stack"], "EMA stack 5>10>60>223 (mirrored for shorts)"),
            (["side", "tightness"], "Bud tightness (range in ATR, terciles)"),
            (["side", "closest_approach"], "How close the bud got to the top (terciles)"),
            (["side", "year"], "Stability by year"),
        ]:
            lines += [f"### {title}", "", fmt(table(t, by)), ""]
        lines += ["### Random baseline by year", "", fmt(table(b, ["side", "year"])), ""]
        lines += ["### How far stopped trades went in our favour before stopping out (MFE, in ATR)", "",
                  "Share of stopped trades whose best price reached at least X ATR in our favour first. "
                  "High values mean a trailing / break-even stop could have saved many of them. "
                  "(Entry candle counted only up to its close, so these are slight underestimates.)", "",
                  mfe_table(t, b), ""]
        if label == "RESEARCH":
            plot_buckets(t, b, "length", out / "by_length.png", title=f"{name} - research period")

    lines += [
        "",
        "## Caveats",
        "- Many buckets are compared: with ~30 groups, one or two will look 'significant' by chance. "
        "Trust only effects that are large, consistent across years and sides, and confirmed on the holdout.",
        "- Overlapping trades are not independent, so confidence intervals are somewhat optimistic.",
        "- Entry assumes a stop order filled exactly at the level (or at the open on gaps); real fills can be worse.",
    ]
    (out / "report.md").write_text("\n".join(lines))
    trades.to_parquet(out / "trades.parquet")
    base.to_parquet(out / "baseline.parquet")
    print("\n".join(lines[:4]))
    print(f"\nReport: {out / 'report.md'}")


if __name__ == "__main__":
    main()
