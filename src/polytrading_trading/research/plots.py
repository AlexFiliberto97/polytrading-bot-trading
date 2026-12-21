"""Static research charts."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .stats import table

LONG = "#257de0"   # blue
SHORT = "#f47230"  # orange
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def plot_buckets(trades: pd.DataFrame, base: pd.DataFrame, by: str, path, title: str = "") -> None:
    """Mean R (gross, 95% CI) per bucket for long and short, with the random baseline as dashed lines."""
    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=130)
    cats = list(trades[by].cat.categories) if hasattr(trades[by], "cat") else sorted(trades[by].unique())
    x = np.arange(len(cats))
    sides = [sc for sc in (("long", LONG), ("short", SHORT)) if (trades["side"] == sc[0]).any()]
    for k, (side, color) in enumerate(sides):
        tb = table(trades[trades["side"] == side], by).reindex(cats)
        xs = x + (k - 0.5) * 0.25
        m = tb["mean_r"].astype(float)
        err = np.vstack([m - tb["mean_r_lo"].astype(float), tb["mean_r_hi"].astype(float) - m])
        ax.errorbar(xs, m, yerr=err, fmt="o", color=color, ms=7, lw=2, capsize=0, label=f"bud {side}")
        for xi, (mi, ni) in enumerate(zip(m, tb["n"])):
            if pd.notna(ni):
                ax.annotate(f"n={int(ni)}", (xs[xi], tb["mean_r_hi"].astype(float).iloc[xi]), textcoords="offset points",
                            xytext=(0, 4), ha="center", fontsize=7, color=MUTED)
        br = base[base["side"] == side]["r_mult"].mean()
        ax.axhline(br, color=color, lw=1.2, ls="--", alpha=0.8, label=f"random {side}: {br:+.2f}R")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, color=MUTED, fontsize=9)
    ax.set_xlabel("bud length (bars below the top)", color=MUTED, fontsize=9)
    ax.set_ylabel("mean R per trade, before fees", color=MUTED, fontsize=9)
    ax.tick_params(axis="y", colors=MUTED, labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.legend(fontsize=8, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


TP_COLOR, SL_COLOR, LEVEL_COLOR = "#008a17", "#ec4647", "#257de0"
EMA_COLORS = {5: "#f2a600", 10: "#f47230", 60: "#6a4ce2", 223: "#191919"}


def plot_event_grid(df: pd.DataFrame, trades: pd.DataFrame, path, ema_spans=(5, 10, 60, 223),
                    ncols: int = 3, pad_left: int = 15, pad_right: int = 8, max_window: int = 220,
                    title: str = "") -> None:
    """One small candle chart per trade: top candle, bud candles (shaded), level, trigger,
    entry, TP / SL lines until the exit, EMAs."""
    from ..indicators.trend import ema

    E = {s: ema(df["close"], s).to_numpy(float) for s in ema_spans}
    O, H, L, C = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    n = len(trades)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 3.6 * nrows), dpi=110, squeeze=False)
    top_pos = df.index.get_indexer(pd.DatetimeIndex(trades["top_time"]))
    for ax, (_, tr), j in zip(axes.flat, trades.iterrows(), top_pos):
        t, x_exit = int(tr["idx"]), int(tr["exit_idx"])
        a = max(0, j - pad_left, x_exit + pad_right - max_window)
        b = min(len(df) - 1, x_exit + pad_right)
        x = np.arange(a, b + 1)
        up = C[x] >= O[x]
        ax.vlines(x, L[x], H[x], color=MUTED, lw=0.7)
        ax.vlines(x[up], O[x][up], C[x][up], color="#9c9c9c", lw=3)
        ax.vlines(x[~up], C[x][~up], O[x][~up], color="#3a3a3a", lw=3)
        for s in ema_spans:
            ax.plot(x, E[s][x], color=EMA_COLORS.get(s, MUTED), lw=0.9, alpha=0.85, label=f"EMA {s}")
        ax.axvspan(j + 0.5, t - 0.5, color=LEVEL_COLOR, alpha=0.08, lw=0)          # bud candles
        ax.axvspan(j - 0.5, j + 0.5, color=LEVEL_COLOR, alpha=0.18, lw=0)          # top candle
        ax.hlines(tr["level"], j, t, color=LEVEL_COLOR, lw=1.4, ls="--")
        ax.plot([t], [tr["entry_price"]], marker=">" if tr["side"] == "long" else "<", color=INK, ms=8)
        sgn = 1 if tr["side"] == "long" else -1
        tp = tr["entry_price"] + sgn * tr["tp_atr"] * tr["atr"]
        sl = tr["entry_price"] - sgn * tr["sl_atr"] * tr["atr"]
        ax.hlines(tp, t, x_exit, color=TP_COLOR, lw=1.2)
        ax.hlines(sl, t, x_exit, color=SL_COLOR, lw=1.2)
        ax.plot([x_exit], [tr["exit_price"]], marker="x", color=INK, ms=7)
        res = {"tp": "TARGET", "sl": "STOP", "time": "TIME"}[tr["outcome"]]
        ax.set_title(f"{tr['side'].upper()} {pd.Timestamp(tr['time']).strftime('%Y-%m-%d %H:%M')}  "
                     f"bud {int(tr['n_bars'])}  top>{int(tr['left_strength'])}  {res} {tr['r_mult']:+.1f}R",
                     fontsize=8.5, color=INK, loc="left")
        ax.tick_params(labelsize=6.5, colors=MUTED)
        ax.set_xticks([])
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="y", color=GRID, lw=0.5)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles += [Line2D([], [], color=LEVEL_COLOR, ls="--", label="bud level"),
                Patch(color=LEVEL_COLOR, alpha=0.18, label="top candle"),
                Patch(color=LEVEL_COLOR, alpha=0.08, label="bud candles"),
                Line2D([], [], color=TP_COLOR, label="target"), Line2D([], [], color=SL_COLOR, label="stop"),
                Line2D([], [], marker=">", color=INK, ls="", label="entry"),
                Line2D([], [], marker="x", color=INK, ls="", label="exit")]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=8, frameon=False)
    fig.suptitle(title + "   (top>N = the top exceeds the previous N candles)", fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(path)
    plt.close(fig)
