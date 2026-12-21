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
    for k, (side, color) in enumerate((("long", LONG), ("short", SHORT))):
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
