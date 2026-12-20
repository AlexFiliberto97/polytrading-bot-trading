"""Static chart of candles with support/resistance zones (debug / visual check)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SUPPORT = "#257de0"     # blue
RESISTANCE = "#f47230"  # orange
INK = "#191919"
MUTED = "#666666"


def plot_levels(df: pd.DataFrame, result, last_n: int = 600, path: str = "levels.png", title: str = "") -> str:
    d = df.iloc[-last_n:]
    t0, t1 = d.index[0], d.index[-1]
    x = np.arange(len(d))
    pos = pd.Series(x, index=d.index)

    fig, ax = plt.subplots(figsize=(12, 6), dpi=130)
    up = d["close"] >= d["open"]
    ax.vlines(x, d["low"], d["high"], color=MUTED, linewidth=0.6)
    ax.vlines(x[up], d["open"][up], d["close"][up], color="#9c9c9c", linewidth=2.2)
    ax.vlines(x[~up], d["close"][~up], d["open"][~up], color="#3a3a3a", linewidth=2.2)

    lv = result.levels
    alive = lv[(lv["created_time"] <= t1) & (lv["retired_time"].isna() | (lv["retired_time"] >= t0))]
    lo_y, hi_y = d["low"].min(), d["high"].max()
    pad = (hi_y - lo_y) * 0.05
    alive = alive[(alive["zone_high"] >= lo_y - pad) & (alive["zone_low"] <= hi_y + pad)]
    last_close = d["close"].iloc[-1]
    min_gap = (hi_y - lo_y + 2 * pad) * 0.02
    labelled: list[float] = []
    for _, r in alive.sort_values("score_at_end", ascending=False).iterrows():
        start = pos.index.searchsorted(max(r["created_time"], t0))
        end_t = r["retired_time"] if pd.notna(r["retired_time"]) else t1
        end = pos.index.searchsorted(min(end_t, t1))
        color = SUPPORT if r["center"] < last_close else RESISTANCE
        alpha = min(0.15 + 0.05 * r["bounces"], 0.55)
        ax.fill_between([start, max(end, start + 1)], r["zone_low"], r["zone_high"], color=color, alpha=alpha, linewidth=0)
        if (pd.isna(r["retired_time"]) or r["retired_time"] >= t1) and all(
            abs(r["center"] - y) > min_gap for y in labelled
        ):
            labelled.append(r["center"])
            ax.annotate(f"{int(r['touches'])}T {int(r['bounces'])}B {int(r['breaks'])}X",
                        (len(d) + 2, r["center"]), fontsize=7, color=INK, va="center")

    ticks = np.linspace(0, len(d) - 1, 6).astype(int)
    ax.set_xticks(ticks)
    ax.set_xticklabels([d.index[i].strftime("%m-%d %H:%M") for i in ticks], fontsize=8, color=MUTED)
    ax.tick_params(axis="y", labelsize=8, colors=MUTED)
    ax.set_xlim(-2, len(d) + 30)
    ax.set_ylim(lo_y - pad, hi_y + pad)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=SUPPORT, alpha=0.4, label="Support (below last close)"),
                       Patch(color=RESISTANCE, alpha=0.4, label="Resistance (above last close)")],
              loc="lower left", fontsize=8, frameon=True, facecolor="white", edgecolor="none", framealpha=0.9)
    ax.set_title(title + "   labels: T=touches B=bounces X=breaks", fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path
