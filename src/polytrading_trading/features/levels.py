"""Support / resistance levels, computed point-in-time (no look-ahead).

How it works
------------
1. **Pivots.** Bar j is a pivot high if its high is strictly above the previous
   ``pivot_left`` highs and >= the next ``pivot_right`` highs (mirror for lows).
   A pivot at j is only *known* at bar ``j + pivot_right`` (its confirmation bar);
   that is when it enters the system.
2. **Levels are zones.** A confirmed pivot within ``merge_atr * ATR`` of an active
   level's center joins that level; otherwise it creates a new one. The zone is
   [min(pivot prices) - pad, max(pivot prices) + pad], pad = ``zone_pad_atr * ATR``,
   and never thicker than ``max_zone_atr * ATR``.
3. **Interactions**, tracked bar by bar for every active level:
   - *touch*: price enters the zone (bar range intersects it) after being outside.
     Consecutive bars inside the zone are one touch (one "episode").
   - the episode ends on the first close outside the zone:
     - same side it came from -> the level *held* (rejection). If within
       ``reaction_window`` bars price moves at least ``bounce_atr * ATR`` away from
       the zone, it is a *bounce*.
     - opposite side -> *break* (crossing). The level flips role
       (support <-> resistance) and stays alive until ``max_breaks``.
   - a level is retired when price is farther than ``max_dist_atr * ATR``, after
     ``max_breaks`` crossings, or after ``max_age_bars``.
4. **Outputs.**
   - ``levels``: one row per level with its final statistics;
   - ``events``: every touch / bounce / hold-without-bounce / break with its bar;
   - ``features``: one row per bar, describing the nearest support and resistance
     *as known at that bar's close*. This is the table meant for ML.

Role: a level is a *support* when the current close is above it and a *resistance*
when below. The "score" column is a simple, documented heuristic; for ML prefer
the raw counts and let the model weigh them.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields

import numpy as np
import pandas as pd

from ..indicators.volatility import atr as atr_fn


@dataclass
class LevelConfig:
    atr_period: int = 14
    pivot_left: int = 10
    pivot_right: int = 10
    merge_atr: float = 0.5
    zone_pad_atr: float = 0.15
    max_zone_atr: float = 1.0
    bounce_atr: float = 1.0
    reaction_window: int = 12
    max_breaks: int = 4
    max_dist_atr: float = 40.0
    max_age_bars: int | None = None
    score_decay_bars: int = 2000
    near_atr: float = 0.5

    @classmethod
    def from_dict(cls, d: dict | None) -> "LevelConfig":
        d = d or {}
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"Unknown level parameters: {sorted(unknown)}")
        return cls(**d)


@dataclass
class Level:
    id: int
    origin: str                 # "high" (from pivot highs) or "low"
    first_pivot_idx: int
    created_idx: int            # confirmation bar: first bar where the level is known
    pad: float
    pivot_prices: list = field(default_factory=list)
    pivot_idxs: list = field(default_factory=list)
    zone_low: float = 0.0
    zone_high: float = 0.0
    touches: int = 0
    holds: int = 0              # episodes that ended on the same side (rejections)
    bounces: int = 0            # holds followed by a reaction >= bounce_atr
    breaks: int = 0             # crossings
    last_touch_idx: int = -1
    reaction_sum_atr: float = 0.0
    reaction_max_atr: float = 0.0
    touch_volume_sum: float = 0.0
    active: bool = True
    retired_idx: int = -1
    retired_reason: str = ""
    # episode state
    side: int = 0               # +1 price above zone, -1 below (last close outside the zone)
    in_zone: bool = False
    entry_side: int = 0
    pending: dict | None = None  # reaction measurement after a hold

    @property
    def center(self) -> float:
        return 0.5 * (self.zone_low + self.zone_high)

    def set_zone(self, max_width: float) -> None:
        lo = min(self.pivot_prices) - self.pad
        hi = max(self.pivot_prices) + self.pad
        if hi - lo > max_width:
            mid = float(np.median(self.pivot_prices))
            lo, hi = mid - max_width / 2, mid + max_width / 2
        self.zone_low, self.zone_high = lo, hi


def find_pivots(df: pd.DataFrame, left: int, right: int) -> tuple[np.ndarray, np.ndarray]:
    """Boolean arrays marking pivot highs / lows *at the pivot bar*.

    Uses future bars (up to j + right): only consult them at bar j + right or later.
    """
    h, lo = df["high"], df["low"]
    left_max = h.shift(1).rolling(left, min_periods=left).max()
    right_max = h[::-1].shift(1).rolling(right, min_periods=right).max()[::-1]
    left_min = lo.shift(1).rolling(left, min_periods=left).min()
    right_min = lo[::-1].shift(1).rolling(right, min_periods=right).min()[::-1]
    ph = ((h > left_max) & (h >= right_max)).to_numpy()
    pl = ((lo < left_min) & (lo <= right_min)).to_numpy()
    return ph, pl


class LevelResult:
    def __init__(self, levels: pd.DataFrame, events: pd.DataFrame, features: pd.DataFrame, config: LevelConfig):
        self.levels, self.events, self.features, self.config = levels, events, features, config

    def save(self, folder) -> None:
        from pathlib import Path
        import json

        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.levels.to_parquet(folder / "levels.parquet")
        self.events.to_parquet(folder / "level_events.parquet")
        self.features.to_parquet(folder / "level_features.parquet")
        (folder / "level_config.json").write_text(json.dumps(asdict(self.config), indent=2))


def compute_levels(df: pd.DataFrame, config: LevelConfig | dict | None = None, prefix: str = "lvl_") -> LevelResult:
    cfg = config if isinstance(config, LevelConfig) else LevelConfig.from_dict(config)
    n = len(df)
    H = df["high"].to_numpy(float)
    L = df["low"].to_numpy(float)
    C = df["close"].to_numpy(float)
    V = df["volume"].to_numpy(float)
    A = atr_fn(df, cfg.atr_period).to_numpy(float)
    ph, pl = find_pivots(df, cfg.pivot_left, cfg.pivot_right)
    R = cfg.pivot_right

    all_levels: list[Level] = []
    active: list[Level] = []
    events: list[tuple] = []
    feat_cols = _feature_names()
    F = np.full((n, len(feat_cols)), np.nan)

    for i in range(n):
        a = A[i]
        if not math.isfinite(a) or a <= 0:
            continue
        h, lo, c = H[i], L[i], C[i]

        # 1) update existing levels with bar i
        still: list[Level] = []
        for lv in active:
            _update_level(lv, i, h, lo, c, V[i], a, cfg, events)
            if lv.active:
                still.append(lv)
        active = still

        # 2) add pivots confirmed at bar i (pivot bar j = i - R)
        j = i - R
        if j >= 0:
            for is_piv, price, origin in ((ph[j], H[j], "high"), (pl[j], L[j], "low")):
                if not is_piv:
                    continue
                lv = _nearest(active, price, cfg.merge_atr * a)
                if lv is not None:
                    lv.pivot_prices.append(price)
                    lv.pivot_idxs.append(j)
                    lv.set_zone(cfg.max_zone_atr * a)
                    events.append((lv.id, i, "pivot_merge", price))
                else:
                    lv = Level(
                        id=len(all_levels), origin=origin, first_pivot_idx=j, created_idx=i,
                        pad=cfg.zone_pad_atr * a, pivot_prices=[price], pivot_idxs=[j],
                        touches=1, last_touch_idx=j,
                    )
                    lv.set_zone(cfg.max_zone_atr * a)
                    lv.side = 1 if c > lv.zone_high else -1 if c < lv.zone_low else (-1 if origin == "high" else 1)
                    all_levels.append(lv)
                    active.append(lv)
                    events.append((lv.id, i, "created", price))

        # 3) point-in-time features at the close of bar i
        F[i] = _bar_features(active, i, c, a, cfg)

    features = pd.DataFrame(F, index=df.index, columns=[prefix + f for f in feat_cols])
    levels = _levels_frame(all_levels, df.index, n, cfg)
    ev = pd.DataFrame(events, columns=["level_id", "idx", "event", "price"])
    ev.insert(2, "timestamp", df.index[ev["idx"].to_numpy()] if len(ev) else pd.DatetimeIndex([], tz="UTC"))
    return LevelResult(levels, ev, features, cfg)


def _nearest(active: list[Level], price: float, tol: float) -> Level | None:
    best, best_d = None, tol
    for lv in active:
        d = abs(lv.center - price)
        if d <= best_d:
            best, best_d = lv, d
    return best


def _resolve_pending(lv: Level, events: list, i: int, bounced: bool) -> None:
    p = lv.pending
    lv.pending = None
    r = p["max_exc"] / p["atr"]
    lv.reaction_sum_atr += r
    lv.reaction_max_atr = max(lv.reaction_max_atr, r)
    if bounced:
        lv.bounces += 1
        events.append((lv.id, i, "bounce", r))
    else:
        events.append((lv.id, i, "hold_no_bounce", r))


def _update_level(lv: Level, i, h, lo, c, v, a, cfg: LevelConfig, events: list) -> None:
    # reaction after a previous hold
    if lv.pending is not None:
        p = lv.pending
        exc = (h - lv.zone_high) if p["side"] > 0 else (lv.zone_low - lo)
        p["max_exc"] = max(p["max_exc"], exc)
        if p["max_exc"] >= cfg.bounce_atr * p["atr"]:
            _resolve_pending(lv, events, i, True)
        elif i - p["exit_idx"] >= cfg.reaction_window:
            _resolve_pending(lv, events, i, False)

    touched = h >= lv.zone_low and lo <= lv.zone_high
    if touched and not lv.in_zone:
        if lv.pending is not None:  # came back before the reaction completed
            _resolve_pending(lv, events, i, False)
        lv.in_zone = True
        lv.entry_side = lv.side
        lv.touches += 1
        lv.last_touch_idx = i
        lv.touch_volume_sum += v
        events.append((lv.id, i, "touch", c))

    close_side = 1 if c > lv.zone_high else -1 if c < lv.zone_low else 0
    if lv.in_zone and close_side != 0:
        lv.in_zone = False
        if lv.entry_side == close_side:
            lv.holds += 1
            exc = (h - lv.zone_high) if close_side > 0 else (lv.zone_low - lo)
            lv.pending = {"side": close_side, "exit_idx": i, "atr": a, "max_exc": max(exc, 0.0)}
            if lv.pending["max_exc"] >= cfg.bounce_atr * a:
                _resolve_pending(lv, events, i, True)
        elif lv.entry_side != 0:
            lv.breaks += 1
            events.append((lv.id, i, "break", c))
    if close_side != 0:
        lv.side = close_side

    # retirement
    reason = ""
    if lv.breaks > cfg.max_breaks:
        reason = "max_breaks"
    elif min(abs(c - lv.zone_low), abs(c - lv.zone_high)) > cfg.max_dist_atr * a:
        reason = "too_far"
    elif cfg.max_age_bars is not None and i - lv.created_idx > cfg.max_age_bars:
        reason = "too_old"
    if reason:
        if lv.pending is not None:
            _resolve_pending(lv, events, i, False)
        lv.active, lv.retired_idx, lv.retired_reason = False, i, reason
        events.append((lv.id, i, "retired", c))


_LEVEL_FEATS = [
    "dist_atr", "width_atr", "touches", "holds", "bounces", "breaks", "n_pivots",
    "age_bars", "bars_since_touch", "bounce_rate", "avg_reaction_atr", "score",
]


def _feature_names() -> list[str]:
    names = [f"sup_{f}" for f in _LEVEL_FEATS] + [f"res_{f}" for f in _LEVEL_FEATS]
    return names + ["n_active", "n_near", "in_zone"]


def _score(lv: Level, i: int, cfg: LevelConfig) -> float:
    base = len(lv.pivot_prices) + 0.5 * lv.touches + 1.5 * lv.bounces - 1.0 * lv.breaks
    return base * math.exp(-(i - lv.last_touch_idx) / cfg.score_decay_bars)


def _level_feats(lv: Level, i: int, c: float, a: float, cfg: LevelConfig, is_sup: bool) -> list[float]:
    dist = (c - lv.zone_high) / a if is_sup else (lv.zone_low - c) / a
    return [
        dist,
        (lv.zone_high - lv.zone_low) / a,
        lv.touches,
        lv.holds,
        lv.bounces,
        lv.breaks,
        len(lv.pivot_prices),
        i - lv.created_idx,
        i - lv.last_touch_idx,
        lv.bounces / lv.holds if lv.holds else np.nan,
        lv.reaction_sum_atr / (lv.holds) if lv.holds else np.nan,
        _score(lv, i, cfg),
    ]


def _bar_features(active: list[Level], i: int, c: float, a: float, cfg: LevelConfig) -> np.ndarray:
    k = len(_LEVEL_FEATS)
    out = np.full(2 * k + 3, np.nan)
    sup = res = None
    n_near = 0
    in_zone = 0
    for lv in active:
        if lv.zone_low <= c <= lv.zone_high:
            in_zone = 1
        if abs(c - lv.center) <= cfg.near_atr * a:
            n_near += 1
        if lv.center < c:
            if sup is None or lv.center > sup.center:
                sup = lv
        elif lv.center > c:
            if res is None or lv.center < res.center:
                res = lv
    if sup is not None:
        out[:k] = _level_feats(sup, i, c, a, cfg, True)
    if res is not None:
        out[k:2 * k] = _level_feats(res, i, c, a, cfg, False)
    out[2 * k:] = [len(active), n_near, in_zone]
    return out


def _levels_frame(levels: list[Level], index: pd.DatetimeIndex, n: int, cfg: LevelConfig) -> pd.DataFrame:
    rows = []
    for lv in levels:
        rows.append({
            "level_id": lv.id,
            "origin": lv.origin,
            "zone_low": lv.zone_low,
            "zone_high": lv.zone_high,
            "center": lv.center,
            "first_pivot_time": index[lv.first_pivot_idx],
            "created_time": index[lv.created_idx],
            "last_touch_time": index[lv.last_touch_idx],
            "retired_time": index[lv.retired_idx] if lv.retired_idx >= 0 else pd.NaT,
            "retired_reason": lv.retired_reason,
            "active": lv.active,
            "n_pivots": len(lv.pivot_prices),
            "touches": lv.touches,
            "holds": lv.holds,
            "bounces": lv.bounces,
            "breaks": lv.breaks,
            "avg_reaction_atr": lv.reaction_sum_atr / lv.holds if lv.holds else np.nan,
            "max_reaction_atr": lv.reaction_max_atr,
            "avg_touch_volume": lv.touch_volume_sum / max(lv.touches - 1, 1),
            "current_role": "support" if lv.side > 0 else "resistance",
            "score_at_end": _score(lv, n - 1, cfg) if lv.active else np.nan,
        })
    return pd.DataFrame(rows)
