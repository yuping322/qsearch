"""Conditional regime evaluation & alpha-governor C1-C6 admission wrapper.

Separates fast search-time conditional fitness scoring (used by GA and LLM
evolution loops to discover regime-specialist factors) from hard final
admission (delegated strictly to ``alpha_governor.governance.conditional_regime``).
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from qsearch.core.regime import build_regime_mask, normalize_target_regimes


def compute_daily_rank_ic_series(
    factor_wide: pd.DataFrame,
    close_wide: pd.DataFrame,
    *,
    horizon: int = 5,
    delay: int = 1,
    min_cross_section: int = 10,
) -> pd.Series:
    """Compute strictly causal T+delay cross-sectional Spearman RankIC series.

    Signal observed at close ``t`` enters at ``t + delay`` and earns forward
    return ``close[t + delay + horizon] / close[t + delay] - 1``.
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    if delay < 0:
        raise ValueError(f"delay must be >= 0, got {delay}")

    f = factor_wide.copy()
    c = close_wide.copy()
    f.index = pd.DatetimeIndex(f.index).tz_localize(None)
    c.index = pd.DatetimeIndex(c.index).tz_localize(None)
    common_idx = f.index.intersection(c.index).sort_values()
    common_cols = f.columns.intersection(c.columns)
    if len(common_idx) == 0 or len(common_cols) < min_cross_section:
        return pd.Series(dtype=np.float64, index=common_idx)

    f = f.loc[common_idx, common_cols].astype(np.float64)
    c = c.loc[common_idx, common_cols].astype(np.float64)

    buy_px = c.shift(-delay) if delay > 0 else c
    sell_px = c.shift(-(delay + horizon))
    with np.errstate(divide="ignore", invalid="ignore"):
        fwd_ret = (sell_px / buy_px - 1.0).where(buy_px > 0.0)

    valid_mask = f.notna() & fwd_ret.notna() & np.isfinite(f) & np.isfinite(fwd_ret)
    counts = valid_mask.sum(axis=1)
    f_ranked = f.where(valid_mask).rank(axis=1)
    r_ranked = fwd_ret.where(valid_mask).rank(axis=1)

    ic_series = f_ranked.corrwith(r_ranked, axis=1).replace([np.inf, -np.inf], np.nan)
    ic_series = ic_series.where(counts >= min_cross_section)
    ic_series.name = "rank_ic"
    return ic_series.astype(np.float64)


def compute_daily_ic_from_long(
    factor_values: np.ndarray,
    market_df: pd.DataFrame,
    *,
    horizon: int = 5,
    delay: int = 1,
    min_cross_section: int = 10,
    date_col: str = "trade_date",
    symbol_col: str = "stock_code",
    close_col: str = "close",
) -> pd.Series:
    """Adapter converting a long-aligned factor array into a daily RankIC Series."""
    tmp = pd.DataFrame(
        {
            date_col: pd.to_datetime(market_df[date_col]).dt.tz_localize(None),
            symbol_col: market_df[symbol_col].astype(str),
            "_f": np.asarray(factor_values, dtype=np.float64),
            "_c": market_df[close_col].to_numpy(dtype=np.float64, na_value=np.nan),
        }
    ).drop_duplicates(subset=[date_col, symbol_col], keep="last")
    f_wide = tmp.pivot(index=date_col, columns=symbol_col, values="_f").sort_index()
    c_wide = tmp.pivot(index=date_col, columns=symbol_col, values="_c").sort_index()
    return compute_daily_rank_ic_series(
        f_wide,
        c_wide,
        horizon=horizon,
        delay=delay,
        min_cross_section=min_cross_section,
    )


@dataclass(frozen=True)
class ConditionalScreeningMetrics:
    """Fast search-time conditional regime screening metrics."""

    target_regimes: tuple[str, ...]
    direction: int
    active_days: int
    off_days: int
    n_episodes: int
    in_regime_ic: float
    in_regime_icir: float
    off_regime_mean_ic: float
    off_regime_floor_ic: float
    interaction_lift: float
    interaction_tstat: float
    fitness: float
    icir_by_regime: dict[str, float]


def _annualized_icir(values: np.ndarray, ann_factor: float = 252.0) -> float:
    finite = values[np.isfinite(values)]
    if finite.size < 2:
        return 0.0
    std = float(np.std(finite, ddof=1))
    if not math.isfinite(std) or std <= 1e-12:
        return 0.0
    return float(np.mean(finite) / std * math.sqrt(ann_factor))


def _count_episodes(mask: np.ndarray, min_gap: int = 10) -> int:
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return 0
    episodes = 1
    for i in range(1, idx.size):
        if int(idx[i]) - int(idx[i - 1]) > min_gap:
            episodes += 1
    return episodes


def _welch_tstat(x: np.ndarray, y: np.ndarray) -> float:
    x_f = x[np.isfinite(x)]
    y_f = y[np.isfinite(y)]
    if x_f.size < 3 or y_f.size < 3:
        return 0.0
    vx = float(np.var(x_f, ddof=1)) / float(x_f.size)
    vy = float(np.var(y_f, ddof=1)) / float(y_f.size)
    se = math.sqrt(max(vx + vy, 0.0))
    if se <= 1e-12:
        return 0.0
    return float((np.mean(x_f) - np.mean(y_f)) / se)


def evaluate_conditional_fitness(
    ic_series: pd.Series,
    regime_series: pd.Series,
    target_regimes: Collection[str],
    *,
    off_regime_floor_ic: float = -0.040,
    off_regime_mean_min: float = -0.015,
    annualization_factor: float = 252.0,
    min_active_days: int = 5,
    direction: int | None = None,
) -> ConditionalScreeningMetrics:
    """Score a candidate factor specifically inside ``target_regimes``.

    Rewards strong annualized in-regime ICIR and positive lift over off-regime
    days while heavily penalizing off-regime toxicity.
    """
    targets = normalize_target_regimes(target_regimes)
    ic = ic_series.copy()
    ic.index = pd.DatetimeIndex(ic.index).tz_localize(None)
    reg = regime_series.copy()
    reg.index = pd.DatetimeIndex(reg.index).tz_localize(None)
    reg = reg.reindex(ic.index)

    valid = ic.notna() & reg.notna() & np.isfinite(ic)
    if int(valid.sum()) < min_active_days:
        return ConditionalScreeningMetrics(
            target_regimes=targets,
            direction=1 if direction is None else int(direction),
            active_days=0,
            off_days=0,
            n_episodes=0,
            in_regime_ic=0.0,
            in_regime_icir=0.0,
            off_regime_mean_ic=0.0,
            off_regime_floor_ic=0.0,
            interaction_lift=0.0,
            interaction_tstat=0.0,
            fitness=-float("inf"),
            icir_by_regime={},
        )

    ic_v = ic[valid].astype(np.float64)
    reg_v = reg[valid].astype(str).str.strip().str.upper()
    active_mask = build_regime_mask(reg_v, targets).to_numpy(dtype=bool)
    off_mask = ~active_mask

    raw_vals = ic_v.to_numpy(dtype=np.float64)
    active_raw = raw_vals[active_mask]
    n_active = int(active_raw.size)
    n_off = int(np.sum(off_mask))
    if n_active < min_active_days:
        return ConditionalScreeningMetrics(
            target_regimes=targets,
            direction=1 if direction is None else int(direction),
            active_days=n_active,
            off_days=n_off,
            n_episodes=_count_episodes(active_mask),
            in_regime_ic=0.0,
            in_regime_icir=0.0,
            off_regime_mean_ic=0.0,
            off_regime_floor_ic=0.0,
            interaction_lift=0.0,
            interaction_tstat=0.0,
            fitness=-float("inf"),
            icir_by_regime={},
        )

    eff_dir = direction if direction in (-1, 1) else (1 if float(np.mean(active_raw)) >= 0.0 else -1)
    vals = raw_vals * float(eff_dir)
    in_vals = vals[active_mask]
    off_vals = vals[off_mask]

    in_ic = float(np.mean(in_vals))
    in_icir = _annualized_icir(in_vals, annualization_factor)
    off_mean = float(np.mean(off_vals)) if n_off >= 1 else 0.0
    if n_off >= 1:
        bucket_means = [
            float(np.mean(vals[(reg_v == lbl).to_numpy(dtype=bool)]))
            for lbl in sorted(set(reg_v[off_mask].tolist()))
            if int(np.sum(reg_v == lbl)) >= 3
        ]
        off_floor = min(bucket_means) if bucket_means else off_mean
    else:
        off_floor = 0.0

    lift = in_ic - off_mean
    t_stat = _welch_tstat(in_vals, off_vals) if n_off >= 3 else 0.0
    n_ep = _count_episodes(active_mask)

    icir_by_regime: dict[str, float] = {}
    for lbl in sorted(set(reg_v.tolist())):
        sub = vals[(reg_v == lbl).to_numpy(dtype=bool)]
        if sub.size >= 2:
            icir_by_regime[lbl] = _annualized_icir(sub, annualization_factor)

    # Composite fitness: in-regime ICIR + regime lift bonus - off-regime toxicity penalty
    score = 0.65 * in_icir + 0.25 * max(-2.0, min(4.0, t_stat)) + 5.0 * max(-0.05, min(0.10, lift))
    if off_floor < off_regime_floor_ic:
        score -= 10.0 * abs(off_floor - off_regime_floor_ic) * 10.0
    if off_mean < off_regime_mean_min:
        score -= 5.0 * abs(off_mean - off_regime_mean_min) * 10.0

    return ConditionalScreeningMetrics(
        target_regimes=targets,
        direction=eff_dir,
        active_days=n_active,
        off_days=n_off,
        n_episodes=n_ep,
        in_regime_ic=in_ic,
        in_regime_icir=in_icir,
        off_regime_mean_ic=off_mean,
        off_regime_floor_ic=off_floor,
        interaction_lift=lift,
        interaction_tstat=t_stat,
        fitness=float(score),
        icir_by_regime=icir_by_regime,
    )


def admit_conditional_candidates(
    factor_ic_map: Mapping[str, pd.Series],
    regime_series: pd.Series,
    target_regimes_map: Mapping[str, Collection[str]],
    *,
    directions: Mapping[str, int] | None = None,
    horizon: int = 5,
    config: Any | None = None,
) -> dict[str, dict[str, Any]]:
    """Run hard C1-C6 conditional-regime admission via ``alpha-governor``.

    Returns ``{factor_name: certificate_dict}`` suitable for ``factor_manifest/1.1``.
    """
    from alpha_governor.governance.conditional_regime import (
        ConditionalRegimeConfig,
        evaluate_conditional_regime,
    )

    base_cfg = config if config is not None else ConditionalRegimeConfig(horizon=horizon)
    certs: dict[str, dict[str, Any]] = {}

    for name, ic_series in factor_ic_map.items():
        targets = normalize_target_regimes(target_regimes_map[name])
        eff_dir = None
        if directions is not None and name in directions:
            eff_dir = int(directions[name])
        else:
            screen = evaluate_conditional_fitness(ic_series, regime_series, targets)
            eff_dir = screen.direction

        directed_ic = ic_series.astype(np.float64) * float(eff_dir)
        res = evaluate_conditional_regime(
            name,
            directed_ic,
            regime_series,
            targets,
            config=base_cfg,
        )
        d = res.to_dict()
        d["direction"] = eff_dir
        d["best_horizon"] = int(horizon)
        d["gate6_pass"] = bool(res.admitted)
        d["valid_regime"] = "+".join(targets)
        certs[name] = d
    return certs


__all__ = [
    "ConditionalScreeningMetrics",
    "admit_conditional_candidates",
    "compute_daily_ic_from_long",
    "compute_daily_rank_ic_series",
    "evaluate_conditional_fitness",
]
