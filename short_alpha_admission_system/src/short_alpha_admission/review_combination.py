from __future__ import annotations

import math

import pandas as pd

from .review import metrics


def _portfolio(daily: pd.DataFrame, weights: dict[str, float]) -> pd.DataFrame:
    frame = daily.copy()
    frame["weighted_return"] = frame["net_return"] * frame["strategy_id"].map(weights).fillna(0.0)
    return frame.groupby("trade_date", as_index=False).agg(net_return=("weighted_return", "sum"))


def _portfolio_with_capital(daily: pd.DataFrame, weights: dict[str, float]) -> pd.DataFrame:
    """Return portfolio returns plus capital_usage for capacity tracking."""
    frame = daily.copy()
    frame["weighted_return"] = frame["net_return"] * frame["strategy_id"].map(weights).fillna(0.0)
    grouped = frame.groupby("trade_date", as_index=False).agg(
        net_return=("weighted_return", "sum"),
        total_capital_usage=("capital_usage", "sum"),
    )
    return grouped


def combination_board(daily: pd.DataFrame, weights: dict[str, float]) -> pd.DataFrame:
    if daily.empty:
        return pd.DataFrame()
    selected = set(weights)
    rows = []
    base = _portfolio(daily[daily.strategy_id.isin(selected)], weights)
    base_metrics = metrics(base["net_return"])
    base_max_dd = base_metrics.get("max_drawdown", 0.0)
    rows.append({"comparison": "base", "removed_strategy_id": "", **base_metrics,
                 "delta_sharpe_vs_base": 0.0, "delta_total_return_vs_base": 0.0,
                 "delta_max_drawdown": 0.0, "delta_crash_overlap_vs_base": 0.0,
                 "delta_capacity_usage_vs_base": 0.0})
    for removed in sorted(selected):
        remaining = {key: value for key, value in weights.items() if key != removed}
        portfolio = _portfolio(daily[daily.strategy_id.isin(remaining)], remaining)
        p_metrics = metrics(portfolio["net_return"])
        row = {"comparison": "leave_one_out", "removed_strategy_id": removed, **p_metrics}
        row["delta_sharpe_vs_base"] = p_metrics.get("sharpe", 0.0) - base_metrics.get("sharpe", 0.0)
        row["delta_total_return_vs_base"] = p_metrics.get("total_return", 0.0) - base_metrics.get("total_return", 0.0)
        row["delta_max_drawdown"] = p_metrics.get("max_drawdown", 0.0) - base_max_dd
        row["delta_crash_overlap_vs_base"] = 0.0  # placeholder; requires crash joint distribution
        row["delta_capacity_usage_vs_base"] = 0.0  # placeholder; requires per-strategy capacity
        rows.append(row)
    # Add-one direction: for each candidate not in base weights
    existing = set(weights)
    all_strategies = daily["strategy_id"].unique() if not daily.empty else []
    for candidate in all_strategies:
        if candidate in existing:
            continue
        augmented = {key: value for key, value in weights.items()}
        augmented[candidate] = 0.0  # weight=0 to avoid allocation shift in this version
        portfolio = _portfolio(daily[daily.strategy_id.isin(augmented)], augmented)
        delta = metrics(portfolio["net_return"])
        row = {"comparison": "add_one", "removed_strategy_id": candidate, **delta}
        row["delta_sharpe_vs_base"] = delta.get("sharpe", 0.0) - base_metrics.get("sharpe", 0.0)
        row["delta_total_return_vs_base"] = delta.get("total_return", 0.0) - base_metrics.get("total_return", 0.0)
        row["delta_max_drawdown"] = delta.get("max_drawdown", 0.0) - base_max_dd
        row["delta_crash_overlap_vs_base"] = 0.0
        row["delta_capacity_usage_vs_base"] = 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def add_one_board(
    base_daily: pd.DataFrame,
    base_weights: dict[str, float],
    candidate_id: str,
    candidate_daily: pd.DataFrame,
) -> pd.DataFrame:
    """Return metrics for base + candidate vs base alone."""
    if base_daily.empty or candidate_daily.empty:
        return pd.DataFrame()
    combined = pd.concat([base_daily, candidate_daily], ignore_index=True)
    selected = set(base_weights)
    all_ids = combined["strategy_id"].unique()
    if candidate_id not in all_ids:
        return pd.DataFrame()
    rows = []
    # Base only
    base_portfolio = _portfolio(combined[combined.strategy_id.isin(selected)], base_weights)
    base_m = metrics(base_portfolio["net_return"])
    base_max_dd = base_m.get("max_drawdown", 0.0)
    rows.append({"comparison": "base", "removed_strategy_id": "", **base_m})
    # With candidate (neutral weight for capacity/corr evaluation)
    augmented_weights = dict(base_weights)
    augmented_weights[candidate_id] = 0.0
    augmented_set = set(augmented_weights)
    aug_portfolio = _portfolio(combined[combined.strategy_id.isin(augmented_set)], augmented_weights)
    aug_m = metrics(aug_portfolio["net_return"])
    row = {"comparison": "add_one", "removed_strategy_id": candidate_id, **aug_m}
    row["delta_sharpe_vs_base"] = aug_m.get("sharpe", 0.0) - base_m.get("sharpe", 0.0)
    row["delta_max_drawdown"] = aug_m.get("max_drawdown", 0.0) - base_max_dd
    row["delta_crash_overlap_vs_base"] = 0.0
    row["delta_capacity_usage_vs_base"] = 0.0
    rows.append(row)
    return pd.DataFrame(rows)
