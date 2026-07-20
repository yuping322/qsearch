from __future__ import annotations

import pandas as pd

from .review import metrics


def _active_weights(weights: dict[str, float]) -> dict[str, float]:
    """Only positive allocations participate in the base portfolio."""
    return {strategy_id: float(weight) for strategy_id, weight in weights.items() if float(weight) > 0}


def _portfolio(daily: pd.DataFrame, weights: dict[str, float]) -> pd.DataFrame:
    frame = daily.copy()
    frame["weight"] = frame["strategy_id"].map(weights).fillna(0.0)
    frame["weighted_return"] = frame["net_return"] * frame["weight"]
    frame["weighted_usage"] = frame.get("capital_usage", 0.0) * frame["weight"]
    return frame.groupby("trade_date", as_index=False).agg(
        net_return=("weighted_return", "sum"), capital_usage=("weighted_usage", "sum"),
    )


def _row_with_deltas(
    portfolio: pd.DataFrame,
    base: pd.DataFrame,
    base_metrics: dict,
    base_max_dd: float,
) -> dict[str, float]:
    current = metrics(portfolio["net_return"])
    worst_dates = set(base.nsmallest(min(5, len(base)), "net_return")["trade_date"])
    base_worst = float(base.loc[base["trade_date"].isin(worst_dates), "net_return"].sum())
    current_worst = float(portfolio.loc[portfolio["trade_date"].isin(worst_dates), "net_return"].sum())
    return {
        **current,
        "delta_sharpe_vs_base": current.get("sharpe", 0.0) - base_metrics.get("sharpe", 0.0),
        "delta_total_return_vs_base": current.get("total_return", 0.0) - base_metrics.get("total_return", 0.0),
        "delta_max_drawdown": current.get("max_drawdown", 0.0) - base_max_dd,
        "delta_crash_overlap_vs_base": 0.0,
        "delta_worst_5_dates_return": current_worst - base_worst,
        "delta_capacity_usage_vs_base": float(portfolio["capital_usage"].mean() - base["capital_usage"].mean()),
    }


def combination_board(
    daily: pd.DataFrame,
    weights: dict[str, float],
    candidate_weights: dict[str, list[float]] | None = None,
) -> pd.DataFrame:
    """Evaluate leave-one-out and predeclared cash-funded add-one candidates.

    No candidate is inferred from performance.  Add-one experiments retain the
    existing active allocations and consume only explicitly available cash.
    """
    if daily.empty:
        return pd.DataFrame()
    base_weights = _active_weights(weights)
    if sum(base_weights.values()) > 1.000001:
        raise ValueError("base portfolio weights exceed 100%")
    base = _portfolio(daily[daily.strategy_id.isin(base_weights)], base_weights)
    base_metrics = metrics(base["net_return"])
    base_max_dd = base_metrics.get("max_drawdown", 0.0)
    rows: list[dict[str, object]] = [{
        "comparison": "base", "removed_strategy_id": "", "candidate_strategy_id": "",
        "candidate_weight": 0.0, "cash_weight": 1.0 - sum(base_weights.values()),
        **base_metrics, "delta_sharpe_vs_base": 0.0, "delta_total_return_vs_base": 0.0,
        "delta_max_drawdown": 0.0, "delta_worst_5_dates_return": 0.0,
        "delta_crash_overlap_vs_base": 0.0,
        "delta_capacity_usage_vs_base": 0.0,
    }]
    for removed in sorted(base_weights):
        remaining = {key: value for key, value in base_weights.items() if key != removed}
        row = {"comparison": "leave_one_out", "removed_strategy_id": removed,
               "candidate_strategy_id": "", "candidate_weight": 0.0,
               "cash_weight": 1.0 - sum(remaining.values())}
        row.update(_row_with_deltas(_portfolio(daily[daily.strategy_id.isin(remaining)], remaining), base, base_metrics, base_max_dd))
        rows.append(row)
    grids = candidate_weights or {}
    for candidate, grid in sorted(grids.items()):
        if candidate in base_weights or candidate not in set(daily["strategy_id"]):
            continue
        for weight in grid:
            weight = float(weight)
            augmented = {**base_weights, candidate: weight}
            if weight <= 0 or sum(augmented.values()) > 1.000001:
                continue
            row = {"comparison": "add_one", "removed_strategy_id": "",
                   "candidate_strategy_id": candidate, "candidate_weight": weight,
                   "cash_weight": 1.0 - sum(augmented.values())}
            row.update(_row_with_deltas(_portfolio(daily[daily.strategy_id.isin(augmented)], augmented), base, base_metrics, base_max_dd))
            rows.append(row)
    return pd.DataFrame(rows)


def add_one_board(
    base_daily: pd.DataFrame,
    base_weights: dict[str, float],
    candidate_id: str,
    candidate_daily: pd.DataFrame,
    candidate_weights: list[float] | None = None,
) -> pd.DataFrame:
    combined = pd.concat([base_daily, candidate_daily], ignore_index=True)
    return combination_board(
        combined,
        base_weights,
        {candidate_id: candidate_weights or [0.05, 0.10, 0.15, 0.20]},
    )
