from __future__ import annotations

import pandas as pd

from .review import metrics


def _portfolio(daily: pd.DataFrame, weights: dict[str, float]) -> pd.DataFrame:
    frame = daily.copy()
    frame["weighted_return"] = frame["net_return"] * frame["strategy_id"].map(weights).fillna(0.0)
    return frame.groupby("trade_date", as_index=False).agg(net_return=("weighted_return", "sum"))


def combination_board(daily: pd.DataFrame, weights: dict[str, float]) -> pd.DataFrame:
    if daily.empty:
        return pd.DataFrame()
    selected = set(weights)
    rows = []
    base = _portfolio(daily[daily.strategy_id.isin(selected)], weights)
    rows.append({"comparison": "base", "removed_strategy_id": "", **metrics(base["net_return"])})
    for removed in sorted(selected):
        remaining = {key: value for key, value in weights.items() if key != removed}
        portfolio = _portfolio(daily[daily.strategy_id.isin(remaining)], remaining)
        row = {"comparison": "leave_one_out", "removed_strategy_id": removed, **metrics(portfolio["net_return"])}
        row["delta_sharpe_vs_base"] = row["sharpe"] - metrics(base["net_return"])["sharpe"]
        row["delta_total_return_vs_base"] = row["total_return"] - metrics(base["net_return"])["total_return"]
        rows.append(row)
    return pd.DataFrame(rows)
