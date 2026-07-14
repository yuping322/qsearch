from __future__ import annotations

import math

import numpy as np
import pandas as pd


def max_drawdown(values: pd.Series) -> float:
    nav = (1 + values.fillna(0)).cumprod()
    return float((nav / nav.cummax() - 1).min()) if not nav.empty else np.nan


def metrics(values: pd.Series) -> dict[str, float]:
    values = pd.to_numeric(values, errors="coerce").dropna()
    if values.empty:
        return {"n_days": 0, "mean": np.nan, "ann_return": np.nan, "sharpe": np.nan,
                "max_drawdown": np.nan, "win_rate": np.nan, "total_return": np.nan}
    std = values.std(ddof=0)
    return {"n_days": int(values.size), "mean": float(values.mean()),
            "ann_return": float(values.mean() * 252),
            "sharpe": float(values.mean() / std * math.sqrt(252)) if std else np.nan,
            "max_drawdown": max_drawdown(values), "win_rate": float((values > 0).mean()),
            "total_return": float((1 + values).prod() - 1)}


def strategy_board(daily: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (sid, ver), group in daily.groupby(["strategy_id", "strategy_version"]):
        row = {"strategy_id": sid, "strategy_version": ver, **metrics(group.set_index("trade_date")["net_return"])}
        row["avg_active_positions"] = float(group.active_positions.mean())
        row["avg_capital_usage"] = float(group.capital_usage.mean())
        rows.append(row)
    return pd.DataFrame(rows)


def pnl_correlation(daily: pd.DataFrame) -> pd.DataFrame:
    if daily.empty:
        return pd.DataFrame()
    wide = daily.pivot_table(index="trade_date", columns="strategy_id", values="net_return")
    return wide.corr()
