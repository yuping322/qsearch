"""
_group_backtest.py — 分组回测引擎

替代 QuantGPT 的 run_factor_backtest，基于 qsearch 生态:
  - qsearch.lib.expression.parse_expression — 因子值计算
  - qsearch.lib._neutralize_core — 中性化
  - qsearch.data.provider.DataProvider — 数据加载

按因子值将股票分为 N 组 (分位数分组), 计算 top group 的等权日收益率。
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

from qsearch.lib.expression import parse_expression
from qsearch.lib._neutralize_core import industry_neutralize, cap_neutralize

logger = logging.getLogger(__name__)


def group_backtest(
    market_df: pd.DataFrame,
    expression: str,
    n_groups: int = 10,
    holding_period: int = 5,
    cost_rate: float = 0.0015,
    neutralize_industry: bool = False,
    neutralize_cap: bool = False,
    industry_col: Optional[str] = None,
    cap_col: str = "market_cap",
) -> dict:
    """
    分组回测: 按因子值分组, 计算 top group 日收益率。

    Parameters
    ----------
    market_df : pd.DataFrame
        日线数据, 必须包含 trade_date, stock_code, returns 列。
        可以通过 DataProvider.load_price_data() 获得。
    expression : str
        因子表达式, 如 "rank(-1 * ts_corr(returns, ts_mean(returns, 20), 20))"
    n_groups : int
        分组数, 默认 10。
    holding_period : int
        持有期 (交易日), 默认 5。
    cost_rate : float
        单边交易成本, 默认 0.0015 (0.15%)。
    neutralize_industry : bool
        是否做行业中性化。
    neutralize_cap : bool
        是否做市值中性化。
    industry_col : str, optional
        行业分类列名 (用于中性化)。如果为 None 尝试从 df 中找 "industry"。
    cap_col : str
        市值列名, 默认 "market_cap"。

    Returns
    -------
    dict
        {
            "strategy_returns": pd.Series 日收益率,
            "group_returns": dict[int, pd.Series] 各组日收益率,
            "top_group_sharpe": float,
            "monotonicity_score": float,
            "spread": float,
            "turnover": float,
            "n_groups": int,
        }
    """
    df = market_df.copy()
    if "returns" not in df.columns:
        df = df.sort_values(["stock_code", "trade_date"])
        df["returns"] = df.groupby("stock_code")["close"].transform(lambda x: x.pct_change())

    # 行业列准备
    ind_col = industry_col if industry_col is not None else ("industry" if "industry" in df.columns else None)

    # 按日期分组计算因子值并分组
    date_groups = df.groupby("trade_date", group_keys=False)
    all_dates = sorted(df["trade_date"].unique())

    top_group_rets: list[pd.Series] = []
    all_group_rets: dict[int, list] = {g: [] for g in range(1, n_groups + 1)}
    group_turnovers: list[float] = []
    prev_members: Optional[set] = None

    # Parse expression once
    try:
        factor_fn = parse_expression(expression)
    except Exception as e:
        logger.error(f"表达式解析失败: {expression} — {e}")
        return _empty_result()

    for date in all_dates:
        day_df = df[df["trade_date"] == date].copy()
        if len(day_df) < n_groups * 2:
            continue

        try:
            fv = factor_fn(day_df)
        except Exception as e:
            logger.debug(f"因子计算失败 {date}: {e}")
            continue

        if neutralize_industry and ind_col is not None:
            fv = industry_neutralize(fv, day_df[ind_col].values)
        if neutralize_cap and cap_col in day_df.columns:
            fv = cap_neutralize(fv, day_df[cap_col].values)

        # 分位数分组 (1..n_groups)
        ranks = fv.rank(method="dense")
        labels = pd.qcut(ranks, q=n_groups, labels=range(1, n_groups + 1), duplicates="drop")

        # 获取次日的 returns (forward return)
        date_idx = all_dates.index(date)
        if date_idx + holding_period >= len(all_dates):
            continue
        future_date = all_dates[date_idx + holding_period]
        future_df = df[df["trade_date"] == future_date].set_index("stock_code")

        for g in range(1, n_groups + 1):
            members = day_df[labels == g]
            stock_codes = members["stock_code"].values
            valid = [c for c in stock_codes if c in future_df.index]
            if len(valid) == 0:
                all_group_rets[g].append(np.nan)
                continue
            ret = future_df.loc[valid, "returns"].mean()
            all_group_rets[g].append(ret)

        # Top group return (group 1 = highest factor value)
        top_ret = all_group_rets[1][-1]
        top_group_rets.append(top_ret)

        # 换手率
        curr_members = set(day_df[labels == 1]["stock_code"].values)
        if prev_members is not None:
            overlap = len(curr_members & prev_members)
            total = len(curr_members | prev_members)
            turnover = 1.0 - (overlap / total) if total > 0 else 0.0
            group_turnovers.append(turnover)
        prev_members = curr_members

    if len(top_group_rets) < 10:
        return _empty_result()

    strategy_returns = pd.Series(
        top_group_rets,
        index=[all_dates[i + 1] for i in range(len(top_group_rets))],
        name="strategy",
    )

    group_returns = {}
    for g in range(1, n_groups + 1):
        vals = all_group_rets[g]
        if len(vals) > 0:
            gr = pd.Series(
                vals,
                index=[all_dates[i + 1] for i in range(len(vals))],
                name=f"group_{g}",
            )
            group_returns[g] = gr

    # 计算指标
    top_sharpe = _calc_sharpe(strategy_returns)
    mono_score = _calc_monotonicity(group_returns)
    spread = _calc_spread(group_returns)
    avg_turnover = float(np.nanmean(group_turnovers)) if group_turnovers else 0.0

    return {
        "strategy_returns": strategy_returns,
        "group_returns": group_returns,
        "top_group_sharpe": top_sharpe,
        "monotonicity_score": round(mono_score, 4),
        "spread": round(spread, 6),
        "turnover": round(avg_turnover, 4),
        "cost_adjusted": round(top_sharpe * (1 - avg_turnover * cost_rate * 252), 3),
        "n_groups": n_groups,
    }


def _empty_result() -> dict:
    return {
        "strategy_returns": pd.Series(dtype=float),
        "group_returns": {},
        "top_group_sharpe": 0.0,
        "monotonicity_score": 0.0,
        "spread": 0.0,
        "turnover": 0.0,
        "cost_adjusted": 0.0,
        "_insufficient_data": True,
    }


def _calc_sharpe(sr: pd.Series, rf: float = 0.02) -> float:
    sr_daily = sr.dropna()
    if len(sr_daily) < 10 or sr_daily.std() < 1e-8:
        return 0.0
    ann_ret = (1 + sr_daily.mean()) ** 252 - 1
    ann_vol = sr_daily.std() * np.sqrt(252)
    return round((ann_ret - rf) / ann_vol, 3)


def _calc_monotonicity(group_returns: dict[int, pd.Series]) -> float:
    """计算分组的单调性得分: group_1 > group_2 > ... > group_N"""
    if len(group_returns) < 3:
        return 0.0
    means = []
    for g in sorted(group_returns.keys()):
        sr = group_returns[g].dropna()
        means.append(sr.mean() if len(sr) > 0 else 0.0)
    if len(means) < 3:
        return 0.0
    # Spearman between group rank and mean return
    from scipy.stats import spearmanr
    corr, _ = spearmanr(range(len(means)), means)
    return float(corr)


def _calc_spread(group_returns: dict[int, pd.Series]) -> float:
    """计算多头-空头 spread (top - bottom group 收益差)"""
    if 1 not in group_returns or len(group_returns) < 2:
        return 0.0
    top = group_returns[1].dropna()
    bottom = group_returns[max(group_returns.keys())].dropna()
    common = top.index.intersection(bottom.index)
    if len(common) < 10:
        return 0.0
    return float((top.loc[common] - bottom.loc[common]).mean())
