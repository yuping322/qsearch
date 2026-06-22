"""
_group_backtest.py — 分组回测引擎 (优化版)

替代 QuantGPT 的 run_factor_backtest，基于 qsearch 生态。

核心优化: 计算因子值仅在完整数据上做一次 (full-panel),
然后按截面日期查表获取当日因子值, 避免逐日重复计算。
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

from qsearch.lib.expression import parse_expression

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
) -> dict:
    """
    分组回测: 按因子值分组, 计算 top group 日收益率。

    优化: 在完整数据上计算因子值一次, 然后按截面查表。

    Parameters
    ----------
    market_df : pd.DataFrame
        日线数据, 含 trade_date, stock_code, close 等。
    expression : str
        因子表达式。
    n_groups : int
        分组数。
    holding_period : int
        持有期 (交易日)。
    cost_rate : float
        单边交易成本 (默认 0.003 = 0.3%, 与 _long_only_backtest 一致).
    neutralize_industry : bool
        是否行业中性化。
    neutralize_cap : bool
        是否市值中性化。

    Returns
    -------
    dict
    """
    df = market_df.copy()
    df = df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)

    ind_col = industry_col if industry_col is not None else (
        "industry" if "industry" in df.columns else None
    )

    # Compute factor values ONCE on the full panel
    try:
        factor_fn = parse_expression(expression)
        fv_all = factor_fn(df)
    except Exception as e:
        logger.error(f"表达式解析失败: {expression} — {e}")
        return _empty_result()

    if fv_all is None or len(fv_all) == 0:
        return _empty_result()

    # Attach factor values back to df
    df = df.copy()
    df["_factor"] = fv_all.values if hasattr(fv_all, "values") else fv_all

    # Optional neutralization (per date cross-section)
    if neutralize_industry or neutralize_cap:
        df["_factor_neut"] = np.nan
        for date, grp in df.groupby("trade_date"):
            idx = grp.index
            vals = df.loc[idx, "_factor"].copy()
            if neutralize_industry and ind_col is not None:
                from qsearch.lib._neutralize_core import industry_neutralize
                vals = industry_neutralize(vals, df.loc[idx, ind_col])
            if neutralize_cap and "market_cap" in df.columns:
                from qsearch.lib._neutralize_core import cap_neutralize
                vals = cap_neutralize(vals, df.loc[idx, "market_cap"])
            df.loc[idx, "_factor_neut"] = vals.values
        factor_col = "_factor_neut"
    else:
        factor_col = "_factor"

    all_dates = sorted(df["trade_date"].unique())
    min_valid_dates = max(10, holding_period * 2)

    if len(all_dates) < min_valid_dates:
        return _empty_result()

    top_group_rets = []
    group_turnovers = []
    prev_members: Optional[set] = None
    group_rets_all: dict[int, list] = {g: [] for g in range(1, n_groups + 1)}

    for idx, current_date in enumerate(all_dates):
        day_df = df[df["trade_date"] == current_date].copy()

        if len(day_df) < n_groups * 2:
            for g in range(1, n_groups + 1):
                group_rets_all[g].append(np.nan)
            continue

        fv = day_df[factor_col]

        # qcut grouping
        valid_fv = fv.dropna()
        if len(valid_fv) < n_groups * 2:
            for g in range(1, n_groups + 1):
                group_rets_all[g].append(np.nan)
            continue

        try:
            bin_labels = pd.qcut(
                valid_fv.rank(method="dense"),
                q=n_groups, labels=False, duplicates="drop"
            )
            labels = pd.Series(bin_labels + 1, index=valid_fv.index)
        except Exception:
            for g in range(1, n_groups + 1):
                group_rets_all[g].append(np.nan)
            continue

        # Get forward returns
        future_idx = idx + holding_period
        if future_idx >= len(all_dates):
            for g in range(1, n_groups + 1):
                group_rets_all[g].append(np.nan)
            continue

        future_date = all_dates[future_idx]
        future_df = df[df["trade_date"] == future_date].set_index("stock_code")

        for g in range(1, n_groups + 1):
            members = labels[labels == g]
            if len(members) == 0:
                group_rets_all[g].append(np.nan)
                continue
            member_stocks = day_df.loc[members.index, "stock_code"].values
            valid_codes = [c for c in member_stocks if c in future_df.index]
            if len(valid_codes) == 0:
                group_rets_all[g].append(np.nan)
                continue
            group_rets_all[g].append(future_df.loc[valid_codes, "returns"].mean())

        top_ret = group_rets_all[1][-1]
        top_group_rets.append(top_ret)

        # Turnover
        top_members = day_df.loc[labels[labels == 1].index, "stock_code"].values
        top_codes = set(top_members)
        if prev_members is not None:
            overlap = len(top_codes & prev_members)
            total = len(top_codes | prev_members)
            turnover = 1.0 - (overlap / total) if total > 0 else 0.0
            group_turnovers.append(turnover)
        prev_members = top_codes

    if len(top_group_rets) < 10:
        return _empty_result()

    result_dates = [all_dates[i + 1] for i in range(len(top_group_rets))]
    strategy_returns = pd.Series(top_group_rets, index=result_dates, name="strategy")

    group_returns = {}
    for g in range(1, n_groups + 1):
        vals = group_rets_all[g]
        if len(vals) > 0:
            # Trim to match top_group_rets length
            vals = vals[-len(top_group_rets):] if len(vals) > len(top_group_rets) else vals
            group_returns[g] = pd.Series(vals, index=result_dates, name=f"group_{g}")

    top_sharpe = _calc_sharpe(strategy_returns)
    mono_score = _calc_monotonicity(group_returns)
    spread = _calc_spread(group_returns)
    avg_turnover = float(np.nanmean(group_turnovers)) if group_turnovers else 0.0

    # Fix P0.5: 计算净收益序列 (真实成本, 非近似公式)
    cost_series = pd.Series(0.0, index=strategy_returns.index)
    if avg_turnover > 0 and len(group_turnovers) == len(strategy_returns):
        for i, to in enumerate(group_turnovers):
            cost_series.iloc[i] = -cost_rate * to
    net_returns = strategy_returns + cost_series
    net_sharpe = _calc_sharpe(net_returns)

    return {
        "strategy_returns": strategy_returns,
        "group_returns": group_returns,
        "top_group_sharpe": top_sharpe,
        "net_sharpe": round(net_sharpe, 3),
        "monotonicity_score": round(mono_score, 4),
        "spread": round(spread, 6),
        "turnover": round(avg_turnover, 4),
        "cost_adjusted": round(net_sharpe, 3),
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
    sr = sr.dropna()
    if len(sr) < 10 or sr.std() < 1e-8:
        return 0.0
    ann_ret = (1 + sr.mean()) ** 252 - 1
    ann_vol = sr.std() * np.sqrt(252)
    return round((ann_ret - rf) / ann_vol, 3)


def _calc_monotonicity(group_returns: dict[int, pd.Series]) -> float:
    if len(group_returns) < 3:
        return 0.0
    means = []
    for g in sorted(group_returns.keys()):
        sr = group_returns[g].dropna()
        means.append(sr.mean() if len(sr) > 0 else 0.0)
    if len(means) < 3:
        return 0.0
    from scipy.stats import spearmanr
    corr, _ = spearmanr(range(len(means)), means)
    return float(corr)


def _calc_spread(group_returns: dict[int, pd.Series]) -> float:
    if 1 not in group_returns or len(group_returns) < 2:
        return 0.0
    top = group_returns[1].dropna()
    bottom = group_returns[max(group_returns.keys())].dropna()
    common = top.index.intersection(bottom.index)
    if len(common) < 10:
        return 0.0
    return float((top.loc[common] - bottom.loc[common]).mean())
