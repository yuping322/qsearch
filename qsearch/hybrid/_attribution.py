"""
_attribution.py — 因子归因分析

提供 Shapley 近似值 (MC 采样) 和 Leave-One-Out 归因。
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
import pandas as pd


def compute_factor_marginal_contribution(
    returns_by_factor: pd.DataFrame,
    baseline_weight_func: callable,
    n_mc: int = 200,
) -> dict:
    """
    Shapley 近似 + Leave-One-Out 归因。

    通过 Monte Carlo 采样随机排列，计算每个因子的 Shapley 值。
    同时计算 full portfolio 的 leave-one-out Sharpe 变化。

    Parameters
    ----------
    returns_by_factor : pd.DataFrame
        各因子日收益率矩阵 (date × factor)。
    baseline_weight_func : callable
        权重函数，输入 DataFrame(date × factor) 返回 np.array 权重。
    n_mc : int
        Monte Carlo 采样次数, 默认 200 (因子越多需要越多)。

    Returns
    -------
    dict
        {
            "shapley": {factor: {shapley_mean, shapley_std, shapley_t_stat, n_samples}},
            "leave_one_out": {factor: {leave_one_out_sharpe, sharpe_delta}},
            "full_portfolio_sharpe": float,
        }
    """
    factors = list(returns_by_factor.columns)
    n = len(factors)

    shapley_values: dict[str, list] = defaultdict(list)
    weights_cache: dict[frozenset, float] = {}
    np.random.seed(42)

    def _portfolio_sharpe(factor_subset: list[str]) -> float:
        if len(factor_subset) == 0:
            return 0.0
        sub = returns_by_factor[factor_subset]
        w = baseline_weight_func(sub)
        port = sub.dot(w)
        if port.std() > 1e-8:
            return port.mean() / port.std() * math.sqrt(252)
        return 0.0

    for _ in range(n_mc):
        perm = np.random.permutation(n)
        coalition: list[int] = []
        for fi, idx in enumerate(perm):
            prev_set = frozenset(coalition)
            coalition.append(idx)
            curr_set = frozenset(coalition)

            if prev_set not in weights_cache:
                prev_factors = [factors[i] for i in prev_set]
                weights_cache[prev_set] = _portfolio_sharpe(prev_factors)

            if curr_set not in weights_cache:
                curr_factors = [factors[i] for i in curr_set]
                weights_cache[curr_set] = _portfolio_sharpe(curr_factors)

            marginal = weights_cache[curr_set] - weights_cache[prev_set]
            shapley_values[factors[idx]].append(marginal)

    result = {}
    for f in factors:
        vals = np.array(shapley_values[f])
        result[f] = {
            "shapley_mean": round(float(vals.mean()), 4),
            "shapley_std": round(float(vals.std()), 4),
            "shapley_t_stat": round(
                float(vals.mean()) / (float(vals.std()) / math.sqrt(len(vals)) + 1e-8), 3
            ),
            "n_samples": len(vals),
        }

    # Leave-One-Out
    loo_results = {}
    all_w = baseline_weight_func(returns_by_factor)
    all_port = returns_by_factor.dot(all_w)
    all_sharpe = (
        all_port.mean() / all_port.std() * math.sqrt(252)
        if all_port.std() > 1e-8
        else 0.0
    )

    for f in factors:
        rest = [c for c in factors if c != f]
        w_rest = baseline_weight_func(returns_by_factor[rest])
        port_rest = returns_by_factor[rest].dot(w_rest)
        sharpe_rest = (
            port_rest.mean() / port_rest.std() * math.sqrt(252)
            if port_rest.std() > 1e-8
            else 0.0
        )
        loo_results[f] = {
            "leave_one_out_sharpe": round(float(sharpe_rest), 3),
            "sharpe_delta": round(float(all_sharpe - sharpe_rest), 4),
        }

    return {
        "shapley": result,
        "leave_one_out": loo_results,
        "full_portfolio_sharpe": round(float(all_sharpe), 3),
    }
