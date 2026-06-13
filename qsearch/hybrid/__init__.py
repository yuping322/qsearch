"""
qsearch.hybrid — 因子合成与深度分析工具包

提供因子分组回测、Deflated Sharpe Ratio (DSR)、因子归因 (Shapley)、
压力测试、日历效应、Purged Walk-Forward CV、Markowitz 优化等分析能力。

所有模块依赖 qsearch.lib.expression 和 qsearch.data.provider，
不依赖 QuantGPT 的 run_factor_backtest。
"""

from qsearch.hybrid._group_backtest import group_backtest
from qsearch.hybrid._deflated_sharpe import (
    compute_deflated_sharpe_ratio,
    compute_dsr_for_strategy,
    run_random_strategy_distribution,
)
from qsearch.hybrid._attribution import (
    compute_factor_marginal_contribution,
)
from qsearch.hybrid._stress_test import run_stress_tests
from qsearch.hybrid._calendar_effect import (
    estimate_calendar_returns,
    calendar_independent_backtest,
)
from qsearch.hybrid._purged_cv import purged_walk_forward_cv
from qsearch.hybrid._markowitz import markowitz_l2_optimization

__all__ = [
    "group_backtest",
    "compute_deflated_sharpe_ratio",
    "compute_dsr_for_strategy",
    "run_random_strategy_distribution",
    "compute_factor_marginal_contribution",
    "run_stress_tests",
    "estimate_calendar_returns",
    "calendar_independent_backtest",
    "purged_walk_forward_cv",
    "markowitz_l2_optimization",
]
