"""标准评分函数 — 所有策略共享的 A+/A/B/C/D 分级。

默认 ``grade_aplus`` 规则 (与 v8/v9 一致):
    A+  sharpe >= 2.0, |rank_ic| >= 0.04, 0.01 <= turnover <= 0.70, metric_path == "full"
    A   sharpe >= 1.5, |rank_ic| >= 0.03, 0.01 <= turnover <= 0.70
    B   sharpe >= 1.0, |rank_ic| >= 0.02
    C   |rank_ic| >= 0.02
    D   其余

策略可通过 ``run_mining(..., grade_fn=my_grade)`` 覆盖。
"""
from __future__ import annotations


def grade_aplus(metrics: dict) -> str:
    """标准 A+/A/B/C/D 评分 (与 v8/v9 batch_mine 一致)。"""
    rank_ic = abs(metrics.get("rank_ic", 0) or 0)
    sharpe = metrics.get("sharpe", 0) or 0
    turnover = metrics.get("turnover", 1.0) or 1.0
    metric_path = metrics.get("metric_path", "mock")

    if metric_path != "full":
        return "D (mock)"

    if sharpe >= 2.0 and rank_ic >= 0.04 and 0.01 <= turnover <= 0.70:
        return "A+"
    if sharpe >= 1.5 and rank_ic >= 0.03 and 0.01 <= turnover <= 0.70:
        return "A"
    if sharpe >= 1.0 and rank_ic >= 0.02:
        return "B"
    if rank_ic >= 0.02:
        return "C"
    if metric_path == "full":
        return "C (low)"
    return "D"


def grade_simple(metrics: dict) -> str:
    """简化评分 — 仅看 IC 和 Sharpe。"""
    rank_ic = abs(metrics.get("rank_ic", 0) or 0)
    sharpe = metrics.get("sharpe", 0) or 0

    if rank_ic >= 0.04 and sharpe >= 2.0:
        return "A+"
    if rank_ic >= 0.03 and sharpe >= 1.5:
        return "A"
    if rank_ic >= 0.02 and sharpe >= 1.0:
        return "B"
    if rank_ic >= 0.02:
        return "C"
    return "D"


# 兼容别名
from_metrics = grade_aplus
