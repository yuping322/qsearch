"""WQ本地模拟预筛 — 在提交到WorldQuant之前估算通过概率"""

import math
import re
from dataclasses import dataclass
from typing import Optional

# L9 SSOT: use L0_IR_MIN for "rank_ic 过高警告" 阈值, 避免重复定义
from qsearch.core.thresholds import L0_IR_MIN


@dataclass
class WQSimResult:
    expression: str = ""
    sharpe: float = 0.0
    fitness_approx: float = 0.0
    sharpe_pass: bool = False
    fitness_pass: bool = False
    returns_pass: bool = False
    turnover_pass: bool = False
    max_weight_pass: bool = True
    sub_universe_pass: bool = False
    n_pass: int = 0
    estimated_submittable: bool = False
    structural_warnings: list = None

    def __post_init__(self):
        if self.structural_warnings is None:
            self.structural_warnings = []

    def summary(self) -> str:
        lines = [
            f"  WQ模拟: {self.n_pass}/6 项通过 {'✓ 可提交' if self.estimated_submittable else '✗ 不建议'}",
            f"  Sharpe={self.sharpe:.2f}  {'✓' if self.sharpe_pass else '✗'} (需≥1.25)",
            f"  Fitness={self.fitness_approx:.2f}  {'✓' if self.fitness_pass else '✗'} (需≥1.0)",
            f"  Turnover  {'✓' if self.turnover_pass else '✗'} (需1%~70%)",
            f"  Returns   {'✓' if self.returns_pass else '✗'} (需≥6.3%)",
            f"  MaxWeight {'✓' if self.max_weight_pass else '✗'} (需≤10%)",
            f"  SubUniv   {'✓' if self.sub_universe_pass else '∼'} (需≥1.191, 本地估算)",
        ]
        if self.structural_warnings:
            lines.append("  警告:")
            for w in self.structural_warnings:
                lines.append(f"    ⚠ {w}")
        return "\n".join(lines)


def simulate_wq_tests(
    entry_metrics: dict,
    expression: str = "",
    n_stocks: int = 300,
) -> WQSimResult:
    """用本地评估指标预估WQ 6项测试的通过情况

    WQ 6项测试:
      1. Sharpe >= 1.25
      2. Fitness >= 1.0  (≈ Sharpe * sqrt(|RankIC|))
      3. Returns >= 6.3% (年化多空收益)
      4. Turnover in [1%, 70%]
      5. Max Weight <= 10%
      6. Sub-Universe Sharpe >= 1.191 (最严格的测试, 用总Sharpe*0.7做近似)
    """
    sharpe = entry_metrics.get("sharpe", 0.0) or 0.0
    rank_ic = abs(entry_metrics.get("rank_ic", 0.0) or 0.0)
    annual_return = entry_metrics.get("annual_return", 0.0) or 0.0
    turnover = entry_metrics.get("turnover", 0.3) or 0.3

    # 1. Sharpe
    sharpe_pass = sharpe >= 1.25

    # 2. Fitness ≈ Sharpe * sqrt(|RankIC|)
    fitness_approx = sharpe * max(rank_ic, 0.001) ** 0.5
    fitness_pass = fitness_approx >= 1.0

    # 3. Returns
    returns_pass = annual_return >= 0.063

    # 4. Turnover
    turnover_pass = 0.01 <= turnover <= 0.70

    # 5. Max Weight (多头20%仓位, 约5%最大权重, 几乎总是≤10%)
    max_weight_pass = True

    # 6. Sub-Universe Sharpe (最严格, 保守估计)
    sub_universe_sharpe = sharpe * 0.7
    sub_universe_pass = sub_universe_sharpe >= 1.191

    warnings = []
    if "ts_corr(ts_corr" in expression:
        warnings.append("嵌套ts_corr: WQ评分惩罚-0.10分")
    if sharpe < 1.5 and sharpe > 0:
        warnings.append(f"Sharpe={sharpe:.2f}偏低, WQ通过对Sharpe要求>1.25")
    if sharpe < 0:
        warnings.append("负Sharpe: 建议翻转方向再提交")
    if turnover < 0.01:
        warnings.append("极低换手(<1%): WQ可能判为无效")
    if turnover > 0.50:
        warnings.append(f"高换手({turnover:.1%}): 交易成本高")
    if rank_ic > L0_IR_MIN:
        warnings.append(f"RankIC过高({rank_ic:.2f}): 可能伪相关, 需警惕")
    n_nested = expression.count("ts_std") + expression.count("ts_zscore")
    if n_nested > 5:
        warnings.append(f"深层嵌套({n_nested}层): WQ可能视为过度优化")

    n_pass = sum([
        sharpe_pass, fitness_pass, returns_pass,
        turnover_pass, max_weight_pass, sub_universe_pass,
    ])

    return WQSimResult(
        expression=expression,
        sharpe=round(sharpe, 4),
        fitness_approx=round(fitness_approx, 4),
        sharpe_pass=sharpe_pass,
        fitness_pass=fitness_pass,
        returns_pass=returns_pass,
        turnover_pass=turnover_pass,
        max_weight_pass=max_weight_pass,
        sub_universe_pass=sub_universe_pass,
        n_pass=n_pass,
        estimated_submittable=n_pass >= 5,
        structural_warnings=warnings,
    )
