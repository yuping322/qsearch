"""Monitor data models — 执行监控层核心数据结构

对应深化设计 §4.3，决策记录 Q6-Q7。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


@dataclass
class ExecutionRecord:
    """单次执行记录"""
    trade_date: str
    pool: str
    portfolio: dict | None = None           # Portfolio 的 dict 表示
    execution_time: float = 0.0             # 执行耗时（秒）
    fill_rate: float = 1.0                  # 成交率
    actual_slippage: float = 0.0            # 实际滑点
    expected_slippage: float = 0.0          # 预期滑点
    status: str = "SUCCESS"
    errors: list[str] = field(default_factory=list)


@dataclass
class SlippageStats:
    """滑点统计"""
    pool: str
    mean_slippage: float = 0.0
    std_slippage: float = 0.0
    max_slippage: float = 0.0
    slippage_p95: float = 0.0
    trend: str = "stable"                   # rising | stable | falling
    n_observations: int = 0
    alert_level: str = "none"               # none | warn | critical


@dataclass
class FactorHealthReport:
    """因子健康报告"""
    factor_expr: str
    pool: str
    ic_20d: float = 0.0
    ic_velocity: float = 0.0
    ic_velocity_ewma: float = 0.0
    decay_slope: float = 0.0
    half_life: float = 0.0
    conviction_score: float = 0.0
    lifecycle_stage: str = "UNKNOWN"
    is_decaying: bool = False
    should_retire: bool = False
    alert_message: str = ""


@dataclass
class PerformanceSummary:
    """绩效摘要"""
    pool: str
    period: str                              # 1m | 3m | 6m | 1y | all
    portfolio_return: float = 0.0
    benchmark_return: float = 0.0
    active_return: float = 0.0
    tracking_error: float = 0.0
    information_ratio: float = 0.0
    sharpe_ratio: float = 0.0
    max_drawdown: float = 0.0
    turnover: float = 0.0
    n_trades: int = 0
    n_trading_days: int = 0


@dataclass
class AttributionResult:
    """归因分析结果（Brinson 归因，决策 Q7-A）"""
    period: str
    pool: str
    allocation_effect: float = 0.0          # 配置效应
    selection_effect: float = 0.0           # 选股效应
    interaction_effect: float = 0.0         # 交互效应
    total_excess_return: float = 0.0
    sector_contributions: dict[str, dict] = field(default_factory=dict)
    residual: float = 0.0




@dataclass
class FamaMacBethResult:
    """Fama-MacBeth 因子归因结果（Phase E 增强，决策 Q7-B v2）"""
    period: str
    pool: str
    factor_exposures: dict[str, float] = field(default_factory=dict)  # {factor: beta}
    factor_returns: dict[str, float] = field(default_factory=dict)    # {factor: lambda}
    t_stats: dict[str, float] = field(default_factory=dict)           # {factor: t_stat}
    p_values: dict[str, float] = field(default_factory=dict)          # {factor: p_value}
    r_squared: float = 0.0                                            # 截面回归 R²
    n_periods: int = 0                                                # 时间序列期数
    n_stocks: int = 0                                                 # 截面股票数
    residual: float = 0.0                                             # 无法解释的超额收益
@dataclass
class Alert:
    """告警记录"""
    alert_id: str
    alert_type: str                          # slippage | decay | performance | poison | system
    severity: str                            # info | warning | critical
    title: str
    message: str
    timestamp: str
    acknowledged: bool = False
    resolved: bool = False
    related_factor: str | None = None
    related_pool: str | None = None


@dataclass
class PoisonReport:
    """PoisonGuard 检测报告（五个维度，Phase E 增强，决策 Q6-B v2）"""
    is_poisoned: bool = False
    severity: str = "none"                   # none | warning | critical | liquidate
    ic_collapse: bool = False
    correlation_collapse: bool = False
    turnover_collapse: bool = False
    volatility_collapse: bool = False        # Phase E: 波动率崩塌
    liquidity_collapse: bool = False         # Phase E: 流动性崩塌
    dimensions_triggered: int = 0
    avg_ic: float = 0.0
    avg_correlation: float = 0.0
    avg_turnover: float = 0.0
    avg_volatility: float = 0.0              # Phase E: 市场波动率
    avg_liquidity: float = 0.0               # Phase E: 市场成交额
    confirm_days_remaining: int = 0
    message: str = ""
