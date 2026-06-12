"""Portfolio — 组合构建层 (Layer 7)

对应 QSEARCH_ARCHITECTURE.md §8.1 Layer 7: 组合构建层。
将 Adaptive Ensemble 的信号转化为可执行订单，叠加上风险预算约束和交易时机决策。

核心模块:
  - PortfolioBuilder: 主控制器，编排权重锚定 → 风险预算 → 交易时机
  - WeightAnchoring: 权重锚定策略 (clipped conviction-weighted)
  - RiskBudget: 风险预算约束 (个股/行业/流动性硬约束)
  - TimingGate: 交易时机决策 (周频 + 收盘竞价)
  - DailyOrchestrator: 每日收盘后闭环编排器
"""
from qsearch.portfolio._config import PortfolioConfig
from qsearch.portfolio._models import TargetOrder, PortfolioState, PortfolioResult, Holding
from qsearch.portfolio._weights import WeightAnchoring
from qsearch.portfolio._risk import RiskBudget
from qsearch.portfolio._timing import TimingGate
from qsearch.portfolio._builder import PortfolioBuilder
from qsearch.portfolio._orchestrator import DailyOrchestrator

__all__ = [
    "PortfolioConfig",
    "TargetOrder", "Holding",
    "PortfolioState",
    "PortfolioResult",
    "WeightAnchoring",
    "RiskBudget",
    "TimingGate",
    "PortfolioBuilder",
    "DailyOrchestrator",
]
