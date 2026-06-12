"""Monitor — 执行监控层 (Layer 8)

对应深化设计 §4，决策记录 Q6-Q7。
"""
from qsearch.monitor._models import (
    ExecutionRecord,
    SlippageStats,
    FactorHealthReport,
    PerformanceSummary,
    AttributionResult,
    Alert,
    PoisonReport,
)
from qsearch.monitor._slippage import SlippageMonitor
from qsearch.monitor._decay import DecayAlert
from qsearch.monitor._performance import PerformanceTracker
from qsearch.monitor._attribution import PnLAttribution
from qsearch.monitor._alert import AlertManager
from qsearch.monitor._poison import PoisonGuard
from qsearch.monitor._config import MonitorConfig

__all__ = [
    "ExecutionRecord",
    "SlippageStats",
    "FactorHealthReport",
    "PerformanceSummary",
    "AttributionResult",
    "Alert",
    "PoisonReport",
    "SlippageMonitor",
    "DecayAlert",
    "PerformanceTracker",
    "PnLAttribution",
    "AlertManager",
    "PoisonGuard",
    "MonitorConfig",
]
