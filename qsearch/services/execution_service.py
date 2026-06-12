"""ExecutionService — 执行服务

对应深化设计 §2.4.3。
"""
from __future__ import annotations

from qsearch.monitor import (
    ExecutionRecord, SlippageMonitor, PerformanceTracker,
    PoisonGuard, PoisonReport,
)


class ExecutionService:
    """执行服务 — 执行记录、滑点估计、PoisonGuard"""

    def __init__(self):
        self.slippage_monitor = SlippageMonitor()
        self.performance_tracker = PerformanceTracker()
        self.poison_guard = PoisonGuard()

    def record_execution(self, record: ExecutionRecord):
        """记录执行结果"""
        self.slippage_monitor.record_execution(record)

    def check_poison(
        self,
        pool: str,
        all_factor_ic: list[float],
        all_factor_corr: list[float],
        all_factor_turnover: list[float],
        trade_date: str,
    ) -> PoisonReport:
        """检查 PoisonGuard"""
        return self.poison_guard.check(
            pool, all_factor_ic, all_factor_corr, all_factor_turnover, trade_date
        )

    def update_performance(
        self,
        pool: str,
        portfolio_return: float,
        benchmark_return: float,
        trade_date: str,
    ):
        """更新绩效"""
        self.performance_tracker.update(pool, portfolio_return, benchmark_return, trade_date)
