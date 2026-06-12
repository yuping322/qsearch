"""PerformanceTracker — 绩效跟踪

对应深化设计 §4.6。
"""
from __future__ import annotations

import numpy as np

from qsearch.monitor._models import PerformanceSummary
from qsearch.core.config.monitor import MonitorConfig


class PerformanceTracker:
    """绩效跟踪 — 跟踪组合净值曲线和风险指标"""

    def __init__(self, config: MonitorConfig | None = None):
        self.config = config or MonitorConfig()
        self._daily_returns: dict[str, list[float]] = {}      # pool -> [daily_returns]
        self._benchmark_returns: dict[str, list[float]] = {}  # pool -> [benchmark_returns]
        self._trade_dates: dict[str, list[str]] = {}          # pool -> [trade_dates]

    def update(
        self,
        pool: str,
        portfolio_return: float,
        benchmark_return: float,
        trade_date: str,
    ):
        """更新每日绩效"""
        if pool not in self._daily_returns:
            self._daily_returns[pool] = []
            self._benchmark_returns[pool] = []
            self._trade_dates[pool] = []

        self._daily_returns[pool].append(portfolio_return)
        self._benchmark_returns[pool].append(benchmark_return)
        self._trade_dates[pool].append(trade_date)

    def get_equity_curve(self, pool: str) -> np.ndarray:
        """获取净值曲线"""
        returns = self._daily_returns.get(pool, [])
        if not returns:
            return np.array([1.0])
        return np.cumprod(1 + np.array(returns))

    def get_summary(self, pool: str, period: str = "1m") -> PerformanceSummary:
        """获取绩效摘要"""
        returns = self._daily_returns.get(pool, [])
        bench = self._benchmark_returns.get(pool, [])

        if not returns:
            return PerformanceSummary(pool=pool, period=period)

        returns_arr = np.array(returns)
        bench_arr = np.array(bench) if bench else np.zeros_like(returns_arr)
        active = returns_arr - bench_arr

        # 累计收益
        portfolio_ret = float(np.prod(1 + returns_arr) - 1)
        benchmark_ret = float(np.prod(1 + bench_arr) - 1)

        # 跟踪误差
        tracking_error = float(np.std(active)) * np.sqrt(252)

        # 信息比率
        information_ratio = float(np.mean(active) / np.std(active) * np.sqrt(252)) if np.std(active) > 0 else 0.0

        # Sharpe（假设无风险利率 0）
        sharpe = float(np.mean(returns_arr) / np.std(returns_arr) * np.sqrt(252)) if np.std(returns_arr) > 0 else 0.0

        # 最大回撤
        equity = np.cumprod(1 + returns_arr)
        peak = np.maximum.accumulate(equity)
        drawdown = (equity - peak) / peak
        max_dd = float(np.min(drawdown))

        return PerformanceSummary(
            pool=pool,
            period=period,
            portfolio_return=portfolio_ret,
            benchmark_return=benchmark_ret,
            active_return=portfolio_ret - benchmark_ret,
            tracking_error=tracking_error,
            information_ratio=information_ratio,
            sharpe_ratio=sharpe,
            max_drawdown=max_dd,
            n_trading_days=len(returns),
        )
