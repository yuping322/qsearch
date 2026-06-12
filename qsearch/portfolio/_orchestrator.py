"""DailyOrchestrator — 每日收盘后闭环编排器

编排 Layer 8 的每日闭环流程：
  1. PerformanceTracker.update() — 更新净值曲线
  2. PnLAttribution.attribute() — Brinson 归因
  3. FeedbackLoop.process_performance() — 生成反馈信号
  4. SearchBiasAdjuster — 更新搜索偏置
  5. FactorMonitor.check_all() — 因子健康检查
  6. 持久化所有结果

设计原则：编排器只做调度，不做计算。每个模块保持独立可测试。
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime

from qsearch.portfolio._config import PortfolioConfig
from qsearch.portfolio._models import PortfolioResult

logger = logging.getLogger(__name__)


@dataclass
class DailyCloseReport:
    """每日收盘报告"""
    trade_date: str
    pool: str
    portfolio_result: PortfolioResult | None = None
    performance_summary: dict | None = None
    attribution_result: dict | None = None
    feedback_signal: dict | None = None
    search_bias: dict | None = None
    monitor_report: dict | None = None
    poison_report: dict | None = None
    warnings: list[str] = field(default_factory=list)
    status: str = "OK"


class DailyOrchestrator:
    """每日收盘后闭环编排器"""

    def __init__(
        self,
        config: PortfolioConfig | None = None,
        data_provider=None,
        governor_db=None,
    ):
        self.config = config or PortfolioConfig()
        self.dp = data_provider
        self.db = governor_db

        # 懒加载各模块
        self._performance_tracker = None
        self._attribution = None
        self._feedback_loop = None
        self._bias_adjuster = None
        self._factor_monitor = None
        self._poison_guard = None

    def _lazy_init(self):
        """懒加载所有监控模块"""
        if self._performance_tracker is not None:
            return

        from qsearch.monitor import PerformanceTracker, PnLAttribution, PoisonGuard
        from qsearch.feedback import FeedbackLoop
        from qsearch.feedback._bias_adjuster import SearchBiasAdjuster
        from qsearch.strategy._monitor import FactorMonitor

        self._performance_tracker = PerformanceTracker()
        self._attribution = PnLAttribution()
        self._feedback_loop = FeedbackLoop()
        self._bias_adjuster = SearchBiasAdjuster()
        self._factor_monitor = FactorMonitor()
        self._poison_guard = PoisonGuard()

    def run_daily_close(
        self,
        pool: str,
        trade_date: str,
        portfolio_result: PortfolioResult | None = None,
        portfolio_return: float | None = None,
        benchmark_return: float | None = None,
        factor_pnl: dict[str, float] | None = None,
        factor_ic_recent: dict[str, float] | None = None,
        factor_ic_original: dict[str, float] | None = None,
        sector_weights: dict[str, float] | None = None,
        sector_returns: dict[str, float] | None = None,
        all_factor_ic: list[float] | None = None,
        all_factor_corr: list[float] | None = None,
        all_factor_turnover: list[float] | None = None,
        market_volatility: float | None = None,
        market_liquidity: float | None = None,
        regime: dict | None = None,
    ) -> DailyCloseReport:
        """执行每日收盘后闭环

        Args:
            pool: 股票池
            trade_date: 交易日
            portfolio_result: 当日组合构建结果（可选）
            portfolio_return: 组合当日收益
            benchmark_return: 基准当日收益
            factor_pnl: 各因子 P&L 贡献 {factor_expr: pnl}
            factor_ic_recent: 各因子近期 IC {factor_expr: ic}
            factor_ic_original: 各因子原始 IC {factor_expr: ic}
            sector_weights: 行业权重 {sector: weight}
            sector_returns: 行业收益 {sector: return}
            all_factor_ic: 全因子 IC 列表（PoisonGuard）
            all_factor_corr: 全因子相关性列表（PoisonGuard）
            all_factor_turnover: 全因子换手率列表（PoisonGuard）
            market_volatility: 市场波动率（PoisonGuard）
            market_liquidity: 市场流动性（PoisonGuard）
            regime: 市场状态

        Returns:
            DailyCloseReport
        """
        self._lazy_init()
        warnings: list[str] = []

        report = DailyCloseReport(
            trade_date=trade_date,
            pool=pool,
            portfolio_result=portfolio_result,
        )

        # ── Step 1: 绩效跟踪 ──
        if portfolio_return is not None and benchmark_return is not None:
            try:
                self._performance_tracker.update(
                    pool, portfolio_return, benchmark_return, trade_date
                )
                perf = self._performance_tracker.get_summary(pool)
                report.performance_summary = {
                    "portfolio_return": perf.portfolio_return,
                    "benchmark_return": perf.benchmark_return,
                    "active_return": perf.active_return,
                    "sharpe_ratio": perf.sharpe_ratio,
                    "information_ratio": perf.information_ratio,
                    "max_drawdown": perf.max_drawdown,
                    "tracking_error": perf.tracking_error,
                    "n_trading_days": perf.n_trading_days,
                }
            except Exception as e:
                warnings.append(f"绩效跟踪失败: {e}")

        # ── Step 2: Brinson 归因 ──
        if sector_weights and sector_returns and portfolio_return is not None and benchmark_return is not None:
            try:
                # 构建基准行业权重和收益（简化：等权基准）
                all_sectors = set(sector_weights.keys())
                bench_weights = {s: 1.0 / len(all_sectors) for s in all_sectors}
                bench_returns = {s: benchmark_return for s in all_sectors}

                attr = self._attribution.attribute(
                    period=trade_date,
                    pool=pool,
                    portfolio_weights=sector_weights,
                    benchmark_weights=bench_weights,
                    portfolio_sector_returns=sector_returns,
                    benchmark_sector_returns=bench_returns,
                    portfolio_total_return=portfolio_return,
                    benchmark_total_return=benchmark_return,
                )
                report.attribution_result = {
                    "allocation_effect": attr.allocation_effect,
                    "selection_effect": attr.selection_effect,
                    "interaction_effect": attr.interaction_effect,
                    "total_excess_return": attr.total_excess_return,
                    "residual": attr.residual,
                }
            except Exception as e:
                warnings.append(f"归因分析失败: {e}")

        # ── Step 3: 反馈信号 ──
        if factor_pnl and factor_ic_recent is not None:
            try:
                signal = self._feedback_loop.process_performance(
                    factor_pnl=factor_pnl,
                    factor_ic_recent=factor_ic_recent,
                    factor_ic_original=factor_ic_original or {},
                    portfolio_return=portfolio_return or 0.0,
                    benchmark_return=benchmark_return or 0.0,
                    tracking_error=report.performance_summary.get("tracking_error", 0.0) if report.performance_summary else 0.0,
                    regime=regime,
                    period="daily",
                )
                report.feedback_signal = {
                    "active_return": signal.active_return,
                    "factor_performance": signal.factor_performance,
                    "timestamp": signal.timestamp,
                }
                if signal.search_bias:
                    report.search_bias = signal.search_bias
                    # Persist search bias to governor.db for SmartPipeline to consume
                    if self.db is not None:
                        try:
                            self.db.save_search_bias(signal.search_bias)
                        except Exception as _bias_err:
                            logger.debug("[DailyOrchestrator] Failed to persist search bias: %s", _bias_err)
            except Exception as e:
                warnings.append(f"反馈信号生成失败: {e}")

        # ── Step 4: 因子健康检查 ──
        try:
            monitor = self._factor_monitor.check_all()
            report.monitor_report = {
                "healthy": monitor.healthy,
                "decaying": monitor.decaying,
                "flipped": monitor.flipped,
                "stale": monitor.stale,
                "need_attention": [
                    {"name": h.name, "status": h.status, "sharpe": h.sharpe}
                    for h in monitor.need_attention[:20]
                ],
            }
        except Exception as e:
            warnings.append(f"因子健康检查失败: {e}")

        # ── Step 5: PoisonGuard 检查 ──
        if all_factor_ic is not None:
            try:
                poison = self._poison_guard.check(
                    pool=pool,
                    all_factor_ic=all_factor_ic,
                    all_factor_corr=all_factor_corr or [],
                    all_factor_turnover=all_factor_turnover or [],
                    trade_date=trade_date,
                    market_volatility=market_volatility,
                    market_liquidity=market_liquidity,
                )
                report.poison_report = {
                    "is_poisoned": poison.is_poisoned,
                    "severity": poison.severity,
                    "dimensions_triggered": poison.dimensions_triggered,
                    "ic_collapse": poison.ic_collapse,
                    "correlation_collapse": poison.correlation_collapse,
                    "turnover_collapse": poison.turnover_collapse,
                    "volatility_collapse": poison.volatility_collapse,
                    "liquidity_collapse": poison.liquidity_collapse,
                }
            except Exception as e:
                warnings.append(f"PoisonGuard 检查失败: {e}")

        # ── Step 6: 持久化 ──
        if self.db is not None:
            try:
                self._persist_report(report)
            except Exception as e:
                warnings.append(f"持久化失败: {e}")

        report.warnings = warnings
        if warnings:
            report.status = "WARNINGS"
            for w in warnings:
                logger.warning(f"[DailyOrchestrator] {w}")

        return report

    def _persist_report(self, report: DailyCloseReport):
        """持久化每日报告到 governor.db"""
        if self.db is None:
            return

        try:
            self.db.insert_daily_report(
                trade_date=report.trade_date,
                pool=report.pool,
                status=report.status,
                performance=report.performance_summary,
                attribution=report.attribution_result,
                poison=report.poison_report,
                warnings=report.warnings,
            )
        except AttributeError:
            # governor.db 可能没有 insert_daily_report 方法，用通用 SQL
            logger.debug("governor.db 不支持 insert_daily_report，跳过持久化")
