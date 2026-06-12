"""FeedbackService — 反馈服务

对应深化设计 §2.4.3。
"""
from __future__ import annotations

from qsearch.feedback import FeedbackLoop, FeedbackSignal, SearchBiasAdjuster
from qsearch.monitor import PerformanceTracker, PnLAttribution, AttributionResult
from qsearch.core.config.feedback import FeedbackConfig


class FeedbackService:
    """反馈服务 — 绩效跟踪、归因分析、反馈闭环"""

    def __init__(self, config: FeedbackConfig | None = None):
        self.config = config or FeedbackConfig()
        self.feedback_loop = FeedbackLoop(self.config)
        self.bias_adjuster = SearchBiasAdjuster()
        self.attribution = PnLAttribution()

    def run_attribution(
        self,
        period: str,
        pool: str,
        portfolio_weights: dict[str, float],
        benchmark_weights: dict[str, float],
        portfolio_sector_returns: dict[str, float],
        benchmark_sector_returns: dict[str, float],
        portfolio_total_return: float,
        benchmark_total_return: float,
    ) -> AttributionResult:
        """运行归因分析"""
        return self.attribution.attribute(
            period=period,
            pool=pool,
            portfolio_weights=portfolio_weights,
            benchmark_weights=benchmark_weights,
            portfolio_sector_returns=portfolio_sector_returns,
            benchmark_sector_returns=benchmark_sector_returns,
            portfolio_total_return=portfolio_total_return,
            benchmark_total_return=benchmark_total_return,
        )

    def process_feedback(
        self,
        factor_pnl: dict[str, float],
        factor_ic_recent: dict[str, float],
        factor_ic_original: dict[str, float],
        portfolio_return: float,
        benchmark_return: float,
        tracking_error: float,
        regime: dict | None = None,
        period: str = "monthly",
    ) -> FeedbackSignal:
        """处理反馈信号"""
        return self.feedback_loop.process_performance(
            factor_pnl=factor_pnl,
            factor_ic_recent=factor_ic_recent,
            factor_ic_original=factor_ic_original,
            portfolio_return=portfolio_return,
            benchmark_return=benchmark_return,
            tracking_error=tracking_error,
            regime=regime,
            period=period,
        )

    def apply_search_bias(self, bias: dict) -> None:
        """应用搜索偏置到 Smart Pipeline"""
        # 实际实现会调用 pipeline 的配置更新接口
        pass
