"""PortfolioService — 组合管理服务

对应深化设计 §2.4.3。
"""
from __future__ import annotations

from qsearch.portfolio import PortfolioBuilder, PortfolioTarget, Portfolio
from qsearch.core.config.portfolio import PortfolioConfig


class PortfolioService:
    """组合管理服务 — 组合构建和再平衡的编排入口"""

    def __init__(self, config: PortfolioConfig | None = None):
        self.config = config or PortfolioConfig()
        self.builder = PortfolioBuilder(self.config)

    def build_portfolio(
        self,
        target: PortfolioTarget,
        current_positions: dict[str, float] | None = None,
        sector_map: dict[str, str] | None = None,
        market_caps: dict[str, float] | None = None,
        daily_amounts: dict[str, float] | None = None,
    ) -> Portfolio:
        """构建投资组合"""
        return self.builder.build(
            target=target,
            current_positions=current_positions,
            sector_map=sector_map,
            market_caps=market_caps,
            daily_amounts=daily_amounts,
        )

    def rebalance_portfolio(
        self,
        current: Portfolio,
        target: PortfolioTarget,
    ) -> Portfolio:
        """再平衡投资组合"""
        return self.builder.build(
            target=target,
            current_positions={o.stock_code: o.target_weight for o in current.orders},
        )
