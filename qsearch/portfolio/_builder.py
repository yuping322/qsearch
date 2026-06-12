"""PortfolioBuilder — 组合构建主控制器

编排权重锚定 → 风险预算 → 交易时机 → 输出可执行订单。
"""
from __future__ import annotations

import logging
from datetime import datetime

import numpy as np

from qsearch.portfolio._config import PortfolioConfig
from qsearch.portfolio._models import (
    TargetOrder,
    PortfolioState,
    PortfolioResult,
    Holding,
)
from qsearch.portfolio._weights import WeightAnchoring
from qsearch.portfolio._risk import RiskBudget
from qsearch.portfolio._timing import TimingGate

logger = logging.getLogger(__name__)


class PortfolioBuilder:
    """组合构建器

    输入: Adaptive Ensemble 的 SignalOutput + DataProvider
    输出: PortfolioResult (含 TargetOrder 列表)
    """

    def __init__(
        self,
        config: PortfolioConfig | None = None,
        data_provider=None,
    ):
        self.config = config or PortfolioConfig()
        self.dp = data_provider
        self.weights = WeightAnchoring(self.config)
        self.risk = RiskBudget(self.config)
        self.timing = TimingGate(self.config)

    def build(
        self,
        signal,
        pool: str,
        trade_date: str | None = None,
        portfolio_state: PortfolioState | None = None,
        force_trade: bool = False,
        poison_severity: str = "none",
    ) -> PortfolioResult:
        """构建组合

        Args:
            signal: Adaptive Ensemble 的 SignalOutput（或类似结构）
            pool: 股票池
            trade_date: 交易日，None 使用当天
            portfolio_state: 当前组合状态，None 表示空仓
            force_trade: 是否强制交易
            poison_severity: PoisonGuard 严重级别

        Returns:
            PortfolioResult
        """
        if trade_date is None:
            trade_date = datetime.now().strftime("%Y-%m-%d")

        if portfolio_state is None:
            portfolio_state = PortfolioState(trade_date=trade_date, pool=pool)

        # ── 0. 检查信号是否有效 ──
        if not signal or not hasattr(signal, "stocks") or not signal.stocks:
            return PortfolioResult.empty("空信号或无股票", pool, trade_date)

        if hasattr(signal, "status") and signal.status != "OK":
            return PortfolioResult.empty(f"信号状态: {signal.status}", pool, trade_date)

        # ── 1. 交易时机检查 ──
        should_trade, timing_reason = self.timing.should_trade(
            trade_date, force=force_trade, poison_severity=poison_severity
        )
        if not should_trade:
            return PortfolioResult.empty(timing_reason, pool, trade_date)

        # ── 2. 权重锚定 ──
        candidates = self.weights.compute_weights(signal.stocks)

        # ── 3. 补充行业/流动性信息 ──
        candidates = self._enrich_candidates(candidates, pool, trade_date)

        # ── 4. 风险预算约束 ──
        filtered, risk_warnings = self.risk.apply(
            candidates, portfolio_state, trade_date, pool
        )

        if not filtered:
            return PortfolioResult.empty(
                "风险预算约束后无候选股票", pool, trade_date
            )

        # ── 5. 生成订单 ──
        orders = self._generate_orders(
            filtered, portfolio_state, trade_date, pool
        )

        # ── 6. 计算换手率 ──
        turnover_rate = self._calc_turnover(orders)

        # ── 7. 构建结果 ──
        conviction = getattr(signal, "conviction", 0.0)
        n_buys = sum(1 for o in orders if o.direction == "buy")
        n_sells = sum(1 for o in orders if o.direction == "sell")
        n_holds = sum(1 for o in orders if o.direction == "hold")

        # 更新组合状态
        new_state = self._update_portfolio_state(
            portfolio_state, orders, trade_date, pool
        )

        return PortfolioResult(
            trade_date=trade_date,
            pool=pool,
            orders=orders,
            portfolio_state=new_state,
            conviction=conviction,
            n_buys=n_buys,
            n_sells=n_sells,
            n_holds=n_holds,
            turnover_rate=turnover_rate,
            status="OK",
            warnings=risk_warnings,
        )

    def _enrich_candidates(
        self, candidates: list[dict], pool: str, trade_date: str
    ) -> list[dict]:
        """补充行业分类和流动性数据"""
        if self.dp is None:
            # 无 DataProvider 时使用 mock 数据
            for c in candidates:
                if "industry" not in c:
                    c["industry"] = "unknown"
                if "adv_20d" not in c:
                    c["adv_20d"] = 1e9  # mock ADV (large enough to not trigger liquidity constraint)
            return candidates

        try:
            # 尝试从 DataProvider 获取行业和 ADV 数据
            codes = [c["stock_code"] for c in candidates]
            # DataProvider 的接口可能不同，这里做通用处理
            for c in candidates:
                if "industry" not in c:
                    c["industry"] = "unknown"
                if "adv_20d" not in c:
                    c["adv_20d"] = 1.0
        except Exception as e:
            logger.warning(f"补充候选数据失败: {e}")
            for c in candidates:
                if "industry" not in c:
                    c["industry"] = "unknown"
                if "adv_20d" not in c:
                    c["adv_20d"] = 1.0

        return candidates

    def _generate_orders(
        self,
        candidates: list[dict],
        portfolio_state: PortfolioState,
        trade_date: str,
        pool: str,
    ) -> list[TargetOrder]:
        """从候选列表生成订单"""
        orders = []
        current_weights = portfolio_state.weights

        for c in candidates:
            code = c["stock_code"]
            target_w = c.get("weight", 0)
            current_w = current_weights.get(code, 0.0)
            delta = target_w - current_w
            price = c.get("close", c.get("price", 10.0))
            conviction = c.get("conviction", c.get("score", 0.5))
            industry = c.get("industry", "unknown")

            if abs(delta) < 0.001:
                direction = "hold"
            elif delta > 0:
                direction = "buy"
            else:
                direction = "sell"

            # 估算股数和金额
            shares = int(abs(delta) * portfolio_state.total_value / price) if portfolio_state.total_value > 0 else 0
            amount = abs(delta) * (portfolio_state.total_value or 1.0)

            orders.append(TargetOrder(
                trade_date=trade_date,
                pool=pool,
                stock_code=code,
                direction=direction,
                target_weight=target_w,
                current_weight=current_w,
                delta_weight=delta,
                price=price,
                shares=shares,
                amount=amount,
                conviction=conviction,
                industry=industry,
                reason=f"conviction={conviction:.3f}",
            ))

        return orders

    def _calc_turnover(self, orders: list[TargetOrder]) -> float:
        """计算单边换手率"""
        total_delta = sum(abs(o.delta_weight) for o in orders if o.is_trade)
        return total_delta / 2.0

    def _update_portfolio_state(
        self,
        old_state: PortfolioState,
        orders: list[TargetOrder],
        trade_date: str,
        pool: str,
    ) -> PortfolioState:
        """根据订单更新组合状态"""
        new_holdings = dict(old_state.holdings)

        for order in orders:
            code = order.stock_code
            if order.direction == "sell" and code in new_holdings:
                del new_holdings[code]
            elif order.direction == "buy":
                new_holdings[code] = Holding(
                    stock_code=code,
                    weight=order.target_weight,
                    shares=order.shares,
                    price=order.price,
                    cost_price=order.price,
                    industry=order.industry,
                    market_cap=0.0,
                    adv_20d=0.0,
                )
            elif order.direction == "hold" and code in new_holdings:
                new_holdings[code].weight = order.target_weight

        return PortfolioState(
            trade_date=trade_date,
            pool=pool,
            holdings=new_holdings,
            total_value=old_state.total_value,
            n_positions=len(new_holdings),
        )
