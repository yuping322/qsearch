"""Portfolio data models — 组合构建层核心数据结构"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


@dataclass
class TargetOrder:
    """预期订单 — PortfolioBuilder 的输出

    代表一笔计划中的交易，尚未实际执行。
    """
    trade_date: str
    pool: str
    stock_code: str
    direction: Literal["buy", "sell", "hold"]
    target_weight: float          # 目标权重 (0-1)
    current_weight: float         # 当前权重 (0-1)
    delta_weight: float           # 调仓幅度 (target - current)
    price: float                  # 预期成交价
    shares: int                   # 预期股数
    amount: float                 # 预期金额
    conviction: float             # 因子 conviction 分数
    industry: str                 # 行业分类
    reason: str = ""              # 调仓原因

    @property
    def is_trade(self) -> bool:
        """是否需要实际交易"""
        return self.direction in ("buy", "sell")


@dataclass
class PortfolioState:
    """当前组合状态 — 持仓快照"""
    trade_date: str
    pool: str
    holdings: dict[str, Holding] = field(default_factory=dict)  # stock_code -> Holding
    total_value: float = 0.0
    cash_weight: float = 0.0
    n_positions: int = 0

    @property
    def stock_codes(self) -> list[str]:
        return list(self.holdings.keys())

    @property
    def weights(self) -> dict[str, float]:
        return {code: h.weight for code, h in self.holdings.items()}


@dataclass
class Holding:
    """单只持仓"""
    stock_code: str
    weight: float         # 当前权重
    shares: int           # 持仓股数
    price: float          # 最新价格
    cost_price: float     # 成本价
    industry: str         # 行业
    market_cap: float     # 市值
    adv_20d: float        # 20 日平均成交额
    pnl: float = 0.0      # 浮动盈亏


@dataclass
class PortfolioResult:
    """PortfolioBuilder 的完整输出"""
    trade_date: str
    pool: str
    orders: list[TargetOrder]
    portfolio_state: PortfolioState
    conviction: float
    n_buys: int = 0
    n_sells: int = 0
    n_holds: int = 0
    turnover_rate: float = 0.0
    status: str = "OK"
    message: str = ""
    warnings: list[str] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return len(self.orders) == 0

    @staticmethod
    def empty(reason: str, pool: str = "", trade_date: str = "") -> PortfolioResult:
        return PortfolioResult(
            trade_date=trade_date,
            pool=pool,
            orders=[],
            portfolio_state=PortfolioState(trade_date=trade_date, pool=pool),
            conviction=0.0,
            status="EMPTY",
            message=f"No portfolio generated: {reason}",
        )
