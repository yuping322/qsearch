"""PortfolioConfig — 组合构建层配置"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class PortfolioConfig:
    """组合构建层配置

    对应 QSEARCH_ARCHITECTURE.md §8.1 Layer 7。
    """

    # ── 组合参数 ──
    target_n_stocks: int = 20               # 目标持仓股票数
    candidate_multiplier: float = 1.5       # 候选池倍率 (target × 1.5)
    min_stocks_alert: int = 5               # 低于此数触发告警

    # ── 权重锚定 ──
    conviction_clip_low: float = 0.1        # conviction 下限 clip
    conviction_clip_high: float = 0.9       # conviction 上限 clip
    weight_method: str = "clipped_conviction"  # equal | conviction | clipped_conviction | rank

    # ── 硬约束 (Layer 7a) ──
    max_stock_weight: float = 0.05          # 个股上限 5%
    min_stock_weight: float = 0.005         # 个股下限 0.5%
    max_industry_weight: float = 0.20       # 行业上限 20%
    max_adv_ratio: float = 0.05             # 持仓量 ≤ ADV × 5%
    max_turnover_rate: float = 0.30         # 单边换手率上限 30%

    # ── 软约束 (Layer 7b, v2) ──
    market_neutral_tolerance: float = 0.5   # 市值偏离容忍度 (σ)
    industry_neutral_tolerance: float = 0.05  # 行业偏离容忍度 (相对于基准)

    # ── 交易时机 (Layer 7c) ──
    trade_frequency: str = "weekly"         # daily | weekly | biweekly | monthly
    trade_session: str = "close_auction"    # close_auction | open_auction | any
    weekly_trade_days: list[str] = field(default_factory=lambda: ["Monday", "Friday"])
    close_auction_start: str = "14:57"      # 收盘竞价开始
    close_auction_end: str = "15:00"        # 收盘竞价结束

    # ── 特殊状态 ──
    poison_critical_reduce: float = 0.50    # critical 时减仓至 50%
    poison_liquidate_cash: str = "cash"     # liquidate 时切换到的资产

    # ── 行业映射 ──
    industry_level: str = "sw_l1"           # sw_l1 | sw_l2 | custom
