"""PortfolioConfig — 组合构建层配置"""
from dataclasses import dataclass, field


@dataclass
class PortfolioConfig:
    """组合构建配置

    对应深化设计 §3.8，决策记录 Q1-Q3。
    """
    # 持仓约束
    max_positions: int = 20
    min_positions: int = 5
    max_single_weight: float = 0.15
    max_sector_weight: float = 0.3
    min_stock_score: float = 0.0

    # 再平衡
    rebalance_frequency: int = 5           # 交易日，固定周期触发
    turnover_limit: float = 0.3            # 单边换手率上限
    min_trade_threshold: float = 0.01      # 最小交易阈值
    emergency_rebalance_conviction_drop: float = 0.3  # conviction 骤降阈值，触发紧急再平衡

    # 择时
    min_conviction_to_trade: float = 0.4
    half_position_conviction: float = 0.6
    full_position_conviction: float = 0.8
    friday_reduce_ratio: float = 0.7
    holiday_reduce_ratio: float = 0.5

    # 容量
    aum: float = 5e7                       # 管理资产规模
    cost_rate: float = 0.001               # 单边交易成本

    # 权重分配（Softmax, T = 1 - conviction）
    softmax_temperature_base: float = 1.0  # T 的基础值
    min_temperature: float = 0.1           # T 的最小值（conviction 接近 1 时）
