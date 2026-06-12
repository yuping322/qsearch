"""MonitorConfig — 执行监控层配置"""
from dataclasses import dataclass, field


@dataclass
class MonitorConfig:
    """执行监控层配置

    对应深化设计 §4.9，决策记录 Q6-Q7。
    """
    # 滑点监控
    slippage_warn_threshold: float = 0.002
    slippage_critical_threshold: float = 0.01
    slippage_trend_window: int = 20

    # 衰减告警
    decay_check_interval: int = 5           # 交易日
    decay_alert_days: int = 30
    decay_retire_threshold: float = -0.05   # IC/月
    decay_velocity_threshold: float = -0.001

    # 绩效跟踪
    performance_window_30d: int = 30
    performance_window_252d: int = 252
    max_drawdown_alert: float = -0.15

    # PoisonGuard（五个维度，Phase E 增强，决策 Q6-B v2）
    poison_ic_threshold: float = -0.01
    poison_corr_threshold: float = 0.8
    poison_corr_change_threshold: float = 0.3  # 30 日变化
    poison_turnover_threshold: float = 0.5
    poison_volatility_threshold: float = 0.95  # 历史 95 分位
    poison_liquidity_threshold: float = 0.05   # 历史 5 分位
    poison_confirm_days: int = 3
    poison_liquidate_dims: int = 3              # 三个维度崩塌 → 强制清仓

    # 告警
    email_enabled: bool = False
    auto_pause_on_critical: bool = True
    alert_cooldown_hours: int = 24
