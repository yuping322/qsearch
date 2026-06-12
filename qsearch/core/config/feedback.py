"""FeedbackConfig — 闭环反馈配置"""
from dataclasses import dataclass, field


@dataclass
class FeedbackConfig:
    """闭环反馈配置

    对应深化设计 §5，决策记录 Q4、Q8。
    """
    # 学习率与衰减
    learning_rate: float = 0.1              # delta — 反馈项权重
    bias_decay: float = 0.95                # 全局偏置衰减因子
    run_bias_decay: float = 0.8             # 单次运行偏置衰减

    # 全局偏置权重（最终偏置 = global_weight * 全局 + (1-global_weight) * 单次）
    global_bias_weight: float = 0.8

    # 最小观测数
    min_observations: int = 20

    # 反馈周期
    daily_feedback: bool = True
    weekly_feedback: bool = True
    monthly_feedback: bool = True
    quarterly_feedback: bool = True

    # 校准漂移（混合触发，决策 Q8-C）
    calibration_interval_days: int = 30
    calibration_drift_threshold: float = 0.05  # 预测误差阈值
    calibration_window: int = 252              # 滚动窗口
