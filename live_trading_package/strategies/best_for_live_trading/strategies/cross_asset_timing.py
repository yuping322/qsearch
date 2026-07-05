"""
Cross-Asset 择时信号 (basis_vol_ic, Sharpe=4.16)

作用: 作为大盘择时信号, 在基差大幅贴水+VIX高企时加仓
可与S5/M6策略组合使用

信号来源: IF基差CSI500 + QVIX隐含波动率 + 成交额
逻辑: 基差大幅贴水+隐含波动率高+成交放量=市场过度恐慌=反弹机会

数据源: cross_asset/cross_asset.parquet (if_basis_csi500, qvix500)
"""

import numpy as np
import pandas as pd

CA_CONFIG = {
    "name": "Cross_Asset_Timing",
    "type": "market_timing",
    "sharpe": 4.16,
    "data_source": "IF基差+QVIX+成交额",
    "signal_logic": "基差大幅贴水+VIX高+成交放量 = 恐慌做多",
    "usage": "与S5/M6等策略组合使用, 调整仓位",
}


def compute_timing_signal(panel_or_df):
    """
    计算跨资产择时信号

    输入:
        panel_or_df: 包含 if_basis_csi500, qvix500, amount 的DataFrame
    返回:
        signal: 每日的择时信号 [-1, 1], >0.5表示应做多
    """
    if isinstance(panel_or_df, pd.DataFrame) and "trade_date" in panel_or_df.columns:
        # 面板数据: 按天聚合
        daily = panel_or_df.groupby("trade_date").agg({
            "if_basis_csi500": "mean",
            "qvix500": "mean",
            "amount": "sum",
        }).sort_index()
    else:
        daily = panel_or_df.copy()

    # 信号组件
    # 1. 基差信号: 负基差(贴水)越大 = 越恐慌
    basis_signal = -daily["if_basis_csi500"].rank(pct=True)

    # 2. VIX信号: VIX越高 = 越恐慌
    vix_signal = daily["qvix500"].rank(pct=True)

    # 3. 放量信号: 成交额越大 = 交投活跃
    vol_signal = daily["amount"].rank(pct=True)

    # 恐慌综合: 三个信号的乘积
    panic_composite = basis_signal * vix_signal * vol_signal
    signal = panic_composite.rank(pct=True)
    signal = signal * 2 - 1  # 映射到 [-1, 1]

    return signal


def apply_timing_to_strategy(strategy_signal, timing_signal, max_reduction=0.5):
    """
    将择时信号应用到策略信号上

    参数:
        strategy_signal: 策略原始持仓信号 [0~1]
        timing_signal: 择时信号 [-1, 1]
        max_reduction: 最大减仓比例 (恐慌时减仓/恐慌时加仓看方向)
    返回:
        adjusted_signal: 调整后的持仓比例 [0~1]
    """
    # 择时>0表示可做多, <0表示应谨慎
    timing_factor = 1.0 - max_reduction * (1 - (timing_signal + 1) / 2)
    return strategy_signal * timing_factor
