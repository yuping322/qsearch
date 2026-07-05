"""
M6_积极Alpha (2026调整版)
========================
基于2026年因子IC分析结果，仅使用仍在有效的因子重新加权。

调整原因:
    2026年A股风格切换，原始M6中的F15_raw(资金流)和F10_anti_beta(反贝塔)
    IC已转负，对策略产生拖累。此版本使用2026年IC为正的因子重新组合。

新权重:
    r_F7_raw              0.50  (主力资金流量)
    r_F12_mf_buy_ratio    0.20  (主力买入占比)
    r_vol_breakout_pe     0.20  (成交量突破)
    r_rzye_delta_5        0.10  (融资余额变化)
"""

from strategy_m6_alpha.strategy_m6 import create_strategy

# 使用工厂函数创建2026调整版
strategy = create_strategy("2026_adjusted")

# 等价于:
# weights = {
#     "r_F7_raw":              {"weight": 0.50, "direction": "positive"},
#     "r_F12_mf_buy_ratio":    {"weight": 0.20, "direction": "positive"},
#     "r_vol_breakout_pe":     {"weight": 0.20, "direction": "positive"},
#     "r_rzye_delta_5":        {"weight": 0.10, "direction": "positive"},
# }
