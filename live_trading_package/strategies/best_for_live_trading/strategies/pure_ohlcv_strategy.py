"""
S4_最优OHLCV — 纯量价策略 (Sharpe=0.522, Calmar=0.29)
适合: 仅有OHLCV数据的平台, 任何平台都可立即运行

因子: 52周新高 + AntiBeta + VWAP偏离 + 60日低波动(空) + 20日低波动(空)
数据源: 纯OHLCV (任何平台)
"""

S4_CONFIG = {
    "name": "S4_最优OHLCV",
    "sharpe": 0.522,
    "annual_return_pct": 8.50,
    "max_dd_pct": -29.10,
    "calmar": 0.29,
    "top_pct": 0.10,
    "horizon": 5,
    "factors": {
        "high_pct_52w":  {"weight": 0.20, "desc": "52周新高"},
        "anti_beta":     {"weight": 0.20, "desc": "AntiBeta"},
        "vwap_ratio":    {"weight": 0.20, "desc": "VWAP偏离"},
        "lowvol_60":     {"weight": 0.20, "desc": "60日低波动"},
        "lowvol_20":     {"weight": 0.20, "desc": "20日低波动"},
    },
}

# 备选的纯OHLCV组合 (S7_经典三因子, Sharpe=0.638, Calmar=0.41)
S7_CONFIG = {
    "name": "S7_经典三因子",
    "sharpe": 0.638,
    "annual_return_pct": 12.72,
    "max_dd_pct": -30.98,
    "calmar": 0.41,
    "factors": {
        "high_pct_52w":  {"weight": 0.20, "desc": "52周新高"},
        "lowvol_20":     {"weight": 0.20, "desc": "20日低波动"},
        "vwap_ratio":    {"weight": 0.20, "desc": "VWAP偏离"},
        "zs_close_20":   {"weight": 0.20, "desc": "20日ZScore"},
        "mom_10":        {"weight": 0.20, "desc": "10日动量"},
    },
}
