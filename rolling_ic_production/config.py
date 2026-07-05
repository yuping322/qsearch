#!/usr/bin/env python3
"""统一参数配置 — 所有可调参数集中在同一文件"""

# ── 数据 ──
UNIVERSE = "csi500"
START_DATE = "2020-01-01"
END_DATE = "2026-06-22"
TEST_START = "2024-01-01"   # 回溯测试起始(等所有因子都可用，F15需要moneyflow)
FWD_HORIZON = 5             # 预测期（交易日）

# ── 因子 ──
FACTOR_DEFS = {
    "F7_52w_high": {
        "name": "F7",
        "desc": "52周新高 = close / ts_max(high, 252)",
        "logic": "接近52周高点 = 趋势向上",
        "expr": "zscore(close / ts_max(high, 252))",
        "requires_mf": False,
    },
    "F15_mf_ratio": {
        "name": "F15",
        "desc": "资金流强度 = buy_lg_vol / (buy_lg_vol + sell_lg_vol)",
        "logic": "大单买入占比高 = 主力看多",
        "requires_mf": True,
    },
    "F3_lowvol_20": {
        "name": "F3",
        "desc": "20日低波动 = -ts_std(returns, 20)",
        "logic": "低波动 = 防御性强",
        "expr": "zscore(-1 * ts_std(returns, 20))",
        "requires_mf": False,
    },
    "F4_lowvol_60": {
        "name": "F4",
        "desc": "60日低波动 = -ts_std(returns, 60)",
        "logic": "中期低波动 = 熊市保险",
        "expr": "zscore(-1 * ts_std(returns, 60))",
        "requires_mf": False,
    },
    "F10_anti_beta": {
        "name": "F10",
        "desc": "Anti-Beta = -corr(stock_ret, market_ret, 60)",
        "logic": "与大盘负相关 = 独立行情/抗跌",
        "requires_mf": False,
    },
}

# F3与F4的相关系数（固定）
F3_F4_CORR = 0.96
NOTES_REDUNDANCY = (
    "F3(20d)与F4(60d)相关系数达0.96，本质包含相同信息。"
    "保留两者但IC加权会自动降权冗余因子。"
)

# ── IC 参数 ──
IC_WINDOW = 60              # 滚动IC窗口（交易日）
IC_MIN_PERIODS = 20         # 最小有效期内天数
IC_METHOD = "rolling"       # "rolling" | "ewm"
IC_HALFLIFE = 40            # EWM半衰期（仅IC_METHOD="ewm"时生效）

# ── 权重参数 ──
WEIGHT_METHOD = "positive"  # "positive"(IC<0置零) | "softmax" | "raw"
SMOOTH_ALPHA = 0.70         # 指数平滑系数
SMOOTH_ENABLED = True       # 是否对权重做指数平滑
TEMPERATURE = 1.0           # softmax温度
MIN_WEIGHT = 0.05           # 最低权重

# ── 选股参数 ──
TOP_N = 50                  # 选股数量
COST = 0.0015               # 单边交易成本 (0.15%)

# ── 风控参数 ──
VOL_WINDOW = 20             # 波动率计算窗口
VOL_PCTILE = 0.80           # 波动率分位阈值（高于此值减仓）
VOL_REDUCE = 0.50           # 减仓比例
NAV_MA_WINDOW = 60          # NAV移动平均窗口
NAV_REDUCE = 0.50           # NAV低于MA时减仓比例

# ── 路径 ──
import os
ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(ROOT, "backtest_results")
os.makedirs(OUTPUT_DIR, exist_ok=True)
DATA_DIR = "data"


def active_factor_keys():
    """返回当前启用的因子键列表"""
    return [k for k, v in FACTOR_DEFS.items()]


def active_factor_names():
    """返回因子短名称列表"""
    return [v["name"] for k, v in FACTOR_DEFS.items()]


def factors_requiring_mf():
    """返回需要资金流数据的因子键"""
    return [k for k, v in FACTOR_DEFS.items() if v.get("requires_mf")]


def print_config():
    print("=" * 60)
    print("  Rolling IC Fusion Strategy — 配置")
    print("=" * 60)
    print(f"  因子: {', '.join(active_factor_names())}")
    print(f"  股票池: {UNIVERSE} | 测试期: {TEST_START}~{END_DATE}")
    print(f"  IC窗口: {IC_WINDOW}d | 方式: {IC_METHOD} | 平滑: {SMOOTH_ALPHA}")
    print(f"  选股: Top{TOP_N} | 持有: {FWD_HORIZON}d | 成本: {COST*100:.1f}%")
    print(f"  F3/F4相关: {F3_F4_CORR}")
    print(f"  备注: {NOTES_REDUNDANCY}")
    print("=" * 60)
