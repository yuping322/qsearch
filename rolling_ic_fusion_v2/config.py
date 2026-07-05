#!/usr/bin/env python3
"""统一参数配置 — F7+F15+F3/F4+F10 滚动IC加权融合策略

所有可调参数集中在此文件，方便调参和复现。

核心思路:
  1. 计算每个因子的截面Rank IC（信息系数）
  2. 滚动窗口（60日）取均值 → 代表因子近期有效性
  3. 有效因子 → 高权重，失效因子 → 低权重/归零
  4. 加权复合得分选股
"""
import os

# ── 股票池与时间 ──
UNIVERSE = "csi500"
START_DATE = "2020-01-01"
END_DATE = "2026-06-22"
TEST_START = "2024-03-01"
FWD_HORIZON = 5

# ── 因子定义 ──
FACTOR_DEFS = {
    "F7_52w_high": {
        "name": "f7",
        "desc": "52周新高比率 = close / ts_max(high, 252)",
        "logic": "接近52周高点的股票 = 趋势向上动量持续",
        "expr": "zscore(close / ts_max(high, 252))",
        "requires_mf": False,
        "family": "momentum",
    },
    "F15_mf_ratio": {
        "name": "f15",
        "desc": "资金流强度 = buy_lg_vol / (buy_lg_vol + sell_lg_vol)",
        "logic": "大单买入占比高 = 主力看多信号",
        "expr": "zscore(buy_lg_vol / (buy_lg_vol + sell_lg_vol))",
        "requires_mf": True,
        "family": "moneyflow",
    },
    "F3_lowvol_20": {
        "name": "f3",
        "desc": "20日低波动 = -ts_std(returns, 20)",
        "logic": "低波动 = 防御性强 = 熊市保护",
        "expr": "zscore(-1 * ts_std(returns, 20))",
        "requires_mf": False,
        "family": "lowvol",
    },
    "F4_lowvol_60": {
        "name": "f4",
        "desc": "60日低波动 = -ts_std(returns, 60)",
        "logic": "中期低波动 = 稳健型品种",
        "expr": "zscore(-1 * ts_std(returns, 60))",
        "requires_mf": False,
        "family": "lowvol",
    },
    "F10_anti_beta": {
        "name": "f10",
        "desc": "Anti-Beta = -corr(stock_ret, market_ret, 60)",
        "logic": "与大盘低相关/负相关 = 走出独立行情",
        "expr": "zscore(-1 * ts_corr(ret, ts_mean(ret, 252), 60))",
        "requires_mf": False,
        "family": "technical",
    },
}

F3_F4_CORR = 0.96
NOTES_REDUNDANCY = (
    "F3(20d低波)与F4(60d低波)相关系数达0.96，本质为同一信号的不同周期变体。"
    "保留两者是为了让滚动IC权重能自适应选择更合适的周期，IC加权会自动给其中一个更高权重。"
)

# ── IC参数 ──
IC_WINDOW = 30
IC_MIN_PERIODS = 20
IC_METHOD = "rolling"
IC_HALFLIFE = 40

# ── 权重参数 ──
WEIGHT_METHOD = "positive"
SMOOTH_ALPHA = 0.80
SMOOTH_ENABLED = True
TEMPERATURE = 1.0
MIN_WEIGHT = 0.05

# ── 选股参数 ──
TOP_N = 50
COST = 0.0015

# ── 风控参数 ──
VOL_WINDOW = 20
VOL_PCTILE = 0.80
VOL_REDUCE = 0.50
NAV_MA_WINDOW = 60
NAV_REDUCE = 0.50

# ── 路径 ──
ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(ROOT, "results")
DATA_DIR = os.path.join(os.path.dirname(ROOT), "data")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def active_factor_keys():
    return [k for k, v in FACTOR_DEFS.items()]


def active_factor_names():
    return [v["name"] for k, v in FACTOR_DEFS.items()]


def factor_name_to_key(name: str) -> str:
    for k, v in FACTOR_DEFS.items():
        if v["name"] == name:
            return k
    raise ValueError(f"Unknown factor name: {name}")


def factors_requiring_mf():
    return [k for k, v in FACTOR_DEFS.items() if v.get("requires_mf")]


def print_config():
    print("=" * 60)
    print("  Rolling IC Fusion Strategy — 配置")
    print("=" * 60)
    print(f"  因子: {', '.join(active_factor_names())}")
    print(f"  股票池: {UNIVERSE} | 测试期: {TEST_START}~{END_DATE}")
    print(f"  IC窗口: {IC_WINDOW}d | 方式: {IC_METHOD} | 平滑: {SMOOTH_ALPHA}")
    print(f"  选股: Top{TOP_N} | 持有: {FWD_HORIZON}d | 成本: {COST*100:.1f}%")
    print(f"  权重: {WEIGHT_METHOD} | 最低权重: {MIN_WEIGHT}")
    print("=" * 60)
