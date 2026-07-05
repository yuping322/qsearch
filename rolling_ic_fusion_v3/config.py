#!/usr/bin/env python3
"""配置 — 滚动IC加权因子融合策略

本文件集中管理全部参数。改参数只需改这里，无需动代码。
"""
import os

# ── 股票池与时间 ──
UNIVERSE = "csi500"
START_DATE = "2020-01-01"
END_DATE = "2026-06-22"
TEST_START = "2024-03-01"
FWD_HORIZON = 5

FACTOR_DEFS = {
    "F7": {
        "name": "f7",
        "desc": "52周新高比率 = close / ts_max(high, 252)",
        "logic": "接近52周高点的股票 → 趋势动量持续. A股动量效应在趋势市有效.",
        "family": "momentum",
        "requires_mf": False,
    },
    "F15": {
        "name": "f15",
        "desc": "资金流强度 = buy_lg_vol / (buy_lg_vol + sell_lg_vol)",
        "logic": "大单买入占比高 = 主力看多. A股最真实的Alpha源之一.",
        "family": "moneyflow",
        "requires_mf": True,
    },
    "F3": {
        "name": "f3",
        "desc": "20日低波动 = -std(returns, 20)",
        "logic": "短期低波动 = 防御性品种. 熊市保护, 牛市拖累.",
        "family": "lowvol",
        "requires_mf": False,
    },
    "F4": {
        "name": "f4",
        "desc": "60日低波动 = -std(returns, 60)",
        "logic": "中期低波动 = 稳健型品种. F3的慢变体, 相关系数0.96.",
        "family": "lowvol",
        "requires_mf": False,
    },
    "F10": {
        "name": "f10",
        "desc": "Anti-Beta = -corr(stock_ret, market_ret, 60)",
        "logic": "与大盘低相关/负相关 = 独立行情. 2024年以来IC持续为负.",
        "family": "technical",
        "requires_mf": False,
    },
}

# ── IC参数 ──
IC_WINDOW = 30
IC_MIN_PERIODS = 20
IC_METHOD = "rolling"

# ── 权重参数 ──
WEIGHT_METHOD = "positive"
SMOOTH_ALPHA = 0.80
SMOOTH_ENABLED = True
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
DOCS_DIR = os.path.join(ROOT, "docs")
DATA_DIR = os.path.join(os.path.dirname(ROOT), "data")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(DOCS_DIR, exist_ok=True)


def active_factor_keys():
    return sorted(FACTOR_DEFS.keys())


def active_factor_names():
    return [FACTOR_DEFS[k]["name"] for k in active_factor_keys()]


def keys_requiring_mf():
    return [k for k in FACTOR_DEFS if FACTOR_DEFS[k]["requires_mf"]]


def print_config():
    print("=" * 60)
    print("  Rolling IC Fusion — 配置")
    print("=" * 60)
    print(f"  因子: {', '.join(active_factor_names())}")
    print(f"  股票池: {UNIVERSE} | 测试: {TEST_START}~{END_DATE}")
    print(f"  IC窗口: {IC_WINDOW}d | 方式: {IC_METHOD} | 平滑: {SMOOTH_ALPHA}")
    print(f"  选股: Top{TOP_N} | 持有: {FWD_HORIZON}d | 成本: {COST*100:.1f}%")
    print(f"  权重: {WEIGHT_METHOD} | 最低: {MIN_WEIGHT}")
    print(f"  风控: VOL>{VOL_PCTILE*100:.0f}%pct({VOL_REDUCE}x) + "
          f"NAV<MA{NAV_MA_WINDOW}({NAV_REDUCE}x)")
    print("=" * 60)


F3_F4_CORR = 0.96
NOTES = {
    "REDUNDANCY": ("F3与F4相关系数0.96, 本质同一信号的短/中期变体."),
    "F15_PARADOX": ("F15滚动IC≈-0.006(5日持有), 但去掉F15后Sharpe从0.633→0.185崩溃. "
                    "IC统计量和实盘Sharpe非线性关系."),
    "F10_NEGATIVE": ("F10 Anti-Beta在2024年IC持续为负(-0.032). "
                     "但positive权重法已自动将负IC因子权重归零."),
}
