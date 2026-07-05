#!/usr/bin/env python3
"""
统一参数配置 — 滚动IC加权因子融合策略 F7+F15+F3+F4+F10

所有可调参数集中在此文件，方便调参和复现。

核心思路:
  1. 每日截面Rank IC → 滚动均值 → 因子近期有效性
  2. 有效因子→高权重，失效因子→低权重/归零(positive截断)
  3. 指数平滑(α=0.80)避免权重突变
  4. 加权复合得分→Top50选股→持有5日

最佳参数(已验证):
  IC窗口: 30日
  权重方法: positive (IC≤0归零)
  平滑系数: 0.80
  选股数量: Top50
  持有期: 5个交易日
"""
import os

# ── 策略标识 ──
STRATEGY_NAME = "Rolling IC Factor Fusion (F7+F15+F3+F4+F10)"
STRATEGY_VERSION = "v3-production"
GENERATED_AT = "2026-06-24"

# ── 股票池与时间 ──
UNIVERSE = "csi500"                       # 股票池
START_DATE = "2020-01-01"                 # 全量数据起始
END_DATE = "2026-06-22"                   # 最新数据截止
TEST_START = "2024-03-01"                 # 回测起始（留足IC预热）
FWD_HORIZON = 5                           # 持有期(交易日)

# ── 因子定义 ──
# 5个因子来自QSearch 1095个有效因子的精炼
# 分属3个独立信号家族：动量(F7) + 资金流(F15) + 低波防御(F3/F4/F10)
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
        "logic": "与大盘低相关 = 走出独立行情",
        "expr": "zscore(-1 * ts_corr(ret, mean(ret, 252), 60))",
        "requires_mf": False,
        "family": "technical",
    },
}

# 因子冗余说明
NOTES_REDUNDANCY = (
    "F3(20d低波)与F4(60d低波)相关系数达0.96，本质为同一信号的不同周期变体。"
    "保留两者是为了让滚动IC权重能自适应选择更合适的周期，IC加权会自动给其中一个更高权重。"
)

# ── IC参数 ──
IC_WINDOW = 30               # 滚动IC窗口（30日最优，参数敏感性已验证）
IC_MIN_PERIODS = 20          # 最少有效天数
IC_METHOD = "rolling"        # rolling/ewm
IC_HALFLIFE = 40             # ewm半衰期（当IC_METHOD=ewm时使用）

# ── 权重参数 ──
WEIGHT_METHOD = "positive"   # positive(IC≤0归零) / softmax / raw
SMOOTH_ALPHA = 0.80          # 指数平滑系数(0.80最优)
SMOOTH_ENABLED = True        # 启用平滑
TEMPERATURE = 1.0            # softmax温度参数
MIN_WEIGHT = 0.05            # 最低权重

# ── 选股参数 ──
TOP_N = 50                   # 选股数量（CSI500的~10%）
COST = 0.0015                # 单边交易成本 0.15%（双边0.30%）

# ── 风控参数 ──
VOL_WINDOW = 20              # 波动率计算窗口
VOL_PCTILE = 0.80            # 波动率百分位阈值（>80%触发减仓）
VOL_REDUCE = 0.50            # 触发时仓位减半
NAV_MA_WINDOW = 60           # NAV均线窗口
NAV_REDUCE = 0.50            # NAV跌破均线时仓位减半

# ── 路径 ──
ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(ROOT, "results")
DATA_DIR = os.path.join(os.path.dirname(ROOT), "data")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def active_factor_keys():
    """返回所有使用的因子key列表"""
    return [k for k, v in FACTOR_DEFS.items()]


def active_factor_names():
    """返回所有使用的因子短名列表"""
    return [v["name"] for k, v in FACTOR_DEFS.items()]


def factor_key_to_name(key: str) -> str:
    """因子key → 短名"""
    return FACTOR_DEFS[key]["name"]


def factor_name_to_key(name: str) -> str:
    """因子短名 → key"""
    for k, v in FACTOR_DEFS.items():
        if v["name"] == name:
            return k
    raise ValueError(f"Unknown factor name: {name}")


def factor_raw_cols():
    """因子raw列名列表"""
    return [f"{v['name']}_raw" for v in FACTOR_DEFS.values()]


def factor_zscore_cols():
    """因子zscore列名列表"""
    return [f"{v['name']}_zscore" for v in FACTOR_DEFS.values()]


def factors_requiring_mf():
    """需要资金流数据的因子"""
    return [k for k, v in FACTOR_DEFS.items() if v.get("requires_mf")]


def print_config():
    """打印当前配置"""
    print("=" * 60)
    print(f"  {STRATEGY_NAME} v{STRATEGY_VERSION}")
    print("=" * 60)
    print(f"  因子: {', '.join(active_factor_names())}")
    print(f"  股票池: {UNIVERSE} | 测试期: {TEST_START}~{END_DATE}")
    print(f"  IC窗口: {IC_WINDOW}d | 方式: {IC_METHOD} | 平滑: {SMOOTH_ALPHA}")
    print(f"  选股: Top{TOP_N} | 持有: {FWD_HORIZON}d | 成本: {COST*100:.1f}%")
    print(f"  权重: {WEIGHT_METHOD} | 最低权重: {MIN_WEIGHT}")
    print(f"  风控: 波动率>{VOL_PCTILE*100:.0f}%分位减半 + NAV<{NAV_MA_WINDOW}d均线减半")
    print("=" * 60)
