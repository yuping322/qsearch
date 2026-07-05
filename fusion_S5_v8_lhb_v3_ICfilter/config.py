#!/usr/bin/env python3
"""
统一参数配置 — S5+v8_best+LHB 三级融合策略

核心思路:
   将 QSearch 全历史调研中最强的3个方向合成一个实盘策略:

   [Layer 1 - S5核心] F7(52周新高) + F15(资金流) + F3(20日低波)
     → v4 IC Fusion 已验证 Sharpe 0.76, MDD -15.8%, 全天候基底

   [Layer 2 - v8增强] F1_amount(成交额倒序) + F2_mom20(反转)
     → v5_clean/v8_best 路线, 纯OHLCV行业中性, 分散度自适应

   [Layer 3 - LHB事件] 龙虎榜净买入强度
     → 独立事件驱动Alpha, 与基本面因子r<0.05, 真正正交信号

   融合方式: 全部6因子 → 滚动Rank IC加权(positive截断) → 分散度自适应Top-N
   风控: 4档分级波动率减仓 + NAV均线减仓 + 涨跌停过滤 + IF对冲可选
"""
import os

STRATEGY_NAME = "S5+v8_best+LHB 三级融合策略"
STRATEGY_VERSION = "v3"
GENERATED_AT = "2026-06-25"

UNIVERSE = "csi500"
START_DATE = "2020-01-01"
END_DATE = "2026-06-22"
TEST_START = "2024-03-01"
FWD_HORIZON = 5

# ===== 因子定义 (3层6因子) =====
FACTOR_DEFS = {
    # Layer 1: S5核心 (来自v4_best, Sharpe=0.76已验证)
    "F7_52w_high": {
        "name": "f7",
        "desc": "52周新高比率 = close / ts_max(high, 252)",
        "logic": "接近52周高点的股票 = 趋势向上动量持续",
        "requires_mf": False, "family": "momentum", "layer": "S5",
    },
    "F15_mf_ratio": {
        "name": "f15",
        "desc": "资金流强度 = buy_lg_vol / (buy_lg_vol + sell_lg_vol)",
        "logic": "大单买入占比高 = 主力看多",
        "requires_mf": True, "family": "moneyflow", "layer": "S5",
    },
    "F3_lowvol_20": {
        "name": "f3",
        "desc": "20日低波动 = -ts_std(returns, 20)",
        "logic": "低波动 = 防御性强 = 熊市保护",
        "requires_mf": False, "family": "lowvol", "layer": "S5",
    },
    # Layer 2: v8增强
    "F1_amount_rev": {
        "name": "f1",
        "desc": "成交额倒序 = -amount_ma5, 低成交额=流动性溢价",
        "logic": "低成交额股票跑赢 = 流动性溢价策略",
        "requires_mf": False, "family": "liquidity", "layer": "v8_best",
    },
    "F2_mom20_rev": {
        "name": "f2",
        "desc": "20日动量倒序 = -cumret_20, A股反转效应>动量效应",
        "logic": "短期超跌反弹 = 反转策略",
        "requires_mf": False, "family": "reversal", "layer": "v8_best",
    },
    # Layer 3: LHB事件驱动
    "LHB_netbuy": {
        "name": "lhb",
        "desc": "龙虎榜净买入强度 = 净买额/流通市值(进入前Top5%则设为信号值,otherwise NaN)",
        "logic": "龙虎榜净买入 = 游资/机构看多信号, 事件后5日有效",
        "requires_mf": False, "requires_lhb": True,
        "family": "event_driven", "layer": "LHB",
    },
}

FUSION_NOTES = (
    "三层独立信号家族:"
    "Layer1 S5: F7(动量)+F15(资金流)+F3(低波) — 彼此r<0.07, 全天候基底"
    "Layer2 v8: F1(成交额倒序)+F2(反转) — 纯OHLCV, 分散度自适应"
    "Layer3 LHB: 龙虎榜净买入 — 事件驱动, 与基本面因子r<0.05"
    "三层间理论相关系数<0.20, 正交的3个独立Alpha源."
)

# IC参数
IC_WINDOW = 30
IC_MIN_PERIODS = 20
IC_METHOD = "rolling"

# 权重参数
WEIGHT_METHOD = "positive"
SMOOTH_ALPHA = 0.85
SMOOTH_ENABLED = True
MIN_WEIGHT = 0.08
MAX_WEIGHT = 0.30

# 分散度自适应选股
DISPERSION_ADAPTIVE = True
DISP_WINDOW = 20
BASE_TOP_N = 50
MIN_TOP_N = 20
MAX_TOP_N = 80

# 行业中性化 (默认关, 避免过度去alpha)
NEUTRALIZE_INDUSTRY = False
INDUSTRY_COL = "industry"
INDUSTRY_METHOD = "demean"

# 选股参数
COST = 0.0015

# 涨跌停过滤
LIMIT_FILTER = True
LIMIT_THRESHOLD = 0.095

# 风控 (4档分级+NAV均线)
VOL_WINDOW = 20
VOL_TIERS = [(0.80, 0.75), (0.90, 0.50), (0.95, 0.25)]
RECOVERY_PCTILE = 0.50
NAV_MA_WINDOW = 60
NAV_REDUCE = 0.50

# ===== IC动态准入 (v3新增) =====
# 当因子60d滚动IC低于门槛, 自动从融合中移除
DYNAMIC_IC_FILTER = True
IC_THRESHOLD = -0.02    # 60d IC低于此值 → 因子权重归零
IC_LONG_WINDOW = 60     # IC准入检查窗口
IC_FILTER_RENORMALIZE = True  # 移除因子后重新归一化权重

# ETF对冲(可选)
HEDGE_BETA = False
HEDGE_RATIO = 0.50
HEDGE_COST = 0.0001

# 默认因子集 (全部6个)
FACTOR_KEYS_DEFAULT = [
    "F7_52w_high",
    "F15_mf_ratio",
    "F3_lowvol_20",
    "F1_amount_rev",
    "F2_mom20_rev",
    "LHB_netbuy",
]

# 路径
ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(ROOT, "results_v6_prod")
DATA_DIR = os.path.join(os.path.dirname(ROOT), "data")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def active_factor_keys():
    return FACTOR_KEYS_DEFAULT


def active_factor_names():
    return [FACTOR_DEFS[k]["name"] for k in FACTOR_KEYS_DEFAULT]


def factor_key_to_name(key):
    return FACTOR_DEFS[key]["name"]


def factor_name_to_key(name):
    for k, v in FACTOR_DEFS.items():
        if v["name"] == name:
            return k
    raise ValueError(f"Unknown factor name: {name}")


def factor_raw_cols():
    return [f"{v['name']}_raw" for v in FACTOR_DEFS.values()
            if v["name"] in active_factor_names()]


def factor_zscore_cols():
    return [f"{v['name']}_zscore" for v in FACTOR_DEFS.values()
            if v["name"] in active_factor_names()]


def factors_requiring_mf():
    return [k for k in FACTOR_KEYS_DEFAULT
            if FACTOR_DEFS[k].get("requires_mf")]


def factors_requiring_lhb():
    return [k for k in FACTOR_KEYS_DEFAULT
            if FACTOR_DEFS[k].get("requires_lhb")]


def factor_layer_map():
    layers = {}
    for k in FACTOR_KEYS_DEFAULT:
        d = FACTOR_DEFS[k]
        layer = d.get("layer", "other")
        layers.setdefault(layer, []).append(k)
    return layers


def print_config():
    print("=" * 64)
    print(f"  {STRATEGY_NAME} v{STRATEGY_VERSION}")
    print("=" * 64)
    layers = factor_layer_map()
    for layer, keys in layers.items():
        names = [FACTOR_DEFS[k]["name"] for k in keys]
        print(f"  [{layer}] {', '.join(names)}")
    print(f"  股票池: {UNIVERSE} | 测试期: {TEST_START}~{END_DATE}")
    print(f"  IC窗口: {IC_WINDOW}d | 平滑: {SMOOTH_ALPHA} | 分散度自适应: {DISPERSION_ADAPTIVE}")
    print(f"  选股: Top{BASE_TOP_N}({MIN_TOP_N}~{MAX_TOP_N}自适应) | 持有: {FWD_HORIZON}d")
    print(f"  风控: 4档分级 + NAV{NAV_MA_WINDOW}d均线 | 涨跌停过滤: {LIMIT_FILTER}")
    print(f"  ETF对冲: {HEDGE_BETA} (beta={HEDGE_RATIO})")
    print("=" * 64)
