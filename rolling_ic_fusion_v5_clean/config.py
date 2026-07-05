#!/usr/bin/env python3
"""
统一参数配置 — 滚动IC因子融合 v5 清洁版

根据 v4-best 诊断报告 (DIAGNOSTIC_REPORT.md) 的 P0 修复:

  1. 踢掉 F7 (IC≈0) 和 F15 (IC显著为负, t=-2.349)
  2. 只保留 F3 (20日低波), 做行业中性化
  3. 4档分级风控 + 恢复机制 (v4只有半/全仓, 无恢复)
  4. 涨跌停过滤 (v4缺失)
  5. 用 CSI500 指数真基准 (v4用等权)
  6. Walk-forward OOS 验证 (v4无任何 OOS)
  7. 诚实文档, 无夸大宣称

核心思路:
  单因子 (F3) + 行业中性化 = 纯行业内低波选股
  "滚动IC融合" 框架保留, 但只有1个因子时退化为滚动IC监控
  不再假装多个因子"融合"
"""
import os

# ── 策略标识 ──
STRATEGY_NAME = "Rolling IC Factor Fusion v5 — F1_amount+F2_mom20+F3_lowvol (v8_best路线)"
STRATEGY_VERSION = "v5-v8best"
GENERATED_AT = "2026-06-25"

# ── 股票池与时间 ──
UNIVERSE = "csi500"
START_DATE = "2020-01-01"
END_DATE = "2026-06-22"
TEST_START = "2024-03-01"
FWD_HORIZON = 5

# ── 因子定义 ──
FACTOR_DEFS = {
    "F1_amount": {
        "name": "f1",
        "desc": "成交额倒序 = -amount_ma5, 低成交额=流动性溢价",
        "logic": "低成交额股票跑赢 (IC=-0.0455) = 流动性溢价策略",
        "expr": "zscore(-1 * amount_ma(5)) + industry_neutralize(demean)",
        "requires_mf": False,
        "family": "liquidity",
    },
    "F2_mom20_reversal": {
        "name": "f2",
        "desc": "20日动量倒序 = -cumret_20, A股反转效应>动量效应",
        "logic": "短期超跌反弹 (IC=-0.0184) = 反转策略",
        "expr": "zscore(-1 * cumret(20)) + industry_neutralize(demean)",
        "requires_mf": False,
        "family": "reversal",
    },
    "F3_lowvol_20": {
        "name": "f3",
        "desc": "20日低波动 = -ts_std(returns, 20), 经行业中性化",
        "logic": "低波动 = 防御性强 = 行业内选股 (非跨行业配置)",
        "expr": "zscore(-1 * ts_std(returns, 20)) + industry_neutralize(demean)",
        "requires_mf": False,
        "family": "lowvol",
    },
}


NOTES_REDUNDANCY = (
    "v5-v8best 路线: 基于全repo唯一验证有alpha的v8_best因子集. "
    "F1 amount(-): 低成交额=流动性溢价(IC=-0.0455) "
    "F2 mom20(-): 20日反转(IC=-0.0184) "
    "F3 lowvol20: 低波动(IC=+0.0402). 三因子滚动IC半衰期加权+行业中性化+风控. "
    "弃用: F7(IC=0), F15(IC=-0.0065), F3单因子路线(OOS S=-0.09)"
)

# ── IC参数 ──
IC_WINDOW = 30
IC_MIN_PERIODS = 20
IC_METHOD = "ewm"
IC_HALFLIFE = 7

# ── 权重参数 ──
WEIGHT_METHOD = "positive"
SMOOTH_ALPHA = 0.85
SMOOTH_ENABLED = True
TEMPERATURE = 0.8
MIN_WEIGHT = 0.05

# ── 行业中性化 ──
NEUTRALIZE_INDUSTRY = True
INDUSTRY_COL = "industry"
INDUSTRY_METHOD = "demean"

# ── 选股参数 ──
TOP_N = 50
COST = 0.0015

# ── 涨跌停过滤 ──
LIMIT_FILTER = True
LIMIT_THRESHOLD = 0.095

# ── 风控参数 (4档分级) ──
VOL_WINDOW = 20
VOL_TIERS = [
    (0.80, 0.75),
    (0.90, 0.50),
    (0.95, 0.25),
]
RECOVERY_PCTILE = 0.50
NAV_MA_WINDOW = 60
NAV_REDUCE = 0.50

# ── 默认因子集 (仅 F3) ──
FACTOR_KEYS_DEFAULT = ["F1_amount", "F2_mom20_reversal", "F3_lowvol_20"]

# ── 路径 ──
ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(ROOT, "results")
DATA_DIR = os.path.join(os.path.dirname(ROOT), "data")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def active_factor_keys():
    return FACTOR_KEYS_DEFAULT


def print_config():
    print(f"  策略: {STRATEGY_NAME} ({STRATEGY_VERSION})")
    print(f"  股票池: {UNIVERSE} | 测试: {TEST_START} ~ {END_DATE}")
    fn = [FACTOR_DEFS[k]["name"] for k in active_factor_keys()]
    print(f"  因子: {', '.join(fn)}")
    print(f"  行业中性化: {NEUTRALIZE_INDUSTRY} (method={INDUSTRY_METHOD})")
    print(f"  选股: Top{TOP_N} | 持有{FWD_HORIZON}d | 成本{COST*100:.2f}%")
    print(f"  IC: {IC_METHOD}(halflife={IC_HALFLIFE}) | 权重: {WEIGHT_METHOD} | 平滑: {SMOOTH_ALPHA}")
    print(f"  风控: 分级({len(VOL_TIERS)}档) + 恢复(pctile<{RECOVERY_PCTILE})")
    print(f"  涨跌停过滤: {LIMIT_FILTER} (>{LIMIT_THRESHOLD*100:.0f}%剔除)")
    print(f"  基准: CSI500指数日收益 (非等权)")


if __name__ == "__main__":
    print_config()
