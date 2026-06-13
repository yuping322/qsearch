"""Centralized defaults — single source of truth for hardcoded constants.

All modules should import from here instead of defining inline literals.
"""

import os
from pathlib import Path

from qsearch.core.field_registry import (
    FUNDAMENTAL_FIELDS,
    PRICE_FIELDS,
    MONEY_FLOW_FIELDS,
    LIMIT_FIELDS,
)

# Allow overriding KB_DIR via env var for testing isolation with concurrent pipelines.
KB_DIR: str = os.environ.get("QUANTGPT_KB_DIR") or str(Path(__file__).resolve().parent.parent.parent / "docs" / "knowledge")

# ── Data ──
DEFAULT_STOCK_POOLS: list[str] = ["csi500", "csi1000", "csi2000", "sz50"]
POOL_CYCLE: list[str] = ["hs300", "csi500", "csi1000", "csi2000", "sz50"]
HORIZON_CYCLE: list[int] = [5, 10, 20, 40, 60]

SMALL_SCALE_STOCKS: list[str] = [
    "sh.600519", "sh.601318", "sz.000858",
    "sz.000333", "sh.600036",
]

# Default base factors for MCTS / LLM agent search.
# R15 (2026-06-08): field list is now the union of all fundamental
# fields in the registry plus the price / money-flow / limit-flag
# subsets. Previously this was a hand-curated 48-entry literal that
# silently diverged from the registry (e.g. ``grossprofit_margin`` was
# in DEFAULT_BASE_FACTORS but not in FUNDAMENTAL_FIELDS; ``ps`` was
# added to the registry on 2026-06-06 but not to this list until now).
# We keep the ordering approximate for human readability.
# R25 (2026-06-12): extended with alt_cache and Tushare fields for A+ factor mining.
# The highest-alpha-potential new fields from:
#   - 涨停/跌停/强势 (zt_pools): zt_flag, zt_consecutive, zt_sealing_funds, zt_bomb_times, strong_flag, dt_flag
#   - 龙虎榜 (lhb_daily): lhb_appear_flag, lhb_is_limit_up, lhb_deviation
#   - 融资融券明细 (margin_detail): rzye, rzmre
#   - 业绩预告 (forecast): p_change_min, p_change_max, net_profit_min, net_profit_max
#   - 限售解禁 (restricted): restricted_circ_pct, restricted_pre_20d_chg
#   - 大宗交易 (dzjy): dzjy_flag, dzjy_amount
#   - 个股事件 (events): event_count, event_restructuring
#   - 创新高 (cxg): cxg_all_time_flag, cxg_year_flag
#   - 股票回购 (repurchase): repurchase_shares, repurchase_amount
#   - 业绩报表 (yjbb): yjbb_roe, yjbb_revenue_yoy, yjbb_profit_yoy, yjbb_gross_margin
#   - 业绩快报 (yjkb): yjkb_roe, yjkb_revenue_yoy, yjkb_profit_yoy
#   - 融资融券汇总 (margin): margin_repay_amount, short_balance_vol, short_sell_vol
_ALT_CACHE_FACTORS: frozenset[str] = frozenset({
    # 涨停/跌停/强势
    "zt_flag", "zt_consecutive", "zt_sealing_funds", "zt_bomb_times",
    "strong_flag", "dt_flag",
    # 龙虎榜
    "lhb_appear_flag", "lhb_is_limit_up", "lhb_deviation",
    # 融资融券明细
    "rzye", "rzmre",
    # 业绩预告
    "p_change_min", "p_change_max", "net_profit_min", "net_profit_max",
    # 限售解禁
    "restricted_circ_pct", "restricted_pre_20d_chg",
    # 大宗交易
    "dzjy_flag", "dzjy_amount",
    # 个股事件
    "event_count", "event_restructuring",
    # 创新高
    "cxg_all_time_flag", "cxg_year_flag",
    # 股票回购
    "repurchase_shares", "repurchase_amount",
    # 业绩报表
    "yjbb_roe", "yjbb_revenue_yoy", "yjbb_profit_yoy", "yjbb_gross_margin",
    # 业绩快报
    "yjkb_roe", "yjkb_revenue_yoy", "yjkb_profit_yoy",
    # 融资融券汇总
    "margin_repay_amount", "short_balance_vol", "short_sell_vol",
})

DEFAULT_BASE_FACTORS: list[str] = sorted(
    set(PRICE_FIELDS) | set(FUNDAMENTAL_FIELDS) | set(MONEY_FLOW_FIELDS) | set(LIMIT_FIELDS) | _ALT_CACHE_FACTORS
)

# ── MCTS Seeds ──
DEFAULT_SEEDS: list[tuple[str, str]] = [
    ("rank(close / open - 1)", "A. 截面排名"),
    ("rank(ts_corr(close, volume, 10))", "B. 量价相关"),
    ("rank(close - vwap)", "C. VWAP偏离"),
    ("ts_delta(close, 5) / close", "D. 短期动量"),
    ("rank(volume) - rank(ts_mean(volume, 20))", "E. 量比"),
    ("indneutralize(rank(close/ts_mean(close,20)-1), industry)", "F. 行业中性动量"),
    ("indneutralize(rank(-1*ts_delta(close,5)/ts_std(close,20)), industry)", "G. 行业中性反转"),
    ("rank(ts_delta(close,60)/ts_std(close,60))", "H. 60日反转"),
    ("rank(ts_corr(close,volume,40))", "I. 40日量价相关"),
    ("rank(-1*pe/ts_mean(pe,60))", "K. PE均值回复"),
    ("indneutralize(rank(roe)*rank(-ts_delta(close,20)), industry)", "L. ROE×反转行业中性"),
    ("rank(zscore(pe) - zscore(pb))", "M. 估值偏离"),
    ("rank(ts_corr(close, ts_mean(volume, 20), 20)) * rank(ts_delta(close, 20))", "N. 量价动量"),
    ("indneutralize(rank(roe) * rank(-1*ts_delta(close,5)), industry)", "O. ROE×短期反转"),
    ("rank(ts_mean(close, 5) / ts_mean(close, 60) - 1) * rank(ts_mean(volume, 20))", "P. 趋势确认"),
    ("indneutralize(rank(revenue / ts_mean(revenue, 60) - 1), industry)", "Q. 营收增长行业中性"),
    ("rank(ts_corr(ts_mean(volume, 10), ts_std(returns, 10), 10))", "R. 量波相关"),
    ("rank(ts_delta(ts_std(returns, 20), 20)) * rank(ts_mean(volume, 20))", "S. 波动变化×成交量"),
    ("indneutralize(rank(pb) - rank(ts_mean(pb, 60)), industry)", "T. PB均值回复行业中性"),
    ("rank(ts_corr(returns, ts_delta(close, 10), 10))", "U. 收益短期自相关"),
]

# ── GA ──
# R15 (2026-06-08): GA sees a curated subset of the registry to keep
# the smaller search budget tractable. The exclusion set is hand-curated
# (limit_up/down flags don't combine well in GA; yoy aliases are
# redundant w/ canonical names; etc.) — but the inclusion set is the
# registry's FUNDAMENTAL_FIELDS union PRICE_FIELDS union MONEY_FLOW.
# If a field is added to the registry and you want GA to see it, it
# happens automatically (no separate edit here).
_GA_EXCLUDE: frozenset[str] = frozenset({
    "limit_up_flag", "limit_down_flag",  # GA doesn't combine well with categorical flags
    "dividend_yield_proposal",            # 派生占位, 无 parquet 数据
    "ar_yoy",                              # redundant w/ eps_growth in GA search
    "eps_turn_positive", "ocf_turn_positive",
    "non_recurring_profit_turn_positive",  # 衍生 boolean 信号, GA 难组合
    "consecutive_up_days", "continuous_dividend",  # 同上
    "ipo_price",                            # 静态占位
    "grossprofit_margin",                   # parser-accept but evaluator doesn't load
    "gp_margin", "equity_yoy", "yoy_equity",
    "assets_yoy", "yoy_asset",
    "pe_static", "ps_static",
})
GA_WINDOWS: list[int] = [5, 10, 15, 20, 30, 40, 60, 80, 120, 250]
GA_BASE_FACTORS: list[str] = sorted(
    (set(PRICE_FIELDS) | set(FUNDAMENTAL_FIELDS) | set(MONEY_FLOW_FIELDS)) - _GA_EXCLUDE
)
GA_UNARY_OPS: list[str] = ["rank", "zscore", "sign", "abs", "log", "sqrt", "tanh", "sigmoid", "negate", "exp", "scale"]
GA_BINARY_OPS: list[str] = ["add", "sub", "mul", "div", "power", "sign_power", "min", "max"]
GA_TS_OPS: list[str] = [
    "ts_mean", "ts_std", "ts_sum", "ts_max", "ts_min", "ts_delta",
    "ts_shift", "ts_rank", "ts_zscore", "decay_linear", "ema",
    "rsi", "sma", "wma", "ts_argmax", "ts_argmin",
    "macd", "ts_av_diff", "quantile", "med", "skew", "kurt", "vari", "autocorr",
]
GA_TS_DUAL_OPS: list[str] = ["ts_corr", "ts_cov", "weighted_ts_corr", "obv"]
GA_CS_OPS: list[str] = ["group_rank", "group_zscore", "pool_rank", "industry_zscore", "indneutralize"]
GA_TECH_OPS: list[str] = ["boll_mid", "boll_upper", "boll_lower"]

# === A 股域默认值 (added by refactor Agent 1) ===
DEFAULT_UNIVERSE_AS: str = "csi500"
DEFAULT_BENCHMARK_AS: str = "hs300"
DEFAULT_N_GROUPS: int = 5
DEFAULT_HOLDING_PERIOD: int = 5
DEFAULT_DELAY: int = 1  # cloud-aligned: factor T close → trade T+1 → return T+1→T+2
DEFAULT_COST_RATE: float = 0.0015
DEFAULT_NEUTRALIZE_INDUSTRY: bool = False
DEFAULT_NEUTRALIZE_CAP: bool = False

# === WQ BRAIN 域默认值 (added by refactor Agent 1) ===
DEFAULT_REGION_WQ: str = "USA"
DEFAULT_UNIVERSE_WQ: str = "TOP3000"
DEFAULT_NEUTRALIZATION_WQ: str = "SUBINDUSTRY"
DEFAULT_DELAY_WQ: int = 1
DEFAULT_DECAY_WQ: int = 0
DEFAULT_TRUNCATION_WQ: float = 0.08
DEFAULT_AUTO_SUBMIT: bool = False
DEFAULT_ACCOUNT_WQ: str = "primary"
