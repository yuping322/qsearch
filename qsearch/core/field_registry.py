"""Field Registry — single source of truth for all field name lists.

Why this module exists
----------------------
QuantGPT had 5+ overlapping field registries that drifted independently:

  1. ``pipeline/context.py:135-145``   (22 fields, GA bootstrap, pre-P1.6 names)
  2. ``engine/evaluator.py:509-529``   (26 fields, MCTS / DiffSearch / OOS)
  3. ``core/operators.py:254-266``     (18 fields, LLM allowlist, with
                                       phantom ``pcf`` / ``hl_range``)
  4. ``services/expression.py:1176``   (10 fields, parser price subset)
  5. ``engine/_expression_tools.py:81`` (~70 fields, FieldGuard allowlist)

Different pipeline stages loaded different widths, and the LLM agent was
being told fields that don't exist in the parquet (verified
2026-06-08 — ``pcf`` / ``hl_range`` are not in any ``data/stocks/*.parquet``).

This module defines one canonical set. All five call-sites import from here.

Convention
----------
- A field name is "canonical" if it appears in :data:`FUNDAMENTAL_FIELDS` or
  one of the tier-1 parquet-column sets.
- :data:`FIELD_ALIAS_MAP` maps any legacy / 10jqka / parquet-renamed name to
  its canonical equivalent. The expression parser applies this before column
  lookup.
- :data:`LLM_AGENT_ALLOW_FIELDS` is **derived** from the canonical sets, not
  hand-curated. Adding ``pcf`` / ``hl_range`` back is impossible by design.

Adding a new field
------------------
Edit one line in :data:`FUNDAMENTAL_FIELDS` (or a tier-1 set). The parser,
LLM prompt, GA bootstrap, and MCTS evaluator all pick it up automatically.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

# ── Tier 1: parquet / price-action columns ──────────────────────────────────
# These are the columns the provider actually loads and the FieldGuard
# expects to see in df.columns.
PRICE_FIELDS: frozenset[str] = frozenset({
    "open", "high", "low", "close", "volume", "amount",
    "vwap", "returns", "adv20",
    "pct_change", "turnover_rate",
    "shares", "float_market_cap",
})
# Note: ``cap`` and ``market_cap`` are in FUNDAMENTAL_FIELDS (P/B ratio
# denominator, derived from price × shares) — not duplicated in PRICE_FIELDS.

# Identifier / grouping columns — not data fields per se but appear in
# expressions (e.g. ``indneutralize(rank(close), industry)``).
META_FIELDS: frozenset[str] = frozenset({
    "trade_date", "stock_code",
    "day", "weekday", "month",
    "industry", "sector", "sub_industry",
})

# Money-flow / margin / north-bound columns.
MONEY_FLOW_FIELDS: frozenset[str] = frozenset({
    "north_net_inflow", "north_avg_inflow_5d",
    "margin_buy_amount", "margin_balance", "margin_sell_amount",
    "big_order_net_pct", "mid_order_net_pct",
})
# Note: margin_detail fields (rzye, rzmre) are in TUSHARE_FIELDS below.

# Limit-up / limit-down daily flags.
LIMIT_FIELDS: frozenset[str] = frozenset({
    "limit_up_flag", "limit_down_flag",
})
# Tushare Pro native fields — fetched via the unified Tushare pipeline
# (qgrid/data/tushare_fetcher.py). These supplement the existing
# Fundamental/Price/MoneyFlow fields with daily market indicators,
# the precomputed factor library (stk_factor_pro), money-flow microstructure,
# and limit-up/down status.
TUSHARE_FIELDS: frozenset[str] = frozenset({
    # Daily basic (pro.daily_basic): market cap, turnover, volume, free float
    "total_mv", "circ_mv",
    "turnover_rate_f",
    "volume_ratio",
    "dy_share",
    "free_share",
    "limit_status",
    # Stk limit (pro.stk_limit): daily limit-up/down price levels
    "up_limit", "down_limit",
    "pct_chg",
    # Money flow (pro.moneyflow): large/small order direction & volume
    "buy_lg_vol", "sell_lg_vol",
    "buy_elg_vol", "sell_elg_vol",
    "net_mf_vol", "net_mf_amount",
    "buy_sm_vol", "sell_sm_vol",
    "buy_md_vol", "sell_md_vol",
    "trade_count",
    # Stk factor pro (pro.stk_factor_pro): representative precomputed factors
    "beta_daily",
    "gross_margin_ttm",
    "holder_number_1q", "holder_number_t_1q",
    "kama_10d", "kama_20d",
    "macd_dif_10d_20d", "macd_dea_10d_20d", "macd_bar_10d_20d",
    "mom_1m", "mom_3m", "mom_6m", "mom_12m",
    "net_profit_ttm",
    "oper_profit_ttm",
    "pcf_ttm",
    "qfa_roe", "qfa_roe_yoy",
    "qfa_net_profit_yoy", "qfa_revenue_yoy",
    "qfa_oper_profit_yoy",
    "roa_ttm",
    "rsi_14d", "rsi_20d",
    "sma_5d", "sma_10d", "sma_20d",
    "std_adj_close_20d", "std_adj_close_60d",
    "turnover_20d", "turnover_60d",
    "volume_20d", "volume_60d",
    "vma_10d", "vma_20d",
    "wad",
    # Fina indicator (pro.fina_indicator): additional financial metrics
    "assets_to_eqt",
    "inv_turn",
    "assets_turn",
    "revenue",
    "net_profit",
    "total_share", "float_share",
    # Factor pro — EMA family
    "ema_5d", "ema_10d", "ema_20d", "ema_60d", "ema_120d",
    # Factor pro — multi-window
    "tr_20d", "tr_60d", "tr_120d",
    "volume_ratio_20d", "volume_ratio_60d",
    "vma_60d", "vma_120d",
    # Alt-D 另类数据 (因子缓存)
    "keyword_total_heat", "keyword_max_heat", "keyword_count",
    "gdhs_change_pct", "gdhs_change", "gdhs_count_current", "gdhs_count_previous",
    "gdhs_avg_market_val", "gdhs_avg_shares",
    "forecast_positive_ratio", "forecast_eps_2025", "forecast_eps_2026",
    "forecast_eps_2027", "forecast_eps_2028",
    "forecast_rating_buy", "forecast_rating_hold", "forecast_report_count",
    "scrd_desire", "scrd_focus", "scrd_inst_pct", "scrd_score",
    "esg_hz_score", "esg_hz_grade", "esg_hz_environment", "esg_hz_social", "esg_hz_governance",
    # ── Alt-Cache: ESG MSCI ────────────────────────────────
    "esg_msci_score", "esg_msci_environment", "esg_msci_governance", "esg_msci_social",
    # ── Alt-Cache: 沪深港通 (HSGT) ──────────────────────────
    "hsgt_hold_pct", "hsgt_hold_shares", "hsgt_hold_value",
    "hsgt_daily_add_amount", "hsgt_daily_add_shares", "hsgt_daily_value_change",
    # ── Alt-Cache: 大宗交易 (BTS) ───────────────────────────
    "bts_amount", "bts_count", "bts_discount", "bts_mcap_ratio", "bts_volume",
    # ── Alt-Cache: 股东增减持 (Stock BTD) ────────────────────
    "stock_btd_amount", "stock_btd_count", "stock_btd_discount",
    "stock_btd_flag", "stock_btd_volume",
    # ── Alt-Cache: SCRD 评级补充 ────────────────────────────
    "scrd_desire_avg_5d", "scrd_desire_avg_chg", "scrd_desire_chg",
    # ── Alt-Cache: 分析师预测补充 ────────────────────────────
    "forecast_rating_neutral", "forecast_rating_reduce", "forecast_rating_sell",
    "goodwill_asset_ratio", "goodwill_change_pct", "goodwill_net_profit_yoy",
    "goodwill_net_profit", "goodwill_prev_year",
    # 板块/事件
    "ths_cxfl_flag", "ths_cxsl_flag", "ths_ljqd_flag", "ths_ljqs_flag",
    "ths_lxsz_flag", "ths_lxxd_flag",
    "zt_flag", "zt_consecutive", "zt_sealing_funds",
    "lhb_appear_flag", "lhb_inst_net",

    # ── Alt-Cache: 涨停/跌停/强势 (zt_pools) ──────────────────────────
    "zt_price", "zt_amount", "zt_circ_mv", "zt_total_mv", "zt_turnover",
    "zt_first_seal_time", "zt_last_seal_time", "zt_bomb_times", "zt_pct_chg",
    "zt_first_seal_time_num",
    "dt_price", "dt_amount", "dt_turnover", "dt_sealing_funds",
    "dt_consecutive", "dt_open_times", "dt_pct_chg", "dt_flag",
    "strong_price", "strong_pct_chg", "strong_turnover", "strong_speed",
    "strong_new_high_flag", "strong_vol_ratio", "strong_flag",

    # ── Alt-Cache: 涨停补充 (zt_ext) ──────────────────────────────────
    "zt_previous_flag", "zt_bombed_flag",

    # ── Alt-Cache: 龙虎榜每日 (lhb_daily) ──────────────────────────────
    "lhb_amount", "lhb_volume", "lhb_deviation",
    "lhb_is_limit_up", "lhb_is_limit_down",
    "lhb_is_high_turnover", "lhb_is_consecutive",
    "lhb_is_amplitude", "lhb_is_delist",

    # ── Alt-Cache: 龙虎榜累计 (lhb_cum) ────────────────────────────────
    "lhb_total_appear", "lhb_total_buy", "lhb_total_sell", "lhb_total_net",
    "lhb_buy_seats", "lhb_sell_seats",
    "lhb_inst_buy", "lhb_inst_sell",
    "lhb_inst_buy_times", "lhb_inst_sell_times",
    "lhb_jg_total_amount",

    # ── Alt-Cache: 龙虎榜统计 (lhb_stats) ──────────────────────────────
    "lhb_stat_appear_times", "lhb_stat_net_buy",
    "lhb_stat_total_buy", "lhb_stat_total_sell", "lhb_stat_total_amount",
    "lhb_stat_inst_buy_times", "lhb_stat_inst_sell_times",
    "lhb_stat_inst_net", "lhb_stat_inst_buy", "lhb_stat_inst_sell",
    "lhb_stat_3m_pct", "lhb_stat_1m_pct", "lhb_stat_6m_pct", "lhb_stat_1y_pct",

    # ── Alt-Cache: 大宗交易 (dzjy) ─────────────────────────────────────
    "dzjy_price", "dzjy_volume", "dzjy_amount", "dzjy_flag",

    # ── Alt-Cache: 个股事件 (events) ───────────────────────────────────
    "event_count", "event_restructuring", "event_pledge", "event_acquisition",

    # ── Alt-Cache: 融资融券汇总 (margin) ───────────────────────────────
    "margin_repay_amount", "short_balance_vol", "short_sell_vol",
    "short_value", "margin_total_balance",

    # ── Tushare: 融资融券明细 (margin_detail) ──────────────────────────
    "rzye", "rzmre",

    # ── Tushare: 业绩预告 (forecast) ───────────────────────────────────
    "forecast_type", "p_change_min", "p_change_max",
    "net_profit_min", "net_profit_max", "last_parent_net",

    # ── Alt-Cache: 限售解禁 (restricted) ───────────────────────────────
    "restricted_shares", "restricted_value", "restricted_circ_pct",
    "restricted_close_before", "restricted_pre_20d_chg",

    # ── Alt-Cache: 股票回购 (repurchase) ───────────────────────────────
    "repurchase_shares", "repurchase_amount",

    # ── Alt-Cache: 创新高 (cxg) ────────────────────────────────────────
    "cxg_all_time_flag", "cxg_year_flag", "cxg_six_month_flag",

    # ── Alt-Cache: 业绩预告 (yjyg) ─────────────────────────────────────
    "yjyg_indicator", "yjyg_pred_value", "yjyg_change_pct",
    "yjyg_type", "yjyg_prior_value", "yjyg_type_code",

    # ── Alt-Cache: 业绩报表 (yjbb) ─────────────────────────────────────
    "yjbb_eps", "yjbb_revenue_yoy", "yjbb_profit", "yjbb_profit_yoy",
    "yjbb_bvps", "yjbb_roe", "yjbb_gross_margin", "yjbb_cfps", "yjbb_revenue",

    # ── Alt-Cache: 业绩快报 (yjkb) ─────────────────────────────────────
    "yjkb_eps", "yjkb_revenue", "yjkb_revenue_yoy", "yjkb_profit",
    "yjkb_profit_yoy", "yjkb_bvps", "yjkb_roe",

    # ── Alt-Cache: IPO 打新 (ipo) ──────────────────────────────────────
    "ipo_first_day_return", "ipo_opening_premium", "ipo_lottery_rate",
    # ── Alt-Cache: 机构调研 ────────────────────────────────
    "jgdy_count",
})



# Derived / 10jqka-style / parquet-renamed fields. These are real columns
# in the loaded DataFrame (the provider adds them either as derived
# calculations in ``_compute_derived_fields`` / ``_derive_fundamental_aliases``
# or as alias views in the deprecation shim at ``data/provider.py:85-95``).
# The evaluator doesn't actively ``load_fundamental_data`` for these — they
# ride along via the price-data and fundamental-alias derivation paths.
# The parser still accepts them (because ``data/fundamentals.ALL_FUNDAMENTAL_NAMES``
# is broader) so user expressions like ``rank(equity_yoy)`` keep parsing.
DERIVED_FIELDS: frozenset[str] = frozenset({
    # Provider-derived (qsearch/data/provider.py:66-145 _derive_fundamental_aliases)
    "eps_ttm",       # = eps × 4 (TTM approximation)
    "pe_ttm",        # = pe (alias)
    "nav",           # = net_profit / roe
    "pb_lf",         # = pb (alias)
    "roic",          # = roe × (1 - debt_to_assets)
    # Long-window ADV (provider.py:1419-1425 _compute_derived_fields)
    "adv60", "adv120",
    # 10jqka-style / parquet-renamed fundamental columns
    "yoy_equity",
    "yoy_asset",
    "gp_margin",
    "pe_static", "ps_static",
})


# ── Tier 2: canonical fundamental fields (the 26 — post-P1.6 2026-06-06) ────
# Source of truth: ``engine/evaluator.py:509-529`` as of 2026-06-08.
# Names are the post-alias canonical form. Old names (``eps_ttm``,
# ``np_margin``, ``ocfps``, ``yoy_ni``, ``yoy_pni``, ``cfo_to_np``) are in
# :data:`FIELD_ALIAS_MAP` and the provider emits them as derived columns
# for backward compat with GA templates / seeds that pre-date P1.6.
FUNDAMENTAL_FIELDS: frozenset[str] = frozenset({
    # 估值 (valuation)
    "pe", "pb", "ps",
    # 盈利能力 (profitability)
    "roe", "roa", "roe_waa",
    "eps", "dt_eps", "bps",
    "netprofit_margin",
    # 规模 (size)
    "market_cap",
    # 派生收益 (dividend)
    "dividend_yield", "dividend_yield_proposal",
    # 增长 (growth)
    "revenue_yoy", "ar_yoy", "eps_growth",
    "eps_turn_positive", "ocf_turn_positive",
    "non_recurring_profit_turn_positive", "continuous_dividend",
    # IPO/事件
    "consecutive_up_days", "ipo_price",
    # 同比 (year-over-year, post-alias canonical)
    "netprofit_yoy", "dt_netprofit_yoy", "ocf_to_profit",
    # 流动性 (liquidity)
    "current_ratio",
    # 资产/权益增长 (from fundamentals parquet)
    "assets_yoy",
    "equity_yoy",
    # 盈利能力/杠杆补充
    "grossprofit_margin",
    "debt_to_assets",
})



# ── Tier 2b: Forensics v2.3 + Real FCF/ROIC + Shareholder Yield + Valuation Margin (PIT) ──
# Strictly Point-in-Time (ann_date < asof_date) fields produced by
# ``qsearch.core.forensics_v23`` and Lixinger Fundamental Forensics v2.3.
FORENSICS_QUALITY_FIELDS: frozenset[str] = frozenset({
    # Forensics v2.3 peer-normalized risk & gate schema
    "fragility_score",
    "peer_adjusted_score",
    "peer_risk_index",
    "peer_delta",
    "forensics_gate_code",
    "forensics_veto_flag",
    "forensics_reduce_flag",
    "forensics_fq_score",
    "forensics_bs_score",
    "forensics_combo_count",
    # Real FCF / ROIC quality & earnings integrity
    "real_roic_ttm",
    "roic_stability_8q",
    "fcf_yield_ttm",
    "fcf_to_ni_ttm",
    "fcf_margin_ttm",
    "sloan_accruals_ttm",
    "roe_stability_8q",
    # Shareholder Yield (cash dividend + 1Y buyback + 5Y streak)
    "shareholder_yield_ttm",
    "buyback_yield_1y",
    "div_streak_5y",
    # Valuation Margin Percentiles (3Y rolling PIT)
    "pe_margin_pct_3y",
    "pb_margin_pct_3y",
    "fcf_margin_pct_3y",
    "val_margin_composite",
})

# ── Tier 2c: Strict PIT Event-Driven Fields (ann_date gated, Direction 2) ──
# Strictly aligned to verified public announcement date (`ann_date` / 实际披露),
# NEVER report period `end_date` or EastMoney's overwritten `最新公告日期`.
# All execution flags enforce T+1 OPEN entry and exclude one-word limit-ups.
PIT_EVENT_FIELDS: frozenset[str] = frozenset({
    # Disclosure causality & timing
    "pit_ann_date_lag_days",
    "pit_days_since_ann",
    "pit_seasonal_window_flag",
    "pit_csi300_ma60_regime",
    # Earnings forecast surprise & upward revision (yjyg)
    "pit_forecast_chg_pct",
    "pit_forecast_pred_val",
    "pit_forecast_revision_delta",
    "pit_forecast_positive_flag",
    # Formal earnings / express PEAD & SUE (yjbb + yjkb + stock_report_disclosure)
    "pit_pead_np_yoy",
    "pit_pead_rev_yoy",
    "pit_pead_sue_eps",
    "pit_pead_mild_gap_flag",
    "pit_pead_vol_confirm_flag",
    # GDHS shareholder concentration drop (gdhs, optimal H=10d)
    "pit_gdhs_chg_pct",
    "pit_gdhs_consec_drop_flag",
    # Execution & composite scoring
    "pit_t1_unbuyable_limit_flag",
    "pit_event_ab_score",
    "pit_event_gdhs_score",
})


# ── Tier 3: alias map (legacy / 10jqka / parquet-renamed → canonical) ──────
# The expression parser applies this map before column lookup. Adding a new
# alias here is the only supported way to keep an old formula working when
# a field is renamed. The provider also adds alias columns so direct
# ``df[old_name]`` access keeps working (see
# ``data/provider.py:85-95`` deprecation shim).
# Convention: each alias maps user-input / 10jqka / parquet-renamed to the
# *evaluator's canonical* name (i.e. the name that appears in
# FUNDAMENTAL_FIELDS and that the parser will look up in the DataFrame).
# The provider emits both names as columns (see ``data/provider.py:85-95``
# deprecation shim) so direct ``df[user_alias]`` access also works.
FIELD_ALIAS_MAP: dict[str, str] = {
    # 估值别名 (pe_ratio / pb_ratio / ps_ratio / pe_ttm → parquet canonical)
    "pe_ratio":          "pe",
    "pb_ratio":          "pb",
    "ps_ratio":          "ps",
    "pe_ttm":            "pe",         # user wrote pe_ttm → evaluator looks up pe
    "roe_avg":           "roe",
    "div_yield":         "dividend_yield",
    # 旧 alias (pre-P1.6 命名, GA 模板还在用)
    "eps_ttm":           "eps",        # post-P1.6: parquet has eps, eps_ttm is derived
    "np_margin":         "netprofit_margin",
    "ocfps":             "ocf_to_profit",
    "cfo_to_np":         "ocf_to_profit",
    "yoy_ni":            "netprofit_yoy",
    "yoy_pni":           "dt_netprofit_yoy",
    "yoy_equity":        "equity_yoy",
    "yoy_asset":         "assets_yoy",
    # 10jqka 风格别名
    "ocf_to_netprofit":  "ocf_to_profit",
    "equity_yoy":        "yoy_equity",   # parquet 同名 (但 user-facing 是 equity_yoy)
    "assets_yoy":        "yoy_asset",
    "grossprofit_margin": "gp_margin",  # 旧 user-facing 名 → parquet 名
    # Forensics v2.3 & 4-Pillar aliases
    "forensics_score":     "peer_adjusted_score",
    "evt_total_sh_yield":  "shareholder_yield_ttm",
    "val_fcf_yield":       "fcf_yield_ttm",
    "evt_div_streak_5y":   "div_streak_5y",
    "qual_roe_stability":  "roe_stability_8q",
    "qual_accruals":       "sloan_accruals_ttm",
    # Direction 2 PIT event aliases
    "pead_sue":           "pit_pead_sue_eps",
    "pead_gap_flag":      "pit_pead_mild_gap_flag",
    "forecast_surprise":  "pit_forecast_chg_pct",
    "gdhs_drop_pct":      "pit_gdhs_chg_pct",
}


# ── Tier 4: derived aggregate ───────────────────────────────────────────────
ALL_FIELDS: frozenset[str] = (
    PRICE_FIELDS
    | META_FIELDS
    | MONEY_FLOW_FIELDS
    | LIMIT_FIELDS
    | FUNDAMENTAL_FIELDS
    | FORENSICS_QUALITY_FIELDS
    | PIT_EVENT_FIELDS
    | TUSHARE_FIELDS
    | DERIVED_FIELDS
)

# Backward-compat alias for ``engine/_expression_tools.ALL_COLUMNS``.
# (kept here so that all references resolve to the same object identity)
ALL_COLUMNS: frozenset[str] = ALL_FIELDS


# ── Tier 5: LLM-facing subset (derived, not hand-curated) ──────────────────
# The LLM agent prompt is constructed from this set (see
# ``core/operators.to_llm_agent_prompt_lists``). Phantom fields that don't
# exist in the parquet (``pcf``, ``hl_range``) are explicitly absent — they
# were removed 2026-06-08 after being identified as a silent-failure source.
LLM_AGENT_ALLOW_FIELDS: frozenset[str] = (
    FUNDAMENTAL_FIELDS
    | FORENSICS_QUALITY_FIELDS
    | PIT_EVENT_FIELDS
    | TUSHARE_FIELDS
    | {
        # Price action — the LLM needs the OHLCV + derived for ts_corr etc.
        "close", "open", "high", "low", "volume",
        "vwap", "returns", "adv20", "pct_change",
        # Industry is a group-by arg, not a signal, but indneutralize
        # templates reference it.
        "industry",
    }
)


# ── Helper functions ───────────────────────────────────────────────────────

def resolve(name: str) -> str:
    """Resolve a field name to its canonical form via :data:`FIELD_ALIAS_MAP`."""
    return FIELD_ALIAS_MAP.get(name, name)


def fields_in_dataframe(df) -> set[str]:
    """Return the subset of :data:`ALL_FIELDS` actually present in df.columns.

    Useful for FieldGuard: ``missing = extract(formula) - fields_in_dataframe(df)``.
    """
    if df is None:
        return set()
    return set(df.columns) & set(ALL_FIELDS)


# Token regex shared with ``pipeline/seed_utils._extract_fields`` to keep the
# two implementations in sync.
_TOKEN_RE = re.compile(r"\b[a-z_][a-z0-9_]*\b")


def extract_fields(formula: str) -> set[str]:
    """Extract referenced field names from a formula string.

    Mirrors ``pipeline/seed_utils._extract_fields`` but kept here so the
    registry is self-contained for tests and ad-hoc validation. Does NOT
    subtract operator names — that's the caller's job, because different
    callers may want different exclusion sets.
    """
    return {t for t in _TOKEN_RE.findall(formula.lower()) if len(t) > 1}


# Names that aren't data fields: ALL_OPS (from operators.py) + non-operator
# reserved keywords + numeric-constant placeholders. We compute this lazily
# to avoid an import-time cycle between this module and operators.py.
_NON_FIELD_TOKENS: frozenset[str] | None = None


def _non_field_tokens() -> frozenset[str]:
    global _NON_FIELD_TOKENS
    if _NON_FIELD_TOKENS is not None:
        return _NON_FIELD_TOKENS
    try:
        from qsearch.core.operators import ALL_OPS
        ops = {op.lower() for op in ALL_OPS}
    except Exception:
        ops = set()
    extras = {
        # logical / constant keywords
        "and", "or", "not", "if", "true", "false",
        # numeric constants
        "e", "pi",
        # parameter placeholders
        "w1", "w2", "w3", "w4", "w5", "w6", "w7", "w8", "w9", "w10",
        "p1", "p2", "p3", "p4", "p5",
        # common aliases that the formula tokenizer may emit but aren't fields
        "normalize", "neg", "ifelse",
        "group", "group_mean", "group_median", "indneutralize_adv",
        "ts_decay_linear", "ts_decay_exp", "ts_mean_diff", "ts_quantile",
        "ts_median", "ts_skewness", "ts_kurtosis", "ts_product",
        "ts_wma", "ts_ema", "ts_sma",
    }
    _NON_FIELD_TOKENS = frozenset(ops | extras)
    return _NON_FIELD_TOKENS


def validate_expression_fields(formula: str, *, extra_fields: object | None = None) -> set[str]:
    """Return the set of fields referenced in *formula* that are not in
    :data:`ALL_FIELDS`, not aliases of fields in :data:`ALL_FIELDS`, and not in
    optional per-run ``extra_fields`` (used for pre-qdata staging overlays).

    Empty set means the formula is fully covered. Non-empty means the
    formula references unknown fields (caller decides whether to reject
    or fall back).

    Subtracted: all operator names (``ALL_OPS``) + reserved keywords +
    parameter placeholders. So a formula like ``rank(close - ts_mean(close, 20))``
    returns an empty set, not ``{"rank", "ts_mean"}``.
    """
    refs = extract_fields(formula)
    non_field = _non_field_tokens()
    refs -= non_field
    known = set(ALL_FIELDS) | set(FIELD_ALIAS_MAP.keys())
    if extra_fields is not None:
        known |= {str(f).strip().lower() for f in extra_fields if str(f).strip()}
    return refs - known


# ── Test helper: real parquet columns ──────────────────────────────────────

_PARQUET_DIR = Path(__file__).resolve().parents[2] / "data" / "stocks"


def parquet_columns(pool: str = "sh.600000") -> set[str]:
    """Read the parquet for *pool* and return its real columns.

    Used by the regression test ``test_llm_allowlist_subset_of_parquet_columns``.
    Falls back to empty set if the parquet is missing (e.g., minimal CI).
    """
    # The user-facing name ``sh.600000`` is the dotted form, but parquet
    # files on disk are stored with the underscore form ``sh_600000``.
    fname = pool.replace(".", "_") + ".parquet"
    path = _PARQUET_DIR / fname
    if not path.exists():
        return set()
    try:
        import pandas as pd
        df = pd.read_parquet(path)
        return set(df.columns)
    except Exception:
        return set()
