"""
V20+ Factor Definitions — 54 Factors across 6 Research Directions

Each factor is a tuple of (name, expression, direction, description, source_reference).
The expression is parsed by the qsearch expression parser to produce a callable.

Reference: see README.md for the academic & empirical motivation behind each direction.
"""

import pandas as pd
import numpy as np
from typing import List, Tuple

FactorDef = Tuple[str, str, str, str, str]

# ─── Factor List — 54 factors, 6 directions ───
FACTORS: List[FactorDef] = [
    # ═══════════════════════════════════════════════════════════
    # D1: 跨算子组合 — decay_linear + ts_corr + indneutralize
    #   "价量相关性衰减": 用decay_linear给近期更高权重
    #   Reference: WorldQuant 101 Alpha #13, #37, #51
    # ═══════════════════════════════════════════════════════════
    ("d1_decay_corr_cv_20_5",         "rank(decay_linear(ts_corr(close, volume, 20), 5))",                 "d1",
     "价量相关性衰减", "WQ Alpha #37 variant"),
    ("d1_decay_corr_ra_10_10",        "rank(decay_linear(ts_corr(returns, amount, 10), 10))",              "d1",
     "收益-金额相关性衰减", "WQ Alpha #13 variant"),
    ("d1_decay_corr_std_amt_10_5",    "rank(decay_linear(ts_corr(ts_std(returns, 20), amount, 10), 5))",  "d1",
     "波动-金额相关性衰减", "WQ Alpha #51 variant"),
    ("d1_decay_corr_ca_20_5",         "rank(decay_linear(ts_corr(close, amount, 20), 5))",                 "d1",
     "价额相关性衰减", "WQ Alpha #37 variant"),
    ("d1_decay_corr_rv_10_10",        "rank(decay_linear(ts_corr(returns, volume, 10), 10))",              "d1",
     "收益-量相关性衰减", "WQ Alpha #13 variant"),
    ("d1_decay_corr_av_10_5",         "rank(decay_linear(ts_corr(amount, volume, 10), 5))",                "d1",
     "金额-量相关性衰减", "WQ Alpha #51 variant"),
    ("d1_decay_corr_std_rv_5_5",      "rank(decay_linear(ts_corr(ts_std(returns, 5), volume, 10), 5))",   "d1",
     "短期波动-量相关性衰减", "WQ Alpha #51 variant"),
    ("d1_decay_corr_ret_vw_10_5",     "rank(decay_linear(ts_corr(returns, vwap, 10), 5))",                 "d1",
     "收益-VWAP相关性衰减", "WQ Alpha #13 variant"),
    ("d1_decay_corr_rt_10_5",         "rank(decay_linear(ts_corr(returns, turnover_rate_f, 10), 5))",      "d1",
     "收益-换手率相关性衰减", "WQ Alpha #13 variant"),
    ("d1_decay_corr_ct_20_5",         "rank(decay_linear(ts_corr(close, turnover_rate_f, 20), 5))",        "d1",
     "价-换手率相关性衰减", "WQ Alpha #37 variant"),

    # ═══════════════════════════════════════════════════════════
    # D2: 尾部风险 / skew-kurt
    #   "偏度偏好": 负偏度股票有风险溢价
    #   Reference: Harvey & Siddique (2000), Amaya et al. (2015)
    # ═══════════════════════════════════════════════════════════
    ("d2_neg_skew_ret_60",            "rank(negate(ts_skew(returns, 60)))",          "d2",
     "负偏度溢价(60日收益率)", "Harvey & Siddique 2000"),
    ("d2_kurt_ret_20",                "rank(ts_kurt(returns, 20))",                  "d2",
     "高峰度溢价(20日收益率)", "Amaya et al. 2015"),
    ("d2_skew_vol_20",                "rank(ts_skew(volume, 20))",                   "d2",
     "成交量偏度", "成交量分布形态"),
    ("d2_neg_skew_ret_40",            "rank(negate(ts_skew(returns, 40)))",          "d2",
     "负偏度溢价(40日)", "Harvey & Siddique 2000"),
    ("d2_neg_kurt_ret_60",            "rank(negate(ts_kurt(returns, 60)))",          "d2",
     "负峰度溢价(60日)", "峰度越低越好"),
    ("d2_skew_tr_20",                 "rank(ts_skew(turnover_rate_f, 20))",          "d2",
     "换手率偏度", "换手率分布形态"),
    ("d2_kurt_tr_20",                 "rank(ts_kurt(turnover_rate_f, 20))",          "d2",
     "换手率峰度", "换手率分布形态"),
    ("d2_neg_skew_tr_20",             "rank(negate(ts_skew(turnover_rate_f, 20)))",  "d2",
     "负换手率偏度", "换手率偏度溢价"),

    # ═══════════════════════════════════════════════════════════
    # D3: 换手率结构 — turnover_rate 多维度
    #   "换手率比成交额更干净": 去掉了股本变化影响
    # ═══════════════════════════════════════════════════════════
    ("d3_delta_amt_20",               "rank(ts_delta(amount, 20))",                             "d3",
     "成交额短期变化(20日)", "成交额变化方向"),
    ("d3_neg_corr_ret_damt5_10",      "rank(negate(ts_corr(returns, ts_delta(amount, 5), 10)))","d3",
     "收益-成交额变化负相关", "缩量上涨好"),
    ("d3_std_amt_10",                 "rank(ts_std(amount, 10))",                               "d3",
     "成交额波动性", "成交额稳定性(低波好)"),
    ("d3_neg_decay_amt_10",           "rank(negate(ts_decay_linear(amount, 10)))",               "d3",
     "成交额负衰减", "成交额近期下降"),
    ("d3_delta_tr_20",                "rank(ts_delta(turnover_rate_f, 20))",                    "d3",
     "换手率短期变化(20日)", "换手率变化方向"),
    ("d3_delta_tr_5",                 "rank(ts_delta(turnover_rate_f, 5))",                     "d3",
     "换手率短期变化(5日)", "换手率短期变化"),
    ("d3_neg_corr_ret_dtr5_10",       "rank(negate(ts_corr(returns, ts_delta(turnover_rate_f, 5), 10)))","d3",
     "收益-换手率变化负相关", "缩量上涨好"),
    ("d3_std_tr_10",                  "rank(ts_std(turnover_rate_f, 10))",                      "d3",
     "换手率稳定性", "换手率低波"),
    ("d3_neg_decay_tr_10",            "rank(negate(ts_decay_linear(turnover_rate_f, 10)))",      "d3",
     "换手率负衰减(10日)", "换手率近期下降"),
    ("d3_neg_decay_tr_20",            "rank(negate(ts_decay_linear(turnover_rate_f, 20)))",      "d3",
     "换手率负衰减(20日)", "换手率中期下降"),
    ("d3_zscore_tr_20",               "rank(ts_zscore(turnover_rate_f, 20))",                   "d3",
     "换手率Z-Score", "换手率在自身时序中的相对位置"),

    # ═══════════════════════════════════════════════════════════
    # D4: 估值动量 — PE/PB变化率而非绝对值
    #   "估值变化比估值水平更具预测性"
    # ═══════════════════════════════════════════════════════════
    ("d4_neg_delta_close_60",         "rank(negate(ts_delta(close, 60)))",                       "d4",
     "价格下降(60日)", "价格动量反转"),
    ("d4_corr_d_close_d_ret_20_10",   "rank(ts_corr(ts_delta(close, 20), ts_delta(returns, 20), 10))","d4",
     "价变-收益变相关性", "价格变化与收益率变化的背离"),
    ("d4_delta_close_20_r_mean_60",   "rank(ts_delta(close, 20) / ts_mean(close, 60))",         "d4",
     "价格标准化变化率", "消除绝对价格影响"),
    ("d4_mean_ret_20",                "rank(ts_mean(returns, 20))",                              "d4",
     "20日均收益", "价格动量基础"),
    ("d4_corr_close_amt_20",          "rank(ts_corr(close, amount, 20))",                        "d4",
     "价额相关性", "经典价量关系"),
    ("d4_neg_delta_pe_60",            "rank(negate(ts_delta(pe_ttm, 60)))",                      "d4",
     "PE下降(60日)", "盈利改善信号"),
    ("d4_delta_pe_20_r_mean_60",      "rank(ts_delta(pe_ttm, 20) / ts_mean(pe_ttm, 60))",        "d4",
     "PE标准化变化率", "消除个股PE水平差异"),
    ("d4_neg_delta_pb_20",            "rank(negate(ts_delta(pb, 20)))",                          "d4",
     "PB下降(20日)", "估值压缩反转"),
    ("d4_delta_pe_20_corr_ret_10",    "rank(ts_corr(ts_delta(pe_ttm, 20), returns, 10))",        "d4",
     "PE变化-收益背离", "盈利改善但股价未反映"),

    # ═══════════════════════════════════════════════════════════
    # D5: 截面时序交叉 — group_rank / group_zscore
    #   "行业内排名天然做半行业中性化"
    # ═══════════════════════════════════════════════════════════
    ("d5_grp_rank_std_ret_20",        "group_rank(ts_std(returns, 20), industry)",               "d5",
     "行业内波动率排名", "行业中性化波动率"),
    ("d5_zscore_d_amt_10",            "zscore(ts_delta(amount, 10))",                            "d5",
     "成交额变化ZScore", "截面标准化成交额变化"),
    ("d5_grp_rank_corr_ca_20",        "group_rank(ts_corr(close, amount, 20), industry)",        "d5",
     "行业内价额相关性排名", "行业中性化价量关系"),
    ("d5_zscore_d_tr_10",             "zscore(ts_delta(turnover_rate_f, 10))",                   "d5",
     "换手率变化ZScore", "截面标准化换手率变化"),
    ("d5_grp_rank_std_tr_20",         "group_rank(ts_std(turnover_rate_f, 20), industry)",       "d5",
     "行业内换手率波动排名", "行业中性化换手率"),

    # ═══════════════════════════════════════════════════════════
    # D6: 时序动量截面化 — ts_argmax / ts_argmin
    #   "新高/新低有持续的截面预测能力"
    #   Reference: George & Hwang (2004) — 52-week high effect
    # ═══════════════════════════════════════════════════════════
    ("d6_argmax_close_60",            "rank(ts_argmax(close, 60))",                              "d6",
     "最近创新高(60日)", "George & Hwang 52-week high"),
    ("d6_argmin_close_60",            "rank(ts_argmin(close, 60))",                              "d6",
     "最近创新低(60日)", "创新低反转"),
    ("d6_argmax_d_close_20_10",       "rank(ts_argmax(ts_delta(close, 20), 10))",                "d6",
     "近期涨幅最大位置", "短期动量位置"),
    ("d6_argmax_v_sub_argmin_v_20",   "rank(ts_argmax(volume, 20) - ts_argmin(volume, 20))",     "d6",
     "成交量位置差", "成交量位置"),
    ("d6_argmax_ret_60",              "rank(ts_argmax(returns, 60))",                            "d6",
     "收益创新高", "收益新高"),
    ("d6_argmin_ret_60",              "rank(ts_argmin(returns, 60))",                            "d6",
     "收益创新低", "收益新低反转"),
    ("d6_argmax_d_amt_20_10",         "rank(ts_argmax(ts_delta(amount, 20), 10))",               "d6",
     "成交额最大涨幅位置", "成交额突变"),
    ("d6_argmax_close_120",           "rank(ts_argmax(close, 120))",                             "d6",
     "最近创新高(120日)", "半年新高"),
    ("d6_argmin_vol_60",              "rank(ts_argmin(volume, 60))",                             "d6",
     "最近成交量新低", "成交量萎缩"),
    ("d6_argmax_ret_sub_amin_ret_40", "rank(ts_argmax(returns, 40) - ts_argmin(returns, 40))",  "d6",
     "收益位置差", "收益波动位置"),
    ("d6_argmax_tr_20",               "rank(ts_argmax(turnover_rate_f, 20))",                    "d6",
     "换手率新高", "换手率位置"),
    ("d6_argmin_tr_20",               "rank(ts_argmin(turnover_rate_f, 20))",                    "d6",
     "换手率新低", "换手率低点"),
]


def get_factors_by_direction(direction: str) -> List[FactorDef]:
    """Filter factors by direction prefix."""
    return [f for f in FACTORS if f[2] == direction]


def get_factor_names() -> List[str]:
    """Return list of factor names."""
    return [f[0] for f in FACTORS]


def get_factor_summary() -> pd.DataFrame:
    """Return a DataFrame summarizing all factors."""
    rows = []
    for name, expr, direction, desc, ref in FACTORS:
        rows.append({
            "name": name, "expression": expr, "direction": direction,
            "description": desc, "reference": ref
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = get_factor_summary()
    print(f"Total factors: {len(df)}")
    for d in ["d1", "d2", "d3", "d4", "d5", "d6"]:
        n = len(df[df["direction"] == d])
        print(f"  {d}: {n} factors")
