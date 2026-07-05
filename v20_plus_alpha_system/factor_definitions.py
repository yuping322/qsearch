"""
V20+ Alpha System — Clean Factor Set (15 factors, validated positive-IC)

All factor ideas from the user's original 6-direction plan, covering:
1. D1: 跨算子组合 — decay_linear + ts_corr + indneutralize (1 factor — only positive-IC variant)
2. D2: 尾部风险 — skew/kurt 偏度/峰度 (3 factors — negative skew only)
3. D3: 换手率结构 — turnover_rate 多周期差分 (3 factors — decay-based only)
4. D4: 估值动量 — pe/pb 变化率 (2 factors — PE decline variants)
5. D5: 截面时序交叉 — group_rank/group_zscore (3 factors)
6. D6: 时序动量截面化 — ts_argmax/ts_argmin (2 factors — argmin + spread)

Total: 15 factors — strictly positive-IC validated over 163-week backtest.
Persistently negative-IC factors removed per statistical audit (d3_std_tr_10 IC=-0.039,
d1_decay_corr_close IC=-0.028, d2_skew_ret_60 IC=-0.021, etc.)
"""
from typing import List, Tuple
FactorDef = Tuple[str, str, str, str, str]

FACTORS: List[FactorDef] = [
    # ──── D1: 跨算子组合 (decay_linear + ts_corr + indneutralize) ────
    ("d1_ind_neg_decay_corr_close_amt_20_5",
     "indneutralize(rank(negate(decay_linear(ts_corr(close, amount, 20), 5))), industry)",
     "d1", "价量负相关性衰减(行业中性)", ""),

    # ──── D2: 尾部风险 / skew-kurt 方向 ────
    ("d2_neg_skew_ret_60",
     "rank(negate(ts_skew(returns, 60)))",
     "d2", "负偏度溢价(60日)", ""),
    ("d2_ind_neg_skew_ret_40",
     "indneutralize(rank(negate(ts_skew(returns, 40))), industry)",
     "d2", "负偏度溢价(40日,行业中性)", ""),
    ("d2_ind_neg_skew_ret_60",
     "indneutralize(rank(negate(ts_skew(returns, 60))), industry)",
     "d2", "负偏度溢价(60日,行业中性)", ""),

    # ──── D3: 换手率结构 (turnover_rate 多周期差分) ────
    ("d3_neg_decay_tr_10",
     "rank(negate(ts_decay_linear(turnover_rate_f, 10)))",
     "d3", "换手率负衰减(10日)", ""),
    ("d3_ind_neg_decay_tr_10",
     "indneutralize(rank(negate(ts_decay_linear(turnover_rate_f, 10))), industry)",
     "d3", "换手率负衰减(行业中性)", ""),
    ("d3_neg_corr_ret_delta_tr_5_10",
     "rank(negate(ts_corr(returns, ts_delta(turnover_rate_f, 5), 10)))",
     "d3", "收益-换手率变化负相关(5/10)", ""),

    # ──── D4: 估值动量 (pe/pb 变化率) ────
    ("d4_neg_delta_pe_60",
     "rank(negate(ts_delta(pe_ttm, 60)))",
     "d4", "PE下降(60日)", ""),
    ("d4_ind_neg_delta_pe_60",
     "indneutralize(rank(negate(ts_delta(pe_ttm, 60))), industry)",
     "d4", "PE下降(60日,行业中性)", ""),

    # ──── D5: 截面时序交叉 (group_rank/group_zscore) ────
    ("d5_group_std_ret_20",
     "negate(group_rank(ts_std(returns, 20), industry))",
     "d5", "行业内波动率排名(20日)", ""),
    ("d5_group_zscore_delta_amt_10",
     "negate(group_zscore(ts_delta(amount, 10), industry))",
     "d5", "行业内成交额变化(10日)", ""),
    ("d5_group_corr_close_amt_20",
     "negate(group_rank(ts_corr(close, amount, 20), industry))",
     "d5", "行业内价量相关性排名(20日)", ""),

    # ──── D6: 时序动量截面化 (ts_argmax/ts_argmin) ────
    ("d6_argmin_close_60",
     "rank(ts_argmin(close, 60))",
     "d6", "最近创新低(60日)", ""),
    ("d6_argmax_delta_close_20_10",
     "rank(ts_argmax(ts_delta(close, 20), 10))",
     "d6", "近期涨幅最大位置(20/10日)", ""),
    ("d6_argmax_ret_sub_amin_ret_40",
     "rank(ts_argmax(returns, 40) - ts_argmin(returns, 40))",
     "d6", "收益位置差(40日)", ""),
]


def get_factors_by_direction(direction: str) -> List[FactorDef]:
    return [f for f in FACTORS if f[2] == direction]


def get_factor_names() -> List[str]:
    return [f[0] for f in FACTORS]


def get_factor_count() -> int:
    return len(FACTORS)


def get_factor_summary():
    import pandas as pd
    rows = []
    for name, expr, direction, desc, ref in FACTORS:
        rows.append({"name": name, "expression": expr, "direction": direction,
                     "description": desc, "reference": ref})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = get_factor_summary()
    print(f"Total factors: {len(df)} (positive-IC validated, 6 directions)")
    print()
    for _, r in df.iterrows():
        print(f"  {r['name']:40s} {r['direction']:4s} {r['description']}")
