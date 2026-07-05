#!/usr/bin/env python3
"""
A+信号因子最新选股 (2026-06-22)
=============================
使用CSI500 5因子IC加权策略 + all9 composite_eq 交叉验证
输出: 10-20只最确信的股票
"""
import sys, os, json, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pandas as pd

BASE = "/Users/yuping/Downloads/git/qsearch"
FACTOR_DIR = f"{BASE}/output/research/factor_data"

# A+ 信号因子定义 (CSI500 IC加权)
PRERANKED = {"pe_inv","pb_inv","ps_inv","ac_value_pb","ac_fscore",
             "turnover_reverse","sell_reverse","neg_buy_lg_vol","market_cap"}
A_FACTORS = [
    ("net_inflow_20", 0.330, "资金流"),
    ("pe_inv", 0.184, "价值"),
    ("high_pct_52w", 0.180, "动量"),
    ("ac_52w_high", 0.167, "学术"),
    ("cov_vr_10", 0.140, "量价协方差"),
]

# 1. 加载数据
print("加载数据...")
fdf = pd.read_parquet(f"{FACTOR_DIR}/all_stocks_factors_5y.parquet")
fdf["trade_date"] = pd.to_datetime(fdf["trade_date"])

# 2. CSI500 最新日
csi = fdf[fdf["universe"] == "csi500"].copy()
latest_date = csi["trade_date"].max()
print(f"CSI500: 最新交易日 = {latest_date.date()}")

last = csi[csi["trade_date"] == latest_date].copy()
n_stocks = len(last)
print(f"当日股票数: {n_stocks}")

# 3. 计算 A+ 复合信号
combo_aplus = pd.Series(0.0, index=last.index)
for fn, w, fam in A_FACTORS:
    if fn not in last.columns:
        print(f"  ⚠ 缺失因子: {fn}")
        continue
    v = last[fn].fillna(last[fn].median() if last[fn].notna().sum() > 0 else 0.5)
    sig = v if fn in PRERANKED else v.rank(pct=True, method="average")
    combo_aplus += sig * w
    print(f"  {fn:20s} (权重{w:.1%}) ✓")

# 4. 加载 all9 composite_eq 做交叉验证
try:
    all9 = pd.read_parquet(f"{FACTOR_DIR}/csi500_all9_factors_5y.parquet")
    all9["trade_date"] = pd.to_datetime(all9["trade_date"])
    last9 = all9[all9["trade_date"] == latest_date].copy()
    eq_map = dict(zip(last9["stock_code"], last9["composite_eq"]))
    core_map = dict(zip(last9["stock_code"], last9["composite_core"]))
    print(f"\n  all9 composite_eq: {len(last9)} stocks")
except:
    eq_map = {}
    core_map = {}
    print("  ⚠ 无法加载all9数据")

# 5. 计算综合评分
n_sel = max(1, int(n_stocks * 0.10))  # top 10%
top_idx = combo_aplus.nlargest(n_sel).index
top = last.loc[top_idx].copy()
top["aplus_score"] = combo_aplus.loc[top_idx].values
top["eq_score"] = top["stock_code"].map(eq_map).fillna(0.5)
top["core_score"] = top["stock_code"].map(core_map).fillna(0.5)
# 综合 = 70% A+信号 + 30% eq
top["combined"] = top["aplus_score"] * 0.7 + top["eq_score"] * 0.3

# 因子值(取关键因子用于展示)
for fn, w, fam in A_FACTORS:
    if fn in last.columns:
        top[fn] = top[fn].values

# 6. 选股排序 (按综合评分)
top_sorted = top.sort_values("combined", ascending=False).reset_index(drop=True)
top_sorted["rank"] = range(1, len(top_sorted) + 1)

# 7. 交叉验证一致度
# 计算A+信号排名与eq得分的排名相关性
a_rank = top_sorted["aplus_score"].rank()
eq_rank = top_sorted["eq_score"].rank()
rank_corr = a_rank.corr(eq_rank)

# 标记高置信度 (A+和eq都进入前50%的)
top_half = len(top_sorted) // 2
top_sorted["conviction"] = "中"
mask_high = (top_sorted["aplus_score"].rank(ascending=False) <= top_half) & \
            (top_sorted["eq_score"].rank(ascending=False) <= top_half)
top_sorted.loc[mask_high, "conviction"] = "高"

# 8. 输出结果
print(f"\n{'='*90}")
print(f"  A+信号因子 最新选股报告 ({latest_date.date()})")
print(f"  CSI500 | 选股 {n_sel}只 | A+权重70% + Eq权重30%")
print(f"  A+ vs Eq 排名相关性: {rank_corr:.3f}")
print(f"{'='*90}")
print()

# Top 20
n_show = min(20, len(top_sorted))
print(f"{'排名':<4} {'代码':<12} {'综合分':<8} {'A+分':<8} {'Eq分':<8} {'确信度':<6}", end="")
for fn, w, fam in A_FACTORS[:3]:
    print(f" {fn[:14]:<14}", end="")
print()
print("-" * 120)

for i in range(n_show):
    row = top_sorted.iloc[i]
    tag = "★" if row["conviction"] == "高" else " "
    print(f"{tag}{row['rank']:<3} {row['stock_code']:<12} {row['combined']:<8.4f} {row['aplus_score']:<8.4f} {row['eq_score']:<8.4f} {row['conviction']:<6}", end="")
    for fn, w, fam in A_FACTORS[:3]:
        if fn in row:
            if abs(row[fn]) > 1000:
                print(f" {row[fn]:>14.1f}", end="")
            else:
                print(f" {row[fn]:>14.4f}", end="")
    print()

print(f"\n{'─'*60}")
print(f"深信度选股 (A+ 和 Eq 都进入前50%):")
high_mask = top_sorted["conviction"] == "高"
high_list = top_sorted[high_mask]
for _, row in high_list.iterrows():
    eq_str = f"eq={row['eq_score']:.4f}" if row['eq_score'] > 0 else ""
    print(f"  ★ {row['stock_code']:12s} | 综合={row['combined']:.4f} | A+={row['aplus_score']:.4f} | {eq_str}")

print(f"\n{'─'*60}")
print(f"前10只选股特征分析:")
for i in range(min(10, n_show)):
    row = top_sorted.iloc[i]
    factors_detail = ", ".join([f"{fn}={row[fn]:.4f}" for fn, w, fam in A_FACTORS[:4] if fn in row])
    print(f"  {row['rank']:2d}. {row['stock_code']:12s} (score={row['combined']:.3f}) | {factors_detail}")

# 9. 因子特征对比
print(f"\n{'─'*60}")
print("选入 vs 剔除 因子特征:")
sel_last = top_sorted.head(n_sel)
rej_last = top_sorted.tail(len(top_sorted) - n_sel)
for fn, w, fam in A_FACTORS:
    if fn not in last.columns: continue
    v = last[fn]
    if fn in PRERANKED:
        s_mean = sel_last[fn].mean() if fn in sel_last.columns else 0
        r_mean = rej_last[fn].mean() if fn in rej_last.columns else 0
    else:
        s_mean = sel_last[fn].rank(pct=True).mean() if fn in sel_last.columns else 0
        r_mean = rej_last[fn].rank(pct=True).mean() if fn in rej_last.columns else 0
    diff = s_mean - r_mean
    print(f"  {fn:<24}: 选入={s_mean:.4f}  剔除={r_mean:.4f}  差={diff:+7.4f}")

# 10. 行业分布(如果有板块信息)
print(f"\n{'─'*60}")
print(f"前20选股完整名单:")
for i in range(n_show):
    row = top_sorted.iloc[i]
    mark = "★" if row["conviction"] == "高" else " "
    print(f"  {mark}{row['rank']:2d}. {row['stock_code']:12s} (综合={row['combined']:.3f})")

print(f"\n{'='*90}")
print("  注意: 因子数据截止于2026-06-18, 未包含6/19-6/22的数据")
print("  如需6/22日选股, 请先运行generate_factor_data.py更新因子数据")
print(f"{'='*90}")
