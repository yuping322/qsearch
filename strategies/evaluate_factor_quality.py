#!/usr/bin/env python3
"""
因子数据质量全面评估 (简化版, 高效执行)
"""
import sys, os, json, warnings, time
from datetime import datetime
from collections import defaultdict
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd

FACTOR_DATA_DIR = "output/research/factor_data"
OUTPUT_DIR = "output/research/factor_quality"
os.makedirs(OUTPUT_DIR, exist_ok=True)

ts = datetime.now().strftime('%Y-%m-%d %H:%M')
print(f"\n{'='*70}")
print(f"  因子数据质量全面评估  {ts}")
print(f"{'='*70}")

# ── 1. 加载 ──
t0 = time.time()
path = os.path.join(FACTOR_DATA_DIR, "all_stocks_factors_5y.parquet")
df = pd.read_parquet(path)
df["trade_date"] = pd.to_datetime(df["trade_date"])
meta_cols = {"trade_date", "stock_code", "universe"}
factor_cols = [c for c in df.columns if c not in meta_cols]
print(f"\n[1] 数据: {len(df):,} 行, {len(factor_cols)} 因子, {df['stock_code'].nunique():,} 股票, {df['trade_date'].nunique():,} 日")
print(f"    {df['trade_date'].min().date()} ~ {df['trade_date'].max().date()}")
df["year"] = df["trade_date"].dt.year.astype(int)

# ── 2. 覆盖率 ──
t1 = time.time()
cov_rows = []
for col in factor_cols:
    vals = df[col].replace([np.inf, -np.inf], np.nan)
    n_val = vals.notna()
    null_pct = float((~n_val).mean() * 100)
    zero_pct = float((vals == 0).mean() * 100)
    # extreme: ±5σ
    clean = vals.dropna()
    if len(clean) > 100 and clean.std() > 0:
        extreme = ((clean - clean.mean()).abs() > 5 * clean.std()).mean() * 100
    else:
        extreme = 0.0
    cov_rows.append({"factor": col, "null_pct": round(null_pct, 4),
                     "zero_pct": round(zero_pct, 4), "extreme_5sig_pct": round(extreme, 4)})

cov_df = pd.DataFrame(cov_rows)
cov_df.to_csv(os.path.join(OUTPUT_DIR, "quality_coverage.csv"), index=False, float_format="%.4f")
print(f"\n[2] 覆盖率 (耗时 {time.time()-t1:.1f}s)")
print(f"    缺失率 > 10%:  {(cov_df['null_pct']>10).sum()} 因子")
print(f"    零值率 > 50%:  {(cov_df['zero_pct']>50).sum()} 因子")
print(f"    极端值 > 1%:   {(cov_df['extreme_5sig_pct']>1).sum()} 因子")
print(f"    最高缺失因子:")
for _, r in cov_df.nlargest(3, "null_pct").iterrows():
    if r["null_pct"] > 0:
        print(f"      {r['factor']:<24} null={r['null_pct']:.2f}%  zero={r['zero_pct']:.2f}%")

# ── 3. 时序稳定性 ──
t1 = time.time()
yearly = df.groupby("year")[factor_cols].agg(["mean", "std", "skew"])
yearly.to_csv(os.path.join(OUTPUT_DIR, "quality_yearly.csv"), float_format="%.6f")
# detect shifts
shifts = []
years = sorted(df["year"].unique())
for col in factor_cols:
    means = df.groupby("year")[col].mean()
    pooled_std = df[col].std()
    if pooled_std == 0:
        continue
    for i in range(1, len(years)):
        dy = abs(means[years[i]] - means[years[i-1]])
        if dy / pooled_std > 1.0:
            shifts.append({"factor": col, "from": int(years[i-1]), "to": int(years[i]),
                           "delta_sig": round(float(dy / pooled_std), 2)})
print(f"\n[3] 时序稳定性 (耗时 {time.time()-t1:.1f}s)")
print(f"    年度移位 >1σ: {len(shifts)} 例")
if shifts:
    top_shifts = sorted(shifts, key=lambda x: -x['delta_sig'])[:5]
    for s in top_shifts:
        print(f"      {s['factor']:<24} {s['from']}→{s['to']}: {s['delta_sig']:.2f}σ")
    pd.DataFrame(shifts).to_csv(os.path.join(OUTPUT_DIR, "quality_regime_shifts.csv"), index=False)

# ── 4. 截面分布 ──
t1 = time.time()
dates_sorted = sorted(df["trade_date"].unique())
sample_dates = dates_sorted[::20]
cs_records = []
for d in sample_dates:
    day = df[df["trade_date"] == d]
    for col in factor_cols:
        v = day[col].dropna()
        if len(v) > 20:
            cs_records.append({"date": str(d.date()), "factor": col,
                               "mean": v.mean(), "std": v.std(),
                               "skew": v.skew(), "n": len(v)})

if cs_records:
    cs_df = pd.DataFrame(cs_records)
    cs_df.to_csv(os.path.join(OUTPUT_DIR, "quality_cross_sectional.csv"), index=False, float_format="%.6f")
    # Instability check
    unstable = []
    for col in factor_cols:
        col_d = cs_df[cs_df["factor"] == col]
        if len(col_d) >= 5:
            cv = (col_d["std"] / (col_d["mean"].abs() + 1e-10)).mean()
            if cv > 10:
                unstable.append({"factor": col, "avg_cv": round(float(cv), 2)})
    print(f"\n[4] 截面分布 (耗时 {time.time()-t1:.1f}s)")
    print(f"    高CV因子 (>10): {len(unstable)} 个")
    if unstable:
        for u in sorted(unstable, key=lambda x: -x['avg_cv'])[:3]:
            print(f"      {u['factor']:<24} CV={u['avg_cv']:.2f}")

# ── 5. 因子相关性 ──
t1 = time.time()
corr_samp = df.sample(min(300000, len(df)), random_state=42)
corr = corr_samp[factor_cols].corr(method="spearman")
pairs = corr.unstack().reset_index()
pairs.columns = ["f1", "f2", "sp_r"]
pairs = pairs[pairs["f1"] < pairs["f2"]]
pairs["abs_r"] = pairs["sp_r"].abs()
pairs.to_csv(os.path.join(OUTPUT_DIR, "quality_factor_correlations.csv"), index=False, float_format="%.4f")

high = pairs[pairs["abs_r"] > 0.7]
FAMILY_MAP = {"mom_5":"动量","mom_10":"动量","mom_20":"动量","mom_60":"动量","high_pct_52w":"动量",
    "low_vol_20":"低波","low_vol_60":"低波","ac_low_vol":"低波",
    "vwap_ratio":"VWAP","zs_close_20":"技术","bollinger":"技术","bias_ratio":"乖离率",
    "high_low_range":"振幅","close_position":"日内",
    "cov_ret_vol_5":"量价协方差","cov_vr_10":"量价协方差",
    "low_turnover_20":"换手率","turnover_reverse":"换手率",
    "buy_ratio":"资金流","sell_reverse":"资金流","net_inflow_5":"资金流","net_inflow_20":"资金流","neg_buy_lg_vol":"资金流",
    "rzye_delta_5":"两融","rzye_avdiff_10":"两融","rzye_mom_20":"两融",
    "pe_inv":"价值","pb_inv":"价值","ps_inv":"价值","market_cap":"市值","anti_beta":"抗Beta",
    "short_term_reversal":"反转","volume_ratio_5":"量比","amihud_illiq":"非流动性",
    "ac_mom_reversal":"学术","ac_low_vol":"学术","ac_mom_60":"学术","ac_trend":"学术",
    "ac_52w_high":"学术","ac_vol_mom":"学术","ac_industry_mom":"学术","ac_residual_mom":"学术",
    "ac_value_pb":"学术","ac_small_mv":"学术","ac_earnings_mom":"学术","ac_pair_trade":"学术","ac_fscore":"学术"}
high["cross"] = high["f1"].map(FAMILY_MAP) != high["f2"].map(FAMILY_MAP)
cross_high = high[high["cross"]]
print(f"\n[5] 因子相关性 (耗时 {time.time()-t1:.1f}s)")
print(f"    |r|>0.7: {len(high)} 对 (跨族: {len(cross_high)} 对)")
if len(cross_high) > 0:
    for _, r in cross_high.nlargest(3, "abs_r").iterrows():
        print(f"      {r['f1']} ↔ {r['f2']}  r={r['sp_r']:+.4f}")

indep = {}
for c in factor_cols:
    indep[c] = corr[c].drop(c).abs().max()
best = min(indep, key=indep.get)
worst = max(indep, key=indep.get)
print(f"    独立性最好: {best} (max|r|={indep[best]:.4f})")
print(f"    独立性最差: {worst} (max|r|={indep[worst]:.4f})")

# ── 6. Rank IC 验证 (CSI1000) ──
t1 = time.time()
print(f"\n[6] Rank IC 验证 (CSI1000)...")
from qsearch.data.provider import DataProvider
prov = DataProvider()
ref = prov.load_price_data(universe="csi1000", start_date="2021-01-01", end_date="2026-06-18")
ref = ref.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
ref["fwd_ret_5"] = ref.groupby("stock_code")["close"].transform(lambda x: x.shift(-5) / x - 1)
ref["fwd_ret_20"] = ref.groupby("stock_code")["close"].transform(lambda x: x.shift(-20) / x - 1)

merged = ref[["trade_date", "stock_code", "fwd_ret_5", "fwd_ret_20"]].merge(
    df[df["universe"] == "csi1000"], on=["trade_date", "stock_code"], how="inner")
dates = sorted(merged["trade_date"].unique())

ic_recs = []
for col in factor_cols:
    ic5s, ic20s = [], []
    for d in dates:
        day = merged[merged["trade_date"] == d].dropna(subset=[col, "fwd_ret_5"])
        if len(day) < 20:
            continue
        # Rank IC: Spearman correlation of ranked values
        f = day[col].rank(pct=True).values
        r5 = day["fwd_ret_5"].rank(pct=True).values
        r20 = day["fwd_ret_20"].rank(pct=True).values
        ic5s.append(float(np.corrcoef(f, r5)[0, 1]) if len(f) > 2 else 0)
        ic20s.append(float(np.corrcoef(f, r20)[0, 1]) if len(f) > 2 else 0)
    if len(ic5s) < 10:
        continue
    s5 = pd.Series(ic5s)
    s20 = pd.Series(ic20s)
    ir5 = s5.mean() / s5.std() * np.sqrt(252) if s5.std() > 0 else 0
    ir20 = s20.mean() / s20.std() * np.sqrt(252) if s20.std() > 0 else 0
    ic_recs.append({"factor": col, "family": FAMILY_MAP.get(col, ""),
                     "ic5_mean": round(float(s5.mean()), 6), "ic5_sharpe": round(float(ir5), 4),
                     "wr5": round(float((s5 > 0).mean()), 4), "n_obs": len(s5),
                     "ic20_mean": round(float(s20.mean()), 6), "ic20_sharpe": round(float(ir20), 4),
                     "wr20": round(float((s20 > 0).mean()), 4)})

ic_df = pd.DataFrame(ic_recs)
ic_df = ic_df.sort_values("ic5_mean", key=lambda x: x.abs(), ascending=False)
ic_df.to_csv(os.path.join(OUTPUT_DIR, "quality_ic_validation.csv"), index=False, float_format="%.6f")

print(f"    验证 {len(ic_df)} 个因子")
print(f"    fwd=5:  正IC {(ic_df['ic5_mean']>0).sum()} 负IC {(ic_df['ic5_mean']<0).sum()} 强>0.02 {(ic_df['ic5_mean']>0.02).sum()}")
print(f"    avg|IC|_5: {ic_df['ic5_mean'].abs().mean():.4f}")
print(f"    fwd=20:  avg|IC|_20: {ic_df['ic20_mean'].abs().mean():.4f}")
print(f"    Top10 (fwd=5):")
for _, r in ic_df.head(10).iterrows():
    print(f"      {r['factor']:<24} IC5={r['ic5_mean']:+8.6f} WR5={r['wr5']:.1%}  IC20={r['ic20_mean']:+8.6f}")
print(f"    Bottom5 (负IC fwd=5):")
for _, r in ic_df.tail(5).iterrows():
    if r['ic5_mean'] < 0:
        print(f"      {r['factor']:<24} IC5={r['ic5_mean']:+8.6f} WR5={r['wr5']:.1%}")

# ── 综合报告 ──
print(f"\n[生成报告]")
n_good = ((cov_df['null_pct'] < 10) & (cov_df['extreme_5sig_pct'] < 1)).sum()
report = {
    "report": "因子数据质量评估报告", "generated_at": datetime.now().isoformat(),
    "data": {"rows": len(df), "factors": len(factor_cols), "stocks": int(df["stock_code"].nunique()),
             "dates": int(df["trade_date"].nunique()),
             "period": f"{df['trade_date'].min().date()} ~ {df['trade_date'].max().date()}",
             "universes": sorted(df["universe"].unique())},
    "coverage": {"good_factors": int(n_good), "total_factors": len(factor_cols),
                 "high_null": int((cov_df['null_pct']>10).sum()),
                 "high_zero": int((cov_df['zero_pct']>50).sum()),
                 "high_extreme": int((cov_df['extreme_5sig_pct']>1).sum())},
    "stability": {"n_yearly_shifts_gt_1sig": len(shifts)},
    "collinearity": {"n_high_corr_pairs": len(high), "n_cross_family_high": len(cross_high),
                     "most_independent": best, "most_collinear": worst},
    "ic_validation_csi1000": {"n_factors": len(ic_df), "n_pos_ic5": int((ic_df['ic5_mean']>0).sum()),
                              "n_strong_ic5": int((ic_df['ic5_mean']>0.02).sum()),
                              "avg_abs_ic5": round(float(ic_df['ic5_mean'].abs().mean()), 6),
                              "avg_abs_ic20": round(float(ic_df['ic20_mean'].abs().mean()), 6)},
}
with open(os.path.join(OUTPUT_DIR, "quality_report.json"), "w") as f:
    json.dump(report, f, indent=2, ensure_ascii=False, default=str)

print(f"  ✅ 报告保存到 {OUTPUT_DIR}/")
print(f"  ⏱ 总耗时: {time.time()-t0:.0f}s")
print(f"{'='*70}")
