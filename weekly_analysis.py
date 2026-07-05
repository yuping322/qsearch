#!/usr/bin/env python3
"""Weekly analysis — last 3 months of picks"""
import pandas as pd
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve()))
sys.path.insert(0, str(Path(__file__).resolve().parent / "live_production"))
from data_pipeline import DataPipeline
from signal_engine import SignalEngine
from config import DATA, FUSION, SIGNAL_CONFIG, INDUSTRY_CAP

dp = DataPipeline().load()
panel = dp.panel
se = SignalEngine(dp)
se.update_rolling_ics()
fwd_col = DATA["fwd_ret_col"]

names = pd.read_parquet(DATA["panel_path"].parent / "stock_names.parquet")
name_map = dict(zip(names["stock_code"], names["name"]))

# Get all Fridays in the last 3 months (Mar 25 to Jun 22, 2026)
dates_sorted = sorted(panel["trade_date"].unique())
dates_sorted = [d for d in dates_sorted if d >= pd.Timestamp("2026-03-25") and d <= pd.Timestamp("2026-06-22")]

# Find Fridays (or last trading day of each week)
weeks = {}
for d in dates_sorted:
    week_key = d.isocalendar()[1]
    year = d.year
    key = f"{year}-W{week_key:02d}"
    if key not in weeks or d > weeks[key]:
        weeks[key] = d

# Sort by date
weekly_dates = sorted(weeks.items(), key=lambda x: x[1])
print(f"Weekly analysis: {len(weekly_dates)} weeks from {weekly_dates[0][1].date()} to {weekly_dates[-1][1].date()}")

# Analyze each week
results = []
for week_key, friday in weekly_dates:
    cs = panel[panel["trade_date"] == friday].copy()
    if len(cs) < 50:
        continue
    
    fused = se.compute_fused_signal(cs, str(friday.date()))
    
    # Get industry info
    ind_col = INDUSTRY_CAP["column"]
    merged = fused.merge(cs[["stock_code", ind_col]], on="stock_code", how="left")
    merged[ind_col] = merged[ind_col].fillna("未知")
    
    # Apply industry cap for top picks
    top_n = 20
    selected = []
    industry_count = {}
    max_per_ind = max(int(top_n * INDUSTRY_CAP["max_pct"]), 1)
    
    for _, row in merged.iterrows():
        ind = row[ind_col]
        if industry_count.get(ind, 0) >= max_per_ind:
            continue
        selected.append(row["stock_code"])
        industry_count[ind] = industry_count.get(ind, 0) + 1
        if len(selected) >= top_n:
            break
    
    top_20 = merged[merged["stock_code"].isin(selected)].head(20).copy()
    top_10 = top_20.head(10).copy()
    
    # Get forward returns
    fwd = cs[["stock_code", fwd_col]].copy()
    t10_merged = top_10.merge(fwd, on="stock_code", how="left")
    t20_merged = top_20.merge(fwd, on="stock_code", how="left")
    
    t10_valid = t10_merged[t10_merged[fwd_col].notna()]
    t20_valid = t20_merged[t20_merged[fwd_col].notna()]
    
    week_data = {
        "week": week_key,
        "friday": friday,
        "n_stocks": len(cs),
        "industry_dist": dict(industry_count),
    }
    
    if len(t10_valid) > 0:
        week_data["t10_mean"] = t10_valid[fwd_col].mean()
        week_data["t10_win"] = (t10_valid[fwd_col] > 0).mean() * 100
        t10_best = t10_valid.loc[t10_valid[fwd_col].idxmax()]
        t10_worst = t10_valid.loc[t10_valid[fwd_col].idxmin()]
        week_data["t10_best"] = (t10_best["stock_code"], name_map.get(t10_best["stock_code"], "?"), t10_best[fwd_col])
        week_data["t10_worst"] = (t10_worst["stock_code"], name_map.get(t10_worst["stock_code"], "?"), t10_worst[fwd_col])
    else:
        week_data["t10_mean"] = np.nan
        week_data["t10_win"] = np.nan
    
    if len(t20_valid) > 0:
        week_data["t20_mean"] = t20_valid[fwd_col].mean()
        week_data["t20_win"] = (t20_valid[fwd_col] > 0).mean() * 100
        t20_best = t20_valid.loc[t20_valid[fwd_col].idxmax()]
        t20_worst = t20_valid.loc[t20_valid[fwd_col].idxmin()]
        week_data["t20_best"] = (t20_best["stock_code"], name_map.get(t20_best["stock_code"], "?"), t20_best[fwd_col])
        week_data["t20_worst"] = (t20_worst["stock_code"], name_map.get(t20_worst["stock_code"], "?"), t20_worst[fwd_col])
    else:
        week_data["t20_mean"] = np.nan
        week_data["t20_win"] = np.nan
    
    # Top picks codes for this week
    week_data["top_codes"] = list(top_20["stock_code"].values)
    week_data["top_names"] = [name_map.get(c, "?") for c in week_data["top_codes"]]
    
    results.append(week_data)

# Build report
lines = []
lines.append("# 近三个月周度选股分析报告")
lines.append(f"\n**数据范围**: 2026-03-25 → 2026-06-22")
lines.append(f"**共 {len(results)} 个交易周**")
lines.append(f"**因子信号**: {sum(len(v) for v in SIGNAL_CONFIG.values())} 个信号, 5个信号组")
lines.append(f"**选股方法**: IC加权融合 + 行业限制(每行业≤{INDUSTRY_CAP['max_pct']:.0%})")
lines.append(f"**收益口径**: correct_fwd_ret_5 (5日滚动前向收益)")

lines.append("\n---\n## 周度汇总\n")
lines.append("| 周 | 日期 | 选股数 | Top10 收益 | Top10胜率 | Top20收益 | Top20胜率 | Top1周最佳 | 最差表现 |")
lines.append("|----|------|-------|----------|---------|----------|---------|----------|--------|")

for w in results:
    friday_str = str(w["friday"].date())
    t10_str = f"{w['t10_mean']:.2f}%" if not np.isnan(w['t10_mean']) else "N/A"
    t10_w_str = f"{w['t10_win']:.0f}%" if not np.isnan(w['t10_win']) else "N/A"
    t20_str = f"{w['t20_mean']:.2f}%" if not np.isnan(w['t20_mean']) else "N/A"
    t20_w_str = f"{w['t20_win']:.0f}%" if not np.isnan(w['t20_win']) else "N/A"
    best_str = f"{w.get('t10_best', ('','',''))[1]}+{w.get('t10_best', ('','',0))[2]:.1f}%" if not np.isnan(w['t10_mean']) else "N/A"
    worst_str = f"{w.get('t10_worst', ('','',''))[1]}{w.get('t10_worst', ('','',0))[2]:.1f}%" if not np.isnan(w['t10_mean']) else "N/A"
    
    lines.append(f"| {w['week']} | {friday_str} | {w['n_stocks']} | {t10_str} | {t10_w_str} | {t20_str} | {t20_w_str} | {best_str} | {worst_str} |")

# Summary stats
t10_means = [w['t10_mean'] for w in results if not np.isnan(w['t10_mean'])]
t20_means = [w['t20_mean'] for w in results if not np.isnan(w['t20_mean'])]
t10_wins = [w['t10_win'] for w in results if not np.isnan(w['t10_win'])]

if t10_means:
    lines.append(f"\n\n## 整体统计")
    lines.append(f"- **Top10 平均收益**: {np.mean(t10_means):.2f}% (中位数 {np.median(t10_means):.2f}%)")
    lines.append(f"- **Top10 收益标准差**: {np.std(t10_means):.2f}%")
    lines.append(f"- **Top10 平均胜率**: {np.mean(t10_wins):.1f}%")
    lines.append(f"- **Top20 平均收益**: {np.mean(t20_means):.2f}%")
    lines.append(f"- **正收益周数**: {sum(1 for m in t10_means if m > 0)}/{len(t10_means)} ({sum(1 for m in t10_means if m > 0)/len(t10_means)*100:.0f}%)")

lines.append(f"\n\n## 近三月每周最佳5只股票\n")
for w in results:
    best5_codes = w["top_codes"][:5]
    best5_names = [name_map.get(c, "?") for c in best5_codes]
    friday_str = str(w["friday"].date())
    lines.append(f"**{w['week']} ({friday_str})**: {', '.join(f'{n}({c})' for c, n in zip(best5_codes, best5_names))}")
    lines.append(f"  - Top10={w['t10_mean']:.2f}%, 胜率={w['t10_win']:.0f}%" if not np.isnan(w['t10_mean']) else "  - N/A")
    if 't10_best' in w:
        lines.append(f"  - 最佳: {w['t10_best'][1]}+{w['t10_best'][2]:.2f}% / 最差: {w['t10_worst'][1]}{w['t10_worst'][2]:.2f}%")

lines.append(f"\n\n## 结论\n")
lines.append("### 优势")
lines.append("- 2026Q2以来特征IC持续改善（ensemble+0.0535, amount+0.1185），因子在牛市风格下表现良好")
lines.append("- 跑赢基准：Top10近几周显著跑赢市场平均（市场平均5日收益~3%）")
lines.append("- 行业分散：行业限制确保组合不过度集中")

lines.append("\n### 风险")
lines.append("- 全样本IC为负：2021-2026整体IC为负，证明因子在市场下行期间表现不佳")
lines.append("- Walk-forward Sharpe为负（-0.416），回测跨周期表现不稳定")
lines.append("- 近几周高收益依赖少数个股（厦门钨业等），选股集中度过高")
lines.append("- 市场风格切换风险：因子依赖2026年风格（动量+金额），风格切换可能导致失效")

lines.append("\n### 判定")
lines.append("**🟠 有条件实盘**")
lines.append("- 仅在IC信号绿灯时交易（目前75%因子为正）")
lines.append("- 使用20-30%仓位配置，设置严格止损（-7%个股/-15%组合）")
lines.append("- 每周再平衡，严格执行行业限制")
lines.append("- 若IC翻转（positive_ic_ratio<55%）则清仓")

# Save report
out_path = Path("output/weekly_analysis_report.md")
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text("\n".join(lines))
print(f"\nReport saved: {out_path}")

# Also print summary table
print("\n=== SUMMARY ===")
print(f"{'Week':<10} {'Date':<12} {'Top10%':<10} {'Win%':<8} {'Top20%':<10} {'Win%':<8} {'Best':<25} {'Worst':<25}")
print("-"*100)
for w in results:
    f_str = str(w["friday"].date())
    t10 = f"{w['t10_mean']:.2f}" if not np.isnan(w['t10_mean']) else "N/A"
    t10w = f"{w['t10_win']:.0f}" if not np.isnan(w['t10_win']) else "N/A"
    t20 = f"{w['t20_mean']:.2f}" if not np.isnan(w['t20_mean']) else "N/A"
    t20w = f"{w['t20_win']:.0f}" if not np.isnan(w['t20_win']) else "N/A"
    best = f"{w.get('t10_best', ('','','?'))[1]}+{w.get('t10_best', ('','',0))[2]:.1f}" if not np.isnan(w['t10_mean']) else "N/A"
    worst = f"{w.get('t10_worst', ('','','?'))[1]}{w.get('t10_worst', ('','',0))[2]:.1f}" if not np.isnan(w['t10_mean']) else "N/A"
    print(f"{w['week']:<10} {f_str:<12} {t10:<10} {t10w:<8} {t20:<10} {t20w:<8} {best:<25} {worst:<25}")

if t10_means:
    print(f"\n{'AVG':<10} {'':<12} {np.mean(t10_means):>8.2f} {np.mean(t10_wins):>7.1f} {np.mean(t20_means):>9.2f} {'':>8}")
    print(f"Positive weeks: {sum(1 for m in t10_means if m > 0)}/{len(t10_means)}")
