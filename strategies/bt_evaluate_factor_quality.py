#!/usr/bin/env python3
"""bt_evaluate_factor_quality.py — 因子数据质量综合评估

对跨9分支因子数据进行多维度质量评估:
 1. 覆盖度: 因子缺失率时间序列
 2. 分布质量: 截面统计 + 时序稳定性
 3. IC分析: Rank IC (1d/5d/10d/20d), ICIR, t-stat
 4. IC衰减: 不同持有期IC对比
 5. 因子收益: 多空分位数收益
 6. 相关性: 因子间截面相关
 7. 稳定性: 滚动IC分析
 8. 综合评分: 多维度汇总打分
"""

import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pandas as pd
from scipy import stats

FACTOR_DIR = os.path.join(os.path.dirname(__file__), "..", "output", "research", "factors")
OUTPUT_DIR = FACTOR_DIR  # 写入同一目录

RANK_COLS = [
   "r_F15_raw", "r_F7_raw", "r_F3_raw",
   "r_F10_anti_beta", "r_pe_inv", "r_F12_mf_buy_ratio",
   "r_ZH_low_to_low_vol", "r_CA_basis_signal", "r_L1_lowvol_macd_obv",
]
FACTOR_NAMES = {
   "r_F15_raw": "F15_mf_vol_ratio(资金流强度)",
   "r_F7_raw": "F7_high_pct_52w(52周新高)",
   "r_F3_raw": "F3_vol_20(低波动)",
   "r_F10_anti_beta": "F10_anti_beta(反Beta)",
   "r_pe_inv": "pe_inv(低PE)",
   "r_F12_mf_buy_ratio": "F12_mf_buy_ratio(大单买入比)",
   "r_ZH_low_to_low_vol": "ZH_low_to_low_vol(低换手低波)",
   "r_CA_basis_signal": "CA_basis_signal(基差恐慌)",
   "r_L1_lowvol_macd_obv": "L1_lowvol_macd_obv(复合治理)",
}

SIG_COLS = ["sig_ew_equal", "sig_ic2_strong", "sig_ic3_extreme",
           "sig_top4_ic2", "sig_f7_50pct", "sig_f7_ma200", "sig_ic2_ma200"]
SIG_NAMES = {
   "sig_ew_equal": "9因子等权",
   "sig_ic2_strong": "IC^2加权(Sharpe>0.3)",
   "sig_ic3_extreme": "IC^3极端加权",
   "sig_top4_ic2": "Top4 IC^2加权",
   "sig_f7_50pct": "F7 50%+F15 25%+F12 15%+CA 10%",
   "sig_f7_ma200": "F7 50%+MA200",
   "sig_ic2_ma200": "IC^2+MA200",
}
ALL_FACTOR_COLS = RANK_COLS + SIG_COLS


# ══════════════════════════════════════════════
#  1. 覆盖度分析
# ══════════════════════════════════════════════

def analyze_coverage(panel, group_by="month"):
   print("\n" + "=" * 80)
   print("  1. 因子覆盖度分析")
   print("=" * 80)
   total_days = panel["trade_date"].nunique()
   total_stocks = panel["stock_code"].nunique()
   print(f"  总天数: {total_days}, 总股票数: {total_stocks}, 总行数: {len(panel):,}")
   print()

   if group_by == "month":
       panel["_period"] = panel["trade_date"].dt.to_period("M").astype(str)
   else:
       panel["_period"] = panel["trade_date"].astype(str)

   results = {}
   for c in ALL_FACTOR_COLS:
       if c not in panel.columns:
           continue
       total_valid = panel[c].notna().sum()
       total = len(panel)
       overall = total_valid / total * 100
       # Per-period coverage
       period_cov = panel.groupby("_period")[c].apply(
           lambda x: x.notna().mean() * 100
       )
       min_cov = period_cov.min()
       results[c] = {"overall_pct": f"{overall:.1f}%",
                     "min_monthly_pct": f"{min_cov:.1f}%",
                     "mean_monthly_pct": f"{period_cov.mean():.1f}%",
                     "low_coverage_months": int((period_cov < 80).sum())}

   cov_df = pd.DataFrame(results).T
   print(cov_df.to_string())
   return cov_df


# ══════════════════════════════════════════════
#  2. 分布质量
# ══════════════════════════════════════════════

def analyze_distribution(panel):
   print("\n" + "=" * 80)
   print("  2. 因子分布质量")
   print("=" * 80)
   rows = []
   for c in RANK_COLS:
       s = panel[c].dropna()
       sk = stats.skew(s)
       ku = stats.kurtosis(s, fisher=True)
       # Normality test (use large sample approximation)
       ks_stat, ks_p = stats.kstest(s.sample(min(5000, len(s))), "uniform")
       dh_stat, dh_p = stats.normaltest(s.sample(min(5000, len(s))))
       rows.append({
           "col": FACTOR_NAMES.get(c, c),
           "mean": f"{s.mean():.4f}",
           "std": f"{s.std():.4f}",
           "skew": f"{sk:.3f}",
           "kurt": f"{ku:.3f}",
           "q1": f"{s.quantile(0.25):.4f}",
           "q3": f"{s.quantile(0.75):.4f}",
           "p5": f"{s.quantile(0.05):.4f}",
           "p95": f"{s.quantile(0.95):.4f}",
           "outlier_ratio": f"{(np.abs(s - s.mean()) > 3*s.std()).mean()*100:.2f}%",
           "ks_unif_p": f"{ks_p:.4f}",
       })
   df = pd.DataFrame(rows)
   print(df.to_string(index=False))

   # Also check signal distributions
   print("\n  【复合信号分布】")
   sig_rows = []
   for c in SIG_COLS:
       s = panel[c].dropna()
       sig_rows.append({
           "col": SIG_NAMES.get(c, c),
           "mean": f"{s.mean():.4f}",
           "std": f"{s.std():.4f}",
           "skew": f"{stats.skew(s):.3f}",
           "kurt": f"{stats.kurtosis(s, fisher=True):.3f}",
           "q1": f"{s.quantile(0.25):.4f}",
           "q3": f"{s.quantile(0.75):.4f}",
       })
   pd.DataFrame(sig_rows).to_string(index=False)
   print(pd.DataFrame(sig_rows).to_string(index=False))
   return df


# ══════════════════════════════════════════════
#  3. IC分析 (核心)
# ══════════════════════════════════════════════

def compute_forward_returns(panel, horizons=[1, 5, 10, 20]):
   """Merge panel with forward returns for IC computation."""
   print(f"\n  计算 {horizons} 种持有期 forward returns...")
   p = panel[["stock_code", "trade_date", "close"]].drop_duplicates().copy()
   p = p.sort_values(["stock_code", "trade_date"])
   for h in horizons:
       p[f"fwd_{h}d"] = (
           p.groupby("stock_code")["close"].shift(-h) / p["close"] - 1
       )
   return p


def compute_daily_ic(panel, fwd_panel, rank_cols, horizon=1):
   """Compute daily Spearman rank IC between factor and forward returns."""
   fwd_label = f"fwd_{horizon}d"
   merged = panel[["stock_code", "trade_date"] + rank_cols].merge(
       fwd_panel[["stock_code", "trade_date", fwd_label]],
       on=["stock_code", "trade_date"], how="inner"
   )
   ic_data = {}
   for c in rank_cols:
       if c not in merged.columns:
           continue
       dates, ics = [], []
       for d, g in merged.groupby("trade_date"):
           valid = g[[c, fwd_label]].dropna()
           if len(valid) < 30:
               continue
           ic, _ = stats.spearmanr(valid[c], valid[fwd_label])
           dates.append(d)
           if np.isfinite(ic):
               ics.append(ic)
           else:
               ics.append(0.0)
       ic_data[c] = pd.Series(ics, index=dates)
   return ic_data


def analyze_ic(panel):
   print("\n" + "=" * 80)
   print("  3. 信息系数(IC)分析")
   print("=" * 80)

   fwd = compute_forward_returns(panel, horizons=[1, 5, 10, 20])
   colors_list = ["\033[91m", "\033[93m", "\033[92m", "\033[94m", "\033[95m",
                  "\033[96m", "\033[97m", "\033[90m", "\033[95m"]

   for h in [1, 5, 10, 20]:
       print(f"\n  ─── 持有期: {h}d ───")
       ic_dict = compute_daily_ic(panel, fwd, RANK_COLS, horizon=h)

       ic_rows = []
       for i, c in enumerate(RANK_COLS):
           if c not in ic_dict:
               continue
           ic_series = ic_dict[c]
           mean_ic = ic_series.mean()
           std_ic = ic_series.std()
           icir = mean_ic / (std_ic + 1e-10)
           t_stat = mean_ic / (std_ic / np.sqrt(len(ic_series)) + 1e-10)
           pos_ratio = (ic_series > 0).mean()

           ic_rows.append({
               "factor": FACTOR_NAMES.get(c, c),
               "mean_IC": f"{mean_ic:.4f}",
               "std_IC": f"{std_ic:.4f}",
               "ICIR": f"{icir:.3f}",
               "t_stat": f"{t_stat:.2f}",
               "pos_ratio": f"{pos_ratio*100:.1f}%",
               "n_days": len(ic_series),
           })

       ic_df = pd.DataFrame(ic_rows)
       print(ic_df.to_string(index=False))

       # Also check composite signals
       sig_dict = compute_daily_ic(panel, fwd, SIG_COLS, horizon=h)
       sig_rows = []
       for c in SIG_COLS:
           if c not in sig_dict:
               continue
           ic_series = sig_dict[c]
           mean_ic = ic_series.mean()
           std_ic = ic_series.std()
           icir = mean_ic / (std_ic + 1e-10)
           t_stat = mean_ic / (std_ic / np.sqrt(len(ic_series)) + 1e-10)
           sig_rows.append({
               "signal": SIG_NAMES.get(c, c),
               "mean_IC": f"{mean_ic:.4f}",
               "ICIR": f"{icir:.3f}",
               "t_stat": f"{t_stat:.2f}",
               "pos_ratio": f"{(ic_series>0).mean()*100:.1f}%",
           })
       print("  【复合信号IC】")
       print(pd.DataFrame(sig_rows).to_string(index=False))

   return ic_dict


# ══════════════════════════════════════════════
#  4. IC衰减
# ══════════════════════════════════════════════

def analyze_ic_decay(panel):
   print("\n" + "=" * 80)
   print("  4. IC衰减分析 (跨持有期)")
   print("=" * 80)

   fwd = compute_forward_returns(panel, horizons=[1, 5, 10, 20])
   horizons = [1, 5, 10, 20]

   decay_data = {}
   for c in RANK_COLS:
       hor_ics = {}
       for h in horizons:
           ic_dict = compute_daily_ic(panel, fwd, [c], horizon=h)
           if c in ic_dict:
               hor_ics[h] = ic_dict[c].mean()
           else:
               hor_ics[h] = np.nan
       decay_data[FACTOR_NAMES.get(c, c)] = hor_ics

   decay_df = pd.DataFrame(decay_data).T
   decay_df.columns = [f"{h}d" for h in horizons]
   # Decay ratio: IC_20d / IC_1d
   decay_df["decay_ratio"] = (decay_df["20d"] / decay_df["1d"].replace(0, np.nan))
   print(decay_df.to_string())

   # Best holding period per factor
   print("\n  【最佳持有期】")
   for fc in decay_data:
       vals = decay_data[fc]
       best = max(vals, key=vals.get)
       print(f"  {fc:<30s}: peak @ {best}d (IC={vals[best]:.4f})")

   return decay_df


# ══════════════════════════════════════════════
#  5. 因子收益 (多空)
# ══════════════════════════════════════════════

def analyze_factor_returns(panel):
   print("\n" + "=" * 80)
   print("  5. 因子多空收益分析 (Top/Bottom Decile)")
   print("=" * 80)

   # Compute forward 1d returns
   fwd = compute_forward_returns(panel, horizons=[1, 5])
   fwd_label = "fwd_1d"

   for c in RANK_COLS:
       merged = panel[["stock_code", "trade_date", c]].merge(
           fwd[["stock_code", "trade_date", fwd_label]],
           on=["stock_code", "trade_date"], how="inner"
       )
       daily_rets = []
       for d, g in merged.groupby("trade_date"):
           valid = g[[c, fwd_label]].dropna()
           if len(valid) < 60:
               continue
           # Decile portfolios
           valid["decile"] = pd.qcut(valid[c], 10, labels=False, duplicates="drop")
           if 0 not in valid["decile"].values or 9 not in valid["decile"].values:
               continue
           top_ret = valid[valid["decile"] == valid["decile"].max()][fwd_label].mean()
           bot_ret = valid[valid["decile"] == valid["decile"].min()][fwd_label].mean()
           daily_rets.append({
               "trade_date": d,
               "top_ret": top_ret,
               "bot_ret": bot_ret,
               "ls_ret": top_ret - bot_ret,
           })

       if not daily_rets:
           continue
       ls_df = pd.DataFrame(daily_rets)
       ls_mean = ls_df["ls_ret"].mean()
       ls_std = ls_df["ls_ret"].std()
       ls_sharpe = ls_mean / (ls_std + 1e-10) * np.sqrt(252)
       t_stat = ls_mean / (ls_std / np.sqrt(len(ls_df)) + 1e-10)
       win_rate = (ls_df["ls_ret"] > 0).mean()

       # Annualized return assuming 252 trading days
       annual_ls = (1 + ls_mean) ** 252 - 1

       name = FACTOR_NAMES.get(c, c)
       print(f"  {name:<35s} LS_mean={ls_mean*100:+.3f}%/d "
             f"ann={annual_ls*100:+.1f}%/yr "
             f"Sharpe={ls_sharpe:.3f} "
             f"t={t_stat:.2f} "
             f"win={win_rate*100:.1f}%")


# ══════════════════════════════════════════════
#  6. 因子相关性
# ══════════════════════════════════════════════

def analyze_correlation(panel):
   print("\n" + "=" * 80)
   print("  6. 因子相关性分析")
   print("=" * 80)

   corr = panel[RANK_COLS].corr()
   # Print with formatting
   print(f"\n  {'Factor':<25s}", end="")
   for c in RANK_COLS:
       short = c.replace("r_F", "").replace("raw_", "").replace("_lowvol_", "_")
       print(f"{short[:10]:>10s}", end="")
   print()

   for c1 in RANK_COLS:
       short1 = c1.replace("r_F", "").replace("raw_", "").replace("_lowvol_", "_")
       print(f"  {short1:<25s}", end="")
       for c2 in RANK_COLS:
           val = corr.loc[c1, c2]
           print(f"{val:>10.3f}", end="")
       print()

   # Correlated pairs
   print("\n  【高度相关对 |corr|>0.3】")
   pairs = []
   for i, c1 in enumerate(RANK_COLS):
       for c2 in RANK_COLS[i+1:]:
           val = corr.loc[c1, c2]
           if abs(val) > 0.3:
               pairs.append((c1, c2, val))
   if pairs:
       for c1, c2, val in sorted(pairs, key=lambda x: -abs(x[2])):
           n1 = FACTOR_NAMES.get(c1, c1)
           n2 = FACTOR_NAMES.get(c2, c2)
           print(f"  {n1:<35s} vs {n2:<35s}: {val:.3f}")
   else:
       print("  (无高度相关对)")


# ══════════════════════════════════════════════
#  7. IC稳定性 (滚动)
# ══════════════════════════════════════════════

def analyze_ic_stability(panel, window=60):
   print("\n" + "=" * 80)
   print(f"  7. IC稳定性分析 (滚动{window}天窗口)")
   print("=" * 80)

   fwd = compute_forward_returns(panel, horizons=[1])
   ic_dict = compute_daily_ic(panel, fwd, RANK_COLS, horizon=1)

   for c in RANK_COLS:
       if c not in ic_dict:
           continue
       ic_series = ic_dict[c].sort_index()
       if len(ic_series) < window:
           continue
       rolling_mean = ic_series.rolling(window, min_periods=window // 2).mean()
       rolling_std = ic_series.rolling(window, min_periods=window // 2).std()
       rolling_ir = rolling_mean / (rolling_std + 1e-10)

       full_mean = ic_series.mean()
       full_std = ic_series.std()
       full_ir = full_mean / (full_std + 1e-10) * np.sqrt(252)

       # Stability measure: std of rolling IC vs full IC std
       roll_mean_std = rolling_mean.dropna().std()
       stability = 1 - roll_mean_std / (full_std + 1e-10)

       # Autocorrelation of IC
       ic_ac = ic_series.autocorr()

       name = FACTOR_NAMES.get(c, c)
       print(f"  {name:<35s} mean_IC={full_mean:.4f} "
             f"roll_std={roll_mean_std:.4f} "
             f"stability={stability:.2f} "
             f"IC_ac(1)={ic_ac:.3f} "
             f"annual_IR={full_ir:.2f}")


# ══════════════════════════════════════════════
#  8. 综合评分
# ══════════════════════════════════════════════

def comprehensive_score(panel):
   print("\n" + "=" * 80)
   print("  8. 因子综合评分")
   print("=" * 80)

   fwd = compute_forward_returns(panel, horizons=[1, 5, 10, 20])
   ic1d = compute_daily_ic(panel, fwd, RANK_COLS, horizon=1)

   scores = []
   for c in RANK_COLS:
       if c not in ic1d:
           continue
       ic_series = ic1d[c]
       mean_ic = ic_series.mean()
       std_ic = ic_series.std()
       icir = mean_ic / (std_ic + 1e-10)
       pos_ratio = (ic_series > 0).mean()
       t_stat = mean_ic / (std_ic / np.sqrt(len(ic_series)) + 1e-10)

       # Coverage penalty
       cov_penalty = panel[c].isna().mean()

       # Multi-horizon consistency
       hor_ics = []
       for h in [5, 10, 20]:
           h_ic = compute_daily_ic(panel, fwd, [c], horizon=h).get(c)
           if h_ic is not None:
               hor_ics.append(h_ic.mean())
       decay_ok = len(hor_ics) >= 3 and all(
           abs(hor_ics[i]) >= abs(hor_ics[i+1]) * 0.3
           for i in range(len(hor_ics)-1)
       )

       # Combined score (0-100)
       score_ic = min(100, max(0, (mean_ic * 100 + 1) * 50))
       score_ir = min(100, max(0, (icir + 0.5) * 50))
       score_pos = min(100, pos_ratio * 200)
       score_t = min(100, max(0, abs(t_stat) * 10))
       score_cov = max(0, (1 - cov_penalty * 5) * 100)
       score_decay = 80 if decay_ok else 40
       total = (score_ic * 0.25 + score_ir * 0.25 + score_pos * 0.15
                + score_t * 0.15 + score_cov * 0.1 + score_decay * 0.1)

       scores.append({
           "factor": FACTOR_NAMES.get(c, c),
           "IC": f"{mean_ic:.4f}",
           "ICIR": f"{icir:.3f}",
           "t_stat": f"{t_stat:.2f}",
           "pos_ratio": f"{pos_ratio*100:.1f}%",
           "cov_penalty": f"{cov_penalty*100:.1f}%",
           "decay_ok": "Y" if decay_ok else "N",
           "综合得分": f"{total:.1f}",
       })

   score_df = pd.DataFrame(scores)
   score_df = score_df.sort_values("综合得分", ascending=False).reset_index(drop=True)
   score_df.index = score_df.index + 1
   print(score_df.to_string())

   return score_df


# ══════════════════════════════════════════════
#  主流程
# ══════════════════════════════════════════════

def main():
   t0 = time.time()
   print("=" * 80)
   print("  跨9分支最优因子数据 — 质量评估报告")
   print(f"  生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
   print("=" * 80)

   # 数据加载
   print("\n[加载] 因子面板...")
   panel_path = os.path.join(FACTOR_DIR, "factor_panel_csi500_2021-06_2026-06.parquet")
   if not os.path.exists(panel_path):
       print(f"  ERROR: 文件不存在\n  {panel_path}")
       return
   panel = pd.read_parquet(panel_path)
   print(f"  {len(panel):,} 行, {len(panel.columns)} 列")
   print(f"  日期: {panel['trade_date'].min()} ~ {panel['trade_date'].max()}")
   print(f"  股票: {panel['stock_code'].nunique()}")

   # 1. 覆盖度
   cov = analyze_coverage(panel)

   # 2. 分布
   dist = analyze_distribution(panel)

   # 3. IC分析
   ic = analyze_ic(panel)

   # 4. IC衰减
   decay = analyze_ic_decay(panel)

   # 5. 因子收益
   analyze_factor_returns(panel)

   # 6. 相关性
   analyze_correlation(panel)

   # 7. 稳定性
   analyze_ic_stability(panel, window=60)

   # 8. 综合评分
   scores = comprehensive_score(panel)

   # 保存报告
   report = {
       "generated_at": datetime.now().isoformat(),
       "panel_info": {
           "n_rows": len(panel),
           "n_cols": len(panel.columns),
           "n_stocks": int(panel["stock_code"].nunique()),
           "n_dates": int(panel["trade_date"].nunique()),
           "date_range": [str(panel["trade_date"].min()), str(panel["trade_date"].max())],
       },
       "coverage": {k: dict(v) for k, v in cov.iterrows()},
       "scores": scores.to_dict(orient="records") if scores is not None else [],
   }
   report_path = os.path.join(OUTPUT_DIR, "factor_quality_report.json")
   with open(report_path, "w") as f:
       json.dump(report, f, indent=2, ensure_ascii=False, default=str)
   print(f"\n  报告已保存 -> {report_path}")
   print(f"\n  耗时: {time.time()-t0:.1f}s")
   print("  [DONE]")

if __name__ == "__main__":
   main()
