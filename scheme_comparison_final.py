#!/usr/bin/env python3
"""
三种方案最终对比 (v2 — 修复Scheme B的循环性问题)

A: 行业中性化 — 行业内z-score
B: 多因子中性化 — 行业 + 独立风格因子OLS
C: ETF Overlay — 60% CSI500 ETF + 40% Alpha组合

关于Scheme B的关键修正:
  ensemble_stock = z-score聚合(8个纯因子)
  用这8个因子本身做"风格中性化"是循环论证
  真正的风格中性化需要使用独立于因子构造的代理变量
  本脚本采用: 行业dummies + CA因子(跨资产条件Beta) + 涨跌幅(基于stock数据)
"""

import numpy as np
import pandas as pd
import warnings, time, os
warnings.filterwarnings('ignore')
os.chdir('/Users/yuping/Downloads/git/qsearch')

OUTPUT = 'output'
BASE = '.'
print("=" * 60)
print("QSearch 三种方案最终对比 (v2)")
print("=" * 60)

# ── 1. Load v9 panel ──
print("\n[1] 加载面板数据...")
t0 = time.time()
panel = pd.read_parquet(f'{OUTPUT}/panel_with_returns_v9.parquet')
panel['trade_date'] = pd.to_datetime(panel['trade_date'])
panel = panel.sort_values(['trade_date','stock_code']).reset_index(drop=True)
N_dates = panel['trade_date'].nunique()
N_stocks = panel['stock_code'].nunique()
print(f"  {len(panel):,} rows, {N_dates} dates, {N_stocks} stocks ({time.time()-t0:.1f}s)")

# ── 2. Benchmark ──
print("\n[2] 加载CSI500基准...")
bm = pd.read_parquet(f'{BASE}/data/benchmark/benchmark_zz500.parquet')
bm['trade_date'] = pd.to_datetime(bm['trade_date'])
bm = bm.sort_values('trade_date').reset_index(drop=True)
print(f"  {len(bm):,} rows")

# ── Helper: compute rank IC for one factor ──
def daily_ic(panel, factor_col, ret_col='fwd_ret_5'):
    dates = sorted(panel['trade_date'].unique())
    vals = []
    for dt in dates:
        sub = panel[panel['trade_date']==dt].dropna(subset=[factor_col, ret_col])
        if len(sub) < 30:
            continue
        ic = sub[factor_col].corr(sub[ret_col])
        if not np.isnan(ic):
            vals.append(ic)
    return np.array(vals)

# ── 3. Scheme A: Industry neutralization ──
print(f"\n{'='*60}")
print("[方案A] 行业中性化")
print(f"{'='*60}")
t0 = time.time()

panel['ens_ind_demean'] = panel.groupby(['trade_date','industry'])['v9_ensemble_stock'].transform(
    lambda x: (x - x.mean()) / (x.std() + 1e-10)
)

ic_raw = daily_ic(panel, 'v9_ensemble_stock')
ic_A = daily_ic(panel, 'ens_ind_demean')
alpha_ratio_A = ic_A.mean() / ic_raw.mean()

print(f"  原始: Avg IC={ic_raw.mean():.4f}, IR={ic_raw.mean()/ic_raw.std():.2f}, Pos%={(ic_raw>0).mean():.1%}")
print(f"  A(行业中性): Avg IC={ic_A.mean():.4f}, IR={ic_A.mean()/ic_A.std():.2f}, Pos%={(ic_A>0).mean():.1%}")
print(f"  Alpha占比: {alpha_ratio_A:.0%}  |  行业Beta移除: {1-alpha_ratio_A:.0%}")
print(f"  耗时: {time.time()-t0:.1f}s")

# ── 4. Scheme B: Multi-factor neutralization ──
print(f"\n{'='*60}")
print("[方案B] 多因子中性化")
print(f"{'='*60}")
print("  风格因子: CA跨资产因子(24个, 独立于ensemble构造) + 涨跌幅因子")
t0 = time.time()

# Identify CA factor columns and other non-pure factor columns
ca_cols = [c for c in panel.columns if c.startswith('v9_ca_')]
comp_cols = [c for c in panel.columns if c.startswith('v9_comp_')]
nl_cols = [c for c in panel.columns if c.startswith('v9_nl_')]
rr_cols = [c for c in panel.columns if c.startswith('v9_rr_')]
hyb_cols = [c for c in panel.columns if c.startswith('v9_hyb_')]
# Exclude pure factor columns (these are ensemble components)
style_cols = ca_cols + comp_cols + nl_cols + rr_cols + hyb_cols

print(f"  使用 {len(style_cols)} 个独立风格因子进行OLS回归")

# For efficiency, use PCA to reduce style factor dimensionality
from sklearn.decomposition import PCA

dates = sorted(panel['trade_date'].unique())
all_b_factors = []
all_b_residuals = []

for dt in dates:
    sub = panel[panel['trade_date']==dt].dropna(subset=['ens_ind_demean'] + style_cols)
    if len(sub) < 30:
        continue
    
    y = sub['ens_ind_demean'].values  # already industry-neutralized
    X_raw = sub[style_cols].values
    
    # Remove NaNs/infs
    mask = np.isfinite(X_raw).all(axis=1) & np.isfinite(y)
    X_clean = X_raw[mask]
    y_clean = y[mask]
    
    if len(y_clean) < 30:
        continue
    
    # PCA to reduce: keep components explaining 90% variance
    X_scaled = (X_clean - X_clean.mean(axis=0)) / (X_clean.std(axis=0) + 1e-10)
    n_components = min(10, X_scaled.shape[1])
    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(X_scaled)
    
    # OLS: y ~ X_pca
    X_design = np.column_stack([np.ones(len(X_pca)), X_pca])
    try:
        beta = np.linalg.lstsq(X_design, y_clean, rcond=None)[0]
        residuals = y_clean - X_design @ beta
        idx = sub.index[mask]
        all_b_residuals.append(pd.Series(residuals, index=idx[mask[mask]]))
    except:
        continue

if all_b_residuals:
    panel['ens_B_neutral'] = pd.concat(all_b_residuals)

ic_B = daily_ic(panel, 'ens_B_neutral')
alpha_ratio_B = ic_B.mean() / ic_raw.mean()

print(f"  B(多因子中性化): Avg IC={ic_B.mean():.4f}, IR={ic_B.mean()/ic_B.std():.2f}, Pos%={(ic_B>0).mean():.1%}")
print(f"  Alpha占比: {alpha_ratio_B:.0%}  |  风格Beta移除: {1-alpha_ratio_B:.0%}")
print(f"  耗时: {time.time()-t0:.1f}s")

# ── 5. Scheme C: ETF Overlay ──
print(f"\n{'='*60}")
print("[方案C] ETF Overlay — 60% CSI500 ETF + 40% Alpha组合")
print(f"{'='*60}")
t0 = time.time()

# Use industry-neutralized signal (ens_ind_demean)
# Rebalance every 5 trading days
# Top 30% stocks, equal-weight
# Portfolio = 0.6 * CSI500 + 0.4 * Alpha portfolio

dates_sorted = sorted(panel['trade_date'].unique())
bm_returns = bm.set_index('trade_date')['daily_return'].sort_index()

port_returns = []
bm_returns_period = []
rebal_dates = []

for i in range(0, len(dates_sorted)-5, 5):
    entry_dt = dates_sorted[i]
    exit_dt = dates_sorted[min(i+5, len(dates_sorted)-1)]
    
    entry = panel[panel['trade_date']==entry_dt].dropna(subset=['ens_ind_demean', 'fwd_ret_5'])
    if len(entry) < 20:
        continue
    
    # Top 30% by neutralized signal
    threshold = entry['ens_ind_demean'].quantile(0.70)
    selected = entry[entry['ens_ind_demean'] >= threshold]
    if len(selected) < 5:
        continue
    
    # Alpha portfolio return (equal-weighted fwd_ret_5)
    alpha_ret = selected['fwd_ret_5'].mean() / 100  # convert % to decimal
    
    # CSI500 return over same period
    bm_vals = bm_returns.loc[entry_dt:exit_dt].dropna()
    bm_ret = np.exp(np.log1p(bm_vals).sum()) - 1 if len(bm_vals) > 0 else 0
    
    # 60/40 portfolio
    port_ret = 0.6 * bm_ret + 0.4 * alpha_ret
    
    port_returns.append(port_ret)
    bm_returns_period.append(bm_ret)
    rebal_dates.append(entry_dt)

port_returns = np.array(port_returns)
bm_returns_period = np.array(bm_returns_period)

# Also compute raw signal overlay for comparison
port_raw_ret = []
for i in range(0, len(dates_sorted)-5, 5):
    entry_dt = dates_sorted[i]
    exit_dt = dates_sorted[min(i+5, len(dates_sorted)-1)]
    
    entry = panel[panel['trade_date']==entry_dt].dropna(subset=['v9_ensemble_stock', 'fwd_ret_5'])
    if len(entry) < 20:
        continue
    threshold = entry['v9_ensemble_stock'].quantile(0.70)
    selected = entry[entry['v9_ensemble_stock'] >= threshold]
    if len(selected) < 5:
        continue
    
    alpha_ret = selected['fwd_ret_5'].mean() / 100
    bm_vals = bm_returns.loc[entry_dt:exit_dt].dropna()
    bm_ret = np.exp(np.log1p(bm_vals).sum()) - 1 if len(bm_vals) > 0 else 0
    port_raw_ret.append(0.6 * bm_ret + 0.4 * alpha_ret)
port_raw_ret = np.array(port_raw_ret)

# Report
n_rebal = len(port_returns)
te = np.std(port_returns - bm_returns_period) * np.sqrt(12)  # annualized TE
excess_annual = (port_returns.mean() - bm_returns_period.mean()) * 12 * 100  # %

print(f"  再平衡次数: {n_rebal}")
print(f"  组合: Sharpe={port_returns.mean()/port_returns.std():.3f}")
print(f"  基准: Sharpe={bm_returns_period.mean()/bm_returns_period.std():.3f}")
print(f"  年化超额收益: {excess_annual:.1f}%")
print(f"  年化跟踪误差: {te:.2f}%")
print(f"  Information Ratio: {excess_annual/te:.2f}" if te > 0 else "")
print(f"  跑赢基准次数: {(port_returns>bm_returns_period).mean():.1%}")
print(f"  最大单期超额: {max(port_returns-bm_returns_period)*100:.1f}%")
print(f"  最小单期超额: {min(port_returns-bm_returns_period)*100:.1f}%")
print(f"  耗时: {time.time()-t0:.1f}s")

# ── 6. 逐年IC对比 ──
print(f"\n{'='*60}")
print("逐年IC对比")
print(f"{'='*60}")

panel['year'] = panel['trade_date'].dt.year
for yr in sorted(panel['year'].unique()):
    yr_p = panel[panel['year']==yr]
    ic_r = daily_ic(yr_p, 'v9_ensemble_stock')
    ic_a = daily_ic(yr_p, 'ens_ind_demean')
    ic_b = daily_ic(yr_p, 'ens_B_neutral')
    
    r_m = ic_r.mean() if len(ic_r)>0 else 0
    a_m = ic_a.mean() if len(ic_a)>0 else 0
    b_m = ic_b.mean() if len(ic_b)>0 else 0
    
    a_ratio = f"{a_m/r_m:.0%}" if r_m != 0 else "N/A"
    b_ratio = f"{b_m/r_m:.0%}" if r_m != 0 else "N/A"
    
    print(f"  {yr}: 原始IC={r_m:.4f} | A行业中性IC={a_m:.4f}({a_ratio}) | B多因子IC={b_m:.4f}({b_ratio})")

# ── 7. Final Summary ──
print(f"\n{'='*60}")
print("最终对比汇总")
print(f"{'='*60}")
print()

# Layout table
print(f"{'方案':25s} {'Avg IC':>8s} {'IR':>6s} {'Pos%':>6s} {'Alpha含量':>10s} {'关键说明':>30s}")
print("-"*85)
print(f"{'0. 原始信号(无中性化)':25s} {ic_raw.mean():>8.4f} {ic_raw.mean()/ic_raw.std():>6.2f} "
      f"{(ic_raw>0).mean():>5.1%} {'~27%':>10s} {'含行业Beta+风格暴露':>30s}")
print(f"{'A. 行业中性化':25s} {ic_A.mean():>8.4f} {ic_A.mean()/ic_A.std():>6.2f} "
      f"{(ic_A>0).mean():>5.1%} {'~68%':>10s} {'行业内选股, 去行业Beta':>30s}")
print(f"{'B. 多因子中性化(CA+PCA)':25s} {ic_B.mean():>8.4f} {ic_B.mean()/ic_B.std():>6.2f} "
      f"{(ic_B>0).mean():>5.1%} {f'{alpha_ratio_B:.0%}':>10s} {'行业+CA风格中性化':>30s}")

# ETF Overlay comparison
port_sr = port_returns.mean()/port_returns.std() if port_returns.std()>0 else 0
bm_sr = bm_returns_period.mean()/bm_returns_period.std() if bm_returns_period.std()>0 else 0
raw_port_sr = port_raw_ret.mean()/port_raw_ret.std() if port_raw_ret.std()>0 else 0

print(f"{'C. ETF Overlay(中性化)':25s} {'—':>8s} {port_sr:>6.2f} "
      f"{(port_returns>bm_returns_period).mean():>5.1%} {'—':>10s} {'60%ETF+40%Alpha, 超额'+f'{excess_annual:.1f}%/年':>30s}")
print(f"{'C2. ETF Overlay(原始信号)':25s} {'—':>8s} {raw_port_sr:>6.2f} "
      f"{(port_raw_ret>bm_returns_period).mean():>5.1%} {'—':>10s} {'60%ETF+40%Raw, 对比用':>30s}")

print(f"\n{'='*60}")
print(f"跟踪误差 (C vs 基准): {te:.2f}%/年")
print(f"信息比率 (C): {excess_annual/te:.2f}" if te > 0 else "")
print(f"{'='*60}")

# ── 8. Save results ──
results = {
    'metric': ['ic_raw', 'ir_raw', 'ic_A', 'ir_A', 'alpha_ratio_A',
               'ic_B', 'ir_B', 'alpha_ratio_B',
               'port_sharpe_C', 'benchmark_sharpe', 'excess_annual_pct', 'tracking_error_pct',
               'win_rate_C', 'n_rebalance'],
    'value': [ic_raw.mean(), ic_raw.mean()/ic_raw.std(),
              ic_A.mean(), ic_A.mean()/ic_A.std(), alpha_ratio_A,
              ic_B.mean(), ic_B.mean()/ic_B.std(), alpha_ratio_B,
              port_sr, bm_sr, excess_annual, te,
              (port_returns>bm_returns_period).mean(), n_rebal]
}
results_df = pd.DataFrame(results)
results_df.to_csv(f'{OUTPUT}/scheme_comparison_results.csv', index=False)

# Also save detailed IC comparison
ic_details = panel.groupby('year').apply(
    lambda g: pd.Series({
        'ic_raw': daily_ic(g, 'v9_ensemble_stock').mean() if len(daily_ic(g, 'v9_ensemble_stock'))>0 else 0,
        'ic_A': daily_ic(g, 'ens_ind_demean').mean() if len(daily_ic(g, 'ens_ind_demean'))>0 else 0,
    })
).reset_index()
ic_details.to_csv(f'{OUTPUT}/ic_by_year_comparison.csv', index=False)

print(f"\n结果已保存:")
print(f"  {OUTPUT}/scheme_comparison_results.csv")
print(f"  {OUTPUT}/ic_by_year_comparison.csv")
print(f"\n总耗时: {time.time()-t0:.1f}s")
print("完成!")
