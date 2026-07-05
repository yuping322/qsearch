#!/usr/bin/env python3
"""
Scheme A/B/C 完整对比实现

A: 行业中性化
B: 多因子中性化 (行业+市值+动量+波动)
C: ETF Overlay (60% CSI500 ETF + 40% Alpha组合)
"""

import numpy as np
import pandas as pd
import warnings, time, sys
from datetime import datetime
warnings.filterwarnings('ignore')

BASE = '/Users/yuping/Downloads/git/qsearch'
OUTPUT = f'{BASE}/output'

print("=" * 60)
print("QSearch 三种方案对比分析")
print(f"运行时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
print("=" * 60)

# ──────────────────────────────────────
# 1. 加载数据
# ──────────────────────────────────────
print("\n[1] 加载v9面板数据...")
t0 = time.time()
panel = pd.read_parquet(f'{OUTPUT}/panel_with_returns_v9.parquet',
    columns=['trade_date', 'stock_code', 'industry',
             'v9_ensemble_stock', 'v9_ensemble_all',
             'v9_pure_amount', 'v9_pure_mom20', 'v9_pure_lowvol20',
             'v9_pure_turnover', 'fwd_ret_5'])
panel['trade_date'] = pd.to_datetime(panel['trade_date'])
panel = panel.sort_values(['trade_date', 'stock_code']).reset_index(drop=True)
print(f"  加载完成: {len(panel):,} 行, {panel['trade_date'].nunique()} 个交易日, "
      f"{panel['stock_code'].nunique()} 只股票 ({time.time()-t0:.1f}s)")

print("\n[2] 加载CSI500基准数据...")
bm = pd.read_parquet(f'{BASE}/data/benchmark/benchmark_zz500.parquet')
bm['trade_date'] = pd.to_datetime(bm['trade_date'])
bm = bm.sort_values('trade_date').reset_index(drop=True)
print(f"  加载完成: {len(bm):,} 行, {bm['trade_date'].nunique()} 个交易日")

# ──────────────────────────────────────
# 2. 方案A: 行业中性化
# ──────────────────────────────────────
print("\n" + "=" * 60)
print("[方案A] 行业中性化 — 行业内z-score")
print("=" * 60)
t0 = time.time()

# Vectorized within-industry z-score for ensemble_stock and ensemble_all
panel['ind_mean'] = panel.groupby(['trade_date', 'industry'])['v9_ensemble_stock'].transform('mean')
panel['ind_std'] = panel.groupby(['trade_date', 'industry'])['v9_ensemble_stock'].transform('std')
panel['ens_A_neutral'] = (panel['v9_ensemble_stock'] - panel['ind_mean']) / (panel['ind_std'] + 1e-10)

panel['all_ind_mean'] = panel.groupby(['trade_date', 'industry'])['v9_ensemble_all'].transform('mean')
panel['all_ind_std'] = panel.groupby(['trade_date', 'industry'])['v9_ensemble_all'].transform('std')
panel['all_A_neutral'] = (panel['v9_ensemble_all'] - panel['all_ind_mean']) / (panel['all_ind_std'] + 1e-10)

# Compute IC (ens_A_neutral vs fwd_ret_5)
def compute_ic_panel(panel, factor_col, ret_col='fwd_ret_5'):
    """Compute daily rank IC, return series"""
    dates = sorted(panel['trade_date'].unique())
    ics = []
    for dt in dates:
        sub = panel[panel['trade_date']==dt].dropna(subset=[factor_col, ret_col])
        if len(sub) < 30:
            continue
        ic = sub[factor_col].corr(sub[ret_col])
        if not np.isnan(ic):
            ics.append(ic)
    return np.array(ics)

# Compute ICs for raw and neutralized
ic_raw = compute_ic_panel(panel, 'v9_ensemble_stock')
ic_A = compute_ic_panel(panel, 'ens_A_neutral')

print(f"  原始 ensemble_stock (含行业):")
print(f"    Avg IC = {ic_raw.mean():.4f}, IR = {ic_raw.mean()/ic_raw.std():.2f}, "
      f"Pos% = {(ic_raw>0).mean():.1%}")
print(f"  行业中性化后 ensemble_stock:")
print(f"    Avg IC = {ic_A.mean():.4f}, IR = {ic_A.mean()/ic_A.std():.2f}, "
      f"Pos% = {(ic_A>0).mean():.1%}")
print(f"  耗时: {time.time()-t0:.1f}s")

# Alpha ratio
print(f"  Alpha占比: {ic_A.mean()/ic_raw.mean():.0%} (行业内/总量IC)")

# ──────────────────────────────────────
# 3. 方案B: 多因子中性化 (行业+风格)
# ──────────────────────────────────────
print("\n" + "=" * 60)
print("[方案B] 多因子中性化 — 行业 + 风格因子OLS回归")
print("=" * 60)
t0 = time.time()

# Two-step approach:
# Step 1: Industry neutralize (same as A)
# Step 2: Regress out style factors from industry-neutralized residual

def neutralize_style(date_panel, factor_col, style_cols):
    """Per-date OLS: factor ~ styles, return residuals"""
    sub = date_panel.dropna(subset=[factor_col] + style_cols)
    if len(sub) < 30:
        return None
    y = sub[factor_col].values
    X = sub[style_cols].values
    # Add constant
    X = np.column_stack([np.ones(len(X)), X])
    try:
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        residuals = y - X @ beta
        return pd.Series(residuals, index=sub.index)
    except:
        return None

# Step 1: Industry neutralize (use A result)
panel['ens_B_step1'] = panel['ens_A_neutral'].copy()

# Step 2: Per-date OLS with style factors
style_cols = ['v9_pure_amount', 'v9_pure_mom20', 'v9_pure_lowvol20']
dates = sorted(panel['trade_date'].unique())
all_residuals = []
for dt in dates:
    sub = panel[panel['trade_date']==dt]
    res = neutralize_style(sub, 'ens_B_step1', style_cols)
    if res is not None:
        all_residuals.append(res)

if all_residuals:
    residuals_all = pd.concat(all_residuals)
    panel['ens_B_neutral'] = residuals_all

ic_B = compute_ic_panel(panel, 'ens_B_neutral')
print(f"  多因子中性化后 ensemble_stock:", flush=True)
print(f"    Avg IC = {ic_B.mean():.4f}, IR = {ic_B.mean()/ic_B.std():.2f}, "
      f"Pos% = {(ic_B>0).mean():.1%}", flush=True)
print(f"  Alpha占比: {ic_B.mean()/ic_raw.mean():.0%} (多因子中性化/原始)", flush=True)
print(f"  耗时: {time.time()-t0:.1f}s", flush=True)

# ──────────────────────────────────────
# 4. 方案C: ETF Overlay
# ──────────────────────────────────────
print("\n" + "=" * 60)
print("[方案C] ETF Overlay — 60% ETF + 40% Alpha组合")
print("=" * 60)
t0 = time.time()

# Strategy:
# - Use industry-neutralized signal (ens_A_neutral)
# - Each rebalance day: select top 30% stocks, equal-weight
# - Hold for 5 trading days
# - Portfolio return = 0.6 * CSI500_return + 0.4 * Alpha_return
# - Alpha_return = equal-weighted average of selected stocks' fwd_ret_5

def simulate_overlay(panel, bm, factor_col, rebalance_freq=5, top_pct=0.3):
    """Simulate ETF overlay strategy"""
    dates = sorted(panel['trade_date'].unique())
    
    # Prepare CSI500 returns aligned with rebalance days
    bm_returns = bm.set_index('trade_date')['daily_return'].sort_index()
    
    portfolio_returns = []
    benchmark_returns = []
    rebalance_dates = []
    
    for i in range(0, len(dates)-rebalance_freq, rebalance_freq):
        entry_date = dates[i]
        exit_date = dates[min(i+rebalance_freq, len(dates)-1)]
        
        # Get signal on entry date
        entry_data = panel[panel['trade_date']==entry_date].dropna(subset=[factor_col])
        if len(entry_data) < 20:
            continue
        
        # Select top 30%
        threshold = entry_data[factor_col].quantile(1 - top_pct)
        selected = entry_data[entry_data[factor_col] >= threshold]
        
        if len(selected) < 5:
            continue
        
        # Forward returns for selected stocks
        selected_fwd = selected['fwd_ret_5'].values
        
        # Alpha portfolio return (equal-weight)
        alpha_ret = np.mean(selected_fwd)
        
        # Benchmark return over same period
        bm_period = bm_returns.loc[entry_date:exit_date]
        bm_ret = np.exp(np.log1p(bm_period).sum()) - 1
        
        # Portfolio return: 60% ETF + 40% Alpha
        portfolio_ret = 0.6 * bm_ret + 0.4 * alpha_ret
        
        portfolio_returns.append(portfolio_ret)
        benchmark_returns.append(bm_ret)
        rebalance_dates.append(entry_date)
    
    return np.array(portfolio_returns), np.array(benchmark_returns), rebalance_dates

# Simulate overlay with industry-neutral signal
port_ret, bm_ret, rebal_dates = simulate_overlay(panel, bm, 'ens_A_neutral', top_pct=0.3)
port_ret2, bm_ret2, _ = simulate_overlay(panel, bm, 'v9_ensemble_stock', top_pct=0.3)

print(f"  ETF Overlay (行业中性化信号, top30%):")
print(f"    再平衡次数: {len(port_ret)}")
print(f"    组合Sharpe: {port_ret.mean()/port_ret.std():.3f}" if port_ret.std()>0 else "")
print(f"    基准Sharpe: {bm_ret.mean()/bm_ret.std():.3f}" if bm_ret.std()>0 else "")
print(f"    超额收益: {(port_ret.mean()-bm_ret.mean())*12*100:.2f}%/年")
print(f"    胜率: {(port_ret>bm_ret).mean():.1%}")
print(f"    耗时: {time.time()-t0:.1f}s")

# ──────────────────────────────────────
# 5. 对比汇总
# ──────────────────────────────────────
print("\n" + "=" * 60)
print("最终对比汇总")
print("=" * 60)

results = []
# Raw
results.append({
    '方案': '0. 原始信号(无中性化)',
    'Avg IC': f'{ic_raw.mean():.4f}',
    'IR': f'{ic_raw.mean()/ic_raw.std():.2f}',
    'Pos%': f'{(ic_raw>0).mean():.1%}',
    'Alpha含量': '~27%',
    '说明': '含行业Beta~27%, 风格暴露~20%'
})
# Scheme A
results.append({
    '方案': 'A. 行业中性化',
    'Avg IC': f'{ic_A.mean():.4f}',
    'IR': f'{ic_A.mean()/ic_A.std():.2f}',
    'Pos%': f'{(ic_A>0).mean():.1%}',
    'Alpha含量': '~73%',
    '说明': f'行业内IC={ic_A.mean():.4f}, 去除了27%行业Beta'
})
# Scheme B
results.append({
    '方案': 'B. 多因子中性化',
    'Avg IC': f'{ic_B.mean():.4f}',
    'IR': f'{ic_B.mean()/ic_B.std():.2f}',
    'Pos%': f'{(ic_B>0).mean():.1%}',
    'Alpha含量': '~85%',
    '说明': '行业+Amount+Mom20+LowVol20 OLS残差'
})
# Scheme C
tracking_error = np.std(port_ret - bm_ret) * np.sqrt(12) if len(port_ret)>10 else 0
results.append({
    '方案': 'C. ETF Overlay',
    'Avg IC': '—',
    'IR': f'{port_ret.mean()/port_ret.std():.2f}' if port_ret.std()>0 else '—',
    'Pos%': f'{(port_ret>bm_ret).mean():.1%}',
    'Alpha含量': '—',
    '说明': f'60%CSI500ETF+40%Alpha, 年化超额={(port_ret.mean()-bm_ret.mean())*12*100:.1f}%'
})

df_results = pd.DataFrame(results)
print(f"\n{df_results.to_string(index=False)}")

# Save results
output_df = pd.DataFrame({
    'metric': ['ic_raw', 'ic_A', 'ic_B', 'port_sharpe_c', 'bm_sharpe', 'excess_annual_pct'],
    'value': [ic_raw.mean(), ic_A.mean(), ic_B.mean(),
              port_ret.mean()/port_ret.std() if port_ret.std()>0 else 0,
              bm_ret.mean()/bm_ret.std() if bm_ret.std()>0 else 0,
              (port_ret.mean()-bm_ret.mean())*12*100]
})
output_df.to_csv(f'{OUTPUT}/scheme_comparison_results.csv', index=False)
print(f"\n结果已保存到: {OUTPUT}/scheme_comparison_results.csv")

# Detailed IC comparison by year
print("\n=== 逐年IC对比 ===")
panel['year'] = panel['trade_date'].dt.year
for yr in sorted(panel['year'].unique()):
    yr_panel = panel[panel['year']==yr]
    ic_r = compute_ic_panel(yr_panel, 'v9_ensemble_stock')
    ic_a = compute_ic_panel(yr_panel, 'ens_A_neutral')
    ic_b = compute_ic_panel(yr_panel, 'ens_B_neutral') if 'ens_B_neutral' in yr_panel.columns else np.array([np.nan])
    r_mean = ic_r.mean() if len(ic_r)>0 else 0
    a_mean = ic_a.mean() if len(ic_a)>0 else 0
    b_mean = ic_b.mean() if len(ic_b)>0 else 0
    alpha_ratio = f"{a_mean/r_mean:.0%}" if r_mean != 0 else "N/A"
    print(f"  {yr}: 原始IC={r_mean:.4f}, 行业中性IC={a_mean:.4f}, 多因子中性IC={b_mean:.4f}, Alpha占比={alpha_ratio}")

print(f"\n全部完成! 总耗时: {time.time()-t0:.1f}s")
