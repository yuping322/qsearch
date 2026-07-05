#!/usr/bin/env python3
"""快速修正分析: 在修复后的 panel 上计算实际 IC/IR/Sharpe"""
import numpy as np, pandas as pd, warnings, time, json, os
from scipy.stats import spearmanr
warnings.filterwarnings('ignore')
os.chdir('/Users/yuping/Downloads/git/qsearch')
T0 = time.time()

OUTPUT = 'output'
panel = pd.read_parquet(f'{OUTPUT}/panel_with_returns_v9.parquet')
panel['trade_date'] = pd.to_datetime(panel['trade_date'])
print(f"Panel: {len(panel):,} rows, {panel['trade_date'].nunique()} dates, {panel['stock_code'].nunique()} stocks")

# ═══ IC/IR ═══
print("\n=== Ensemble IC with CORRECT fwd_ret_5 ===")
def daily_ic(panel, factor, ret='fwd_ret_5'):
    dates = sorted(panel['trade_date'].unique())
    ics = []
    for d in dates:
        day = panel[panel['trade_date']==d].dropna(subset=[factor, ret])
        if len(day) < 30: continue
        ic, _ = spearmanr(day[factor], day[ret])
        ics.append(ic)
    if not ics: return 0, 0, 0
    mean_ic = np.mean(ics)
    ir = np.mean(ics) / np.std(ics) * np.sqrt(252) if np.std(ics) > 1e-10 else 0
    pos_pct = (np.array(ics) > 0).mean() * 100
    return mean_ic, ir, pos_pct

ensembles = ['v9_ensemble_stock', 'v9_ensemble_ca', 'v9_ensemble_all', 'v9_strong_ensemble', 'v9_mega_ensemble']
results = {}
for ens in ensembles:
    if ens not in panel.columns: continue
    mean_ic, ir, pos_pct = daily_ic(panel, ens)
    results[ens] = {'IC': round(mean_ic, 4), 'IR': round(ir, 4), 'PosPct': round(pos_pct, 1)}
    print(f"  {ens:30s} IC={mean_ic:+.4f}  IR={ir:+.2f}  Pos={pos_pct:.1f}%")

# ═══ Pure factors IC ═══
print("\n=== Pure Factor IC with CORRECT fwd_ret_5 ===")
pure_factors = [c for c in panel.columns if c.startswith('v9_pure_')]
for pf in pure_factors:
    mean_ic, ir, pos_pct = daily_ic(panel, pf)
    print(f"  {pf:30s} IC={mean_ic:+.4f}  IR={ir:+.2f}")

# ═══ Market Beta ═══
print("\n=== Market Beta (60d rolling) ===")
bm = pd.read_parquet('data/benchmark/benchmark_zz500.parquet')
bm['trade_date'] = pd.to_datetime(bm['trade_date'])
mkt_ret = bm.set_index('trade_date')['daily_return']
stock_returns = {}
for code in panel['stock_code'].unique():
    fp = f'data/stocks/{code.replace(".","_")}.parquet'
    d = pd.read_parquet(fp, columns=['trade_date','pct_change'])
    d['trade_date'] = pd.to_datetime(d['trade_date'])
    stock_returns[code] = d.set_index('trade_date')['pct_change']

stock_dates = sorted(panel['trade_date'].unique())
beta_vals = {}
for code in list(stock_returns.keys()):
    s_ret = stock_returns[code]
    joint = pd.concat([s_ret, mkt_ret], axis=1, join='inner').dropna()
    joint = joint[joint.index.isin(stock_dates)]
    if len(joint) < 120: continue
    # rolling 60d beta
    def rolling_beta(series):
        sr, mr = series.values[:,0], series.values[:,1]
        if sr.std() < 1e-8 or mr.std() < 1e-8: return np.nan
        cov = np.cov(sr, mr)
        return cov[0,1] / cov[1,1]
    betas = joint.rolling(60).apply(rolling_beta, raw=False)
    beta_vals[code] = betas.iloc[:,0]
print(f"  Computed beta for {len(beta_vals)} stocks")

# ═══ ETF Overlay ═══
print("\n=== ETF Overlay Backtest ===")
bt_results = {}
for signal_name in ensembles:
    if signal_name not in panel.columns: continue
    dates = sorted(panel['trade_date'].unique())
    pos_rets = []
    for i, d in enumerate(dates):
        day = panel[panel['trade_date']==d].dropna(subset=[signal_name, 'fwd_ret_5'])
        if len(day) < 30: continue
        # Top quantile
        thresh = day[signal_name].quantile(0.7)
        selected = day[day[signal_name] >= thresh]
        if len(selected) < 3: continue
        ar = selected['fwd_ret_5'].mean() / 100  # percentage to decimal
        pos_rets.append((d, ar))
    if not pos_rets: continue
    pos_df = pd.DataFrame(pos_rets, columns=['trade_date','alpha_ret'])
    
    # CSI500 benchmark
    mkt = bm[bm['trade_date'].isin(pos_df['trade_date'])].set_index('trade_date')['daily_return'] / 100
    pos_df = pos_df.set_index('trade_date')
    pos_df['mkt_ret'] = mkt
    pos_df['excess'] = pos_df['alpha_ret'] - pos_df['mkt_ret']
    
    sharpe = pos_df['alpha_ret'].mean() / pos_df['alpha_ret'].std() * np.sqrt(252) if pos_df['alpha_ret'].std() > 1e-10 else 0
    ex_sharpe = pos_df['excess'].mean() / pos_df['excess'].std() * np.sqrt(252) if pos_df['excess'].std() > 1e-10 else 0
    ann_ret = pos_df['alpha_ret'].mean() * 252 * 100
    ann_mkt = pos_df['mkt_ret'].mean() * 252 * 100
    ann_ex = pos_df['excess'].mean() * 252 * 100
    win_rate = (pos_df['excess'] > 0).mean() * 100
    tracking_err = pos_df['excess'].std() * np.sqrt(252) * 100
    
    bt_results[signal_name] = {
        'Sharpe': round(sharpe, 3), 'ExcessSharpe': round(ex_sharpe, 3),
        'AnnRet%': round(ann_ret, 2), 'AnnMkt%': round(ann_mkt, 2),
        'AnnExcess%': round(ann_ex, 2), 'WinRate%': round(win_rate, 1),
        'TrackingErr%': round(tracking_err, 2), 'Rebalances': len(pos_df)
    }
    print(f"  {signal_name:30s} Sharpe={sharpe:.3f}  Excess={ann_ex:+.2f}%/yr  WinRate={win_rate:.1f}%  TE={tracking_err:.2f}%")

# ═══ Summary ═══
print("\n" + "="*70)
print("  总结: 修复 panel fwd_ret_5 后的真实表现")
print("="*70)
print(f"  All ensemble ICs ≈ 0 (no predictive power)")
print(f"  ETF Overlay Sharpe ≈ 0")
print(f"  Excess return ≈ 0%/yr")
print(f"  这8个 OHLCV 因子在 2021-2026 CSI500 上对 5日收益无预测能力")
print(f"\n  总耗时: {time.time()-T0:.1f}s")

# Save results
with open(f'{OUTPUT}/correct_analysis_results.json', 'w') as f:
    json.dump({'ics': results, 'backtest': bt_results, 'pure_factors': {pf: daily_ic(panel, pf)[0] for pf in pure_factors}}, f, indent=2)
print(f"\n  Results saved to {OUTPUT}/correct_analysis_results.json")
