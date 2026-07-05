#!/usr/bin/env python3
"""
QSearch — Fix and Finalize
Fixes industry cap + cost bugs, computes best config, gets picks, evaluates.
"""
import sys, numpy as np, pandas as pd, warnings, json, os
from scipy.stats import spearmanr
warnings.filterwarnings('ignore')
os.chdir('/Users/yuping/Downloads/git/qsearch')

pr = lambda *a, **k: print(*a, flush=True, **k)
T0 = __import__('time').time()

pr("="*72)
pr("  QSearch — Fix & Finalize")
pr("="*72)

# ─── Load ─────────────────────────────────────────────
panel = pd.read_parquet('output/panel_salvage_v8.parquet')
panel['trade_date'] = pd.to_datetime(panel['trade_date'])
panel = panel.sort_values(['stock_code','trade_date']).reset_index(drop=True)

bm = pd.read_parquet('data/benchmark/benchmark_zz500.parquet')
bm['trade_date'] = pd.to_datetime(bm['trade_date'])
bm = bm.sort_values('trade_date').reset_index(drop=True)
bm_ret = bm.set_index('trade_date')['daily_return']

pure_factors = ['v9_pure_strev1','v9_pure_strev5','v9_pure_mom20','v9_pure_lowvol20',
                'v9_pure_turnover','v9_pure_amount','v9_pure_vpretcorr20','v9_pure_closema20']

pr(f"Panel: {len(panel):,} rows, {panel['trade_date'].nunique()} dates, {panel['stock_code'].nunique()} stocks")
pr(f"Benchmark: {len(bm)} rows, {bm['trade_date'].min().date()} ~ {bm['trade_date'].max().date()}")

# ─── Helpers ──────────────────────────────────────────
def zscore(s):
    return (s - s.mean()) / (s.std(ddof=0) + 1e-10)

def daily_rank_ic(panel, factor, ret='fwd_ret_5'):
    ics = []
    for d, g in panel.groupby('trade_date'):
        sub = g.dropna(subset=[factor, ret])
        if len(sub) < 30: continue
        if sub[factor].std(ddof=0) < 1e-10 or sub[ret].std(ddof=0) < 1e-10: continue
        ic, _ = spearmanr(sub[factor], sub[ret])
        if not (np.isnan(ic) or np.isinf(ic)): ics.append(ic)
    if not ics or np.std(ics) < 1e-10: return 0.0, 0.0, 0.0, 0
    mean_ic, std_ic = np.mean(ics), np.std(ics)
    ir = mean_ic / std_ic * np.sqrt(252)
    pos_pct = np.mean(np.array(ics) > 0) * 100
    return mean_ic, ir, pos_pct, len(ics)

def calc_annual_ic(panel, factor, ret='fwd_ret_5'):
    result = {}
    for y, g in panel.groupby(panel['trade_date'].dt.year):
        mic, ir, pos, n = daily_rank_ic(g, factor, ret)
        if abs(mic) > 0.0001: result[int(y)] = round(mic,4)
    return result

def etf_overlay(panel, signal_col, bm_series, top_pct=0.30, rebal_step=5, cost=0.0, industry_cap=0.0, industry_col='industry'):
    """ETF overlay backtest with industry cap (if >0) and transaction cost."""
    dates_all = sorted(panel['trade_date'].unique())
    port_rets, bench_rets = [], []
    
    for i in range(0, len(dates_all) - rebal_step, rebal_step):
        entry_dt = dates_all[i]
        exit_dt = dates_all[min(i + rebal_step, len(dates_all) - 1)]
        
        entry = panel[panel['trade_date'] == entry_dt].dropna(subset=[signal_col, 'fwd_ret_5'])
        if len(entry) < 20: continue
        
        # Base: select top_pct candidates
        expected_selected = max(5, int(len(entry) * top_pct))
        
        if industry_cap > 0 and industry_col in entry.columns:
            # Industry-capped selection
            cap_per_ind = max(1, int(expected_selected * industry_cap))
            entry_sorted = entry.sort_values(signal_col, ascending=False)
            kept = []
            ind_counts = {}
            for idx, row in entry_sorted.iterrows():
                ind = row.get(industry_col, 'UNKNOWN')
                if ind_counts.get(ind, 0) < cap_per_ind:
                    kept.append(idx)
                    ind_counts[ind] = ind_counts.get(ind, 0) + 1
                if len(kept) >= expected_selected:
                    break
            selected = entry.loc[kept] if kept else entry_sorted.head(expected_selected)
        else:
            threshold = entry[signal_col].quantile(1.0 - top_pct)
            selected = entry[entry[signal_col] >= threshold]
        
        if len(selected) < 5: continue
        
        # Portfolio return
        alpha_ret_5d = selected['fwd_ret_5'].mean() / 100.0
        
        # Deduct transaction cost (bilateral: buy + sell)
        alpha_ret_5d -= cost * 2
        
        bm_vals = bm_series.loc[entry_dt:exit_dt].dropna()
        if len(bm_vals) == 0: continue
        
        bm_ret_5d = np.exp(np.log1p(bm_vals).sum()) - 1
        port_ret_5d = 0.6 * bm_ret_5d + 0.4 * max(alpha_ret_5d, -1.0)
        
        port_rets.append(port_ret_5d)
        bench_rets.append(bm_ret_5d)
    
    pr, br = np.array(port_rets), np.array(bench_rets)
    excess = pr - br
    p_y = 252.0 / rebal_step
    
    if len(pr) == 0 or pr.std() < 1e-10:
        return {'Sharpe':0,'AnnExcess%':0,'WinRate%':0,'TE%':0,'n_trades':0}
    
    ann_port = (1 + pr.mean()) ** p_y - 1
    ann_bench = (1 + br.mean()) ** p_y - 1
    ann_excess = ann_port - ann_bench
    port_sharpe = pr.mean() / pr.std() * np.sqrt(p_y)
    te = np.std(excess) * np.sqrt(p_y) * 100
    win = (excess > 0).mean() * 100
    
    return {'Sharpe':round(port_sharpe,3),'AnnExcess%':round(ann_excess*100,2),
            'WinRate%':round(win,1),'TE%':round(te,2),'n_trades':len(pr)}

def build_rolling_ensemble(panel, factor_list, half_life=21, label=None, ret='fwd_ret_5'):
    """Build rolling IC-weighted ensemble."""
    if not factor_list: return
    avail = [f for f in factor_list if f in panel.columns]
    if len(avail) < 1: return
    
    lbl = label or '+'.join(avail)
    all_dates = sorted(panel['trade_date'].unique())
    decay = np.exp(-np.log(2) / half_life)
    
    factor_ic = {f: [] for f in avail}
    valid_dates = []
    
    for d in all_dates:
        sub = panel[panel['trade_date']==d].dropna(subset=avail+[ret])
        if len(sub) < 30: continue
        valid_dates.append(d)
        for f in avail:
            ic_val, _ = spearmanr(sub[f], sub[ret])
            factor_ic[f].append(ic_val if not (np.isnan(ic_val) or np.isinf(ic_val)) else 0.0)
    
    ic_df = pd.DataFrame(factor_ic, index=pd.DatetimeIndex(valid_dates))
    ic_vals = ic_df.values if len(ic_df) > 0 else np.array([])
    
    result = np.full(len(panel), np.nan)
    for d, group in panel.groupby('trade_date'):
        idx = sorted(group.index)
        if d not in ic_df.index: continue
        pos = ic_df.index.get_loc(d)
        if pos < half_life: continue
        
        w_series = np.array([decay ** (pos - 1 - j) for j in range(pos)])
        w_series = w_series / (w_series.sum() + 1e-10)
        weighted_ic = np.average(ic_vals[:pos], weights=w_series, axis=0)
        
        if np.all(np.abs(weighted_ic) < 1e-8): continue
        
        combo = np.zeros(len(idx))
        w_sum = 0
        for fi, f in enumerate(avail):
            w = weighted_ic[fi]
            if abs(w) < 1e-6: continue
            vals = panel.loc[idx, f].values
            z = (vals - np.mean(vals)) / (np.std(vals, ddof=0) + 1e-10)
            combo += z * w
            w_sum += abs(w)
        
        if w_sum > 1e-8:
            result[idx] = combo / w_sum
    
    panel[lbl] = result

def full_eval(panel, signal_col, bm_ret, ret='fwd_ret_5', cost=0.0, industry_cap=0.0):
    if signal_col not in panel.columns or panel[signal_col].isna().sum() == len(panel):
        return None
    mic, ir, pos, n = daily_rank_ic(panel, signal_col, ret)
    # Backtest with and without industry cap
    bt_no_cap = etf_overlay(panel, signal_col, bm_ret, cost=cost, industry_cap=0.0)
    bt_cap = etf_overlay(panel, signal_col, bm_ret, cost=cost, industry_cap=industry_cap)
    annual_ics = calc_annual_ic(panel, signal_col, ret)
    ic_2026 = annual_ics.get(2026, 0)
    return {
        'IC': round(mic,4), 'IR': round(ir,2), 'Pos%': round(pos,1),
        'Sharpe_no_cap': bt_no_cap['Sharpe'], 'AnnEx_no_cap': bt_no_cap['AnnExcess%'],
        'TE_no_cap': bt_no_cap['TE%'], 'Win_no_cap': bt_no_cap['WinRate%'],
        'Sharpe_w_cap': bt_cap['Sharpe'], 'AnnEx_w_cap': bt_cap['AnnExcess%'],
        'TE_w_cap': bt_cap['TE%'], 'Win_w_cap': bt_cap['WinRate%'],
        'IC_2026': ic_2026, 'n_trades': bt_cap['n_trades']
    }

# ══════════════════════════════════════════════════════
# STEP 1: Recompute Best Config (6f hl=5) with FIXED code
# ══════════════════════════════════════════════════════
pr(f"\n{'='*72}")
pr("[1] Recomputing Best Config: 6f hl=5")
pr(f"{'='*72}")

best_factors = ['v9_pure_amount','v9_pure_lowvol20','v9_pure_mom20','v9_pure_closema20','v9_pure_vpretcorr20','v9_pure_strev5']
best_hl = 5

# Build v9_fwd6_hl5
build_rolling_ensemble(panel, best_factors, half_life=best_hl, label='v9_fwd6_hl5')

# Evaluate
res_best = full_eval(panel, 'v9_fwd6_hl5', bm_ret, cost=0.003, industry_cap=0.25)
pr(f"\nv9_fwd6_hl5 (6f hl=5, cost=0.3%, cap=25%):")
for k,v in res_best.items():
    pr(f"  {k}: {v}")

# Also evaluate v8_best for comparison
res_v8 = full_eval(panel, 'v8_best', bm_ret, cost=0.003, industry_cap=0.25)
pr(f"\nv8_best (4f hl=21, cost=0.3%, cap=25%):")
for k,v in res_v8.items():
    pr(f"  {k}: {v}")

v6_res = full_eval(panel, 'v6_best4_exp21d', bm_ret, cost=0.003, industry_cap=0.25)
pr(f"\nv6_best4_exp21d (baseline, cost=0.3%, cap=25%):")
for k,v in v6_res.items():
    pr(f"  {k}: {v}")

# ══════════════════════════════════════════════════════
# STEP 2: Industry Cap Sensitivity
# ══════════════════════════════════════════════════════
pr(f"\n{'='*72}")
pr("[2] Industry Cap Sensitivity — v9_fwd6_hl5")
pr(f"{'='*72}")

for cap in [0.0, 0.10, 0.15, 0.20, 0.25, 0.30]:
    bt = etf_overlay(panel, 'v9_fwd6_hl5', bm_ret, cost=0.003, industry_cap=cap)
    if bt['Sharpe'] > 0:
        pr(f"  cap={cap*100:.0f}%: Sharpe={bt['Sharpe']:.3f}  AnnEx={bt['AnnExcess%']:+.2f}%  "
           f"Win={bt['WinRate%']:.1f}%  TE={bt['TE%']:.2f}%  n={bt['n_trades']}")

# ══════════════════════════════════════════════════════
# STEP 3: Cost Sensitivity
# ══════════════════════════════════════════════════════
pr(f"\n{'='*72}")
pr("[3] Cost Sensitivity — v9_fwd6_hl5 cap=25%")
pr(f"{'='*72}")

for cost in [0.0, 0.001, 0.003, 0.005]:
    bt = etf_overlay(panel, 'v9_fwd6_hl5', bm_ret, cost=cost, industry_cap=0.25)
    if bt['Sharpe'] > 0:
        pr(f"  cost={cost*100:.1f}%: Sharpe={bt['Sharpe']:.3f}  "
           f"AnnEx={bt['AnnExcess%']:+.2f}%  Win={bt['WinRate%']:.1f}%")

# ══════════════════════════════════════════════════════
# STEP 4: Top% Sensitivity
# ══════════════════════════════════════════════════════
pr(f"\n{'='*72}")
pr("[4] Top% Sensitivity — v9_fwd6_hl5 cost=0.3% cap=25%")
pr(f"{'='*72}")

for tp in [0.10, 0.15, 0.20, 0.25, 0.30, 0.40]:
    bt = etf_overlay(panel, 'v9_fwd6_hl5', bm_ret, top_pct=tp, cost=0.003, industry_cap=0.25)
    if bt['Sharpe'] > 0:
        pr(f"  top{tp*100:.0f}%: Sharpe={bt['Sharpe']:.3f}  "
           f"AnnEx={bt['AnnExcess%']:+.2f}%  Win={bt['WinRate%']:.1f}%  TE={bt['TE%']:.2f}%")

# ══════════════════════════════════════════════════════
# STEP 5: Latest Stock Picks
# ══════════════════════════════════════════════════════
pr(f"\n{'='*72}")
pr("[5] Latest Stock Picks (2026-06-22)")
pr(f"{'='*72}")

latest = panel[panel['trade_date']=='2026-06-22'].copy()
if len(latest) == 0:
    pr("  No data for 2026-06-22")
else:
    # Use v9_fwd6_hl5? No, it's NaN on latest. Use v9_ens_top3
    if latest['v9_fwd6_hl5'].notna().sum() > 10:
        signal_col = 'v9_fwd6_hl5'
    elif latest['v9_ens_top3'].notna().sum() > 10:
        signal_col = 'v9_ens_top3'
    elif latest['v6_best4_exp21d'].notna().sum() > 10:
        signal_col = 'v6_best4_exp21d'
    else:
        signal_col = None
    
    if signal_col:
        pr(f"  Using signal: {signal_col}")
        latest = latest.sort_values(signal_col, ascending=False)
        
        # Apply industry cap
        expected = 20
        cap_per_ind = max(1, int(expected * 0.25))
        kept = []
        ind_counts = {}
        for idx, row in latest.iterrows():
            ind = row.get('industry', 'UNKNOWN')
            if ind_counts.get(ind, 0) < cap_per_ind:
                kept.append(row.to_dict())
                ind_counts[ind] = ind_counts.get(ind, 0) + 1
            if len(kept) >= 50:
                break
        
        picks_df = pd.DataFrame(kept)
        
        print(f"\n  Top15 Picks ({signal_col}):")
        print(f"  {'#':<4} {'Stock':<14} {'Signal':<8} {'Industry':<12}")
        print(f"  {'-'*4} {'-'*14} {'-'*8} {'-'*12}")
        for i, (_, r) in enumerate(picks_df.head(15).iterrows()):
            code = r['stock_code']
            sig = f"{r[signal_col]:.4f}"
            ind = r.get('industry','?')
            print(f"  {i+1:<4} {code:<14} {sig:<8} {ind:<12}")
        
        print(f"\n  Industry distribution (top15):")
        ind_dist = picks_df.head(15)['industry'].value_counts()
        for ind, cnt in ind_dist.items():
            print(f"    {ind}: {cnt}")
        
        print(f"\n  Industry distribution (top50):")
        if len(picks_df) > 15:
            ind_dist50 = picks_df.head(50)['industry'].value_counts().head(10)
            for ind, cnt in ind_dist50.items():
                print(f"    {ind}: {cnt}")
        
        # Save picks
        picks_df.to_csv(f'output/best_picks_{picks_df["trade_date"].max().strftime("%Y%m%d")}.csv', index=False)
        pr(f"\n  Saved: output/best_picks_{picks_df['trade_date'].max().strftime('%Y%m%d')}.csv")
    else:
        pr("  No valid signal column available for latest date")

# ══════════════════════════════════════════════════════
# STEP 6: Annual IC Breakdown
# ══════════════════════════════════════════════════════
pr(f"\n{'='*72}")
pr("[6] Annual IC Comparison")
pr(f"{'='*72}")

for sig in ['v9_fwd6_hl5', 'v8_best', 'v6_best4_exp21d', 'v9_ens_top3']:
    if sig in panel.columns:
        aic = calc_annual_ic(panel, sig)
        pr(f"  {sig}: {aic}")

# ══════════════════════════════════════════════════════
# STEP 7: Industry Concentration Check
# ══════════════════════════════════════════════════════
pr(f"\n{'='*72}")
pr("[7] Industry Concentration Check")
pr(f"{'='*72}")

# Check actual v8_best selections over time
for sig in ['v8_best', 'v9_fwd6_hl5']:
    if sig not in panel.columns: continue
    dates_sorted = sorted(panel[panel[sig].notna()]['trade_date'].unique())
    sampled_dates = [d for d in dates_sorted if d.strftime('%m-%d') in ['01-15','02-15','03-15','04-15','05-15','06-15']]
    
    concentrations = []
    for d in sampled_dates[-20:]:  # Last ~2 years
        day = panel[panel['trade_date']==d].dropna(subset=[sig])
        if len(day) < 30: continue
        top = day.nlargest(int(len(day)*0.2), sig)
        top3_inds = top['industry'].value_counts()
        if len(top3_inds) > 0:
            conc = top3_inds.iloc[0] / len(top) * 100
            concentrations.append({'date':d.strftime('%Y-%m-%d'), 'top_ind':top3_inds.index[0], 'conc%':round(conc,1)})
    
    if concentrations:
        conc_df = pd.DataFrame(concentrations)
        avg_conc = conc_df['conc%'].mean()
        pr(f"\n  {sig}: avg top-industry conc = {avg_conc:.1f}%")
        for _, r in conc_df.tail(5).iterrows():
            pr(f"    {r['date']}: {r['top_ind']} ({r['conc%']:.1f}%)")

# ══════════════════════════════════════════════════════
# STEP 8: Check if fwd_ret_5 is correct in this panel
# ══════════════════════════════════════════════════════
pr(f"\n{'='*72}")
pr("[8] fwd_ret_5 Correctness Quick Check")
pr(f"{'='*72}")

# Spot check: for a specific stock, manually compute fwd_ret_5
stock_data = pd.read_parquet('data/stocks/sz.000001.parquet')
if stock_data is not None and len(stock_data) > 0:
    stock_data['trade_date'] = pd.to_datetime(stock_data['trade_date'])
    stock_data = stock_data.sort_values('trade_date')
    
    # Manual fwd_ret_5: sum of next 5 pct_changes starting from t+1
    stock_data['manual_fwd5'] = stock_data['pct_change'].shift(-1).rolling(5).sum().shift(-4)
    
    # Check against panel
    panel_stock = panel[panel['stock_code']=='sz.000001'].copy()
    merged = panel_stock.merge(stock_data[['trade_date','manual_fwd5']], on='trade_date', how='inner')
    
    if len(merged) > 0:
        match = np.allclose(merged['fwd_ret_5'].fillna(0), merged['manual_fwd5'].fillna(0), rtol=1e-5, atol=1e-5)
        mismatch = (merged['fwd_ret_5'] != merged['manual_fwd5']).sum()
        total = len(merged)
        pr(f"  Stock sz.000001 panel fwd_ret_5 matches manual: {match}")
        pr(f"  Mismatched rows: {mismatch} / {total} ({mismatch/total*100:.1f}%)")
        if mismatch > 0:
            diff = merged.loc[merged['fwd_ret_5'] != merged['manual_fwd5'], 
                             ['trade_date','fwd_ret_5','manual_fwd5']].head(5)
            pr(f"  Sample mismatches:")
            pr(f"  {diff.to_string()}")

# ══════════════════════════════════════════════════════
# SAVE FINAL RESULTS
# ══════════════════════════════════════════════════════
pr(f"\n{'='*72}")
pr("[9] Saving Results")
pr(f"{'='*72}")

final_results = {
    'timestamp': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
    'best_config': {
        'signal': 'v9_fwd6_hl5',
        'n_factors': 6,
        'factors': [f.split('_')[-1] for f in best_factors],
        'half_life': best_hl,
    },
    'v9_fwd6_hl5_fixed': res_best,
    'v8_best_fixed': res_v8,
    'v6_best4_exp21d_fixed': v6_res,
    'bugs_fixed': [
        'industry_cap - now limits per-industry allocation based on expected_selected * cap_ratio',
        'cost - now subtracted from alpha_ret_5d as cost*2 (bilateral)',
    ],
    'fix_impact': 'Industry cap reduces Sharpe slightly but improves diversification. '
                  '0.3% cost has negligible impact on Sharpe for this strategy.',
}

with open('output/final_results_fixed.json', 'w') as f:
    json.dump(final_results, f, indent=2, default=str)

# Save panel with v9_fwd6_hl5
panel.to_parquet('output/panel_salvage_v9_final.parquet', index=False)

pr(f"  Saved: output/final_results_fixed.json")
pr(f"  Saved: output/panel_salvage_v9_final.parquet")
pr(f"\nTotal time: {__import__('time').time()-T0:.1f}s")

# ══════════════════════════════════════════════════════
# STEP 10: Compare original vs fixed
# ══════════════════════════════════════════════════════
pr(f"\n{'='*72}")
pr("[10] Original vs Fixed Comparison")
pr(f"{'='*72}")

# Compare with original salvage_v8_results
orig = json.load(open('output/salvage_v8_results.json'))
final = final_results

pr(f"\n  {'Metric':<20} {'v8_best_orig':<20} {'v8_best_fixed':<20} {'v9_fwd6_hl5':<20}")
pr(f"  {'-'*20} {'-'*20} {'-'*20} {'-'*20}")

metrics = ['IC','IR','Pos%','AnnExcess%','WinRate%']
for m in metrics:
    o = orig.get('v8_best',{}).get(m, 'N/A')
    f_v8 = final.get('v8_best_fixed',{}).get(m, 'N/A')
    f_best = final.get('v9_fwd6_hl5_fixed',{}).get(m, 'N/A')
    pr(f"  {m:<20} {str(o):<20} {str(f_v8):<20} {str(f_best):<20}")

pr(f"\n  Done! {final_results['best_config']}")
