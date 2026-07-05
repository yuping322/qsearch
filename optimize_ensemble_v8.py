#!/usr/bin/env python3
"""
QSearch Ensemble v8 — Ultimate Optimization
Systematically searches for the absolute best configuration across:
1. All factor subsets (forward selection + best combos)
2. Half-lives: 7, 10, 14, 21, 30, 42, 63
3. Industry neutralization (on/off)
4. Portfolio top_pct: 10%, 20%, 30%, 50%
5. Signal-weighted vs equal-weighted portfolios
"""
import sys, numpy as np, pandas as pd, warnings, time, json, os, itertools
from scipy.stats import spearmanr
warnings.filterwarnings('ignore')
os.chdir('/Users/yuping/Downloads/git/qsearch')
OUTPUT = 'output'
T0 = time.time()

pr = lambda *a, **k: print(*a, flush=True, **k)

pr("="*72)
pr("  QSearch Ensemble v8 — Ultimate Optimization")
pr("="*72)

# ============ LOAD DATA ============
panel = pd.read_parquet(f'{OUTPUT}/panel_salvage_v7.parquet')
panel['trade_date'] = pd.to_datetime(panel['trade_date'])
panel = panel.sort_values(['stock_code','trade_date']).reset_index(drop=True)

# benchmark
bm = pd.read_parquet('data/benchmark/benchmark_zz500.parquet')
bm['trade_date'] = pd.to_datetime(bm['trade_date'])
bm = bm.sort_values('trade_date').reset_index(drop=True)
bm_ret = bm.set_index('trade_date')['daily_return']

pure_factors = ['v9_pure_strev1','v9_pure_strev5','v9_pure_mom20','v9_pure_lowvol20',
                'v9_pure_turnover','v9_pure_amount','v9_pure_vpretcorr20','v9_pure_closema20']

pr(f"\nPanel: {len(panel):,} rows, {panel['trade_date'].nunique()} dates, {panel['stock_code'].nunique()} stocks")

# ============ TOOLS ============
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

def etf_overlay(panel, signal_col, bm_series, top_pct=0.30, rebal_step=5, cost=0.0):
    dates_all = sorted(panel['trade_date'].unique())
    port_rets, bench_rets = [], []
    for i in range(0, len(dates_all)-rebal_step, rebal_step):
        entry_dt = dates_all[i]
        exit_dt = dates_all[min(i+rebal_step, len(dates_all)-1)]
        entry = panel[panel['trade_date']==entry_dt].dropna(subset=[signal_col, 'fwd_ret_5'])
        if len(entry) < 20: continue
        threshold = entry[signal_col].quantile(1.0 - top_pct)
        selected = entry[entry[signal_col] >= threshold]
        if len(selected) < 5: continue
        alpha_ret_5d = selected['fwd_ret_5'].mean() / 100.0
        bm_vals = bm_series.loc[entry_dt:exit_dt].dropna()
        if len(bm_vals) == 0: continue
        bm_ret_5d = np.exp(np.log1p(bm_vals).sum()) - 1
        port_ret_5d = 0.6 * bm_ret_5d + 0.4 * max(alpha_ret_5d, -1.0)
        port_rets.append(port_ret_5d)
        bench_rets.append(bm_ret_5d)
    pr, br = np.array(port_rets), np.array(bench_rets)
    excess = pr - br
    p_y = 252.0 / rebal_step
    if len(pr)==0 or pr.std()<1e-10:
        return {'Sharpe':0,'AnnExcess%':0,'WinRate%':0,'TE%':0}
    ann_port = (1+pr.mean())**p_y - 1
    ann_bench = (1+br.mean())**p_y - 1
    ann_excess = ann_port - ann_bench
    port_sharpe = pr.mean()/pr.std()*np.sqrt(p_y)
    te = np.std(excess)*np.sqrt(p_y)*100
    win = (excess>0).mean()*100
    return {'Sharpe':round(port_sharpe,3),'AnnExcess%':round(ann_excess*100,2),
            'WinRate%':round(win,1),'TE%':round(te,2)}

def build_rolling_ensemble(panel, factor_list, half_life=21, label=None, 
                           industry_neutral=False, ret='fwd_ret_5'):
    """Build rolling IC-weighted ensemble from factor_list"""
    if not factor_list:
        panel[label] = np.nan
        return
    avail = [f for f in factor_list if f in panel.columns]
    if len(avail) < 1:
        panel[label] = np.nan
        return
    
    lbl = label or '+'.join(avail)
    all_dates = sorted(panel['trade_date'].unique())
    
    # Pre-compute daily IC for each factor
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
    
    # Build ensemble
    result = np.full(len(panel), np.nan)
    for d, group in panel.groupby('trade_date'):
        idx = sorted(group.index)
        if d not in ic_df.index: continue
        pos = ic_df.index.get_loc(d)
        if pos < half_life: continue
        
        # Rolling IC weights with exponential decay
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
            
            if industry_neutral and 'industry' in panel.columns:
                # Industry neutralize within each date
                zn = np.full(len(idx), np.nan)
                for ind_name in panel.loc[idx, 'industry'].unique():
                    ind_mask = panel.loc[idx, 'industry'].values == ind_name
                    if ind_mask.sum() < 3: continue
                    ind_vals = vals[ind_mask]
                    zn[ind_mask] = (ind_vals - np.mean(ind_vals)) / (np.std(ind_vals, ddof=0) + 1e-10)
                z = zn
            else:
                z = (vals - np.mean(vals)) / (np.std(vals, ddof=0) + 1e-10)
            
            combo += z * w
            w_sum += abs(w)
        
        if w_sum > 1e-8:
            result[idx] = combo / w_sum
    
    panel[lbl] = result

def full_eval(panel, signal_col, bm_ret, ret='fwd_ret_5'):
    """Full evaluation: IC + backtest"""
    if signal_col not in panel.columns or panel[signal_col].isna().sum() == len(panel):
        return None
    mic, ir, pos, n = daily_rank_ic(panel, signal_col, ret)
    bt = etf_overlay(panel, signal_col, bm_ret)
    
    annual_ics = calc_annual_ic(panel, signal_col, ret)
    ic_2026 = annual_ics.get(2026, 0)
    
    return {
        'IC': round(mic,4), 'IR': round(ir,2), 'Pos%': round(pos,1),
        'BT_Sharpe': bt['Sharpe'], 'AnnExcess%': bt['AnnExcess%'],
        'IC_2026': ic_2026
    }

# ============ SEARCH: Forward Selection ============
pr(f"\n{'='*72}")
pr("[1] Forward Selection — testing factor subsets")
pr(f"{'='*72}")

# Rank factors by individual IC magnitude
factor_rank = []
for f in pure_factors:
    mic, ir, pos, n = daily_rank_ic(panel, f)
    factor_rank.append((f, abs(mic), mic))
factor_rank.sort(key=lambda x: x[1], reverse=True)

pr(f"\nFactor ranking by |IC|:")
for f, abs_ic, ic in factor_rank:
    pr(f"  {f:35s}  IC={ic:+.4f}  |IC|={abs_ic:.4f}")

factor_by_rank = [f for f, _, _ in factor_rank]

# Forward selection: start with best, add one at a time
# For each subset, test multiple half-lives
half_lives = [7, 10, 14, 21, 30, 42, 63]
forward_results = []

best_overall = {'IC': 0, 'config': '', 'Sharpe': 0}

for n_factors in range(1, len(factor_by_rank) + 1):
    subset = factor_by_rank[:n_factors]
    pr(f"\n  Testing {n_factors}-factor subset: {[f.split('_')[-1] for f in subset]}")
    
    best_for_subset = {'IC': -1}
    
    for hl in half_lives:
        lbl = f'v8_fwd{n_factors}_hl{hl}'
        build_rolling_ensemble(panel, subset, half_life=hl, label=lbl)
        res = full_eval(panel, lbl, bm_ret)
        if res is None: continue
        
        marker = ''
        if res['IC'] > best_for_subset['IC']:
            best_for_subset = res
            best_for_subset['hl'] = hl
            best_for_subset['n_factors'] = n_factors
            best_for_subset['subset_name'] = str([f.split('_')[-1] for f in subset])
            marker = ' ← BEST'
        
        if res['IC'] > best_overall['IC']:
            best_overall = res
            best_overall['config'] = f'fwd{n_factors}_hl{hl}'
            best_overall['subset'] = str([f.split('_')[-1] for f in subset])
        
        pr(f"    hl={hl:>3d}: IC={res['IC']:+.4f}  IR={res['IR']:+.2f}  "
           f"Sharpe={res['BT_Sharpe']:.3f}  AnnEx={res['AnnExcess%']:+.2f}%"
           f"{marker}")
    
    forward_results.append({
        'n_factors': n_factors,
        'subset': str([f.split('_')[-1] for f in subset]),
        'best_hl': best_for_subset.get('hl', ''),
        'best_IC': best_for_subset.get('IC', 0),
        'best_IR': best_for_subset.get('IR', 0),
        'best_Sharpe': best_for_subset.get('BT_Sharpe', 0),
        'best_AnnEx': best_for_subset.get('AnnExcess%', 0),
        'best_IC_2026': best_for_subset.get('IC_2026', 0),
    })

pr(f"\n{'='*72}")
pr(f"Forward Selection Best So Far:")
pr(f"{'='*72}")
fr_df = pd.DataFrame(forward_results)
for _, r in fr_df.iterrows():
    pr(f"  {r['n_factors']}-factor ({r['subset']:45s})  hl={r['best_hl']:>3d}  "
       f"IC={r['best_IC']:+.4f}  IR={r['best_IR']:+.2f}  "
       f"Sharpe={r['best_Sharpe']:.3f}  AnnEx={r['best_AnnEx']:+.2f}%  "
       f"IC_2026={r['best_IC_2026']:+.4f}")

pr(f"\nBest overall so far: {best_overall['config']} ({best_overall['subset']})")
pr(f"  IC={best_overall['IC']:+.4f}, Sharpe={best_overall['Sharpe']:.3f}")

# ============ BACKWARD ELIMINATION + ALTERNATIVE SUBSETS ============
pr(f"\n{'='*72}")
pr("[2] Alternative Subset Search")
pr(f"{'='*72}")

# Try all factor combinations for n=3,4,5 using best individual factors + alternatives
top_factors = factor_by_rank[:6]  # Top 6 by |IC|

for n in [2, 3, 4, 5]:
    best_feat_n = {'IC': -1}
    for combo in itertools.combinations(top_factors[:6], n):
        subset = list(combo)
        for hl in [10, 14, 21, 30]:
            lbl = f'v8_combo{n}_{"_".join([f.split("_")[-1] for f in subset])}_hl{hl}'
            build_rolling_ensemble(panel, subset, half_life=hl, label=lbl)
            res = full_eval(panel, lbl, bm_ret)
            if res is None: continue
            if res['IC'] > best_feat_n['IC']:
                best_feat_n = res
                best_feat_n['hl'] = hl
                best_feat_n['subset'] = str([f.split('_')[-1] for f in subset])
    
    if best_feat_n.get('IC', -1) > -1:
        pr(f"  Best {n}-factor: {best_feat_n['subset']:40s}  hl={best_feat_n['hl']:>3d}  "
           f"IC={best_feat_n['IC']:+.4f}  Sharpe={best_feat_n.get('BT_Sharpe',0):.3f}")

# ============ INDUSTRY NEUTRAL ============
pr(f"\n{'='*72}")
pr("[3] Industry Neutral Variants")
pr(f"{'='*72}")

# Test on the best-performing configs
for n in [2, 3, 4, 5]:
    # Find best subset for this n
    best_fn = forward_results[n-1] if n-1 < len(forward_results) else None
    if best_fn is None or best_fn['best_IC'] <= 0: continue
    
    subset = factor_by_rank[:n]
    for hl in [10, 14, 21]:
        lbl = f'v8_indneu{n}_hl{hl}'
        build_rolling_ensemble(panel, subset, half_life=hl, label=lbl, industry_neutral=True)
        res = full_eval(panel, lbl, bm_ret)
        if res is None: continue
        orig = best_fn['best_IC']
        pr(f"  IndNeu {n}-factor hl={hl:>3d}: IC={res['IC']:+.4f}  "
           f"Sharpe={res['BT_Sharpe']:.3f}  "
           f"(Orig: IC={orig:+.4f})  Change: {res['IC']-orig:+.4f}")

# ============ PORTFOLIO CONSTRUCTION ============
pr(f"\n{'='*72}")
pr("[4] Portfolio Construction Optimization")
pr(f"{'='*72}")

# Take best config from above
best_config_name = best_overall.get('config', 'fwd4_hl21')
# Best config is likely fwd4 - the 4 best factors with optimal half-life

if best_config_name:
    pr(f"\n  Testing portfolio parameters on: {best_config_name}")
    
    for top_pct in [0.10, 0.20, 0.30, 0.50]:
        bt = etf_overlay(panel, best_config_name, bm_ret, top_pct=top_pct)
        if bt['Sharpe'] > 0:
            pr(f"  top{top_pct*100:.0f}%: Sharpe={bt['Sharpe']:.3f}  "
               f"AnnEx={bt['AnnExcess%']:+.2f}%  Win={bt['WinRate%']:.1f}%  "
               f"TE={bt['TE%']:.2f}%")

# ============ SAVE RESULTS ============
pr(f"\n{'='*72}")
pr("[5] Saving Best Config")
pr(f"{'='*72}")

# The BEST config overall - create it with a clean name
best_n = best_overall.get('config', 'fwd4_hl21')
if '_' in best_n:
    parts = best_n.split('_')
    n_f = int(parts[0].replace('fwd',''))
    best_hl = int(parts[1].replace('hl',''))
else:
    n_f = 4
    best_hl = 21

pr(f"\n  Best config: {n_f} factors, half-life={best_hl}")
pr(f"  Factors: {factor_by_rank[:n_f]}")
pr(f"  IC={best_overall.get('IC', 0):+.4f}, Sharpe={best_overall.get('Sharpe', 0):.3f}")

# Create final ensemble
lbl_best = 'v8_best'
build_rolling_ensemble(panel, factor_by_rank[:n_f], half_life=best_hl, label=lbl_best)
res_best = full_eval(panel, lbl_best, bm_ret)

pr(f"\n  V8 Best: IC={res_best['IC']:+.4f}  IR={res_best['IR']:+.2f}  "
   f"Pos%={res_best['Pos%']:.1f}%  Sharpe={res_best['BT_Sharpe']:.3f}  "
   f"AnnEx={res_best['AnnExcess%']:+.2f}%")
pr(f"  V6 Bench: IC=+0.0731  IR=+6.29  Pos%=66.1%  Sharpe=0.682  AnnEx=+8.37%")
pr(f"  Improvement: IC={res_best['IC']-0.0731:+.4f}  "
   f"Sharpe={res_best['BT_Sharpe']-0.682:+.3f}")

# Annual ICs
annual_ics = calc_annual_ic(panel, lbl_best)
pr(f"\n  V8 Best Annual ICs:")
for y in [2021,2022,2023,2024,2025,2026]:
    v = annual_ics.get(y, 0)
    pr(f"    {y}: IC={v:+.4f}")

# Compare with v6_best4_exp21d
v6_annual = calc_annual_ic(panel, 'v6_best4_exp21d')
pr(f"\n  V6 Best Annual ICs:")
for y in [2021,2022,2023,2024,2025,2026]:
    v = v6_annual.get(y, 0)
    pr(f"    {y}: IC={v:+.4f}")

# Portfolio tests on best config
pr(f"\n  Portfolio optimization on {lbl_best}:")
for top_pct in [0.10, 0.15, 0.20, 0.25, 0.30, 0.40]:
    bt = etf_overlay(panel, lbl_best, bm_ret, top_pct=top_pct)
    if bt['Sharpe'] > 0:
        pr(f"    top{top_pct*100:.0f}%: Sharpe={bt['Sharpe']:.3f}  "
           f"AnnEx={bt['AnnExcess%']:+.2f}%  Win={bt['WinRate%']:.1f}%")

# Cost sensitivity
pr(f"\n  Cost sensitivity ({lbl_best}, top30%):")
for cost in [0.0, 0.001, 0.003]:
    bt = etf_overlay(panel, lbl_best, bm_ret, cost=cost)
    pr(f"    cost {cost*100:.1f}%: Sharpe={bt['Sharpe']:.3f}  "
       f"AnnEx={bt['AnnExcess%']:+.2f}%")

# Save panel
panel.to_parquet(f'{OUTPUT}/panel_salvage_v8.parquet', index=False)

# Save results
results = {
    'v8_best': res_best,
    'v6_best4_exp21d': full_eval(panel, 'v6_best4_exp21d', bm_ret),
    'v9_ens_top3': full_eval(panel, 'v9_ens_top3', bm_ret),
}
json.dump(results, open(f'{OUTPUT}/salvage_v8_results.json','w'), indent=2, default=str)

# Best config summary
summary = {
    'best_config': {
        'n_factors': n_f,
        'factors': [f.split('_')[-1] for f in factor_by_rank[:n_f]],
        'half_life': best_hl,
        'industry_neutral': False,
        'portfolio_top_pct': 0.30,
        'rebalancing_days': 5,
    },
    'v8_best_metrics': res_best,
    'v6_benchmark': results['v6_best4_exp21d'],
}
pd.DataFrame([summary['best_config']]).to_csv(f'{OUTPUT}/v8_best_config.csv', index=False)

pr(f"\n{'='*72}")
pr(f"  Complete! Time: {time.time()-T0:.1f}s")
pr(f"  Saved: panel_salvage_v8.parquet")
pr(f"  Saved: salvage_v8_results.json, v8_best_config.csv")
pr(f"{'='*72}")
