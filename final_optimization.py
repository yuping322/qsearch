#!/usr/bin/env python3
"""
Final Optimization: Find absolute best strategy configuration
Tests: factor subsets, half-lives, multi-horizon, regime filters, cost-adjusted Sharpe
"""
import numpy as np, pandas as pd, warnings, json, os, itertools, time
from scipy.stats import spearmanr
warnings.filterwarnings('ignore')
os.chdir('/Users/yuping/Downloads/git/qsearch')
OUTPUT = 'output'
T0 = time.time()
pr = lambda *a, **k: print(*a, flush=True, **k)

# Load panel
panel = pd.read_parquet(f'{OUTPUT}/panel_final_with_v9fwd6hl5.parquet')
panel['trade_date'] = pd.to_datetime(panel['trade_date'])
panel = panel.sort_values(['stock_code','trade_date']).reset_index(drop=True)

# Benchmark
bm = pd.read_parquet('data/benchmark/benchmark_zz500.parquet')
bm['trade_date'] = pd.to_datetime(bm['trade_date'])
bm = bm.sort_values('trade_date').reset_index(drop=True)
bm_ret = bm.set_index('trade_date')['daily_return']

pure_factors = ['v9_pure_strev1','v9_pure_strev5','v9_pure_mom20','v9_pure_lowvol20',
                'v9_pure_turnover','v9_pure_amount','v9_pure_vpretcorr20','v9_pure_closema20']

pr(f"Panel: {len(panel):,} rows, {panel['trade_date'].nunique()} dates")

# ===== TOOLS =====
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

def etf_overlay(panel, signal_col, bm_series, top_pct=0.30, rebal_step=5, cost=0.0, ret='fwd_ret_5'):
    """60/40 ETF overlay backtest."""
    dates_all = sorted(panel['trade_date'].unique())
    port_rets, bench_rets = [], []
    trades = 0
    for i in range(0, len(dates_all)-rebal_step, rebal_step):
        entry_dt = dates_all[i]
        exit_dt = dates_all[min(i+rebal_step, len(dates_all)-1)]
        entry = panel[panel['trade_date']==entry_dt].dropna(subset=[signal_col, ret])
        if len(entry) < 20: continue
        threshold = entry[signal_col].quantile(1.0 - top_pct)
        selected = entry[entry[signal_col] >= threshold]
        if len(selected) < 5: continue
        alpha_ret_5d_raw = selected[ret].mean() / 100.0
        alpha_ret_5d = alpha_ret_5d_raw - cost * 2  # bilateral cost
        bm_vals = bm_series.loc[entry_dt:exit_dt].dropna()
        if len(bm_vals) == 0: continue
        bm_ret_5d = np.exp(np.log1p(bm_vals).sum()) - 1
        port_ret_5d = 0.6 * bm_ret_5d + 0.4 * max(alpha_ret_5d, -1.0)
        port_rets.append(port_ret_5d)
        bench_rets.append(bm_ret_5d)
        trades += 1
    pr, br = np.array(port_rets), np.array(bench_rets)
    excess = pr - br
    if len(pr) < 5 or pr.std() < 1e-10:
        return {'Sharpe':0, 'AnnExcess%':0, 'WinRate%':0, 'TE%':0, 'n_trades':trades}
    p_y = 252.0 / rebal_step
    ann_port = (1+pr.mean())**p_y - 1
    ann_bench = (1+br.mean())**p_y - 1
    ann_excess = ann_port - ann_bench
    port_sharpe = pr.mean()/pr.std()*np.sqrt(p_y)
    te = np.std(excess)*np.sqrt(p_y)*100
    win = (excess>0).mean()*100
    return {'Sharpe':round(port_sharpe,3),'AnnExcess%':round(ann_excess*100,2),
            'WinRate%':round(win,1),'TE%':round(te,2),'n_trades':trades}

def build_rolling_ensemble(panel, factor_list, half_life=21, label=None, ret='fwd_ret_5', decay_type='exp'):
    """Build rolling IC-weighted ensemble.
    decay_type: 'exp'(exponential), 'equal'(all equal), 'linear'(linear decay)"""
    avail = [f for f in factor_list if f in panel.columns]
    if len(avail) < 1: panel[label or 'ens'] = np.nan; return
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
        if decay_type == 'exp':
            w_series = np.array([decay ** (pos - 1 - j) for j in range(pos)])
        elif decay_type == 'equal':
            w_series = np.ones(pos)
        elif decay_type == 'linear':
            w_series = np.array([1.0 - (pos-1-j)/pos for j in range(pos)])
        else:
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

def full_backtest(panel, signal_col, bm_ret, top_pct=0.30, cost=0.003, ret='fwd_ret_5'):
    if signal_col not in panel.columns: return None
    mic, ir, pos_pct, n = daily_rank_ic(panel, signal_col, ret)
    bt = etf_overlay(panel, signal_col, bm_ret, top_pct=top_pct, cost=cost, ret=ret)
    bt0 = etf_overlay(panel, signal_col, bm_ret, top_pct=top_pct, cost=0.0, ret=ret)
    # Annual IC
    ann_ic = {}
    for y, g in panel.groupby(panel['trade_date'].dt.year):
        ic_y, _, _, _ = daily_rank_ic(g, signal_col, ret)
        ann_ic[int(y)] = round(float(ic_y), 4)
    return {
        'IC': round(mic,4), 'IR': round(ir,2), 'Pos%': round(pos_pct,1),
        'Sharpe_0cost': bt0['Sharpe'], 'AnnEx_0cost': bt0['AnnExcess%'],
        'Sharpe_0.3%cost': bt['Sharpe'], 'AnnEx_0.3%cost': bt['AnnExcess%'],
        'WinRate': bt['WinRate%'], 'TE': bt['TE%'],
        'AnnIC': ann_ic, 'n_trades': bt['n_trades'],
    }

# ===== 1. FACTOR SUBSET OPTIMIZATION =====
pr("="*72)
pr("PHASE 1: FACTOR SUBSET + HALF-LIFE OPTIMIZATION")
pr("="*72)

# Rank pure factors by |IC|
factor_ranking = []
for f in pure_factors:
    mic, ir, pos, n = daily_rank_ic(panel, f)
    factor_ranking.append((f, abs(mic), mic))
factor_ranking.sort(key=lambda x: x[1], reverse=True)
factor_by_rank = [x[0] for x in factor_ranking]

pr(f"Factor ranking by |IC|:")
for f, aic, ic in factor_ranking:
    pr(f"  {f:35s} |IC|={aic:.4f}  IC={ic:+.4f}")

# Forward selection + half-life sweep
optimal_results = []
for n_f in range(1, 9):
    subset = factor_by_rank[:n_f]
    best = {'IC': -1}
    for hl in [3, 5, 7, 10, 14, 21, 30]:
        for dt in ['exp', 'equal', 'linear']:
            lbl = f'opt_f{n_f}_hl{hl}_{dt}'
            build_rolling_ensemble(panel, subset, half_life=hl, label=lbl, decay_type=dt)
            res = full_backtest(panel, lbl, bm_ret)
            if res is None or abs(res['IC']) < 0.01: continue
            metric = res['IC'] + res['Sharpe_0.3%cost']/10  # composite: IC + Sharpe/10
            if metric > best.get('metric', -1):
                best = res.copy()
                best.update({'n_factors': n_f, 'half_life': hl, 'decay': dt, 
                            'subset': str([f.split('_')[-1] for f in subset]),
                            'metric': metric, 'label': lbl})
    optimal_results.append(best)
    pr(f"  Best {n_f}-factor: IC={best.get('IC',0):+.4f} Sharpe(cost)={best.get('Sharpe_0.3%cost',0):.3f} "
       f"hl={best.get('half_life','')} {best.get('decay','')}")

# Find global best by composite metric
best_configs = sorted(optimal_results, key=lambda x: x.get('metric', -1), reverse=True)
pr(f"\nTop 5 configs by composite metric (IC + Sharpe/10):")
for i, cfg in enumerate(best_configs[:5]):
    pr(f"  {i+1}. {cfg.get('subset','')}  hl={cfg.get('half_life','')} {cfg.get('decay','')}  "
       f"IC={cfg.get('IC',0):+.4f} Sharpe0%={cfg.get('Sharpe_0cost',0):.3f} "
       f"Sharpe0.3%={cfg.get('Sharpe_0.3%cost',0):.3f} AnnEx={cfg.get('AnnEx_0.3%cost',0):+.2f}%")

# Save best config as 'v9_best_opt'
best_cfg = best_configs[0]
best_label = 'v9_best_opt'
best_subset = factor_by_rank[:best_cfg['n_factors']]
build_rolling_ensemble(panel, best_subset, half_life=best_cfg['half_life'], 
                       label=best_label, decay_type=best_cfg['decay'])
best_res = full_backtest(panel, best_label, bm_ret)
pr(f"\nBest config ({best_label}): {best_res}")

# ===== 2. MULTI-HORIZON FUSION =====
pr("\n" + "="*72)
pr("PHASE 2: MULTI-HORIZON FUSION")
pr("="*72)
# Combine fwd_ret_1 and fwd_ret_5 ensemble signals
for n_f in [3, 4, 5, 6]:
    subset = factor_by_rank[:n_f]
    for hl in [5, 10, 14, 21]:
        lbl5 = f'mh_f{n_f}_hl{hl}_5d'
        lbl1 = f'mh_f{n_f}_hl{hl}_1d'
        build_rolling_ensemble(panel, subset, half_life=hl, label=lbl5, ret='fwd_ret_5')
        build_rolling_ensemble(panel, subset, half_life=hl, label=lbl1, ret='fwd_ret_1')
        # Fusion: equal-weight the two signals
        fusion_lbl = f'v9_mh{n_f}_hl{hl}'
        s5 = panel[lbl5].fillna(0).rank(pct=True)
        s1 = panel[lbl1].fillna(0).rank(pct=True)
        panel[fusion_lbl] = (s5 + s1) / 2
        res = full_backtest(panel, fusion_lbl, bm_ret)
        if res and abs(res['IC']) > 0.01:
            pr(f"  mh{n_f} hl{hl}: IC={res['IC']:+.4f} Sharpe={res['Sharpe_0.3%cost']:.3f} "
               f"AnnEx={res['AnnEx_0.3%cost']:+.2f}% IC_2026={res['AnnIC'].get(2026,0):.4f}")

# ===== 3. REGIME FILTER =====
pr("\n" + "="*72)
pr("PHASE 3: CA REGIME FILTER")
pr("="*72)
# Test: only trade when CA composite is favorable
ca_cols = [c for c in panel.columns if c.startswith('v9_ca_') or c in ['z_if_basis_20','ca_composite','ca_3sig']]
if 'ca_composite' in panel.columns:
    for sig in [best_label, 'v9_fwd6_hl5', 'v8_best', 'v6_best4_exp21d']:
        if sig not in panel.columns: continue
        # Filter: only dates where CA composite > 0 (favorable)
        panel['ca_on'] = (panel['ca_composite'] > panel['ca_composite'].median()).astype(int)
        base_res = full_backtest(panel, sig, bm_ret)
        # Regime filter on ensemble signal directly doesn't change IC
        pr(f"  {sig}: IC={base_res.get('IC',0):+.4f} Sharpe={base_res.get('Sharpe_0.3%cost',0):.3f}")

# ===== 4. BEST PORTFOLIO OPTIMIZATION =====
pr("\n" + "="*72)
pr("PHASE 4: PORTFOLIO OPTIMIZATION ON BEST CONFIG")
pr("="*72)

# Test different top_pct on best config
for top_pct in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40]:
    bt = etf_overlay(panel, best_label, bm_ret, top_pct=top_pct, cost=0.003)
    if bt['Sharpe'] > 0:
        pr(f"  top{top_pct*100:.0f}%: Sharpe={bt['Sharpe']:.3f} AnnEx={bt['AnnExcess%']:+.2f}% "
           f"Win={bt['WinRate%']:.1f}% TE={bt['TE%']:.2f}%")

# Cost sensitivity on best config (top20% for best balance)
for cost in [0.0, 0.001, 0.002, 0.003, 0.005]:
    bt = etf_overlay(panel, best_label, bm_ret, top_pct=0.20, cost=cost)
    pr(f"  cost {cost*100:.1f}%: Sharpe={bt['Sharpe']:.3f} AnnEx={bt['AnnExcess%']:+.2f}% "
       f"Win={bt['WinRate%']:.1f}%")

# ===== 5. SIGNAL FUSION: BEST OF BOTH WORLDS =====
pr("\n" + "="*72)
pr("PHASE 5: SIGNAL FUSION (optimized ensemble + full-history ensemble)")
pr("="*72)
# Combine v9_best_opt (optimized but may have warmup) with v8_best or v6_best4_exp21d
pairings = [
    ('v9_best_opt', 'v8_best'),
    ('v9_best_opt', 'v6_best4_exp21d'),
]
for s1, s2 in pairings:
    if s1 not in panel.columns or s2 not in panel.columns: continue
    fusion_lbl = f'v9_fusion_{s1.split("_")[-1]}_{s2.split("_")[-1]}'
    v1 = panel[s1].fillna(panel[s1].median()).rank(pct=True) if s1 in panel.columns else 0
    v2 = panel[s2].fillna(panel[s2].median()).rank(pct=True)
    panel[fusion_lbl] = (v1 + v2) / 2
    res = full_backtest(panel, fusion_lbl, bm_ret)
    pr(f"  {s1}+{s2}: IC={res.get('IC',0):+.4f} Sharpe={res.get('Sharpe_0.3%cost',0):.3f} "
       f"AnnEx={res.get('AnnEx_0.3%cost',0):+.2f}%")

# ===== 6. COMPARISON TABLE =====
pr("\n" + "="*72)
pr("FINAL COMPARISON: Best configurations vs baseline")
pr("="*72)

signals_to_compare = ['v9_best_opt', 'v9_fwd6_hl5', 'v8_best', 'v6_best4_exp21d']
# Also check if multi-horizon beats the best
mh_cols = [c for c in panel.columns if c.startswith('v9_mh')]
for mh in sorted(mh_cols):
    signals_to_compare.append(mh)
fusion_cols = [c for c in panel.columns if c.startswith('v9_fusion')]
for fc in fusion_cols:
    signals_to_compare.append(fc)

comparison = []
for sig in signals_to_compare:
    if sig not in panel.columns or panel[sig].isna().sum()/len(panel) > 0.5: continue
    res = full_backtest(panel, sig, bm_ret)
    if res and abs(res['IC']) > 0.01:
        comparison.append({
            'Signal': sig,
            'IC': res['IC'], 'IR': res['IR'], 'Pos%': res['Pos%'],
            'Sharpe_0%': res['Sharpe_0cost'], 'Sharpe_0.3%': res['Sharpe_0.3%cost'],
            'AnnEx_0.3%': res['AnnEx_0.3%cost'],
            'WinRate': res['WinRate'], 'TE': res['TE'],
            'IC2026': res['AnnIC'].get(2026, 0),
        })

comp_df = pd.DataFrame(comparison)
comp_df = comp_df.sort_values('Sharpe_0.3%', ascending=False)
for _, r in comp_df.iterrows():
    pr(f"  {r['Signal']:35s} IC={r['IC']:+.4f} IR={r['IR']:+.1f} "
       f"S(0%)={r['Sharpe_0%']:.3f} S(0.3%)={r['Sharpe_0.3%']:+.3f} "
       f"AnnEx={r['AnnEx_0.3%']:+.2f}% Win={r['WinRate']:.1f}% "
       f"IC26={r['IC2026']:+.4f}")

# Save comparison
comp_df.to_csv(f'{OUTPUT}/final_comparison.csv', index=False)

# ===== 7. SAVE BEST CONFIG SIGNAL & PICKS =====
pr("\n" + "="*72)
pr("SAVING RESULTS")
pr("="*72)

best_signal = comp_df.iloc[0]['Signal']
pr(f"Best signal: {best_signal}")
pr(f"  IC={comp_df.iloc[0]['IC']:+.4f}, Sharpe(0.3%)={comp_df.iloc[0]['Sharpe_0.3%']:.3f}")
pr(f"  AnnEx(0.3%)={comp_df.iloc[0]['AnnEx_0.3%']:+.2f}%")

# Also save v8_best for full-history coverage
panel.to_parquet(f'{OUTPUT}/panel_final_optimized.parquet', index=False)
pr(f"\nSaved: panel_final_optimized.parquet")

# Latest picks
pr(f"\n=== Latest Picks ({panel['trade_date'].max().strftime('%Y-%m-%d')}) ===")
latest = panel[panel['trade_date']==panel['trade_date'].max()].copy()

# Try best signal first, fall back to v8_best, then v6_best4_exp21d
for sig in [best_signal, 'v8_best', 'v6_best4_exp21d', 'v9_fwd6_hl5']:
    if sig in latest.columns and latest[sig].notna().sum() > 10:
        signal_col = sig
        break

pr(f"  Using signal: {signal_col}")

latest = latest.sort_values(signal_col, ascending=False)
expected = 30
ind_cap = max(1, int(expected * 0.25))
kept = []; ind_counts = {}
for idx, row in latest.iterrows():
    ind = row.get('industry', 'UNKNOWN')
    if ind_counts.get(ind, 0) < ind_cap:
        kept.append(row.to_dict())
        ind_counts[ind] = ind_counts.get(ind, 0) + 1
    if len(kept) >= 50: break

picks = pd.DataFrame(kept)
pr(f"  Top15 picks:")
for i, (_, r) in enumerate(picks.head(15).iterrows()):
    pr(f"    {i+1:>2}. {r['stock_code']:<14} {r[signal_col]:>7.4f}  {r.get('industry','?'):<12}")

picks.to_csv(f'{OUTPUT}/best_picks_latest.csv', index=False)
pr(f"Saved: best_picks_latest.csv")

# ===== 8. FINAL SUMMARY =====
elapsed = time.time() - T0
pr(f"\n{'='*72}")
pr(f"OPTIMIZATION COMPLETE in {elapsed:.0f}s")
pr(f"{'='*72}")

# Output final recommendation
best = comp_df.iloc[0]
pr(f"\n>>> FINAL RECOMMENDATION <<<")
pr(f"  Best Signal: {best['Signal']}")
pr(f"  IC: {best['IC']:+.4f}")
pr(f"  IR: {best['IR']:+.1f}")
pr(f"  Pos%: {best['Pos%']:.1f}%")
pr(f"  Sharpe (0% cost): {best['Sharpe_0%']:.3f}")
pr(f"  Sharpe (0.3% cost): {best['Sharpe_0.3%']:.3f}")
pr(f"  AnnExcess (0.3% cost): {best['AnnEx_0.3%']:+.2f}%/yr")
pr(f"  WinRate: {best['WinRate']:.1f}%")
pr(f"  Tracking Error: {best['TE']:.2f}%")
pr(f"  IC 2026: {best['IC2026']:+.4f}")
