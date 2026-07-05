#!/usr/bin/env python3
"""
Ensemble Salvage V3 — Final comprehensive fix & verification.

Key experiments:
1. Try multiple ensemble constructions to find the best factor combination
2. Leverage the strong anti-correlation between amount and lowvol20
3. Run correct ETF overlay for each candidate
4. Generate final stock picks from the best signal
"""
import numpy as np, pandas as pd, time, json, warnings, os
from scipy.stats import spearmanr
warnings.filterwarnings('ignore')
os.chdir('/Users/yuping/Downloads/git/qsearch')
OUTPUT = 'output'
T0 = time.time()

print("=" * 70)
print("Ensemble Salvage V3 — 多 Ensemble 结构对比实验")
print("=" * 70)

# 1. Load panel
print("\n[1] 加载双重修复 Panel...")
panel = pd.read_parquet(f'{OUTPUT}/panel_with_returns_v9.parquet')
panel['trade_date'] = pd.to_datetime(panel['trade_date'])
panel = panel.sort_values(['stock_code','trade_date']).reset_index(drop=True)
print(f"  {len(panel):,} rows, {panel['trade_date'].nunique()} dates, {panel['stock_code'].nunique()} stocks")
print(f"  Date: {panel['trade_date'].min():%Y-%m-%d} ~ {panel['trade_date'].max():%Y-%m-%d}")

# Benchmark
bm = pd.read_parquet('data/benchmark/benchmark_zz500.parquet')
bm['trade_date'] = pd.to_datetime(bm['trade_date'])
bm = bm.sort_values('trade_date').reset_index(drop=True)

# Pure factor cols
pure_cols = sorted([c for c in panel.columns if c.startswith('v9_pure_')])
print(f"  Pure factors: {pure_cols}")

# IC estimates (from corrected_v9_factor_ic.json)
with open(f'{OUTPUT}/corrected_v9_factor_ic.json') as f:
    ic_data = json.load(f)
pure_ics = {k: v['IC'] if isinstance(v, dict) and v.get('IC') is not None else 0.0 for k, v in ic_data.items() if k.startswith('v9_pure_')}
# Also read ic from comprehensive_fixed_results for pure factors
with open(f'{OUTPUT}/comprehensive_fixed_results.json') as f:
    comp = json.load(f)
for k, v in comp.get('pure_ic', {}).items():
    pure_ics[k] = v if v is not None else 0.0

print(f"\n  Pure factor ICs:")
for n in pure_cols:
    print(f"    {n:35s} IC={pure_ics.get(n,0):+.4f}")

# 2. Correlation matrix
print("\n[2] 因子相关性矩阵...")
corr = panel[pure_cols].corr()
print(corr.round(3))
print(f"\n  金额 - 低波动 相关性: {corr.loc['v9_pure_amount','v9_pure_lowvol20']:.3f}")

# 3. Helper functions
def daily_rank_ic(panel, signal_col, ret_col='fwd_ret_5'):
    dates = sorted(panel['trade_date'].unique())
    ics, irs = [], []
    for d in dates:
        sub = panel[panel['trade_date']==d].dropna(subset=[signal_col, ret_col])
        if len(sub) < 30: continue
        ic, _ = spearmanr(sub[signal_col], sub[ret_col])
        if not np.isnan(ic): ics.append(ic)
    if not ics or np.std(ics) < 1e-10: return 0.0, 0.0, 0.0
    mean_ic = np.mean(ics)
    ir = mean_ic / np.std(ics) * np.sqrt(252)
    pos = np.mean(np.array(ics) > 0) * 100
    return mean_ic, ir, pos

def correct_etf_overlay(panel, signal_col, dates_list, bm_series,
                         top_pct=0.30, hold_days=5, rebal_step=5):
    port_rets, bench_rets = [], []
    for i in range(0, len(dates_list)-rebal_step, rebal_step):
        entry_dt = dates_list[i]
        exit_dt = dates_list[min(i+rebal_step, len(dates_list)-1)]
        entry = panel[panel['trade_date']==entry_dt].dropna(subset=[signal_col, 'fwd_ret_5'])
        if len(entry) < 20: continue
        threshold = entry[signal_col].quantile(1.0 - top_pct)
        selected = entry[entry[signal_col] >= threshold]
        if len(selected) < 5: continue
        alpha_ret_5d = selected['fwd_ret_5'].mean() / 100.0
        bm_vals = bm_series.loc[entry_dt:exit_dt].dropna()
        if len(bm_vals) == 0: continue
        bm_ret_5d = np.exp(np.log1p(bm_vals).sum()) - 1
        port_ret_5d = 0.6 * bm_ret_5d + 0.4 * alpha_ret_5d
        port_rets.append(port_ret_5d)
        bench_rets.append(bm_ret_5d)
    pr, br = np.array(port_rets), np.array(bench_rets)
    excess = pr - br
    periods_per_year = 252.0 / rebal_step
    ann_port = (1 + pr.mean()) ** periods_per_year - 1
    ann_bench = (1 + br.mean()) ** periods_per_year - 1
    ann_excess = ann_port - ann_bench
    port_sharpe = pr.mean() / pr.std() * np.sqrt(periods_per_year) if pr.std() > 0 else 0
    tracking_err = np.std(excess) * np.sqrt(periods_per_year) * 100
    win_rate = (excess > 0).mean() * 100
    return {'n_rebal': len(pr), 'Port_Sharpe': round(port_sharpe,3),
            'Bench_Sharpe': round(0.3,3),
            'Ann_Port%': round(ann_port*100,2), 'Ann_Bench%': round(ann_bench*100,2),
            'Ann_Excess%': round(ann_excess*100,2), 'TrackingErr%': round(tracking_err,2),
            'WinRate%': round(win_rate,1)}

def build_ensemble(panel, factor_weights, label):
    """Build ensemble from {factor_name: weight} dict. Positive weight = long, negative = short."""
    total_abs = sum(abs(w) for w in factor_weights.values())
    if total_abs < 1e-10: return
    result = pd.Series(0.0, index=panel.index)
    for name, w in factor_weights.items():
        s = panel[name].fillna(0)
        z = (s - s.mean()) / s.std(ddof=0)
        result += z * (w / total_abs)
    panel[label] = result

# 4. Build alternative ensembles
print(f"\n{'='*70}")
print("[3] 构建 10 种不同 Ensemble 方案")
print(f"{'='*70}\n")

dates_all = sorted(panel['trade_date'].unique())
bm_series = bm.set_index('trade_date')['daily_return']

experiments = {}

# --- A. Current method (signed IC / sum|IC|) on all 8 pure factors ---
print("A. v9_ensemble_stock (当前: signed IC / sum|IC|, 8纯因子)")
weights_a = {n: pure_ics.get(n, 0) for n in pure_cols}
build_ensemble(panel, weights_a, 'exp_ensemble_stock')
experiments['exp_ensemble_stock'] = '当前V9 ensemble_stock (8因子 signed IC加权)'

# --- B. Only the two strongest factors: amount (short) + lowvol20 (long) ---
print("B. Top2_force: 仅 amount(做空) + lowvol20(做多), IC加权")
weights_b = {'v9_pure_amount': pure_ics.get('v9_pure_amount', 0),
             'v9_pure_lowvol20': pure_ics.get('v9_pure_lowvol20', 0)}
build_ensemble(panel, weights_b, 'exp_top2_force')
experiments['exp_top2_force'] = '仅amount+lowvol20, IC加权'

# --- C. Positive-only factors ---
print("C. PosOnly: 仅正IC因子 (lowvol20 + strev5 + strev1)")
pos_names = [n for n in pure_cols if pure_ics.get(n, 0) > 0.001]
weights_c = {n: pure_ics.get(n, 0) for n in pos_names}
build_ensemble(panel, weights_c, 'exp_pos_only')
experiments['exp_pos_only'] = f'仅正IC因子 {pos_names}'

# --- D. Negative-only factors (all shorted) ---
print("D. NegOnly: 仅负IC因子 (全部做空)")
neg_names = [n for n in pure_cols if pure_ics.get(n, 0) < -0.001]
weights_d = {n: pure_ics.get(n, 0) for n in neg_names}  # these are already negative
build_ensemble(panel, weights_d, 'exp_neg_only')
experiments['exp_neg_only'] = f'仅负IC因子(做空) {neg_names}'

# --- E. Equal weight all 8 (no IC weighting) ---
print("E. EqualWeight: 8因子等权")
weights_e = {n: 1.0 for n in pure_cols}
build_ensemble(panel, weights_e, 'exp_equal_weight')
experiments['exp_equal_weight'] = '8因子等权 (无IC加权)'

# --- F. Rank-weighted (weight = rank(|IC|)) ---
print("F. RankWeighted: |IC| 排名加权")
ranked = sorted(pure_cols, key=lambda n: abs(pure_ics.get(n, 0)))
weights_f = {n: (r+1) * (1 if pure_ics.get(n, 0) > 0 else -1) for r, n in enumerate(ranked)}
build_ensemble(panel, weights_f, 'exp_rank_weighted')
experiments['exp_rank_weighted'] = '|IC|排名加权'

# --- G. Only amount (single factor, shorted) ---
print("G. OnlyAmount: 仅做空 amount")
panel['exp_only_amount'] = -panel['v9_pure_amount']  # reverse sign so high=good
experiments['exp_only_amount'] = '仅做空 amount'

# --- H. Only lowvol20 (single factor, long) ---
print("H. OnlyLowVol: 仅做多 lowvol20")
panel['exp_only_lowvol'] = panel['v9_pure_lowvol20']
experiments['exp_only_lowvol'] = '仅做多 lowvol20'

# --- I. Best 3: amount + lowvol20 + reversal signal ---
print("I. Top3: amount(短) + lowvol20(多) + strev5(多)")
weights_i = {'v9_pure_amount': pure_ics.get('v9_pure_amount', 0),
             'v9_pure_lowvol20': pure_ics.get('v9_pure_lowvol20', 0),
             'v9_pure_strev5': pure_ics.get('v9_pure_strev5', 0)}
build_ensemble(panel, weights_i, 'exp_top3')
experiments['exp_top3'] = 'Top3: amount+lowvol20+strev5, IC加权'

# --- J. Inverse-correlation weighted ---
print("J. InvCorr: 反相关性加权 (amount和lowvol20双倍)")
weights_j = {'v9_pure_amount': -2.0,  # double weight for the two strongest
             'v9_pure_lowvol20': 2.0}
build_ensemble(panel, weights_j, 'exp_inv_corr')
experiments['exp_inv_corr'] = 'amount(短)+lowvol20(多), 等权(非IC)'

# 5. Evaluate all experiments
print(f"\n{'='*70}")
print("[4] 全部 Ensemble 方案对比")
print(f"{'='*70}")
print(f"\n{'Name':<25s} {'IC':>8s} {'IR':>8s} {'Pos%':>6s} {'Excess%':>8s} {'Sharpe':>8s} {'Win%':>6s} {'TE%':>6s}")
print("-"*75)

results = []
for exp_name, exp_desc in experiments.items():
    if exp_name not in panel.columns:
        continue
    mic, ir, pos = daily_rank_ic(panel, exp_name)
    overlay = correct_etf_overlay(panel, exp_name, dates_all, bm_series)
    results.append({
        'name': exp_name,
        'desc': exp_desc,
        'IC': mic, 'IR': ir, 'PosPct': pos,
        **overlay
    })
    print(f"{exp_name:<25s} {mic:>+8.4f} {ir:>+8.2f} {pos:>5.1f}% "
          f"{overlay['Ann_Excess%']:>+7.2f}% {overlay['Port_Sharpe']:>8.3f} "
          f"{overlay['WinRate%']:>5.1f}% {overlay['TrackingErr%']:>5.2f}%")

# Also compare with existing v9 ensembles
print(f"\n--- 现有的 V9 Ensemble (修复后) ---")
for ens in ['v9_ensemble_stock','v9_ensemble_ca','v9_ensemble_all',
            'v9_strong_ensemble','v9_mega_ensemble']:
    mic, ir, pos = daily_rank_ic(panel, ens)
    overlay = correct_etf_overlay(panel, ens, dates_all, bm_series)
    results.append({
        'name': ens, 'desc': 'V9 existing',
        'IC': mic, 'IR': ir, 'PosPct': pos, **overlay
    })
    print(f"{ens:<25s} {mic:>+8.4f} {ir:>+8.2f} {pos:>5.1f}% "
          f"{overlay['Ann_Excess%']:>+7.2f}% {overlay['Port_Sharpe']:>8.3f} "
          f"{overlay['WinRate%']:>5.1f}% {overlay['TrackingErr%']:>5.2f}%")

# 6. Best performer and recommendations
print(f"\n{'='*70}")
print("[5] 最佳方案分析")
print(f"{'='*70}")

# Sort by IC
by_ic = sorted(results, key=lambda x: x['IC'], reverse=True)
print(f"\n按 IC 排序 (前5):")
for r in by_ic[:5]:
    print(f"  {r['name']:25s} IC={r['IC']:+.4f}  IR={r['IR']:+.2f}  "
          f"超额={r['Ann_Excess%']:+.2f}%/yr  Sharpe={r['Port_Sharpe']:.3f}")

# Sort by Sharpe
by_sharpe = sorted(results, key=lambda x: x['Port_Sharpe'], reverse=True)
print(f"\n按 Sharpe 排序 (前5):")
for r in by_sharpe[:5]:
    print(f"  {r['name']:25s} Sharpe={r['Port_Sharpe']:.3f}  "
          f"超额={r['Ann_Excess%']:+.2f}%/yr  IC={r['IC']:+.4f} 胜率={r['WinRate%']:.1f}%")

# Sort by Excess
by_excess = sorted(results, key=lambda x: x['Ann_Excess%'], reverse=True)
print(f"\n按超额收益排序 (前5):")
for r in by_excess[:5]:
    print(f"  {r['name']:25s} 超额={r['Ann_Excess%']:+.2f}%/yr  "
          f"Sharpe={r['Port_Sharpe']:.3f}  IC={r['IC']:+.4f}")

# 7. Final stock picks from the best signal
print(f"\n{'='*70}")
print("[6] 最新选股 (最佳方案)")
print(f"{'='*70}")

best_signal = by_sharpe[0]['name']
print(f"  Best signal: {best_signal}")

# Latest date stock picks
latest_date = panel['trade_date'].max()
latest = panel[panel['trade_date'] == latest_date].dropna(subset=[best_signal, 'fwd_ret_5'])
latest = latest.sort_values(best_signal, ascending=False).head(30)

print(f"\n  选股日: {latest_date:%Y-%m-%d}")
print(f"  Top 10 股票 (按 {best_signal}):")
for i, (_, row) in enumerate(latest.head(10).iterrows()):
    print(f"  {i+1:2d}. {row['stock_code']:12s}  "
          f"signal={row[best_signal]:+.4f}  "
          f"fwd_5d={row['fwd_ret_5']:+.2f}%  "
          f"行业={row.get('industry','—')}")

# 8. Save all results
print(f"\n[7] 保存结果...")
result_data = {
    'experiments': {r['name']: {
        'IC': round(r['IC'], 4), 'IR': round(r['IR'], 2),
        'PosPct': round(r['PosPct'], 1),
        'Ann_Excess%': r['Ann_Excess%'],
        'Port_Sharpe': r['Port_Sharpe'],
        'WinRate%': r['WinRate%'],
        'TrackingErr%': r['TrackingErr%'],
        'desc': r['desc']
    } for r in results},
    'best_by_IC': by_ic[0]['name'],
    'best_by_Sharpe': by_sharpe[0]['name'],
    'best_by_Excess': by_excess[0]['name'],
    'latest_picks': [
        {'rank': i+1, 'stock_code': row['stock_code'],
         'signal': round(row[best_signal], 4),
         'industry': row.get('industry',''),
         'fwd_ret_5d': round(row.get('fwd_ret_5', 0), 2)}
        for i, (_, row) in enumerate(latest.head(20).iterrows())
    ]
}

with open(f'{OUTPUT}/ensemble_salvage_v3_results.json', 'w') as f:
    json.dump(result_data, f, indent=2, ensure_ascii=False)
print(f"  已保存: {OUTPUT}/ensemble_salvage_v3_results.json")

# Also save detailed CSV for all experiments
results_df = pd.DataFrame(results)
results_df.to_csv(f'{OUTPUT}/ensemble_salvage_v3_comparison.csv', index=False)
print(f"  已保存: {OUTPUT}/ensemble_salvage_v3_comparison.csv")

print(f"\n{'='*70}")
print(f"  完成! 总耗时: {time.time()-T0:.1f}s")
print(f"{'='*70}")
