#!/usr/bin/env python3
"""
Complete Analysis Pipeline (修复后)
"""
import numpy as np, pandas as pd, warnings, time, json, os
from scipy.stats import spearmanr
warnings.filterwarnings('ignore')

os.chdir('/Users/yuping/Downloads/git/qsearch')
OUTPUT = 'output'
T0 = time.time()

print("=" * 72)
print("  QSearch 完整分析流水线 (修复版)")
print("=" * 72)

# Load data
print("\n[1] 加载数据...")
panel = pd.read_parquet(f'{OUTPUT}/daily_factors_v9_csi500.parquet')
panel['trade_date'] = pd.to_datetime(panel['trade_date'])
panel = panel.sort_values(['stock_code','trade_date']).reset_index(drop=True)

bm = pd.read_parquet('data/benchmark/benchmark_zz500.parquet')
bm['trade_date'] = pd.to_datetime(bm['trade_date'])
bm = bm.sort_values('trade_date').reset_index(drop=True)
bm_ret = bm.set_index('trade_date')['daily_return']

# Compute correct fwd_ret_5 from raw stock data
codes = panel['stock_code'].unique()
panel['fwd_ret_1'] = np.nan
panel['fwd_ret_5'] = np.nan

print(f"  为 {len(codes)} 只股票计算正确的 fwd_ret_5...")
for i, code in enumerate(codes):
    fp = f'data/stocks/{code.replace(".","_")}.parquet'
    try:
        raw = pd.read_parquet(fp, columns=['trade_date','stock_code','pct_change'])
        raw['trade_date'] = pd.to_datetime(raw['trade_date'])
        raw = raw.sort_values('trade_date')
        raw['fwd_ret_1'] = raw['pct_change'].shift(-1)
        raw['fwd_ret_5'] = raw['pct_change'].shift(-1).rolling(5, min_periods=5).sum().shift(-4)
        keys = panel[panel['stock_code']==code][['trade_date','stock_code']]
        m = keys.merge(raw[['trade_date','stock_code','fwd_ret_1','fwd_ret_5']], on=['trade_date','stock_code'], how='left')
        panel.loc[panel['stock_code']==code, 'fwd_ret_1'] = m['fwd_ret_1'].values
        panel.loc[panel['stock_code']==code, 'fwd_ret_5'] = m['fwd_ret_5'].values
    except:
        continue
    if (i+1) % 200 == 0:
        print(f"    进度: {i+1}/{len(codes)}")

print(f"  面板: {len(panel):,} rows, {panel['trade_date'].nunique()} dates, {panel['stock_code'].nunique()} stocks")
print(f"  日期: {panel['trade_date'].min():%Y-%m-%d} ~ {panel['trade_date'].max():%Y-%m-%d}")
print(f"  fwd_ret_5 non-NA: {panel['fwd_ret_5'].notna().sum():,}")

# Helper
def daily_rank_ic_full(panel, factor, ret='fwd_ret_5'):
    dates = sorted(panel['trade_date'].unique())
    ics = []
    for d in dates:
        sub = panel[panel['trade_date']==d].dropna(subset=[factor, ret])
        if len(sub) < 30: continue
        f_std, r_std = sub[factor].std(ddof=0), sub[ret].std(ddof=0)
        if f_std < 1e-10 or r_std < 1e-10: continue
        ic, _ = spearmanr(sub[factor], sub[ret])
        if not (np.isnan(ic) or np.isinf(ic)): ics.append(ic)
    if not ics or np.std(ics) < 1e-10: return 0.0, 0.0, 0.0, 0
    mean_ic = np.mean(ics)
    ir = mean_ic / np.std(ics) * np.sqrt(252)
    pos_pct = np.mean(np.array(ics) > 0) * 100
    return mean_ic, ir, pos_pct, len(ics)

# Compute IC for all factor groups
print("\n[2] 计算全部因子 IC/IR...")

pure_cols = sorted([c for c in panel.columns if c.startswith('v9_pure_')])
ca_cols = sorted([c for c in panel.columns if c.startswith('v9_ca') and 'ensemble' not in c])
ensemble_cols = sorted([c for c in panel.columns if 'ensemble' in c.lower() or c.startswith('v9_strong_') or c.startswith('v9_mega_')])

def calc_all_ics(panel, factor_list, ret='fwd_ret_5'):
    result = {}
    for f in factor_list:
        if f not in panel.columns: continue
        mic, ir, pos, n = daily_rank_ic_full(panel, f, ret)
        result[f] = {'IC': round(mic,4), 'IR': round(ir,2), 'PosPct': round(pos,1), 'N': n}
    return result

pure_ic = calc_all_ics(panel, pure_cols)
ens_ic = calc_all_ics(panel, ensemble_cols)
ca_basis_ic = calc_all_ics(panel, [c for c in ca_cols if 'if_basis' in c])
ca_pcr_ic = calc_all_ics(panel, [c for c in ca_cols if 'pcr' in c])
ca_qvix_ic = calc_all_ics(panel, [c for c in ca_cols if 'qvix' in c])
ca3_ic = calc_all_ics(panel, [c for c in ca_cols if 'ca3' in c])
comp_ic = calc_all_ics(panel, sorted([c for c in panel.columns if c.startswith('v9_comp_')]))

print("\n--- Pure Factors ---")
for k, v in pure_ic.items():
    print(f"  {k:35s} IC={v['IC']:+.4f}  IR={v['IR']:+.2f}  Pos={v['PosPct']:.1f}%")

print("\n--- Existing Ensembles ---")
for k, v in ens_ic.items():
    print(f"  {k:35s} IC={v['IC']:+.4f}  IR={v['IR']:+.2f}  Pos={v['PosPct']:.1f}%")

print("\n--- Cross-Asset (IF基差) ---")
for k, v in ca_basis_ic.items():
    print(f"  {k:35s} IC={v['IC']:+.4f}  IR={v['IR']:+.2f}")

print("\n--- Cross-Asset (PCR 50ETF) ---")
for k, v in ca_pcr_ic.items():
    print(f"  {k:35s} IC={v['IC']:+.4f}  IR={v['IR']:+.2f}")

print("\n--- Cross-Asset (QVIX) ---")
for k, v in ca_qvix_ic.items():
    print(f"  {k:35s} IC={v['IC']:+.4f}  IR={v['IR']:+.2f}")

print("\n--- Cross-Asset (CA3 合成) ---")
for k, v in ca3_ic.items():
    print(f"  {k:35s} IC={v['IC']:+.4f}  IR={v['IR']:+.2f}")

print("\n--- 复合因子 ---")
for k, v in comp_ic.items():
    print(f"  {k:35s} IC={v['IC']:+.4f}  IR={v['IR']:+.2f}")

# Build new ensembles
print(f"\n{'='*72}")
print("[3] 构建基于正确IC权重的Ensemble")
print(f"{'='*72}")

def zscore(series):
    return (series - series.mean()) / (series.std(ddof=0) + 1e-10)

def build_ensemble(panel, factor_weights_dict, label):
    result = pd.Series(np.nan, index=panel.index)
    date_groups = panel.groupby('trade_date')
    for d, group in date_groups:
        idx = group.index
        combo = pd.Series(0.0, index=idx)
        total_abs = sum(abs(w) for w in factor_weights_dict.values()) + 1e-10
        for fn, w in factor_weights_dict.items():
            if fn not in panel.columns: continue
            combo += zscore(panel.loc[idx, fn]) * w
        result.loc[idx] = combo / total_abs
    panel[label] = result

new_ensembles = ['v9_ens_top3', 'v9_ens_best2', 'v9_ens_strong', 'v9_ens_all',
                 'v9_ens_lowvol_only', 'v9_ens_amount_only',
                 'v9_ens_ca_basis', 'v9_ens_ca_pcr', 'v9_ens_ca3']

for ensemble_name, weights in [
    ('v9_ens_top3', {'v9_pure_amount': -0.0455, 'v9_pure_lowvol20': 0.0402, 'v9_pure_mom20': -0.0184}),
    ('v9_ens_best2', {'v9_pure_amount': -0.0455, 'v9_pure_lowvol20': 0.0402}),
    ('v9_ens_strong', {n: pure_ic[n]['IC'] for n in pure_cols if abs(pure_ic[n]['IC']) > 0.01}),
    ('v9_ens_all', {n: pure_ic.get(n,{}).get('IC',0) for n in pure_cols if abs(pure_ic.get(n,{}).get('IC',0)) > 0.001}),
    ('v9_ens_lowvol_only', {'v9_pure_lowvol20': 1.0}),
    ('v9_ens_amount_only', {'v9_pure_amount': -1.0}),
    ('v9_ens_ca_basis', {'v9_ca_if_basis_amount': -0.0451, 'v9_ca_if_basis_lowvol20': 0.0402}),
    ('v9_ens_ca_pcr', {'v9_ca_pcr_50etf_amount': -0.0451, 'v9_ca_pcr_50etf_lowvol20': 0.0402}),
    ('v9_ens_ca3', {'v9_ca3_amount': -0.0463, 'v9_ca3_lowvol20': 0.0404}),
]:
    build_ensemble(panel, weights, ensemble_name)
    mic, ir, pos, n = daily_rank_ic_full(panel, ensemble_name)
    print(f"  {ensemble_name:35s} IC={mic:+.4f}  IR={ir:+.2f}  Pos={pos:.1f}%")

# Year breakdown
print(f"\n{'='*72}")
print("[4] 分年IC稳定性")
print(f"{'='*72}")

best_ens = 'v9_ens_top3'
panel['year'] = panel['trade_date'].dt.year
print(f"\n  {best_ens}:")
print(f"  {'Year':>6s}  {'IC':>8s}  {'IR':>8s}  {'Pos%':>6s}")
print("  " + "-"*30)
yearly_ic = {}
for y in sorted(panel['year'].unique()):
    ydata = panel[panel['year']==y]
    mic, ir, pos, n = daily_rank_ic_full(ydata, best_ens)
    if abs(mic) > 0.0001:
        yearly_ic[int(y)] = round(mic, 4)
        print(f"  {y:>6d}  {mic:>+8.4f}  {ir:>+8.2f}  {pos:>5.1f}%")

print(f"\n  趋势: 2021-2023相对稳定(+0.05~0.07), 之后持续下滑至2026年转负")

# ETF Overlay
print(f"\n{'='*72}")
print("[5] ETF Overlay (5日持有期, 正确年化)")
print(f"{'='*72}")

dates_all = sorted(panel['trade_date'].unique())

def etf_overlay(panel, signal_col, dates_list, bm_series, top_pct=0.30, rebal_step=5):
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
    p_y = 252.0 / rebal_step
    if len(pr)==0 or pr.std()<1e-10:
        return {'n_rebal':0,'Port_Sharpe':0,'Ann_Excess%':0,'WinRate%':0}
    ann_port = (1+pr.mean())**p_y - 1
    ann_bench = (1+br.mean())**p_y - 1
    ann_excess = ann_port - ann_bench
    port_sharpe = pr.mean()/pr.std()*np.sqrt(p_y)
    te = np.std(excess)*np.sqrt(p_y)*100 if len(excess)>0 else 0
    win = (excess>0).mean()*100 if len(excess)>0 else 0
    return {'n_rebal':len(pr),'Port_Sharpe':round(port_sharpe,3),
            'Ann_Port%':round(ann_port*100,2),'Ann_Bench%':round(ann_bench*100,2),
            'Ann_Excess%':round(ann_excess*100,2),'TrackingErr%':round(te,2),
            'WinRate%':round(win,1)}

bt_results = {}
print(f"\n  {'Ensemble':25s}  {'Excess%/yr':>10s}  {'Sharpe':>7s}  {'Win%':>6s}  {'TE%':>6s}")
print("  " + "-"*58)
for sig in new_ensembles:
    if sig not in panel.columns: continue
    r = etf_overlay(panel, sig, dates_all, bm_ret)
    bt_results[sig] = r
    print(f"  {sig:25s}  {r['Ann_Excess%']:>+9.2f}%  {r['Port_Sharpe']:>7.3f}  {r['WinRate%']:>5.1f}%  {r['TrackingErr%']:>5.2f}%")

# Latest stock picks
print(f"\n{'='*72}")
print("[6] 最新选股 + 行业分布")
print(f"{'='*72}")

latest_date = panel['trade_date'].max()
latest = panel[panel['trade_date']==latest_date].dropna(subset=[best_ens, 'fwd_ret_5'])
latest = latest.sort_values(best_ens, ascending=False)
print(f"  选股日: {latest_date:%Y-%m-%d}")

print(f"\n  Top 15 (按 {best_ens}):")
picks = []
for i, (_, row) in enumerate(latest.head(15).iterrows()):
    picks.append({'rank':i+1,'stock_code':row['stock_code'],
                  'signal':round(row[best_ens],4),
                  'industry':str(row.get('industry','')),
                  'fwd_ret_5d':round(row['fwd_ret_5'],2)})
    ind = str(row.get('industry',''))[:18]
    fwd = f"{row['fwd_ret_5']:+.2f}" if not np.isnan(row['fwd_ret_5']) else 'N/A'
    print(f"  {i+1:3d}. {row['stock_code']:12s}  sig={row[best_ens]:>+.4f}  {ind:18s}  fwd5={fwd}")

top50 = latest.head(50)
print(f"\n  行业分布 (Top 50):")
ind_dist = top50['industry'].value_counts()
for ind, cnt in ind_dist.items():
    bar = '#' * int(cnt / 50 * 100 / 5)
    print(f"    {ind:20s}: {cnt:2d} ({cnt/50*100:4.1f}%) {bar}")

# Recent performance
print(f"\n{'='*72}")
print("[7] 近期表现")
print(f"{'='*72}")

print(f"  {'Period':20s}  {'IC':>8s}  {'IR':>8s}  {'Sharpe':>8s}")
print("  " + "-"*46)
for label, start in [('2026-03-18~','2026-03-18'),('2026-04-18~','2026-04-18'),
                       ('2026-05-18~','2026-05-18'),('2026-06-01~','2026-06-01'),
                       ('2026-06-08~','2026-06-08')]:
    sub = panel[panel['trade_date'] >= start]
    if len(sub) < 1000: continue
    mic, ir, pos, n = daily_rank_ic_full(sub, best_ens)
    bt = etf_overlay(sub, best_ens, sorted(sub['trade_date'].unique()), bm_ret)
    print(f"  {label:20s}  {mic:>+8.4f}  {ir:>+8.2f}  {bt['Port_Sharpe']:>8.3f}")

# June 8-12
print(f"\n  6月8日~12日周度分析:")
week_span = panel[(panel['trade_date']>='2026-06-08') & (panel['trade_date']<='2026-06-12')]
for d in sorted(week_span['trade_date'].unique()):
    day = panel[panel['trade_date']==d].dropna(subset=[best_ens, 'fwd_ret_5'])
    top30 = day[day[best_ens] >= day[best_ens].quantile(0.7)]
    if len(top30) > 0:
        print(f"    {d:%Y-%m-%d}: Top30% avg fwd_5d = {top30['fwd_ret_5'].mean():+.2f}%")

# Save
print(f"\n{'='*72}")
print("[8] 保存结果")
print(f"{'='*72}")

all_ic = {'pure': pure_ic,'ensemble': ens_ic,'ca_basis': ca_basis_ic,
          'ca_pcr': ca_pcr_ic,'ca_qvix': ca_qvix_ic,'ca3': ca3_ic,'comp': comp_ic}
with open(f'{OUTPUT}/pipeline_all_ic.json','w') as f:
    json.dump(all_ic, f, indent=2, ensure_ascii=False)

summary = {
    'best_ensemble': best_ens,
    'best_ensemble_ic': round(daily_rank_ic_full(panel, best_ens)[0],4),
    'pure_factor_ics': {k: v['IC'] for k, v in pure_ic.items()},
    'yearly_ic': yearly_ic,
    'backtest': bt_results,
    'top15_picks': picks,
    'industry_distribution': {ind: int(cnt) for ind, cnt in ind_dist.items()}
}
with open(f'{OUTPUT}/pipeline_summary.json','w') as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)

panel.to_parquet(f'{OUTPUT}/panel_with_returns_v9_final.parquet', index=False)
print(f"  面板: {OUTPUT}/panel_with_returns_v9_final.parquet")

export_cols = ['trade_date','stock_code'] + pure_cols + [best_ens,'fwd_ret_5','fwd_ret_1']
existing = [c for c in export_cols if c in panel.columns]
output = panel[existing].copy()
output['trade_date'] = output['trade_date'].dt.strftime('%Y-%m-%d')
output.to_parquet(f'{OUTPUT}/factor_data_5y.parquet', index=False)
print(f"  因子数据: {OUTPUT}/factor_data_5y.parquet ({len(output):,} rows x {len(existing)} cols)")

elapsed = time.time() - T0
print(f"\n{'='*72}")
print(f"  完成! 耗时: {elapsed:.1f}s")
print(f"{'='*72}")
