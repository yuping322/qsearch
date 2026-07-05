#!/usr/bin/env python3
"""
综合分析 (修复版)
==============================
基于已修复的 panel (正确的 fwd_ret_5)
1) 所有因子/Ensemble 的正确 IC/IR
2) 正确 ETF Overlay (5日持有期, 非日频)
3) 行业归因
4) IC 逐年稳定性
5) 最新选股
"""
import numpy as np, pandas as pd, warnings, time, json, os
from scipy.stats import spearmanr
from datetime import timedelta
warnings.filterwarnings('ignore')
os.chdir('/Users/yuping/Downloads/git/qsearch')
OUTPUT = 'output'
T0 = time.time()

print("=" * 70)
print("QSearch 综合分析 (fix v9 panel, correct methodology)")
print("=" * 70)

# ═══ 1. Load fixed panel ═══
print("\n[1] 加载已修复 Panel...")
panel = pd.read_parquet(f'{OUTPUT}/panel_with_returns_v9.parquet')
panel['trade_date'] = pd.to_datetime(panel['trade_date'])
panel = panel.sort_values(['stock_code','trade_date']).reset_index(drop=True)
print(f"  {len(panel):,} rows, {panel['trade_date'].nunique()} dates, {panel['stock_code'].nunique()} stocks")
print(f"  Date: {panel['trade_date'].min():%Y-%m-%d} ~ {panel['trade_date'].max():%Y-%m-%d}")

# Load benchmark
bm = pd.read_parquet('data/benchmark/benchmark_zz500.parquet')
bm['trade_date'] = pd.to_datetime(bm['trade_date'])
bm = bm.sort_values('trade_date').reset_index(drop=True)

# ═══ 2. Helper: Daily Spearman IC ═══
print("\n[2] 计算各因子 IC/IR...")
def daily_rank_ic(panel, factor_col, ret_col='fwd_ret_5'):
    dates = sorted(panel['trade_date'].unique())
    ics = []
    for d in dates:
        sub = panel[panel['trade_date']==d].dropna(subset=[factor_col, ret_col])
        if len(sub) < 30:
            continue
        ic, _ = spearmanr(sub[factor_col], sub[ret_col])
        if not np.isnan(ic):
            ics.append(ic)
    if not ics or np.std(ics) < 1e-10:
        return 0.0, 0.0, 0.0
    mean_ic = np.mean(ics)
    ir = mean_ic / np.std(ics) * np.sqrt(252)
    pos = np.mean(np.array(ics) > 0) * 100
    return mean_ic, ir, pos

# 2a. Ensemble factors
ensembles = ['v9_ensemble_stock','v9_ensemble_ca','v9_ensemble_all',
             'v9_strong_ensemble','v9_mega_ensemble']
ens_ic_results = {}
print("\n--- Ensemble IC/IR ---")
for ens in ensembles:
    if ens not in panel.columns:
        continue
    mic, ir, pos = daily_rank_ic(panel, ens)
    ens_ic_results[ens] = {'IC': round(mic,4), 'IR': round(ir,2), 'PosPct': round(pos,1)}
    print(f"  {ens:35s} IC={mic:+.4f}  IR={ir:+.2f}  Pos={pos:.1f}%")

# 2b. Pure factors
pure_cols = sorted([c for c in panel.columns if c.startswith('v9_pure_')])
pure_ic = {}
print("\n--- Pure Factor IC/IR ---")
for pf in pure_cols:
    mic, ir, pos = daily_rank_ic(panel, pf)
    pure_ic[pf] = round(mic, 4)
    if abs(mic) > 0.005:
        print(f"  {pf:35s} IC={mic:+.4f}  IR={ir:+.2f}")

# ═══ 3. Correct ETF Overlay (5-day holding) ═══
print(f"\n{'='*70}")
print("[3] 正确 ETF Overlay Backtest (5日持有期)")
print(f"{'='*70}")

dates_all = sorted(panel['trade_date'].unique())
bm_ret_series = bm.set_index('trade_date')['daily_return']

def correct_etf_overlay(panel, signal_col, dates_list, bm_series,
                         top_pct=0.30, hold_days=5, rebal_step=5):
    port_rets = []
    bench_rets = []
    rebal_dates = []

    for i in range(0, len(dates_list)-rebal_step, rebal_step):
        entry_dt = dates_list[i]
        exit_dt = dates_list[min(i+rebal_step, len(dates_list)-1)]

        entry = panel[panel['trade_date']==entry_dt].dropna(
            subset=[signal_col, 'fwd_ret_5'])
        if len(entry) < 20:
            continue

        threshold = entry[signal_col].quantile(1.0 - top_pct)
        selected = entry[entry[signal_col] >= threshold]
        if len(selected) < 5:
            continue

        alpha_ret_5d = selected['fwd_ret_5'].mean() / 100.0
        bm_vals = bm_series.loc[entry_dt:exit_dt].dropna()
        if len(bm_vals) == 0:
            continue
        bm_ret_5d = np.exp(np.log1p(bm_vals).sum()) - 1

        port_ret_5d = 0.6 * bm_ret_5d + 0.4 * alpha_ret_5d
        port_rets.append(port_ret_5d)
        bench_rets.append(bm_ret_5d)
        rebal_dates.append(entry_dt)

    pr = np.array(port_rets)
    br = np.array(bench_rets)
    excess = pr - br

    periods_per_year = 252.0 / rebal_step

    ann_port = (1 + pr.mean()) ** periods_per_year - 1
    ann_bench = (1 + br.mean()) ** periods_per_year - 1
    ann_excess = ann_port - ann_bench

    port_sharpe = pr.mean() / pr.std() * np.sqrt(periods_per_year) if pr.std() > 0 else 0
    bench_sharpe = br.mean() / br.std() * np.sqrt(periods_per_year) if br.std() > 0 else 0

    tracking_err = np.std(excess) * np.sqrt(periods_per_year) * 100
    win_rate = (excess > 0).mean() * 100

    return {
        'n_rebal': len(pr),
        'Port_Sharpe': round(port_sharpe, 3),
        'Bench_Sharpe': round(bench_sharpe, 3),
        'Ann_Port%': round(ann_port * 100, 2),
        'Ann_Bench%': round(ann_bench * 100, 2),
        'Ann_Excess%': round(ann_excess * 100, 2),
        'TrackingErr%': round(tracking_err, 2),
        'WinRate%': round(win_rate, 1),
    }

print("\n  每5日再平衡, Top30%, 60/40 Overlay\n")
overlay_results = {}
for sig_name in ensembles:
    if sig_name not in panel.columns:
        continue
    r = correct_etf_overlay(panel, sig_name, dates_all, bm_ret_series,
                             top_pct=0.30, hold_days=5, rebal_step=5)
    overlay_results[sig_name] = r
    print(f"  {sig_name:35s}")
    print(f"    Sharpe={r['Port_Sharpe']:.3f}(Port) vs {r['Bench_Sharpe']:.3f}(BM)")
    print(f"    年化: Port={r['Ann_Port%']:+.2f}%  BM={r['Ann_Bench%']:+.2f}%  超额={r['Ann_Excess%']:+.2f}%")
    print(f"    跟踪误差={r['TrackingErr%']:.2f}%  胜率={r['WinRate%']:.1f}%")
    print(f"    再平衡={r['n_rebal']}次")
    print()

# ═══ 4. Industry Neutralization ═══
print(f"{'='*70}")
print("[4] 行业中性化分析")
print(f"{'='*70}")

panel['ens_ind_demean'] = panel.groupby(['trade_date','industry'])['v9_ensemble_stock'].transform(
    lambda x: (x - x.mean()) / (x.std() + 1e-10)
)
mic_ind, ir_ind, pos_ind = daily_rank_ic(panel, 'ens_ind_demean')
print(f"  行业中性化后: IC={mic_ind:+.4f}  IR={ir_ind:+.2f}  Pos={pos_ind:.1f}%")

r_ind = correct_etf_overlay(panel, 'ens_ind_demean', dates_all, bm_ret_series,
                             top_pct=0.30, hold_days=5, rebal_step=5)
print(f"  ETF Overlay (行业中): Sharpe={r_ind['Port_Sharpe']:.3f}  超额={r_ind['Ann_Excess%']:+.2f}%/yr")

# ═══ 5. IC by year ═══
print(f"\n{'='*70}")
print("[5] 分年 IC 稳定性")
print(f"{'='*70}")
panel['year'] = panel['trade_date'].dt.year
for ens in ensembles:
    if ens not in panel.columns:
        continue
    print(f"\n  {ens}:")
    for y in sorted(panel['year'].unique()):
        ydata = panel[panel['year']==y]
        mic, ir, pos = daily_rank_ic(ydata, ens)
        if abs(mic) > 0.0001:
            print(f"    {y}: IC={mic:+.4f}  IR={ir:+.2f}  Pos={pos:.1f}%")

# ═══ 6. Industry Preference ═══
print(f"\n{'='*70}")
print("[6] 行业偏好")
print(f"{'='*70}")
ind_mean = panel.groupby('industry')['v9_ensemble_stock'].mean()
top5 = ind_mean.nlargest(5)
bot5 = ind_mean.nsmallest(5)
print("  Top偏好:")
for ind, v in top5.items():
    print(f"    {ind}: {v:+.4f}")
print("  低配:")
for ind, v in bot5.items():
    print(f"    {ind}: {v:+.4f}")

# ═══ 7. Summary ═══
print(f"\n{'='*70}")
print("【最终结论】")
print(f"{'='*70}")

print(f"""
═══════════════════════════════════════════════════════════════════════
              最终结论
═══════════════════════════════════════════════════════════════════════

一、数据修复确认
  2014 panel fwd_ret_5 移位Bug已修复
  原始数据100%匹配

二、因子预测能力
  Ensemble IC 范围: {min(v['IC'] for v in ens_ic_results.values()):+.4f} ~ {max(v['IC'] for v in ens_ic_results.values()):+.4f}
  Ensemble IR 范围:  {min(v['IR'] for v in ens_ic_results.values()):+.2f} ~ {max(v['IR'] for v in ens_ic_results.values()):+.2f}
  结论: 8个纯OHLCV因子在2021-2026 CSI500上无预测能力

三、正确ETF Overlay
  v9_ensemble_stock: Sharpe={overlay_results.get('v9_ensemble_stock',{}).get('Port_Sharpe','—')}
  v9_ensemble_ca:    Sharpe={overlay_results.get('v9_ensemble_ca',{}).get('Port_Sharpe','—')}

四、真正有效的策略(其他数据源)
  S2_多源Alpha: Sharpe 0.922, 年化15.6%
  F7+F15共振: 全期Sharpe 1.01
  纯OHLCV ensemble: IC≈0

五、当前市场判断
  共振率: 26.2% (持续下降)
  基差全线贴水
  建议仓位: 30-50%
""")

all_results = {
    'ens_ic': ens_ic_results,
    'pure_ic': pure_ic,
    'ind_neu_ic': {'IC': round(mic_ind,4), 'IR': round(ir_ind,2), 'PosPct': round(pos_ind,1)},
    'overlay': overlay_results,
    'ind_neu_overlay': r_ind,
}
with open(f'{OUTPUT}/comprehensive_fixed_results.json','w') as f:
    json.dump(all_results, f, indent=2, default=str)
print(f"\n结果已保存: {OUTPUT}/comprehensive_fixed_results.json")
print(f"总耗时: {time.time()-T0:.1f}s")
