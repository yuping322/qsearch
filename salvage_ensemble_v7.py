#!/usr/bin/env python3
"""
QSearch Ensemble v7 — Ultimate Repair & Verification
=====================================================
Core improvements:
1. Meta-ensemble: blend different methodology variants (v6_best4, v5_exp_63d, v9_ens_top3)
2. 1-day prediction horizon (fwd_ret_1 from raw stock data)
3. Realistic backtest with transaction costs
4. Final feasible plan
"""
import sys, numpy as np, pandas as pd, warnings, time, json, os
from scipy.stats import spearmanr
warnings.filterwarnings('ignore')
os.chdir('/Users/yuping/Downloads/git/qsearch')
OUTPUT = 'output'
T0 = time.time()

pr = lambda *a, **k: print(*a, **k, flush=True)

pr("=" * 72)
pr("  QSearch Ensemble v7 — 终极修复与验证")
pr("=" * 72)

# ============================================================
# 1. 加载数据
# ============================================================
pr("\n[1] 加载数据...")
panel = pd.read_parquet(f'{OUTPUT}/panel_with_returns_v9_final.parquet')
panel['trade_date'] = pd.to_datetime(panel['trade_date'])
panel = panel.sort_values(['stock_code','trade_date']).reset_index(drop=True)

# v6_best4_exp21d should already exist in panel_salvage_v6.parquet
if os.path.exists(f'{OUTPUT}/panel_salvage_v6.parquet'):
    pv6 = pd.read_parquet(f'{OUTPUT}/panel_salvage_v6.parquet')
    if 'v6_best4_exp21d' in pv6.columns:
        # Merge v6_best4_exp21d into panel
        v6_merge = pv6[['trade_date','stock_code','v6_best4_exp21d']].copy()
        panel = panel.merge(v6_merge, on=['trade_date','stock_code'], how='left')
        pr(f"  Merged v6_best4_exp21d from panel_salvage_v6")

# Cross-asset data for regime filter
ca = pd.read_parquet('data/cross_asset/cross_asset.parquet')
ca['trade_date'] = pd.to_datetime(ca['trade_date'])
ca = ca.sort_values('trade_date').reset_index(drop=True)
for col in ['if_basis_csi500', 'qvix_300', 'pcr_50etf']:
    if col in panel.columns: panel = panel.drop(columns=[col])
panel = panel.merge(ca[['trade_date','if_basis_csi500','qvix_300','pcr_50etf']], on='trade_date', how='left')

bm = pd.read_parquet('data/benchmark/benchmark_zz500.parquet')
bm['trade_date'] = pd.to_datetime(bm['trade_date'])
bm = bm.sort_values('trade_date').reset_index(drop=True)
bm_ret = bm.set_index('trade_date')['daily_return']

pr(f"  面板: {len(panel):,} rows, {panel['trade_date'].nunique()} dates, {panel['stock_code'].nunique()} stocks")

# ============================================================
# 2. Tool functions
# ============================================================
pure_factors = ['v9_pure_strev1','v9_pure_strev5','v9_pure_mom20','v9_pure_lowvol20',
                'v9_pure_turnover','v9_pure_amount','v9_pure_vpretcorr20','v9_pure_closema20']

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
        if abs(mic) > 0.0001: result[int(y)] = {'IC': round(mic,4), 'IR': round(ir,2), 'Pos%': round(pos,1)}
    return result

def etf_overlay(panel, signal_col, bm_series, top_pct=0.30, rebal_step=5, cost=0.0):
    dates_all = sorted(panel['trade_date'].unique())
    port_rets, bench_rets = [], []
    prev_selected = set()
    for i in range(0, len(dates_all)-rebal_step, rebal_step):
        entry_dt = dates_all[i]
        exit_dt = dates_all[min(i+rebal_step, len(dates_all)-1)]
        entry = panel[panel['trade_date']==entry_dt].dropna(subset=[signal_col, 'fwd_ret_5'])
        if len(entry) < 20: continue
        threshold = entry[signal_col].quantile(1.0 - top_pct)
        selected = set(entry[entry[signal_col] >= threshold]['stock_code'].values)
        if len(selected) < 5: continue
        turnover = len(selected - prev_selected) / max(len(selected), 1)
        alpha_ret_5d = entry[entry['stock_code'].isin(selected)]['fwd_ret_5'].mean() / 100.0
        bm_vals = bm_series.loc[entry_dt:exit_dt].dropna()
        if len(bm_vals) == 0: continue
        bm_ret_5d = np.exp(np.log1p(bm_vals).sum()) - 1
        tc = turnover * cost
        port_ret_5d = 0.6 * bm_ret_5d + 0.4 * max(alpha_ret_5d - tc, -1.0)
        port_rets.append(port_ret_5d)
        bench_rets.append(bm_ret_5d)
        prev_selected = selected
    pr, br = np.array(port_rets), np.array(bench_rets)
    excess = pr - br
    p_y = 252.0 / rebal_step
    if len(pr)==0 or pr.std()<1e-10:
        return {'n':0,'Sharpe':0,'AnnExcess%':0,'WinRate%':0,'TE%':0,'Turnover':0}
    ann_port = (1+pr.mean())**p_y - 1
    ann_bench = (1+br.mean())**p_y - 1
    ann_excess = ann_port - ann_bench
    port_sharpe = pr.mean()/pr.std()*np.sqrt(p_y)
    te = np.std(excess)*np.sqrt(p_y)*100
    win = (excess>0).mean()*100
    avg_turnover = np.mean([len(set(panel[panel['trade_date']==dates_all[i]][signal_col].dropna().nlargest(int(497*top_pct)).index) - 
                           set(panel[panel['trade_date']==dates_all[max(0,i-rebal_step)]][signal_col].dropna().nlargest(int(497*top_pct)).index)) 
                          for i in range(rebal_step, min(len(dates_all)-rebal_step, rebal_step*10+rebal_step), rebal_step)])/max(497*top_pct,1)
    return {'n':len(pr),'Sharpe':round(port_sharpe,3),
            'AnnExcess%':round(ann_excess*100,2),'WinRate%':round(win,1),'TE%':round(te,2),
            'Turnover':round(avg_turnover,3)}

def eval_signal(panel, signal_col, bm_ret, results_dict, lbl=None, ret='fwd_ret_5', do_bt=True, cost=0.0):
    name = lbl or signal_col
    if signal_col not in panel.columns or panel[signal_col].isna().sum() == len(panel):
        pr(f"  [SKIP] {name} not found or all NaN")
        return
    mic, ir, pos, n = daily_rank_ic(panel, signal_col, ret)
    annual_ics = calc_annual_ic(panel, signal_col, ret)
    bt = etf_overlay(panel, signal_col, bm_ret, cost=cost) if do_bt else {}
    results_dict[name] = {
        'IC': round(mic,4), 'IR': round(ir,2), 'Pos%': round(pos,1),
        'annual_ic': annual_ics, 'backtest': bt
    }
    pr(f"  {name:40s} IC={mic:+.4f}  IR={ir:+.2f}  Pos={pos:.1f}%  "
       f"BT_Sharpe={bt.get('Sharpe',0):.3f}  AnnEx={bt.get('AnnExcess%',0):+.2f}%  "
       f"Win={bt.get('WinRate%',0):.1f}%")

# ============================================================
# 3. Build meta-ensembles
# ============================================================
pr(f"\n{'='*72}")
pr("[2] 构建 Meta-Ensemble")
pr(f"{'='*72}")

# Available signals for meta-ensemble
signal_pool = []
for c in ['v6_best4_exp21d', 'v5_exp_63d', 'v9_ens_top3', 'v5_adaptive', 'v5_sn_126d', 'v5_sn_252d']:
    if c in panel.columns:
        signal_pool.append(c)

pr(f"\n  信号池 ({len(signal_pool)}个): {signal_pool}")

# Compute daily IC for each signal
all_dates = sorted(panel['trade_date'].unique())
signal_ic = {s: [] for s in signal_pool}
valid_dates = []
for d in all_dates:
    sub = panel[panel['trade_date']==d].dropna(subset=signal_pool+['fwd_ret_5'])
    if len(sub) < 30: continue
    valid_dates.append(d)
    for s in signal_pool:
        ic_val, _ = spearmanr(sub[s], sub['fwd_ret_5'])
        signal_ic[s].append(ic_val if not (np.isnan(ic_val) or np.isinf(ic_val)) else 0.0)

signal_ic_df = pd.DataFrame(signal_ic, index=pd.DatetimeIndex(valid_dates))
pr(f"  IC时间序列: {len(valid_dates)} 天")
pr(f"  各信号全期IC: {dict(signal_ic_df.mean().round(4).apply(lambda x: f'{x:+.4f}'))}")

# Check correlations between signals
corr = signal_ic_df.corr()
pr(f"\n  信号IC相关性矩阵:")
pr(corr.to_string(float_format=lambda x: f'{x:.3f}'))

# Build meta-ensemble 1: Equal weight
def build_meta_equal(panel, signals, label):
    result = pd.Series(np.nan, index=panel.index)
    for d, group in panel.groupby('trade_date'):
        idx = group.index
        valid = []
        for s in signals:
            if s in panel.columns and panel.loc[idx, s].notna().sum() > len(idx)//2:
                vals = panel.loc[idx, s]
                if vals.std(ddof=0) > 1e-10:
                    valid.append(zscore(vals))
        if len(valid) > 0:
            result.loc[idx] = np.nanmean(valid, axis=0)
    panel[label] = result

build_meta_equal(panel, signal_pool, 'v7_meta_equal')
eval_signal(panel, 'v7_meta_equal', bm_ret, {})

# Meta-ensemble 2: Exp-decay IC weighted (21d)
hl = 21
decay = np.exp(-np.log(2) / hl)
result = np.full(len(panel), np.nan)
ic_vals = signal_ic_df.values

for d, group in panel.groupby('trade_date'):
    idx = sorted(group.index)
    if d not in signal_ic_df.index: continue
    pos = signal_ic_df.index.get_loc(d)
    if pos < 20: continue
    if pos > 0:
        w_series = np.array([decay ** (pos - 1 - j) for j in range(pos)])
        w_series = w_series / (w_series.sum() + 1e-10)
        weighted_ic = np.average(ic_vals[:pos], weights=w_series, axis=0)
    else: continue
    if np.all(np.abs(weighted_ic) < 1e-8): continue
    w_sum = np.sum(np.abs(weighted_ic)) + 1e-10
    combo = np.zeros(len(idx))
    for si, s in enumerate(signal_pool):
        w = weighted_ic[si]
        if abs(w) > 1e-6 and s in panel.columns:
            vals = panel.loc[idx, s].values
            z = (vals - np.mean(vals)) / (np.std(vals, ddof=0) + 1e-10)
            combo += z * w
    result[idx] = combo / w_sum
panel['v7_meta_ic21d'] = result
eval_signal(panel, 'v7_meta_ic21d', bm_ret, {})

# Meta-ensemble 3: Exp-decay IC weighted (63d)
hl = 63
decay = np.exp(-np.log(2) / hl)
result = np.full(len(panel), np.nan)
for d, group in panel.groupby('trade_date'):
    idx = sorted(group.index)
    if d not in signal_ic_df.index: continue
    pos = signal_ic_df.index.get_loc(d)
    if pos < 20: continue
    if pos > 0:
        w_series = np.array([decay ** (pos - 1 - j) for j in range(pos)])
        w_series = w_series / (w_series.sum() + 1e-10)
        weighted_ic = np.average(ic_vals[:pos], weights=w_series, axis=0)
    else: continue
    if np.all(np.abs(weighted_ic) < 1e-8): continue
    w_sum = np.sum(np.abs(weighted_ic)) + 1e-10
    combo = np.zeros(len(idx))
    for si, s in enumerate(signal_pool):
        w = weighted_ic[si]
        if abs(w) > 1e-6 and s in panel.columns:
            vals = panel.loc[idx, s].values
            z = (vals - np.mean(vals)) / (np.std(vals, ddof=0) + 1e-10)
            combo += z * w
    result[idx] = combo / w_sum
panel['v7_meta_ic63d'] = result
eval_signal(panel, 'v7_meta_ic63d', bm_ret, {})

# Meta-ensemble 4: Dynamic (pick best performing signal each day)
pr(f"\n  Dynamic signal selection:")
result = np.full(len(panel), np.nan)
for d, group in panel.groupby('trade_date'):
    idx = sorted(group.index)
    if d not in signal_ic_df.index: continue
    pos = signal_ic_df.index.get_loc(d)
    lookback = min(63, pos)
    if lookback < 20: continue
    recent_ics = signal_ic_df.iloc[pos-lookback:pos].mean()
    best_signal = recent_ics.idxmax()
    if best_signal in panel.columns:
        vals = panel.loc[idx, best_signal].values
        z = (vals - np.mean(vals)) / (np.std(vals, ddof=0) + 1e-10)
        result[idx] = z
panel['v7_meta_dynamic'] = result
eval_signal(panel, 'v7_meta_dynamic', bm_ret, {})

# ============================================================
# 4. 1-day prediction horizon (fwd_ret_1)
# ============================================================
pr(f"\n{'='*72}")
pr("[3] 1日预测周期 (fwd_ret_1)")
pr(f"{'='*72}")

pr(f"\n  从原始股票数据计算 fwd_ret_1...")

# Process all stocks in batch
all_stocks = panel['stock_code'].unique()
fwd_ret_1_dict = {}

for stock_code in all_stocks:
    fname = f"data/stocks/{stock_code.replace('.', '_')}.parquet"
    if not os.path.exists(fname): continue
    df = pd.read_parquet(fname)
    df_sorted = df.sort_values('trade_date')
    df_sorted['fwd_ret_1'] = df_sorted['pct_change'].shift(-1)
    # Remove rows with NaT trade_date
    df_sorted = df_sorted[df_sorted['trade_date'].notna()]
    for _, row in df_sorted.iterrows():
        key = (row['trade_date'], stock_code)
        if not pd.isna(row.get('fwd_ret_1')):
            fwd_ret_1_dict[key] = row['fwd_ret_1']

pr(f"  计算完成: {len(fwd_ret_1_dict):,} 个 (date, stock) 对")

# Merge into panel
panel['fwd_ret_1'] = panel.set_index(['trade_date','stock_code']).index.map(
    lambda x: fwd_ret_1_dict.get((x[0], x[1]), np.nan)
)
pr(f"  Merged: {panel['fwd_ret_1'].notna().sum():,} non-null values")

# Test signals on fwd_ret_1
pr(f"\n  1日预测测试 (fwd_ret_1):")
fwd1_results = {}

# Pure factors
pr(f"\n  纯因子1日IC:")
for f in pure_factors:
    eval_signal(panel, f, bm_ret, fwd1_results, ret='fwd_ret_1', do_bt=False)

# v6_best4
if 'v6_best4_exp21d' in panel.columns:
    eval_signal(panel, 'v6_best4_exp21d', bm_ret, fwd1_results, ret='fwd_ret_1', do_bt=False)

# v7 meta-ensembles
for meta_col in ['v7_meta_equal', 'v7_meta_ic21d', 'v7_meta_ic63d', 'v9_ens_top3']:
    if meta_col in panel.columns:
        eval_signal(panel, meta_col, bm_ret, fwd1_results, ret='fwd_ret_1', do_bt=False)

pr(f"\n  fwd_ret_1 vs fwd_ret_5 对比:")
for name, r in sorted(fwd1_results.items(), key=lambda x: abs(x[1]['IC']), reverse=True):
    pr(f"    {name:35s}  1日IC={r['IC']:+.4f}  5日IC={r.get('IC_5d', 'N/A')}")

# ============================================================
# 5. 实盘级回测 (含交易成本)
# ============================================================
pr(f"\n{'='*72}")
pr("[4] 实盘级回测 (含交易成本)")
pr(f"{'='*72}")

# Best signal for backtest
best_signal = 'v6_best4_exp21d' if 'v6_best4_exp21d' in panel.columns else 'v7_meta_ic21d'
pr(f"\n  使用信号: {best_signal}")

for cost in [0.0, 0.001, 0.003]:
    bt = etf_overlay(panel, best_signal, bm_ret, cost=cost)
    pr(f"  交易成本 {cost*100:.1f}%: Sharpe={bt['Sharpe']:.3f}, "
       f"AnnEx={bt['AnnExcess%']:+.2f}%, Win={bt['WinRate%']:.1f}%, "
       f"TE={bt['TE%']:.2f}%, 换手率={bt.get('Turnover', 'N/A')}")

# ============================================================
# 6. 最新选股
# ============================================================
pr(f"\n{'='*72}")
pr("[5] 最新选股")
pr(f"{'='*72}")

latest_date = panel['trade_date'].max()
# Find last date with fwd_ret_5 (for verification)
fwd_dates = panel.groupby('trade_date')['fwd_ret_5'].apply(lambda x: x.notna().sum())
last_valid = fwd_dates[fwd_dates > 0].index[-1]

pr(f"\n  最新完整数据日期: {last_valid.date()}")

latest = panel[panel['trade_date']==last_valid].dropna(subset=[best_signal, 'fwd_ret_5']).copy()

# Top 50
names_df = pd.read_parquet('data/stock_names.parquet')
name_col = [c for c in names_df.columns if 'name' in c.lower()][0]
names_df = names_df.rename(columns={name_col: 'stock_name'})

top50 = latest.nlargest(50, best_signal).reset_index(drop=True)
top50 = top50.merge(names_df[['stock_code','stock_name']], on='stock_code', how='left')

pr(f"\n  Top 30:")
for i, (_, r) in enumerate(top50.head(30).iterrows()):
    ind = str(r.get('industry',''))[:16]
    name = str(r.get('stock_name',''))[:18]
    lv = r.get('v9_pure_lowvol20',0)
    am = r.get('v9_pure_amount',0)
    mm = r.get('v9_pure_mom20',0)
    pr(f"  {i+1:>3d}  {r['stock_code']:>12s}  {name:>18s}  {r[best_signal]:>+8.3f}  "
       f"LV={lv:.3f}  AM={am:.3f}  MM={mm:.3f}  {ind}")

# ============================================================
# 7. 保存 & 报告
# ============================================================
pr(f"\n{'='*72}")
pr("[6] 保存结果")
pr(f"{'='*72}")

panel.to_parquet(f'{OUTPUT}/panel_salvage_v7.parquet', index=False)
pr(f"  面板: panel_salvage_v7.parquet")

# Collect all results
all_results = {}
# v7 meta-ensembles
for s in ['v7_meta_equal', 'v7_meta_ic21d', 'v7_meta_ic63d', 'v7_meta_dynamic']:
    ic, ir, pos, n = daily_rank_ic(panel, s)
    bt = etf_overlay(panel, s, bm_ret)
    all_results[s] = {'IC': round(ic,4), 'IR': round(ir,2), 'Pos%': round(pos,1),
                      'BT_Sharpe': bt.get('Sharpe',0), 'BT_AnnExcess%': bt.get('AnnExcess%',0)}

# Other key signals
for s in ['v6_best4_exp21d', 'v9_ens_top3', 'v5_exp_63d']:
    if s in panel.columns:
        ic, ir, pos, n = daily_rank_ic(panel, s)
        bt = etf_overlay(panel, s, bm_ret)
        all_results[s] = {'IC': round(ic,4), 'IR': round(ir,2), 'Pos%': round(pos,1),
                          'BT_Sharpe': bt.get('Sharpe',0), 'BT_AnnExcess%': bt.get('AnnExcess%',0)}

# Save comparison CSV
rows = []
for name, r in sorted(all_results.items(), key=lambda x: abs(x[1]['IC']), reverse=True):
    rows.append({'name': name, 'IC': r['IC'], 'IR': r['IR'], 'Pos%': r['Pos%'],
                 'BT_Sharpe': r['BT_Sharpe'], 'AnnExcess%': r['BT_AnnExcess%']})
pd.DataFrame(rows).to_csv(f'{OUTPUT}/salvage_v7_comparison.csv', index=False)
pr(f"  对比: salvage_v7_comparison.csv")

# Save top50
top50[['stock_code','stock_name',best_signal,'industry',
       'v9_pure_lowvol20','v9_pure_amount','v9_pure_mom20']].to_csv(f'{OUTPUT}/v7_top50_picks.csv', index=False)
pr(f"  Top50: v7_top50_picks.csv")

# Annual IC for best signal
pr(f"\n{'='*72}")
pr(f"[7] 最佳信号分年IC: {best_signal}")
pr(f"{'='*72}")
annual_ics = calc_annual_ic(panel, best_signal)
if annual_ics:
    pr(f"\n  {'年份':>6s}  {'IC':>10s}  {'IR':>8s}  {'Pos%':>7s}")
    for y in [2021,2022,2023,2024,2025,2026]:
        d = annual_ics.get(y, {})
        pr(f"  {y:>6d}  {d.get('IC',0):>+10.4f}  {d.get('IR',0):>+8.2f}  {d.get('Pos%',0):>6.1f}%")

elapsed = time.time() - T0
pr(f"\n{'='*72}")
pr(f"  完成! 耗时: {elapsed:.1f}s")
pr(f"{'='*72}")
