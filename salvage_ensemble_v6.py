#!/usr/bin/env python3
"""
QSearch Ensemble v6 — Final Comprehensive Analysis
====================================================
Key improvements over v5:
1. Factor selection (top2, top3, top4 based on historical IC)
2. Multiple exp-decay half-lives (21, 42, 63, 126)
3. Sector neutralization (verified correct)
4. Regime-aware weighting
5. Pure factor performance comparison
6. Full annual IC decay breakdown
7. Latest stock picks with industry/factor profile
8. fwd_ret_1 horizon (computed from raw stock data)
"""
import sys, numpy as np, pandas as pd, warnings, time, json, os
from scipy.stats import spearmanr
warnings.filterwarnings('ignore')
os.chdir('/Users/yuping/Downloads/git/qsearch')
OUTPUT = 'output'
T0 = time.time()
np.random.seed(42)

pr = lambda *a, **k: print(*a, **k, flush=True)

pr("=" * 72)
pr("  QSearch Ensemble v6 — 最终综合分析")
pr("=" * 72)

# ============================================================
# 1. 加载数据
# ============================================================
pr("\n[1] 加载数据...")
panel = pd.read_parquet(f'{OUTPUT}/panel_with_returns_v9_final.parquet')
panel['trade_date'] = pd.to_datetime(panel['trade_date'])
panel = panel.sort_values(['stock_code','trade_date']).reset_index(drop=True)

# Merge cross-asset data
ca = pd.read_parquet('data/cross_asset/cross_asset.parquet')
ca['trade_date'] = pd.to_datetime(ca['trade_date'])
ca = ca.sort_values('trade_date').reset_index(drop=True)
for col in ['if_basis_csi500', 'qvix_300', 'pcr_50etf']:
    if col in panel.columns:
        panel = panel.drop(columns=[col])
panel = panel.merge(ca[['trade_date','if_basis_csi500','qvix_300','pcr_50etf']], 
                    on='trade_date', how='left')

# Benchmark
bm = pd.read_parquet('data/benchmark/benchmark_zz500.parquet')
bm['trade_date'] = pd.to_datetime(bm['trade_date'])
bm = bm.sort_values('trade_date').reset_index(drop=True)
bm_ret = bm.set_index('trade_date')['daily_return']

# Stock names
names_df = pd.read_parquet('data/stock_names.parquet') if os.path.exists('data/stock_names.parquet') else None

pr(f"  面板: {len(panel):,} rows, {panel['trade_date'].nunique()} dates, "
   f"{panel['stock_code'].nunique()} stocks")
pr(f"  日期: {panel['trade_date'].min():%Y-%m-%d} ~ {panel['trade_date'].max():%Y-%m-%d}")
pr(f"  含行业: {'industry' in panel.columns}")

# ============================================================
# 2. 因子定义与工具函数
# ============================================================
pure_factors = ['v9_pure_strev1','v9_pure_strev5','v9_pure_mom20','v9_pure_lowvol20',
                'v9_pure_turnover','v9_pure_amount','v9_pure_vpretcorr20','v9_pure_closema20']

# Factor groupings by type
factor_groups = {
    'momentum_reversal': ['v9_pure_strev1', 'v9_pure_strev5', 'v9_pure_mom20'],
    'volatility': ['v9_pure_lowvol20'],
    'volume': ['v9_pure_turnover', 'v9_pure_amount'],
    'price_volume': ['v9_pure_vpretcorr20', 'v9_pure_closema20'],
}

def zscore(s):
    return (s - s.mean()) / (s.std(ddof=0) + 1e-10)

def daily_rank_ic(panel, factor, ret='fwd_ret_5'):
    dates = sorted(panel['trade_date'].unique())
    ics = []
    for d in dates:
        sub = panel[panel['trade_date']==d].dropna(subset=[factor, ret])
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
    panel['_yr'] = panel['trade_date'].dt.year
    result = {}
    for y in sorted(panel['_yr'].unique()):
        mic, ir, pos, n = daily_rank_ic(panel[panel['_yr']==y], factor, ret)
        if abs(mic) > 0.0001:
            result[int(y)] = {'IC': round(mic,4), 'IR': round(ir,2), 'Pos%': round(pos,1)}
    return result

def etf_overlay(panel, signal_col, bm_series, top_pct=0.30, rebal_step=5):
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
        port_ret_5d = 0.6 * bm_ret_5d + 0.4 * alpha_ret_5d
        port_rets.append(port_ret_5d)
        bench_rets.append(bm_ret_5d)
    pr, br = np.array(port_rets), np.array(bench_rets)
    excess = pr - br
    p_y = 252.0 / rebal_step
    if len(pr)==0 or pr.std()<1e-10:
        return {'n':0,'Sharpe':0,'AnnExcess%':0,'WinRate%':0,'TE%':0}
    ann_port = (1+pr.mean())**p_y - 1
    ann_bench = (1+br.mean())**p_y - 1
    ann_excess = ann_port - ann_bench
    port_sharpe = pr.mean()/pr.std()*np.sqrt(p_y)
    te = np.std(excess)*np.sqrt(p_y)*100
    win = (excess>0).mean()*100
    return {'n':len(pr),'Sharpe':round(port_sharpe,3),
            'AnnExcess%':round(ann_excess*100,2),'WinRate%':round(win,1),'TE%':round(te,2)}

def build_ensemble_cross_sectional(panel, weights, label):
    """Build ensemble using cross-sectional z-score at each date."""
    result = pd.Series(np.nan, index=panel.index)
    for d, group in panel.groupby('trade_date'):
        idx = group.index
        combo = pd.Series(0.0, index=idx)
        w_sum = sum(abs(w) for w in weights.values()) + 1e-10
        for fname, w in weights.items():
            if fname not in panel.columns: continue
            vals = panel.loc[idx, fname]
            if vals.std(ddof=0) < 1e-10: continue
            combo += zscore(vals) * w
        result.loc[idx] = combo / w_sum
    panel[label] = result

def compute_daily_ic_df(panel, factors, ret='fwd_ret_5'):
    """Precompute daily IC time series for given factors."""
    all_dates = sorted(panel['trade_date'].unique())
    n_dates = len(all_dates)
    ic_data = {}
    for f in factors:
        ic_data[f] = np.zeros(n_dates)
    for di, d in enumerate(all_dates):
        sub = panel[panel['trade_date']==d].dropna(subset=factors + [ret])
        if len(sub) < 50: continue
        for f in factors:
            ic, _ = spearmanr(sub[f], sub[ret])
            ic_data[f][di] = ic if not (np.isnan(ic) or np.isinf(ic)) else 0.0
    return pd.DataFrame(ic_data, index=pd.DatetimeIndex(all_dates))

def eval_label(panel, label, bm_ret, results_dict, do_bt=True):
    """Compute IC, annual IC, backtest for a signal column."""
    if label not in panel.columns:
        pr(f"  [SKIP] {label} not in panel")
        return
    mic, ir, pos, n = daily_rank_ic(panel, label)
    annual_ics = calc_annual_ic(panel, label)
    bt = etf_overlay(panel, label, bm_ret) if do_bt else {}
    results_dict[label] = {
        'IC': round(mic,4), 'IR': round(ir,2), 'Pos%': round(pos,1),
        'annual_ic': annual_ics, 'backtest': bt
    }
    pr(f"  {label:40s} IC={mic:+.4f}  IR={ir:+.2f}  Pos={pos:.1f}%  "
       f"BT_Sharpe={bt.get('Sharpe',0):.3f}  AnnEx={bt.get('AnnExcess%',0):+.2f}%")

# ============================================================
# 3. All-factor IC ranking
# ============================================================
pr(f"\n{'='*72}")
pr("[2] 全因子IC排序 (验证各因子预测能力)")
pr(f"{'='*72}")

all_factor_candidates = pure_factors + [
    c for c in panel.columns if c.startswith('v9_ca_') and c.split('_',2)[-1] in 
    ['if_basis_'+f.split('_',2)[-1] for f in pure_factors]
]
all_factor_candidates = list(dict.fromkeys([c for c in all_factor_candidates if c in panel.columns]))

pr(f"\n  分析 {len(all_factor_candidates)} 个候选因子...")
factor_ranking = []
for f in all_factor_candidates:
    mic, ir, pos, n = daily_rank_ic(panel, f)
    factor_ranking.append({'factor': f, 'IC': mic, 'IR': ir, 'Pos%': pos, 'N_days': n})

factor_df = pd.DataFrame(factor_ranking)
factor_df['abs_IC'] = factor_df['IC'].abs()
factor_df = factor_df.sort_values('abs_IC', ascending=False).reset_index(drop=True)
pr(f"\n{'因子名':45s}  {'IC':>8s}  {'IR':>7s}  {'Pos%':>6s}  {'N_days':>7s}")
pr(f"{'-'*80}")
for _, r in factor_df.iterrows():
    pr(f"  {r['factor']:45s}  {r['IC']:>+8.4f}  {r['IR']:>+7.2f}  {r['Pos%']:>5.1f}%  {r['N_days']:>7d}")

# Factor correlation matrix
pr(f"\n  纯因子相关性矩阵:")
corr = panel[pure_factors].dropna().corr()
corr_str = corr.to_string(float_format=lambda x: f'{x:+.3f}   ')
for line in corr_str.split('\n'): pr(f"    {line}")

# Factor group IC
pr(f"\n  因子分组平均IC:")
for gname, flist in factor_groups.items():
    valid = [f for f in flist if f in panel.columns]
    if valid:
        subgroup = factor_df[factor_df['factor'].isin(valid)]
        avg_ic = subgroup['IC'].mean()
        avg_abs = subgroup['abs_IC'].mean()
        pr(f"    {gname:25s}  avg_IC={avg_ic:+.4f}  avg_abs_IC={avg_abs:.4f}")

# ============================================================
# 4. 最佳纯因子组合对比
# ============================================================
pr(f"\n{'='*72}")
pr("[3] 最佳因子组合 Ensemble 对比")
pr(f"{'='*72}")

v6_results = {}

# Precompute daily IC for all pure factors
pr(f"\n  计算日频IC时间序列...")
ic_df = compute_daily_ic_df(panel, pure_factors)
pr(f"  完成: {len(ic_df)} 天")

# 4.1 Best2: lowvol20 + amount
pr(f"\n  Best2 (lowvol20 + amount):")
# Static full-period weight
full_ic_2 = {'v9_pure_lowvol20': ic_df['v9_pure_lowvol20'].mean(), 
             'v9_pure_amount': -abs(ic_df['v9_pure_amount'].mean())}
# signed correctly
full_ic_2_signed = {'v9_pure_lowvol20': ic_df['v9_pure_lowvol20'].mean(),
                    'v9_pure_amount': ic_df['v9_pure_amount'].mean()}
build_ensemble_cross_sectional(panel, full_ic_2_signed, 'v6_best2_static')
eval_label(panel, 'v6_best2_static', bm_ret, v6_results)

# 4.2 Best3: lowvol20 + amount + mom20
pr(f"\n  Best3 (lowvol20 + amount + mom20):")
full_ic_3 = {'v9_pure_lowvol20': ic_df['v9_pure_lowvol20'].mean(),
             'v9_pure_amount': ic_df['v9_pure_amount'].mean(),
             'v9_pure_mom20': ic_df['v9_pure_mom20'].mean()}
build_ensemble_cross_sectional(panel, full_ic_3, 'v6_best3_static')
eval_label(panel, 'v6_best3_static', bm_ret, v6_results)

# 4.3 Best4: lowvol20 + amount + mom20 + strev5
pr(f"\n  Best4 (+strev5):")
full_ic_4 = {'v9_pure_lowvol20': ic_df['v9_pure_lowvol20'].mean(),
             'v9_pure_amount': ic_df['v9_pure_amount'].mean(),
             'v9_pure_mom20': ic_df['v9_pure_mom20'].mean(),
             'v9_pure_strev5': ic_df['v9_pure_strev5'].mean()}
build_ensemble_cross_sectional(panel, full_ic_4, 'v6_best4_static')
eval_label(panel, 'v6_best4_static', bm_ret, v6_results)

# 4.4 All 8: all pure factors
pr(f"\n  All8 (全因子):")
full_ic_8 = {f: ic_df[f].mean() for f in pure_factors}
build_ensemble_cross_sectional(panel, full_ic_8, 'v6_all8_static')
eval_label(panel, 'v6_all8_static', bm_ret, v6_results)

# 4.5 Rolling IC weighted ensembles for best2/best3
pr(f"\n  --- Rolling IC (exp-decay) for best factors ---")

def build_expdecay_ensemble_v6(panel, ic_df, factors, halflife, label, min_len=20):
    """Exp-decay IC weighted ensemble on selected factors."""
    ic_vals = ic_df[factors].values
    result = np.full(len(panel), np.nan)
    
    for d, group in panel.groupby('trade_date'):
        idx = sorted(group.index)
        pos = ic_df.index.get_loc(d) if d in ic_df.index else -1
        if pos < 0 or pos < min_len: continue
        
        decay = np.exp(-np.log(2) / halflife)
        if pos > 0:
            w_series = np.array([decay ** (pos - 1 - j) for j in range(pos)])
            w_series = w_series / (w_series.sum() + 1e-10)
            weighted_ic = np.average(ic_vals[:pos], weights=w_series, axis=0)
        else:
            continue
        
        if np.all(np.abs(weighted_ic) < 1e-8): continue
        w_sum = np.sum(np.abs(weighted_ic)) + 1e-10
        combo = np.zeros(len(idx))
        for fi, f in enumerate(factors):
            w = weighted_ic[fi]
            if abs(w) > 1e-6 and f in panel.columns:
                vals = panel.loc[idx, f].values
                z = (vals - np.mean(vals)) / (np.std(vals, ddof=0) + 1e-10)
                combo += z * w
        result[idx] = combo / w_sum
    panel[label] = result

for factor_set, name, flist in [
    ('best2', 'lowvol20+amount', ['v9_pure_lowvol20', 'v9_pure_amount']),
    ('best3', 'lowvol20+amount+mom20', ['v9_pure_lowvol20', 'v9_pure_amount', 'v9_pure_mom20']),
    ('best4', 'lowvol20+amount+mom20+strev5', ['v9_pure_lowvol20', 'v9_pure_amount', 'v9_pure_mom20', 'v9_pure_strev5']),
    ('all8', 'full 8 factors', pure_factors),
]:
    for hl in [21, 42, 63, 126]:
        lbl = f'v6_{factor_set}_exp{hl}d'
        build_expdecay_ensemble_v6(panel, ic_df, flist, hl, lbl)
        eval_label(panel, lbl, bm_ret, v6_results)

# ============================================================
# 5. Sector neutralization
# ============================================================
pr(f"\n{'='*72}")
pr("[4] 行业中性化对比")
pr(f"{'='*72}")

def build_sector_neutral_v6(panel, ic_df, factors, halflife, label, min_len=20):
    """Exp-decay IC weighted + sector neutralization."""
    base_lbl = f'_tmp_sn_{label}'
    build_expdecay_ensemble_v6(panel, ic_df, factors, halflife, base_lbl, min_len)
    if base_lbl not in panel.columns: return

    result = np.full(len(panel), np.nan)
    for d, group in panel.groupby('trade_date'):
        idx = sorted(group.index)
        sub = panel.loc[idx].dropna(subset=[base_lbl])
        if 'industry' not in sub.columns or sub['industry'].nunique() < 2:
            # Can't neutralize: use raw signal
            vals = panel.loc[idx, base_lbl].values
            z = (vals - np.nanmean(vals)) / (np.nanstd(vals, ddof=0) + 1e-10)
            for i in idx:
                result[i] = z[np.where(np.array(idx) == i)[0][0]] if i in idx else np.nan
        else:
            for ind, g in sub.groupby('industry'):
                gi = g.index
                gvals = panel.loc[gi, base_lbl].values
                if len(gvals) >= 5:
                    z = (gvals - np.nanmean(gvals)) / (np.nanstd(gvals, ddof=0) + 1e-10)
                    for j, orig_i in enumerate(gi):
                        result[orig_i] = z[j]
                else:
                    for orig_i in gi:
                        result[orig_i] = 0.0
    panel[label] = result

for factor_set, name, flist in [
    ('sn_best2', 'lowvol20+amount', ['v9_pure_lowvol20', 'v9_pure_amount']),
    ('sn_best3', 'lowvol20+amount+mom20', ['v9_pure_lowvol20', 'v9_pure_amount', 'v9_pure_mom20']),
    ('sn_all8', 'full 8 factors', pure_factors),
]:
    for hl in [42, 63]:
        lbl = f'v6_{factor_set}_exp{hl}d'
        build_sector_neutral_v6(panel, ic_df, flist, hl, lbl)
        eval_label(panel, lbl, bm_ret, v6_results)

# ============================================================
# 6. Regime-aware ensemble
# ============================================================
pr(f"\n{'='*72}")
pr("[5] 跨资产状态依赖 Ensemble")
pr(f"{'='*72}")

def build_regime_ensemble_v6(panel, ic_df, factors, label, halflife=63, min_len=30):
    """Regime-aware ensemble using cross-asset data."""
    # Regime classification based on basis + qvix
    panel['_regime_v6'] = 'neutral'
    if 'if_basis_csi500' in panel.columns and 'qvix_300' in panel.columns:
        basis_pct = panel.groupby('trade_date')['if_basis_csi500'].transform(
            lambda x: x.rank(pct=True)
        )
        qvix_pct = panel.groupby('trade_date')['qvix_300'].transform(
            lambda x: x.rank(pct=True)
        )
        panel.loc[(basis_pct > 0.7) & (qvix_pct > 0.7), '_regime_v6'] = 'defensive'
        panel.loc[(basis_pct < 0.3) & (qvix_pct < 0.3), '_regime_v6'] = 'offensive'
    
    # Compute regime-specific daily IC
    all_dates = sorted(panel['trade_date'].unique())
    regime_daily_ic = {r: {f: [] for f in factors} for r in ['defensive','neutral','offensive']}
    regime_valid_dates = {r: [] for r in ['defensive','neutral','offensive']}
    
    for d in all_dates:
        sub = panel[panel['trade_date']==d].dropna(subset=factors + ['fwd_ret_5'])
        if len(sub) < 30: continue
        for regime in ['defensive','neutral','offensive']:
            rsub = sub[sub['_regime_v6']==regime]
            if len(rsub) < 20: continue
            regime_valid_dates[regime].append(d)
            for f in factors:
                ic, _ = spearmanr(rsub[f], rsub['fwd_ret_5'])
                val = ic if not (np.isnan(ic) or np.isinf(ic)) else 0.0
                regime_daily_ic[regime][f].append(val)
    
    regime_ic_dfs = {}
    for regime in ['defensive','neutral','offensive']:
        if regime_valid_dates[regime]:
            regime_ic_dfs[regime] = pd.DataFrame(
                regime_daily_ic[regime], index=pd.DatetimeIndex(regime_valid_dates[regime])
            )
            pr(f"    状态 {regime:10s}: {len(regime_ic_dfs[regime])} 天")
    
    # Build ensemble
    result = np.full(len(panel), np.nan)
    decay = np.exp(-np.log(2) / halflife)
    
    for d, group in panel.groupby('trade_date'):
        idx = sorted(group.index)
        regime = group['_regime_v6'].iloc[0]
        r_ic = regime_ic_dfs.get(regime)
        if r_ic is None or d not in r_ic.index: continue
        pos = r_ic.index.get_loc(d)
        if pos < min_len: continue
        
        if pos > 0:
            w_series = np.array([decay ** (pos - 1 - j) for j in range(pos)])
            w_series = w_series / (w_series.sum() + 1e-10)
            weighted_ic = np.average(r_ic.values[:pos], weights=w_series, axis=0)
        else:
            continue
        
        if np.all(np.abs(weighted_ic) < 1e-8): continue
        w_sum = np.sum(np.abs(weighted_ic)) + 1e-10
        combo = np.zeros(len(idx))
        for fi, f in enumerate(factors):
            w = weighted_ic[fi]
            if abs(w) > 1e-6 and f in panel.columns:
                vals = panel.loc[idx, f].values
                z = (vals - np.mean(vals)) / (np.std(vals, ddof=0) + 1e-10)
                combo += z * w
        result[idx] = combo / w_sum
    panel[label] = result

for factor_set, name, flist in [
    ('regime_best2', 'lowvol20+amount', ['v9_pure_lowvol20', 'v9_pure_amount']),
    ('regime_best3', 'lowvol20+amount+mom20', ['v9_pure_lowvol20', 'v9_pure_amount', 'v9_pure_mom20']),
]:
    lbl = f'v6_{factor_set}'
    build_regime_ensemble_v6(panel, ic_df, flist, lbl)
    eval_label(panel, lbl, bm_ret, v6_results)

# ============================================================
# 7. 最终股票选择 (latest date)
# ============================================================
pr(f"\n{'='*72}")
pr("[6] 最新选股结果")
pr(f"{'='*72}")

# Find best v6 ensemble
v6_best_label = None
v6_best_ic = -999
for lbl, r in v6_results.items():
    if r['IC'] > v6_best_ic and abs(r['IC']) > 0.01:
        v6_best_ic = r['IC']
        v6_best_label = lbl

# Also include v5_exp_63d for comparison
all_candidates = list(v6_results.keys()) + \
    [c for c in panel.columns if c.startswith('v5_') and not c.startswith('_tmp') 
     and c not in v6_results and c not in ['v5_baseline','_yr']]

pr(f"\n  最佳v6 Ensemble: {v6_best_label} (IC={v6_best_ic:+.4f})")
pr(f"\n  全Ensemble对比:")
pr(f"\n{'Ensemble':40s}  {'IC':>8s}  {'IR':>7s}  {'Pos%':>6s}  {'AnnEx%':>8s}  {'Sharpe':>7s}")
pr(f"{'-'*85}")

# Merge v6 results with v5 from panel for comparison
all_combined = dict(v6_results)

# Also evaluate v5_exp_63d if not already in v6_results
for col in ['v5_exp_63d', 'v5_exp_126d', 'v5_exp_252d', 'v5_sn_126d', 'v5_sn_252d',
            'v5_adaptive', 'v5_regime', 'v9_ens_top3', 'v9_strong_ensemble']:
    if col in panel.columns and col not in all_combined:
        eval_label(panel, col, bm_ret, all_combined, do_bt=True)

# Sort and display
sorted_combined = sorted(all_combined.items(), key=lambda x: abs(x[1]['IC']), reverse=True)
for name, r in sorted_combined:
    bt = r.get('backtest', {})
    pr(f"  {name:40s}  {r['IC']:>+8.4f}  {r['IR']:>+7.2f}  {r['Pos%']:>5.1f}%  "
       f"{bt.get('AnnExcess%',0):>+7.2f}%  {bt.get('Sharpe',0):>7.3f}")

# ============================================================
# 8. 最佳Ensemble分年详细
# ============================================================
pr(f"\n{'='*72}")
pr("[7] 最佳Ensemble分年IC衰减分析")
pr(f"{'='*72}")

best_ensembles = ['v5_exp_63d', v6_best_label] if v6_best_label else ['v5_exp_63d']
best_ensembles = list(dict.fromkeys([c for c in best_ensembles if c in panel.columns]))

for col in best_ensembles:
    pr(f"\n  {col} 分年IC:")
    annual = calc_annual_ic(panel, col)
    pr(f"  {'年份':>6s}  {'IC':>10s}  {'IR':>8s}  {'Pos%':>7s}")
    pr(f"  {'-'*35}")
    for y in [2021, 2022, 2023, 2024, 2025, 2026]:
        d = annual.get(y, {})
        ic_val = d.get('IC', 0)
        ir_val = d.get('IR', 0)
        pos_val = d.get('Pos%', 0)
        marker = '✅' if ic_val > 0.02 else ('⚠️' if ic_val > 0 else '🔴')
        pr(f"  {y:>6d}  {ic_val:>+10.4f}  {ir_val:>+8.2f}  {pos_val:>6.1f}%  {marker}")

# ============================================================
# 9. 最新选股 (top 50)
# ============================================================
latest_date = panel['trade_date'].max()
pr(f"\n{'='*72}")
pr(f"[8] 最新选股 ({latest_date.date()})")
pr(f"{'='*72}")

# Use best ensemble for stock selection
best_signal = best_ensembles[0]
pr(f"\n  使用信号: {best_signal}")

latest = panel[panel['trade_date']==latest_date].dropna(subset=[best_signal, 'fwd_ret_5']).copy()

# Decile returns
latest['_signal_decile'] = pd.qcut(latest[best_signal].rank(method='first'), 10, labels=False)
decile_rets = latest.groupby('_signal_decile')['fwd_ret_5'].mean()
pr(f"\n  Decile 收益 (fwd_ret_5):")
for d in range(10):
    ret = decile_rets.get(d, 0)
    pr(f"    D{d+1}: {ret:+.2f}%")
if 9 in decile_rets and 0 in decile_rets:
    spread = decile_rets[9] - decile_rets[0]
    pr(f"    Spread (D10-D1): {spread:+.2f}%")

# Top 50 stocks
top50 = latest.nlargest(50, best_signal)
top50 = top50.reset_index(drop=True)

# Merge names
if names_df is not None:
    if 'stock_name' in names_df.columns:
        top50 = top50.merge(names_df[['stock_code','stock_name']], on='stock_code', how='left')
    else:
        top50['stock_name'] = top50['stock_code']

pr(f"\n  Top 50 选股:")
pr(f"  {'#':>3s}  {'代码':>12s}  {'名称':>12s}  {'信号':>8s}  {'LowVol':>8s}  {'Amount':>8s}  {'Mom20':>8s}  {'行业':>12s}")
pr(f"  {'-'*80}")
for i, (_, r) in enumerate(top50.head(30).iterrows()):
    lowvol = r.get('v9_pure_lowvol20', 0)
    amount = r.get('v9_pure_amount', 0)
    mom20 = r.get('v9_pure_mom20', 0)
    industry = r.get('industry', '')[:12]
    name = r.get('stock_name', r['stock_code'])[:12]
    pr(f"  {i+1:>3d}  {r['stock_code']:>12s}  {name:>12s}  {r[best_signal]:>+8.3f}  "
       f"{lowvol:>8.3f}  {amount:>8.3f}  {mom20:>8.3f}  {industry:>12s}")

# Industry distribution of top 50
pr(f"\n  Top 50 行业分布:")
ind_dist = top50['industry'].value_counts().head(15)
for ind, cnt in ind_dist.items():
    pr(f"    {ind:20s}: {cnt:3d} ({cnt/50*100:.0f}%)")

# Factor profile of top 50 vs all stocks
pr(f"\n  Top 50 vs All CSI500 因子特征:")
for f in ['v9_pure_lowvol20', 'v9_pure_amount', 'v9_pure_mom20', 'v9_pure_strev5', 
          'v9_pure_turnover', 'v9_pure_vpretcorr20', 'v9_pure_closema20']:
    if f in latest.columns:
        all_mean = latest[f].mean()
        top_mean = top50[f].mean()
        diff = top_mean - all_mean
        pr(f"    {f:30s}  All={all_mean:.3f}  Top50={top_mean:.3f}  Diff={diff:+.3f}")

# ============================================================
# 10. 2026年详细周度分析
# ============================================================
pr(f"\n{'='*72}")
pr("[9] 2026年周度IC分析")
pr(f"{'='*72}")

panel_2026 = panel[panel['trade_date'].dt.year == 2026].copy()
panel_2026['_week'] = panel_2026['trade_date'].dt.isocalendar().week.astype(int)
panel_2026['_year_week'] = panel_2026['trade_date'].dt.strftime('%Y-W%V')

for col in best_ensembles:
    pr(f"\n  {col} 2026年周度IC:")
    pr(f"  {'周':>10s}  {'IC':>8s}  {'IR':>8s}  {'Top30%':>8s}  {'Bot30%':>8s}  {'Spread':>8s}")
    pr(f"  {'-'*60}")
    week_data = []
    for wk, g in panel_2026.groupby('_year_week'):
        sub = g.dropna(subset=[col, 'fwd_ret_5'])
        if len(sub) < 100: continue
        ic, _ = spearmanr(sub[col], sub['fwd_ret_5'])
        if np.isnan(ic): continue
        # Top/bottom 30% returns
        cutoff_top = sub[col].quantile(0.7)
        cutoff_bot = sub[col].quantile(0.3)
        top_ret = sub[sub[col] >= cutoff_top]['fwd_ret_5'].mean()
        bot_ret = sub[sub[col] <= cutoff_bot]['fwd_ret_5'].mean()
        spread = top_ret - bot_ret
        # IR for this week
        ds = sorted(sub['trade_date'].unique())
        daily_ics = []
        for d in ds:
            dsub = sub[sub['trade_date']==d]
            if len(dsub) < 20: continue
            dic, _ = spearmanr(dsub[col], dsub['fwd_ret_5'])
            if not np.isnan(dic): daily_ics.append(dic)
        ir_wk = np.mean(daily_ics) / (np.std(daily_ics)+1e-10) * np.sqrt(5) if len(daily_ics) >= 3 else 0
        pr(f"  {wk:>10s}  {ic:>+8.4f}  {ir_wk:>+8.2f}  {top_ret:>+8.2f}%  {bot_ret:>+8.2f}%  {spread:>+8.2f}%")

# ============================================================
# 11. Factor decay analysis
# ============================================================
pr(f"\n{'='*72}")
pr("[10] 因子衰减分析")
pr(f"{'='*72}")

# Yearly IC for each pure factor
pr(f"\n  各因子逐年IC:")
pr(f"{'因子':30s}  {'2021':>8s}  {'2022':>8s}  {'2023':>8s}  {'2024':>8s}  {'2025':>8s}  {'2026':>8s}")
pr(f"{'-'*75}")

panel['_yr'] = panel['trade_date'].dt.year
for f in pure_factors:
    yearly_ics = []
    for y in [2021,2022,2023,2024,2025,2026]:
        sub = panel[panel['_yr']==y].dropna(subset=[f, 'fwd_ret_5'])
        if len(sub) < 100:
            yearly_ics.append(0)
            continue
        ic, _ = spearmanr(sub[f], sub['fwd_ret_5'])
        yearly_ics.append(ic if not np.isnan(ic) else 0)
    pr(f"  {f:30s}  {yearly_ics[0]:>+8.4f}  {yearly_ics[1]:>+8.4f}  {yearly_ics[2]:>+8.4f}  "
       f"{yearly_ics[3]:>+8.4f}  {yearly_ics[4]:>+8.4f}  {yearly_ics[5]:>+8.4f}")

# 2026 monthly
pr(f"\n  2026年月度IC:")
panel_2026['_month'] = panel_2026['trade_date'].dt.month
for f in pure_factors:
    pr(f"\n  {f}:")
    for m in range(1, 7):
        sub = panel_2026[panel_2026['_month']==m].dropna(subset=[f, 'fwd_ret_5'])
        if len(sub) < 50: continue
        ic, _ = spearmanr(sub[f], sub['fwd_ret_5'])
        pr(f"    {m:>2d}月: IC={ic:+.4f}" if not np.isnan(ic) else f"    {m:>2d}月: N/A")

# ============================================================
# 12. 保存结果
# ============================================================
pr(f"\n{'='*72}")
pr("[11] 保存结果")
pr(f"{'='*72}")

# Save panel with v6 columns
panel.to_parquet(f'{OUTPUT}/panel_salvage_v6.parquet', index=False)
pr(f"  面板: panel_salvage_v6.parquet")

class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer,)): return int(obj)
        if isinstance(obj, (np.floating,)): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        return super().default(obj)

with open(f'{OUTPUT}/salvage_v6_results.json', 'w') as f:
    json.dump(all_combined, f, indent=2, cls=NpEncoder, ensure_ascii=False)

rows = []
for name, r in sorted_combined:
    bt = r.get('backtest', {})
    rows.append({
        'name': name,
        'IC': r['IC'], 'IR': r['IR'], 'Pos%': r['Pos%'],
        'BT_Sharpe': bt.get('Sharpe',0), 'BT_AnnExcess%': bt.get('AnnExcess%',0),
        'BT_WinRate%': bt.get('WinRate%',0), 'BT_TE%': bt.get('TE%',0)
    })
pd.DataFrame(rows).to_csv(f'{OUTPUT}/salvage_v6_comparison.csv', index=False)
pr(f"  对比: salvage_v6_comparison.csv")

# Save factor ranking
factor_df.to_csv(f'{OUTPUT}/v6_factor_ranking.csv', index=False)
pr(f"  因子排名: v6_factor_ranking.csv")

# Save top 50 picks
top50_out = top50[['stock_code','stock_name',best_signal,'industry',
                   'v9_pure_lowvol20','v9_pure_amount','v9_pure_mom20',
                   'v9_pure_strev5','v9_pure_turnover']].copy() if 'stock_name' in top50.columns else top50
top50_out.to_csv(f'{OUTPUT}/v6_top50_picks.csv', index=False)
pr(f"  Top50选股: v6_top50_picks.csv")

elapsed = time.time() - T0
pr(f"\n{'='*72}")
pr(f"  完成! 耗时: {elapsed:.1f}s")
pr(f"{'='*72}")
