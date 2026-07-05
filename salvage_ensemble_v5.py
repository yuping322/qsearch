#!/usr/bin/env python3
"""
Ensemble 全面拯救方案 v5 —— 核心改进：
1. Rolling IC 权重 (无前视偏差)
2. 行业中性化
3. 跨资产状态依赖权重
4. 信号反转 (IC<0时)
5. 自适应参数
6. 完整 OOS 验证对比
"""
import sys, numpy as np, pandas as pd, warnings, time, json, os
from scipy.stats import spearmanr
warnings.filterwarnings('ignore')
os.chdir('/Users/yuping/Downloads/git/qsearch')
OUTPUT = 'output'
T0 = time.time()
np.random.seed(42)

pr = lambda *a, **k: print(*a, **k, flush=True)  # unbuffered print

pr("=" * 72)
pr("  QSearch Ensemble 全面拯救 v5")
pr("=" * 72)

# ============================================================
# 1. 加载数据
# ============================================================
pr("\n[1] 加载数据...")
panel = pd.read_parquet(f'{OUTPUT}/panel_with_returns_v9_final.parquet')
panel['trade_date'] = pd.to_datetime(panel['trade_date'])
panel = panel.sort_values(['stock_code','trade_date']).reset_index(drop=True)

# 加载跨资产数据
ca = pd.read_parquet('data/cross_asset/cross_asset.parquet')
ca['trade_date'] = pd.to_datetime(ca['trade_date'])
ca = ca.sort_values('trade_date').reset_index(drop=True)
# Merge cross-asset data, drop conflicting pre-existing columns
for col in ['if_basis_csi500', 'qvix_300', 'pcr_50etf']:
    if col in panel.columns:
        panel = panel.drop(columns=[col])
panel = panel.merge(ca[['trade_date','if_basis_csi500','qvix_300','pcr_50etf']], 
                    on='trade_date', how='left')

bm = pd.read_parquet('data/benchmark/benchmark_zz500.parquet')
bm['trade_date'] = pd.to_datetime(bm['trade_date'])
bm = bm.sort_values('trade_date').reset_index(drop=True)
bm_ret = bm.set_index('trade_date')['daily_return']

pr(f"  面板: {len(panel):,} rows, {panel['trade_date'].nunique()} dates, "
   f"{panel['stock_code'].nunique()} stocks")
pr(f"  日期: {panel['trade_date'].min():%Y-%m-%d} ~ {panel['trade_date'].max():%Y-%m-%d}")

# ============================================================
# 2. 工具函数
# ============================================================
pure_factors = ['v9_pure_strev1','v9_pure_strev5','v9_pure_mom20','v9_pure_lowvol20',
                'v9_pure_turnover','v9_pure_amount','v9_pure_vpretcorr20','v9_pure_closema20']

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

def build_ensemble_simple(panel, weights_dict, label):
    result = pd.Series(np.nan, index=panel.index)
    for d, group in panel.groupby('trade_date'):
        idx = group.index
        combo = pd.Series(0.0, index=idx)
        w_sum = sum(abs(w) for w in weights_dict.values()) + 1e-10
        for fname, w in weights_dict.items():
            if fname not in panel.columns: continue
            combo += zscore(panel.loc[idx, fname]) * w
        result.loc[idx] = combo / w_sum
    panel[label] = result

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

def calc_annual_ic(panel, factor, ret='fwd_ret_5'):
    panel['_yr'] = panel['trade_date'].dt.year
    result = {}
    for y in sorted(panel['_yr'].unique()):
        mic, ir, pos, n = daily_rank_ic(panel[panel['_yr']==y], factor, ret)
        if abs(mic) > 0.0001:
            result[int(y)] = {'IC': round(mic,4), 'IR': round(ir,2), 'Pos%': round(pos,1)}
    return result

def eval_ens(panel, signal_col, label, bm_ret, results_dict, do_bt=True):
    mic, ir, pos, n = daily_rank_ic(panel, signal_col)
    annual_ics = calc_annual_ic(panel, signal_col)
    bt = etf_overlay(panel, signal_col, bm_ret) if do_bt else {}
    results_dict[label] = {
        'IC': round(mic,4), 'IR': round(ir,2), 'Pos%': round(pos,1),
        'annual_ic': annual_ics, 'backtest': bt
    }
    pr(f"  {label:35s} IC={mic:+.4f}  IR={ir:+.2f}  Pos={pos:.1f}%  "
       f"BT_Sharpe={bt.get('Sharpe',0):.3f}  AnnEx={bt.get('AnnExcess%',0):+.2f}%")

# ============================================================
# 3. 计算日频IC时间序列
# ============================================================
pr("\n[2] 计算日频IC时间序列 (8个纯因子)...")

all_dates = sorted(panel['trade_date'].unique())
n_dates = len(all_dates)
date_ics = {f: np.zeros(n_dates) for f in pure_factors}

for di, d in enumerate(all_dates):
    sub = panel[panel['trade_date']==d].dropna(subset=pure_factors + ['fwd_ret_5'])
    if len(sub) < 50: continue
    for f in pure_factors:
        ic, _ = spearmanr(sub[f], sub['fwd_ret_5'])
        date_ics[f][di] = ic if not (np.isnan(ic) or np.isinf(ic)) else 0.0

ic_df = pd.DataFrame(date_ics, index=pd.DatetimeIndex(all_dates))
pr(f"  日频IC数据: {len(ic_df)} 天")

pr(f"\n  {'因子':20s}  {'全期IC':>8s}")
for f in pure_factors:
    pr(f"  {f:25s}  {ic_df[f].mean():>+8.4f}")

# ============================================================
# 4. 构造各类拯救方案
# ============================================================
pr(f"\n{'='*72}")
pr("[3] 构建 Ensemble 拯救方案")
pr(f"{'='*72}")

salvage_results = {}

# -----------------------------------------------------------
# 4.0 Baseline
# -----------------------------------------------------------
pr(f"\n  --- Baseline (全样本IC权重, 有前视偏差) ---")
bl_weights = {f: ic_df[f].mean() for f in pure_factors}
build_ensemble_simple(panel, bl_weights, 'v5_baseline')
eval_ens(panel, 'v5_baseline', 'v5_baseline (full IC)', bm_ret, salvage_results)

# -----------------------------------------------------------
# 4.1 滚动IC权重 (无前视偏差)
# -----------------------------------------------------------
pr(f"\n  --- Rolling IC权重 (无前视偏差) ---")

def build_rolling_ensemble(panel, ic_df, window, label, min_len=20):
    ic_vals = ic_df.values  # numpy array for speed
    n = len(ic_vals)
    result = np.full(len(panel), np.nan)
    
    for d, group in panel.groupby('trade_date'):
        idx = sorted(group.index)
        pos = ic_df.index.get_loc(d) if d in ic_df.index else -1
        if pos < 0 or pos < min_len: continue
        start = max(0, pos - window)
        window_ic_avg = ic_vals[start:pos].mean(axis=0)  # no lookahead
        if np.all(np.abs(window_ic_avg) < 1e-8): continue
        
        w_sum = np.sum(np.abs(window_ic_avg)) + 1e-10
        combo = np.zeros(len(idx))
        for fi, f in enumerate(pure_factors):
            w = window_ic_avg[fi]
            if abs(w) > 1e-6:
                vals = panel.loc[idx, f].values
                z = (vals - np.mean(vals)) / (np.std(vals, ddof=0) + 1e-10)
                combo += z * w
        result[idx] = combo / w_sum
    panel[label] = result

for window in [63, 126, 252, 504]:
    lbl = f'v5_roll_{window}d'
    build_rolling_ensemble(panel, ic_df, window, lbl)
    eval_ens(panel, lbl, f'v5_roll_{window}d', bm_ret, salvage_results)

# -----------------------------------------------------------
# 4.2 指数衰减IC权重
# -----------------------------------------------------------
pr(f"\n  --- ExpDecay IC权重 ---")

def build_expdecay_ensemble(panel, ic_df, halflife, label, min_len=20):
    ic_vals = ic_df.values
    n = len(ic_vals)
    decay = np.exp(-np.log(2) / halflife)
    result = np.full(len(panel), np.nan)
    
    for d, group in panel.groupby('trade_date'):
        idx = sorted(group.index)
        pos = ic_df.index.get_loc(d) if d in ic_df.index else -1
        if pos < 0 or pos < min_len: continue
        
        if pos > 0:
            w_series = np.array([decay ** (pos - 1 - j) for j in range(pos)])
            w_series = w_series / (w_series.sum() + 1e-10)
            weighted_ic = np.average(ic_vals[:pos], weights=w_series, axis=0)
        else:
            continue
        
        if np.all(np.abs(weighted_ic) < 1e-8): continue
        w_sum = np.sum(np.abs(weighted_ic)) + 1e-10
        combo = np.zeros(len(idx))
        for fi, f in enumerate(pure_factors):
            w = weighted_ic[fi]
            if abs(w) > 1e-6:
                vals = panel.loc[idx, f].values
                z = (vals - np.mean(vals)) / (np.std(vals, ddof=0) + 1e-10)
                combo += z * w
        result[idx] = combo / w_sum
    panel[label] = result

for hl in [63, 126, 252]:
    lbl = f'v5_exp_{hl}d'
    build_expdecay_ensemble(panel, ic_df, hl, lbl)
    eval_ens(panel, lbl, f'v5_exp_{hl}d', bm_ret, salvage_results)

# -----------------------------------------------------------
# 4.3 自适应窗口
# -----------------------------------------------------------
pr(f"\n  --- 自适应窗口 ---")

def build_adaptive_ensemble(panel, ic_df, label, windows=[63,126,252], lookback_ic=63, min_len=60):
    # Precompute ensemble signals for all windows
    tmp_ens = {}
    for w in windows:
        el = f'_tmp_ad_{w}'
        build_rolling_ensemble(panel, ic_df, w, el, min_len)
        tmp_ens[w] = el
    
    # Precompute daily IC for each ensemble variant in one pass
    all_dates = sorted(panel['trade_date'].unique())
    ens_daily_ic = {w: [] for w in windows}
    valid_dates = []
    
    for d in all_dates:
        sub = panel[panel['trade_date']==d].dropna(subset=list(tmp_ens.values()) + ['fwd_ret_5'])
        if len(sub) < 30: continue
        valid_dates.append(d)
        for w in windows:
            el = tmp_ens[w]
            if el not in sub.columns: continue
            ic, _ = spearmanr(sub[el], sub['fwd_ret_5'])
            val = ic if not (np.isnan(ic) or np.isinf(ic)) else 0.0
            ens_daily_ic[w].append(val)
    
    if not valid_dates:
        pr("  [WARN] No valid dates for adaptive ensemble")
        return
    ens_ic_df = pd.DataFrame(ens_daily_ic, index=pd.DatetimeIndex(valid_dates))
    
    # For each date, pick window with best avg IC over lookback
    result = np.full(len(panel), np.nan)
    for d, group in panel.groupby('trade_date'):
        idx = sorted(group.index)
        if d not in ens_ic_df.index: continue
        pos_idx = list(ens_ic_df.index).index(d)
        if pos_idx < lookback_ic: continue
        
        window_ics = ens_ic_df.iloc[max(0, pos_idx-lookback_ic):pos_idx].mean()
        best_w = window_ics.idxmax()
        el = tmp_ens[best_w]
        if el in panel.columns:
            result[idx] = panel.loc[idx, el].values
        else:
            # Fallback: use first working ensemble
            for w in windows:
                if tmp_ens[w] in panel.columns:
                    result[idx] = panel.loc[idx, tmp_ens[w]].values
                    break
    
    panel[label] = result

build_adaptive_ensemble(panel, ic_df, 'v5_adaptive')
eval_ens(panel, 'v5_adaptive', 'v5_adaptive', bm_ret, salvage_results)

# -----------------------------------------------------------
# 4.4 信号反转
# -----------------------------------------------------------
pr(f"\n  --- 信号反转 (IC<0时反转) ---")

def build_inverse_ensemble(panel, ic_df, window, label, min_len=20):
    ic_vals = ic_df.values
    result = np.full(len(panel), np.nan)
    
    for d, group in panel.groupby('trade_date'):
        idx = sorted(group.index)
        pos = ic_df.index.get_loc(d) if d in ic_df.index else -1
        if pos < 0 or pos < min_len: continue
        start = max(0, pos - window)
        window_ic_avg = ic_vals[start:pos].mean(axis=0)
        mean_ic = np.mean(window_ic_avg)
        if np.all(np.abs(window_ic_avg) < 1e-8): continue
        
        w_sum = np.sum(np.abs(window_ic_avg)) + 1e-10
        sign = -1.0 if mean_ic < 0 else 1.0
        combo = np.zeros(len(idx))
        for fi, f in enumerate(pure_factors):
            w = window_ic_avg[fi] * sign
            if abs(w) > 1e-6:
                vals = panel.loc[idx, f].values
                z = (vals - np.mean(vals)) / (np.std(vals, ddof=0) + 1e-10)
                combo += z * w
        result[idx] = combo / w_sum
    panel[label] = result

for window in [126, 252]:
    lbl = f'v5_inv_{window}d'
    build_inverse_ensemble(panel, ic_df, window, lbl)
    eval_ens(panel, lbl, f'v5_inv_{window}d', bm_ret, salvage_results)

# -----------------------------------------------------------
# 4.5 行业中性化
# -----------------------------------------------------------
pr(f"\n  --- 行业中性化 ---")

def build_sector_neutral(panel, ic_df, window, label, min_len=20):
    base = f'_tmp_sn_{window}'
    build_rolling_ensemble(panel, ic_df, window, base, min_len)
    if base not in panel.columns: return

    result = np.full(len(panel), np.nan)
    for d, group in panel.groupby('trade_date'):
        idx = sorted(group.index)
        sub = panel.loc[idx].dropna(subset=[base])
        if 'industry' not in sub.columns: 
            result[idx] = panel.loc[idx, base].values
            continue
        neutral = np.full(len(idx), np.nan)
        for ind, g in sub.groupby('industry'):
            gi = [panel.index.get_loc(i) for i in g.index]
            if len(g) < 5:
                neutral[np.isin(idx, gi)] = 0.0
            else:
                gvals = panel.loc[g.index, base].values
                z = (gvals - np.mean(gvals)) / (np.std(gvals, ddof=0) + 1e-10)
                for i, orig_idx in enumerate(g.index):
                    result[orig_idx] = z[i]

    panel[label] = result

for window in [126, 252]:
    lbl = f'v5_sn_{window}d'
    build_sector_neutral(panel, ic_df, window, lbl)
    eval_ens(panel, lbl, f'v5_sn_{window}d', bm_ret, salvage_results)

# -----------------------------------------------------------
# 4.6 跨资产状态依赖
# -----------------------------------------------------------
pr(f"\n  --- 跨资产状态依赖 ---")

def build_regime_ensemble(panel, ic_df, label, min_len=30):
    panel['_basis_pct'] = panel['if_basis_csi500'].fillna(0).rank(pct=True)
    panel['_qvix_pct'] = panel['qvix_300'].fillna(panel['qvix_300'].median()).rank(pct=True)
    panel['_pcr_pct'] = panel['pcr_50etf'].fillna(panel['pcr_50etf'].median()).rank(pct=True)
    
    panel['_regime'] = 'neutral'
    panel.loc[(panel['_basis_pct'] > 0.7) & (panel['_qvix_pct'] > 0.7), '_regime'] = 'defensive'
    panel.loc[(panel['_basis_pct'] < 0.3) & (panel['_qvix_pct'] < 0.3), '_regime'] = 'offensive'
    
    regime_counts = panel['_regime'].value_counts()
    pr(f"    状态分布: {dict(regime_counts)}")
    
    # 对每个状态单独算IC
    regime_ics = {}
    for regime in ['defensive', 'neutral', 'offensive']:
        rp = panel[panel['_regime']==regime]
        regime_vals = {f: [] for f in pure_factors}
        regime_dates = []
        for d in sorted(rp['trade_date'].unique()):
            sub = rp[rp['trade_date']==d].dropna(subset=pure_factors + ['fwd_ret_5'])
            if len(sub) < 30: continue
            for f in pure_factors:
                ic, _ = spearmanr(sub[f], sub['fwd_ret_5'])
                regime_vals[f].append(ic if not (np.isnan(ic) or np.isinf(ic)) else 0.0)
            regime_dates.append(d)
        regime_ics[regime] = pd.DataFrame(regime_vals, index=pd.DatetimeIndex(regime_dates))
        pr(f"    状态 {regime:10s}: {len(regime_ics[regime])} 天")
    
    result = np.full(len(panel), np.nan)
    for d, group in panel.groupby('trade_date'):
        idx = sorted(group.index)
        regime = group['_regime'].iloc[0]
        r_ic = regime_ics.get(regime)
        if r_ic is None or d not in r_ic.index: continue
        pos = r_ic.index.get_loc(d)
        if pos < min_len: continue
        
        start = max(0, pos - 126)
        window_ic = r_ic.iloc[start:pos]
        if len(window_ic) < 10: continue
        
        avg_ic = window_ic.mean()
        if np.all(np.abs(avg_ic) < 1e-8): continue
        w_sum = np.sum(np.abs(avg_ic)) + 1e-10
        combo = np.zeros(len(idx))
        for fi, f in enumerate(pure_factors):
            w = avg_ic[f]
            if abs(w) > 1e-6:
                vals = panel.loc[idx, f].values
                z = (vals - np.mean(vals)) / (np.std(vals, ddof=0) + 1e-10)
                combo += z * w
        result[idx] = combo / w_sum
    panel[label] = result

build_regime_ensemble(panel, ic_df, 'v5_regime')
eval_ens(panel, 'v5_regime', 'v5_regime', bm_ret, salvage_results)

# -----------------------------------------------------------
# 4.7 综合最优
# -----------------------------------------------------------
pr(f"\n  --- 综合最优方案 ---")

def build_best_combined(panel, ic_df, label, window=252, min_len=20):
    base = '_tmp_comb'
    build_rolling_ensemble(panel, ic_df, window, base, min_len)
    if base not in panel.columns: return

    result = np.full(len(panel), np.nan)
    for d, group in panel.groupby('trade_date'):
        idx = sorted(group.index)
        pos = ic_df.index.get_loc(d) if d in ic_df.index else -1
        if pos < min_len: continue

        start = max(0, pos - window)
        mean_ic = ic_df.values[start:pos].mean()
        invert = mean_ic < 0

        # 行业中性化
        sub = panel.loc[idx].dropna(subset=[base])
        if 'industry' in sub.columns:
            for ind, g in sub.groupby('industry'):
                if len(g) < 5:
                    for i in g.index:
                        result[i] = 0.0
                else:
                    gvals = g[base].values
                    z = (gvals - np.mean(gvals)) / (np.std(gvals, ddof=0) + 1e-10)
                    for j, i in enumerate(g.index):
                        result[i] = z[j] * (-1.0 if invert else 1.0)
        else:
            vals = sub[base].values
            z = (vals - np.mean(vals)) / (np.std(vals, ddof=0) + 1e-10)
            result[idx] = z * (-1.0 if invert else 1.0)

    panel[label] = result
build_best_combined(panel, ic_df, 'v5_best')
eval_ens(panel, 'v5_best', 'v5_best (combined)', bm_ret, salvage_results)

# -----------------------------------------------------------
# 4.8 分状态  
# -----------------------------------------------------------
pr(f"\n  --- 分状态 ---")
build_ensemble_simple(panel, {'v9_pure_lowvol20': 1.0, 'v9_pure_amount': -0.5}, 'v5_def')
eval_ens(panel, 'v5_def', 'v5_def (lowvol+amount)', bm_ret, salvage_results)

build_ensemble_simple(panel, {'v9_pure_mom20': 0.5, 'v9_pure_strev5': 0.3, 
                               'v9_pure_strev1': 0.2}, 'v5_off')
eval_ens(panel, 'v5_off', 'v5_off (mom+rev)', bm_ret, salvage_results)

# ============================================================
# 5. 综合对比
# ============================================================
pr(f"\n{'='*72}")
pr("[4] 综合对比")
pr(f"{'='*72}")

pr(f"\n{'方案':35s}  {'IC':>8s}  {'IR':>6s}  {'Pos%':>6s}  {'BT_Sharpe':>10s}  {'AnnExc%':>8s}")
pr(f"{'-'*75}")
sorted_results = sorted(salvage_results.items(), key=lambda x: abs(x[1]['IC']), reverse=True)
for name, r in sorted_results:
    bt = r.get('backtest', {})
    pr(f"  {name:35s}  {r['IC']:>+8.4f}  {r['IR']:>+6.2f}  {r['Pos%']:>5.1f}%  "
       f"{bt.get('Sharpe',0):>10.3f}  {bt.get('AnnExcess%',0):>+7.2f}%")

# ============================================================
# 6. 按年对比
# ============================================================
pr(f"\n{'='*72}")
pr("[5] 最佳方案按年IC对比")
pr(f"{'='*72}")

best_name, best_data = sorted_results[0]
best_ic = best_data['IC']

pr(f"\n  最佳方案: {best_name} (IC={best_ic:+.4f})")
pr(f"  Baseline: v5_baseline")

pr(f"\n  {'年份':>6s}  {'Baseline IC':>12s}  {'Best IC':>10s}")
for y in range(2021, 2027):
    bl_ann = salvage_results.get('v5_baseline', {}).get('annual_ic', {}).get(y, {})
    best_ann = salvage_results.get(best_name, {}).get('annual_ic', {}).get(y, {})
    bl_ic = bl_ann.get('IC', 0)
    best_ic_val = best_ann.get('IC', 0)
    pr(f"  {y:>6d}  {bl_ic:>+12.4f}  {best_ic_val:>+10.4f}")

# ============================================================
# 7. 保存
# ============================================================
pr(f"\n{'='*72}")
pr("[6] 保存结果")
pr(f"{'='*72}")

panel.to_parquet(f'{OUTPUT}/panel_salvage_v5.parquet', index=False)
pr(f"  面板: panel_salvage_v5.parquet")

class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer,)): return int(obj)
        if isinstance(obj, (np.floating,)): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        return super().default(obj)

with open(f'{OUTPUT}/salvage_v5_results.json', 'w') as f:
    json.dump(salvage_results, f, indent=2, cls=NpEncoder, ensure_ascii=False)

rows = []
for name, r in sorted_results:
    bt = r.get('backtest', {})
    rows.append({
        'name': name,
        'IC': r['IC'], 'IR': r['IR'], 'Pos%': r['Pos%'],
        'BT_Sharpe': bt.get('Sharpe',0), 'BT_AnnExcess%': bt.get('AnnExcess%',0),
        'BT_WinRate%': bt.get('WinRate%',0), 'BT_TE%': bt.get('TE%',0)
    })
pd.DataFrame(rows).to_csv(f'{OUTPUT}/salvage_v5_comparison.csv', index=False)
pr(f"  对比: salvage_v5_comparison.csv")

elapsed = time.time() - T0
pr(f"\n{'='*72}")
pr(f"  完成! 耗时: {elapsed:.1f}s")
pr(f"{'='*72}")
