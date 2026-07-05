#!/usr/bin/env python3
"""
新因子挖掘分析 v2（优化版）
核心思路：
1. 三天/一周/一月的收益越来越有效 → 加权收益因子
2. 不用跨池都有效，在某个池有效就行 → 仅 CSI500
3. 不要低波的，高波动高收益 → 高波×高收益交互因子
"""
import os, warnings, json, time
import numpy as np, pandas as pd
from scipy.stats import spearmanr
warnings.filterwarnings('ignore')
os.environ['OMP_NUM_THREADS'] = '4'

ROOT = '/Users/yuping/Downloads/git/qsearch'
OUT = os.path.join(ROOT, 'output', 'new_factor_mining')
os.makedirs(OUT, exist_ok=True)
T0 = time.time()
pr = lambda *a, **k: print(*a, flush=True, **k)

np.random.seed(42)

# ═══ 1. LOAD DATA ═══
pr("="*70)
pr("QSEARCH 新因子挖掘分析 v2")
pr("="*70)

pr("\n[1] 加载数据...")
panel = pd.read_parquet(os.path.join(ROOT, 'data', 'panel_with_correct_returns_extended.parquet'))
panel['trade_date'] = pd.to_datetime(panel['trade_date'])
panel = panel.sort_values(['stock_code','trade_date']).reset_index(drop=True)

bm = pd.read_parquet(os.path.join(ROOT, 'data', 'benchmark', 'benchmark_zz500.parquet'))
bm['trade_date'] = pd.to_datetime(bm['trade_date'])
bm_ret = bm.set_index('trade_date')['daily_return']

names = pd.read_parquet(os.path.join(ROOT, 'data', 'stock_names.parquet'))
name_map = dict(zip(names['stock_code'], names["name"]))

rp = pd.read_parquet(os.path.join(ROOT, 'data', 'returns_panel.parquet'))
rp['trade_date'] = pd.to_datetime(rp['trade_date'])

pr(f"  主面板: {len(panel):,} 行, {panel['stock_code'].nunique()} 股票, {panel['trade_date'].nunique()} 交易日")
pr(f"  收益面板: {len(rp):,} 行, {rp['stock_code'].nunique()} 股票")

# Limit to panel stocks only
panel_stocks = set(panel['stock_code'].unique())
rp_sub = rp[rp['stock_code'].isin(panel_stocks)].copy()
rp_sub = rp_sub.sort_values(['stock_code','trade_date']).reset_index(drop=True)
pr(f"  子收益面板: {len(rp_sub):,} 行, {rp_sub['stock_code'].nunique()} 股票")

# ═══ 2. COMPUTE PAST RETURNS (OPTIMIZED) ═══
pr("\n[2] 计算历史收益特征 (优化版)...")

# 2a. Past cumulative returns - vectorized
for window, label in [(1,'1d'),(2,'2d'),(3,'3d'),(5,'5d'),(10,'10d'),(20,'20d'),(60,'60d')]:
    rp_sub[f'past_ret_{label}'] = rp_sub.groupby('stock_code')['pct_change'].transform(
        lambda x: x.shift(1).rolling(window, min_periods=window).sum()
    )
    pr(f"   past_ret_{label} 完成")

# 2b. Volatility - vectorized
for window, label in [(5,'5d'),(10,'10d'),(20,'20d'),(60,'60d')]:
    rp_sub[f'vol_{label}'] = rp_sub.groupby('stock_code')['pct_change'].transform(
        lambda x: x.shift(1).rolling(window, min_periods=int(window*0.7)).std(ddof=0)
    )
    pr(f"   vol_{label} 完成")

# 2c. Weighted returns - use numpy for speed
def fast_weighted(x, weights):
    """Fast rolling weighted sum using numpy stride."""
    result = np.full(len(x), np.nan)
    w_len = len(weights)
    arr = x.shift(1).values
    for i in range(w_len-1, len(arr)):
        if np.isnan(arr[i]).any() if w_len > 1 else np.isnan(arr[i]):
            continue
        window = arr[i-w_len+1:i+1]
        if np.isnan(window).any():
            continue
        result[i] = np.dot(window, weights)
    return result

# Exponential weights
for window, label in [(3,'3d'),(5,'5d'),(10,'10d'),(20,'20d')]:
    weights_lin = np.arange(1, window+1, dtype=np.float64)
    weights_lin /= weights_lin.sum()
    
    weights_exp = np.array([0.5**(window-i-1) for i in range(window)], dtype=np.float64)
    weights_exp /= weights_exp.sum()
    
    rp_sub[f'ret_lin_{label}'] = rp_sub.groupby('stock_code')['pct_change'].transform(
        lambda x: fast_weighted(x, weights_lin)
    )
    rp_sub[f'ret_exp_{label}'] = rp_sub.groupby('stock_code')['pct_change'].transform(
        lambda x: fast_weighted(x, weights_exp)
    )
    pr(f"   加权收益 {label} 完成")

# 2d. Acceleration - vectorized
rp_sub['accel_3d_1d'] = rp_sub['past_ret_3d'] - rp_sub['past_ret_1d']
rp_sub['accel_5d_3d'] = rp_sub['past_ret_5d'] - rp_sub['past_ret_3d']
rp_sub['accel_5d_20d'] = rp_sub['past_ret_5d'] - rp_sub['past_ret_20d']
rp_sub['accel_10d_20d'] = rp_sub['past_ret_10d'] - rp_sub['past_ret_20d']
rp_sub['accel_3d_20d'] = rp_sub['past_ret_3d'] - rp_sub['past_ret_20d']
pr("   加速度因子完成")

# 2e. Vol-adjusted returns (risk-adjusted momentum)
for w_ret, w_vol in [('3d','5d'),('5d','10d'),('10d','20d'),('20d','20d')]:
    rp_sub[f'ret_vol_ratio_{w_ret}_{w_vol}'] = (rp_sub[f'past_ret_{w_ret}'] / (rp_sub[f'vol_{w_vol}'] + 0.01))

# 2f. Ret × Vol interaction (HIGH VOL HIGH RETURN)
for w_ret, w_vol in [('3d','5d'),('5d','10d'),('10d','20d')]:
    rp_sub[f'retXvol_{w_ret}_{w_vol}'] = rp_sub[f'past_ret_{w_ret}'] * rp_sub[f'vol_{w_vol}']

pr("   交互因子完成")

# 2g. Consistency - simpler version
for window, label in [(5,'5d'),(10,'10d'),(20,'20d')]:
    def _pos_ratio(x):
        shifted = x.shift(1)
        return shifted.rolling(window, min_periods=window).apply(
            lambda s: (np.array(s) > 0).mean(), raw=True
        )
    rp_sub[f'pos_pct_{label}'] = rp_sub.groupby('stock_code')['pct_change'].transform(
        lambda x: _pos_ratio(x)
    )
    pr(f"   pos_pct_{label} 完成")

pr("  收益持续性因子完成")
rp_sub.rename(columns={'pct_change': 'daily_ret'}, inplace=True)
pr(f"  完成! rp_sub 列数: {len(rp_sub.columns)}")

# ═══ 3. MERGE WITH PANEL ═══
pr("\n[3] 合并到主面板...")
factor_cols = [c for c in rp_sub.columns if c not in ['trade_date','stock_code','daily_ret']]
merge_cols = ['trade_date','stock_code'] + factor_cols
panel_ext = panel.merge(rp_sub[merge_cols], on=['trade_date','stock_code'], how='left')
pr(f"  合并后: {len(panel_ext):,} 行")

# ═══ 4. COMPUTE CROSS-SECTIONAL RANKS ═══
pr("\n[4] 计算截面排名因子...")

new_factor_configs = []
# 1. Simple momentum factors
for w in ['1d','3d','5d','10d','20d','60d']:
    new_factor_configs.append({'name': f'mom_{w}', 'col': f'past_ret_{w}', 'ascending': True, 'desc': f'Momentum {w}'})
    new_factor_configs.append({'name': f'rev_{w}', 'col': f'past_ret_{w}', 'ascending': False, 'desc': f'Reversal {w}'})

# 2. Volatility
for w in ['5d','10d','20d','60d']:
    new_factor_configs.append({'name': f'vol_{w}', 'col': f'vol_{w}', 'ascending': True, 'desc': f'高波动 {w}'})
    new_factor_configs.append({'name': f'low_vol_{w}', 'col': f'vol_{w}', 'ascending': False, 'desc': f'低波动 {w}'})

# 3. Weighted returns
for w in ['3d','5d','10d','20d']:
    new_factor_configs.append({'name': f'mom_lin_{w}', 'col': f'ret_lin_{w}', 'ascending': True, 'desc': f'线性加权动量 {w}'})
    new_factor_configs.append({'name': f'mom_exp_{w}', 'col': f'ret_exp_{w}', 'ascending': True, 'desc': f'指数加权动量 {w}'})
    new_factor_configs.append({'name': f'rev_lin_{w}', 'col': f'ret_lin_{w}', 'ascending': False, 'desc': f'线性加权反转 {w}'})
    new_factor_configs.append({'name': f'rev_exp_{w}', 'col': f'ret_exp_{w}', 'ascending': False, 'desc': f'指数加权反转 {w}'})

# 4. Acceleration
for label in ['3d_1d','5d_3d','5d_20d','10d_20d','3d_20d']:
    new_factor_configs.append({'name': f'accel_{label}', 'col': f'accel_{label}', 'ascending': True, 'desc': f'加速 {label}'})
    new_factor_configs.append({'name': f'decel_{label}', 'col': f'accel_{label}', 'ascending': False, 'desc': f'减速 {label}'})

# 5. Risk-adjusted momentum
for wr, wv in [('3d','5d'),('5d','10d'),('10d','20d'),('20d','20d')]:
    new_factor_configs.append({'name': f'risk_mom_{wr}_{wv}', 'col': f'ret_vol_ratio_{wr}_{wv}', 'ascending': True, 'desc': f'风险调整动量 {wr}/{wv}'})

# 6. ★ High Vol × High Ret
for wr, wv in [('3d','5d'),('5d','10d'),('10d','20d')]:
    new_factor_configs.append({'name': f'retXvol_{wr}_{wv}', 'col': f'retXvol_{wr}_{wv}', 'ascending': True, 'desc': f'★高波高收 {wr}×{wv}'})

# 7. Consistency
for w in ['5d','10d','20d']:
    new_factor_configs.append({'name': f'pos_pct_{w}', 'col': f'pos_pct_{w}', 'ascending': True, 'desc': f'上涨占比 {w}'})
    new_factor_configs.append({'name': f'neg_pct_{w}', 'col': f'pos_pct_{w}', 'ascending': False, 'desc': f'下跌占比 {w}'})

pr(f"  共 {len(new_factor_configs)} 个新因子配置")

# Batch rank computation - faster to do it per date
def compute_all_ranks(panel_ext, configs, batch_size=20):
    """Compute cross-sectional ranks for all factors."""
    dates = panel_ext['trade_date'].unique()
    n_configs = len(configs)
    valid_configs = []
    for cfg in configs:
        if cfg['col'] in panel_ext.columns:
            valid_configs.append(cfg)
    
    pr(f"  实际可计算因子: {len(valid_configs)}/{n_configs}")
    
    # Pre-allocate rank columns
    for cfg in valid_configs:
        panel_ext[cfg['name']] = np.nan
    
    # Compute per date for memory efficiency
    n_dates = len(dates)
    for di, d in enumerate(dates):
        mask = panel_ext['trade_date'] == d
        idx = panel_ext.index[mask]
        
        for cfg in valid_configs:
            col = cfg['col']
            vals = panel_ext.loc[idx, col].values
            nan_mask = np.isnan(vals)
            
            if (~nan_mask).sum() < 10:
                continue
            
            valid_vals = vals[~nan_mask]
            
            # Rank (percentile)
            if cfg['ascending']:
                ranks = pd.Series(valid_vals).rank(pct=True).values
            else:
                ranks = pd.Series(-valid_vals).rank(pct=True).values
            
            # Assign back
            vals[~nan_mask] = ranks
            panel_ext.loc[idx, cfg['name']] = vals
        
        if (di+1) % 200 == 0:
            pr(f"    [{di+1}/{n_dates}] 交易日完成")
    
    return panel_ext, valid_configs

panel_ext, valid_configs = compute_all_ranks(panel_ext, new_factor_configs)
pr("  截面排名计算完成!")

panel_ext.to_parquet(os.path.join(OUT, 'panel_with_new_factors.parquet'))

# ═══ 5. IC EVALUATION ═══
pr("\n" + "="*70)
pr("═══ 5. IC/IR 评估 ═══")
pr("="*70)

def compute_ic(panel_ext, signal, ret='correct_fwd_ret_1', min_n=30):
    ics = []
    for d, g in panel_ext.groupby('trade_date'):
        sub = g.dropna(subset=[signal, ret])
        if len(sub) < min_n: continue
        ic, _ = spearmanr(sub[signal], sub[ret])
        if not np.isnan(ic): ics.append(ic)
    if not ics: return {'mean_ic':0,'std_ic':0,'ir':0,'win%':0,'n_days':0}
    arr = np.array(ics)
    return {'mean_ic': round(np.mean(arr),5), 'std_ic': round(np.std(arr),5),
            'ir': round(np.mean(arr)/(np.std(arr)+1e-10),4),
            'win%': round(np.mean(arr>0)*100,1), 'n_days': len(arr)}

ic_results = []
targets = {'correct_fwd_ret_1': '未来1天'}
pr("计算IC/IR...")
for cfg in valid_configs:
    fn = cfg['name']
    for target, tlabel in targets.items():
        res = compute_ic(panel_ext, fn, ret=target)
        ic_results.append({'factor':fn, 'target':tlabel, 'desc':cfg['desc'], **res})

ic_df = pd.DataFrame(ic_results)
ic_1d = ic_df.sort_values('ir', ascending=False)

pr(f"\n─── Top 25 因子 (针对未来1天, 按IR排序) ───")
pr(f"{'因子':20s} {'IC':9s} {'IR':8s} {'胜率':6s} {'天数':5s}  说明")
pr("-"*85)
for _, r in ic_1d.head(25).iterrows():
    pr(f"{r['factor']:20s} {r['mean_ic']:+.5f} {r['ir']:+.4f} {r['win%']:5.1f}% {r['n_days']:4d}  {r['desc'][:40]}")

pr(f"\n─── 最弱 10 个因子 ───")
for _, r in ic_1d.tail(10).iterrows():
    pr(f"{r['factor']:20s} {r['mean_ic']:+.5f} {r['ir']:+.4f} {r['win%']:5.1f}% {r['n_days']:4d}  {r['desc'][:40]}")

ic_df.to_csv(os.path.join(OUT, 'ic_results.csv'), index=False)

# ═══ 6. BACKTESTS ═══
pr("\n" + "="*70)
pr("═══ 6. 分组回测 ═══")
pr("="*70)

def backtest_factor(panel_ext, signal, ret='correct_fwd_ret_5', top_pct=0.20):
    dates = sorted(panel_ext['trade_date'].unique())
    long_rets = []
    for d in dates:
        sub = panel_ext[panel_ext['trade_date']==d].dropna(subset=[signal, ret])
        if len(sub) < 30: continue
        n = max(3, int(len(sub)*top_pct))
        sub = sub.sort_values(signal, ascending=False)
        long_rets.append(np.mean(sub.iloc[:n][ret].values)/100.0)
    arr = np.array(long_rets)
    if len(arr) < 5: return {}
    ann = np.mean(arr)*252*100
    sd = np.std(arr,ddof=1)*np.sqrt(252)*100
    sr = np.mean(arr)/(np.std(arr,ddof=1)+1e-10)*np.sqrt(252)
    wr = np.mean(arr>0)*100
    cum = (1+arr).cumprod()
    peak = cum.expanding().max()
    mdd = (cum/peak-1).min()*100
    return {'ann_ret%':round(ann,2),'ann_vol%':round(sd,2),'sharpe':round(sr,3),
            'win%':round(wr,1),'mdd%':round(mdd,2),
            'calmar':round(ann/100/(abs(mdd)/100+1e-10),3),'n_days':len(arr)}

# Run backtest for ALL factors
pr("回测所有因子...")
all_bt = []
for cfg in valid_configs:
    bt = backtest_factor(panel_ext, cfg['name'])
    if bt:
        bt['factor'] = cfg['name']
        bt['desc'] = cfg['desc']
        all_bt.append(bt)

bt_df = pd.DataFrame(all_bt).sort_values('sharpe', ascending=False)

pr(f"\n─── Top 30 因子 (Long-Only, 未来5天收益, Top20%) ───")
pr(f"{'因子':20s} {'年化%':8s} {'波动%':8s} {'Sharpe':8s} {'胜率%':6s} {'回撤%':8s} {'卡玛':8s}  说明")
pr("-"*105)
for _, r in bt_df.head(30).iterrows():
    pr(f"{r['factor']:20s} {r['ann_ret%']:7.2f}% {r['ann_vol%']:7.2f}% {r['sharpe']:+.3f} {r['win%']:5.1f}% {r['mdd%']:7.2f}% {r['calmar']:+.3f}  {r['desc'][:40]}")

bt_df.to_csv(os.path.join(OUT, 'backtest_results.csv'), index=False)

# ═══ 7. CATEGORY COMPARISON ═══
pr("\n" + "="*70)
pr("═══ 7. 类别对比 ═══")
pr("="*70)

categories = {
    'Momentum': [f'mom_{w}' for w in ['1d','3d','5d','10d','20d']],
    'Weighted Mom': [f'mom_exp_{w}' for w in ['3d','5d']] + [f'mom_lin_{w}' for w in ['3d','5d']],
    'Reversal': [f'rev_{w}' for w in ['1d','3d','5d','10d','20d']],
    'Weighted Rev': [f'rev_exp_{w}' for w in ['3d','5d']] + [f'rev_lin_{w}' for w in ['3d','5d']],
    'Acceleration': [f'accel_{l}' for l in ['3d_1d','5d_3d','5d_20d','3d_20d']],
    'Deceleration': [f'decel_{l}' for l in ['3d_1d','5d_3d','5d_20d','3d_20d']],
    '★ 高波×高收': [f'retXvol_{wr}_{wv}' for wr,wv in [('3d','5d'),('5d','10d'),('10d','20d')]],
    '风险调整动量': [f'risk_mom_{wr}_{wv}' for wr,wv in [('3d','5d'),('5d','10d'),('10d','20d')]],
    'Vol仅波动': [f'vol_{w}' for w in ['5d','10d','20d']],
    'Consistency': [f'pos_pct_{w}' for w in ['5d','10d','20d']],
}

pr(f"\n{'类别':20s} {'最佳因子':20s} {'IC':9s} {'IR':8s} {'年化%':8s} {'Sharpe':8s} {'回撤%':8s}")
pr("-"*90)

best_per_cat = {}
for cat, factors in categories.items():
    valid = [f for f in factors if f in panel_ext.columns]
    if not valid: continue
    
    # Get IC info
    ic_sub = ic_df[ic_df['factor'].isin(valid)].sort_values('ir', ascending=False)
    best_ic = ic_sub.head(1)
    
    # Get BT info
    bt_sub = bt_df[bt_df['factor'].isin(valid)].sort_values('sharpe', ascending=False)
    best_bt = bt_sub.head(1)
    
    best_f = best_bt.iloc[0] if len(best_bt) > 0 else None
    best_ic_row = best_ic.iloc[0] if len(best_ic) > 0 else None
    
    if best_f is not None:
        ic_val = best_ic_row['mean_ic'] if best_ic_row is not None else 0
        ir_val = best_ic_row['ir'] if best_ic_row is not None else 0
        pr(f"{cat:20s} {best_f['factor']:20s} {ic_val:+.5f} {ir_val:+.4f} {best_f['ann_ret%']:7.2f}% {best_f['sharpe']:+.3f} {best_f['mdd%']:7.2f}%")
        best_per_cat[cat] = {'factor': best_f['factor'], 'sharpe': best_f['sharpe'], 'ann': best_f['ann_ret%']}

# Focus comparison: Simple return windows (does recent = better?)
pr("\n" + "="*70)
pr("═══ 8. 核心问题分析 ═══")
pr("="*70)

pr("\n① 问题: 近期收益是否比远期收益更有效?")
pr("─── 比较 mom_1d, mom_3d, mom_5d, mom_10d, mom_20d ───")
for w in ['1d','3d','5d','10d','20d']:
    f = f'mom_{w}'
    ic_r = compute_ic(panel_ext, f)
    bt_r = bt_df[bt_df['factor']==f]
    if len(bt_r) > 0:
        b = bt_r.iloc[0]
        pr(f"  {w:>4s} | IC={ic_r['mean_ic']:+.5f} IR={ic_r['ir']:+.4f} | Ann={b['ann_ret%']:7.2f}% SR={b['sharpe']:+.3f} MDD={b['mdd%']:7.2f}%")

pr("\n② 问题: 加权(近期权重更高)动量比简单动量更有效?")
for w in ['3d','5d','10d']:
    simple = compute_ic(panel_ext, f'mom_{w}')
    exp = compute_ic(panel_ext, f'mom_exp_{w}')
    lin = compute_ic(panel_ext, f'mom_lin_{w}')
    pr(f"  {w:>4s}: Simple IC={simple['mean_ic']:+.5f} | Exp IC={exp['mean_ic']:+.5f} | Lin IC={lin['mean_ic']:+.5f}")

pr("\n③ 问题: 高波×高收因子表现如何? (用户最想要的)")
for wr, wv in [('3d','5d'),('5d','10d'),('10d','20d')]:
    f = f'retXvol_{wr}_{wv}'
    ic_r = compute_ic(panel_ext, f)
    bt_r = bt_df[bt_df['factor']==f]
    if len(bt_r) > 0:
        b = bt_r.iloc[0]
        pr(f"  retXvol_{wr}_{wv}: IC={ic_r['mean_ic']:+.5f} IR={ic_r['ir']:+.4f} | Ann={b['ann_ret%']:7.2f}% SR={b['sharpe']:+.3f} MDD={b['mdd%']:7.2f}%")

pr("\n④ 最佳因子的经济学特征:")
best_overall = bt_df.iloc[0]['factor']
pr(f"  最佳因子: {best_overall} (Sharpe={bt_df.iloc[0]['sharpe']}, Ann={bt_df.iloc[0]['ann_ret%']:.1f}%)")

# Check industry exposure
pr("\n  行业偏好 (最高分20% vs 最低分20%):")
day0 = panel_ext['trade_date'].iloc[0]
sub = panel_ext[panel_ext['trade_date']==day0].dropna(subset=[best_overall, 'industry'])
if len(sub) > 30:
    n = max(3, int(len(sub)*0.20))
    sub = sub.sort_values(best_overall, ascending=False)
    top_ind = sub.iloc[:n]['industry'].value_counts()
    bot_ind = sub.iloc[-n:]['industry'].value_counts()
    pr(f"  高分组 Top 行业: {dict(top_ind.head(5))}")
    pr(f"  低分组 Top 行业: {dict(bot_ind.head(5))}")

# Year-by-year for best factor
pr(f"\n  分年度表现 ({best_overall}):")
panel_ext['year'] = panel_ext['trade_date'].dt.year
for y, g in panel_ext.groupby('year'):
    sub = g.dropna(subset=[best_overall, 'correct_fwd_ret_5'])
    if len(sub) < 100: continue
    sub = sub.sort_values(best_overall, ascending=False)
    n = max(3, int(len(sub)*0.20))
    long_r = sub.iloc[:n]['correct_fwd_ret_5'].mean()
    bot_r = sub.iloc[-n:]['correct_fwd_ret_5'].mean()
    pr(f"    {int(y)}: 多={long_r:.2f}% 空={bot_r:.2f}% 多空={long_r-bot_r:.2f}%")

# ═══ 9. COMPARISON WITH EXISTING FACTORS ═══
pr("\n" + "="*70)
pr("═══ 9. 与已有因子对比 ═══")
pr("="*70)

existing_factors = ['v9_pure_strev1', 'v9_pure_strev5', 'v9_pure_mom20']
for f in existing_factors:
    ic_r = compute_ic(panel, f)
    pr(f"  {f:25s}: IC={ic_r['mean_ic']:+.5f} IR={ic_r['ir']:+.4f}")

# Also check v9_ensemble factors
for f in panel.columns:
    if 'ensemble' in f:
        ic_r = compute_ic(panel, f)
        if abs(ic_r['mean_ic']) > 0.001:
            pr(f"  {f:25s}: IC={ic_r['mean_ic']:+.5f} IR={ic_r['ir']:+.4f}")

# ═══ 10. SAVE SUMMARY ═══
pr("\n" + "="*70)
pr("═══ 10. 保存摘要 ═══")
pr("="*70)

top_ic_list = ic_1d.head(20)[['factor','mean_ic','ir','win%']].to_dict('records')
top_bt_list = bt_df.head(20)[['factor','ann_ret%','sharpe','mdd%','desc']].to_dict('records')

summary = {
    'total_factors_tested': len(valid_configs),
    'runtime_seconds': round(time.time()-T0, 1),
    'top_ic_factors': top_ic_list,
    'top_bt_factors': top_bt_list,
    'best_per_category': best_per_cat,
    'best_overall_factor': best_overall,
    'best_overall_sharpe': bt_df.iloc[0]['sharpe'],
    'best_overall_ann': bt_df.iloc[0]['ann_ret%']
}
with open(os.path.join(OUT, 'summary.json'), 'w') as f:
    json.dump(top_ic_list, f, ensure_ascii=False, indent=2, default=str)

pr(f"\n✅ 分析完成!")
pr(f"  总耗时: {time.time()-T0:.1f} 秒")
pr(f"  结果保存: {OUT}")
pr(f"  文件: ic_results.csv, backtest_results.csv, summary.json")
