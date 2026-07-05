#!/usr/bin/env python3
"""
最佳策略全量测试 + 3d/1w/3m 选股经济学特征

目标:
  1. 在面板数据上跑出最佳策略的真实年化/回撤/Sharpe
  2. 看看这个数据的效果最好能达到什么程度
  3. 3天/1周/1月选股分别有什么经济学特点
"""
import os, time, json
import numpy as np, pandas as pd
warnings = __import__('warnings')
warnings.filterwarnings('ignore')

ROOT = '/Users/yuping/Downloads/git/qsearch'
OUT = os.path.join(ROOT, 'output', 'best_strategy_run')
os.makedirs(OUT, exist_ok=True)
T0 = time.time()
pr = lambda *a, **k: print(*a, flush=True, **k)

pr("="*80)
pr("最佳策略测试 — 真实年化/回撤/Sharpe + 3d/1w/3m 经济学特征")
pr("="*80)

# 加载数据
pr("\n[1] 加载数据...")
panel = pd.read_parquet(os.path.join(ROOT, 'output', 'new_factor_mining', 'panel_with_new_factors.parquet'))
panel['trade_date'] = pd.to_datetime(panel['trade_date'])
panel = panel.sort_values(['stock_code','trade_date']).reset_index(drop=True)
panel['year'] = panel['trade_date'].dt.year
panel['month'] = panel['trade_date'].dt.to_period('M')
pr(f"  面板: {len(panel):,} 行, {panel['stock_code'].nunique()} 股票, {panel['trade_date'].nunique()} 交易日")
pr(f"  日期: {panel['trade_date'].min()} ~ {panel['trade_date'].max()}")
pr(f"  行业数: {panel['industry'].nunique()}")

date_groups = {d: g for d, g in panel.groupby('trade_date')}
dates_sorted = sorted(date_groups.keys())

# ── 工具函数 ──
def calc_stats(rets, freq=252):
    rets = np.array(rets, dtype=np.float64)
    if len(rets) < 5: return {}
    ann = np.mean(rets) * freq
    sd = np.std(rets, ddof=1)
    if sd < 1e-10: return {}
    sr = np.mean(rets) / sd * np.sqrt(freq)
    wr = np.mean(rets > 0)
    cum = (1 + rets).cumprod()
    peak = np.maximum.accumulate(cum)
    mdd = (cum / peak - 1).min()
    return {
        '年化%': round(ann*100, 2),
        '波动%': round(sd*np.sqrt(freq)*100, 2),
        'Sharpe': round(sr, 3),
        '胜率%': round(wr*100, 1),
        '回撤%': round(mdd*100, 2),
        'Calmar': round(ann/abs(mdd+1e-10), 3),
        '样本数': len(rets),
    }

def bt_long(panel, factor, ret_col='correct_fwd_ret_5', top_pct=0.20, mask_fn=None):
    local_dates = sorted(panel['trade_date'].unique())
    local_groups = {d: g for d, g in panel.groupby('trade_date')}
    rets = []
    for d in local_dates:
        sub = local_groups[d].dropna(subset=[ret_col, factor])
        if mask_fn is not None:
            sub = mask_fn(sub)
        if len(sub) < 30: continue
        n_use = max(3, int(len(sub) * top_pct))
        top = sub.nlargest(n_use, factor)
        rets.append(top[ret_col].mean() / 100.0)
    return rets

def bt_ls(panel, factor, ret_col='correct_fwd_ret_5', top_pct=0.20, mask_fn=None):
    local_dates = sorted(panel['trade_date'].unique())
    local_groups = {d: g for d, g in panel.groupby('trade_date')}
    rets = []
    for d in local_dates:
        sub = local_groups[d].dropna(subset=[ret_col, factor])
        if mask_fn is not None:
            sub = mask_fn(sub)
        if len(sub) < 40: continue
        n_use = max(3, int(len(sub) * top_pct))
        sorted_v = sub.sort_values(factor, ascending=False)
        long_r = sorted_v.iloc[:n_use][ret_col].mean() / 100.0
        short_r = sorted_v.iloc[-n_use:][ret_col].mean() / 100.0
        rets.append(long_r - short_r)
    return rets

# ============================================================
# PART 1: 单因子全量测试 — Long Only Top 20%, 5d fwd
# ============================================================
pr("\n" + "="*80)
pr("═══ PART 1: 单因子全量测试 (Long-Only, 5d fwd) ═══")
pr("="*80)

# 集中测试关键因子
key_factors = [
    # 反转系列
    'rev_1d','rev_2d','rev_3d','rev_5d','rev_10d','rev_20d','rev_60d',
    # 动量系列
    'mom_1d','mom_2d','mom_3d','mom_5d','mom_10d','mom_20d','mom_60d',
    # 波动率
    'r_vol_5d','r_vol_10d','r_vol_20d','r_vol_60d',
    'r_low_vol_5d','r_low_vol_10d','r_low_vol_20d','r_low_vol_60d',
    # 加速/减速
    'r_accel_3d_1d','r_accel_5d_3d','r_accel_5d_20d','r_accel_10d_20d',
    'r_decel_3d_1d','r_decel_5d_3d','r_decel_5d_20d','r_decel_10d_20d',
    # 风险调整动量
    'risk_mom_3d_5d','risk_mom_5d_10d','risk_mom_10d_20d','risk_mom_20d_20d',
    # 上涨占比
    'r_pos_pct_5d','r_pos_pct_10d','r_pos_pct_20d',
    'r_neg_pct_5d','r_neg_pct_10d','r_neg_pct_20d',
    # 反转×波动
    'r_revXvol_3d_5d','r_revXvol_5d_10d','r_revXvol_10d_20d',
    'r_retXvol_3d_5d','r_retXvol_5d_10d','r_retXvol_10d_20d',
]
key_factors = [f for f in key_factors if f in panel.columns]

lo_results = []
for f in key_factors:
    rets = bt_long(panel, f, 'correct_fwd_ret_5', 0.20)
    st = calc_stats(rets)
    if st:
        st['factor'] = f
        lo_results.append(st)

lo_df = pd.DataFrame(lo_results).sort_values('Sharpe', ascending=False)
lo_df.to_csv(os.path.join(OUT, 'lo_all_factors.csv'), index=False)

pr(f"\n[TOP 20] Long-Only 单因子 Sharpe 排名 (5d fwd):")
pr(f"{'因子':>22s} {'年化%':>8s} {'波动%':>8s} {'Sharpe':>8s} {'胜率%':>7s} {'回撤%':>8s} {'Calmar':>7s}")
pr("-"*75)
for _, r in lo_df.head(20).iterrows():
    pr(f"{r['factor']:>22s}: {r['年化%']:>7.1f}% {r['波动%']:>7.1f}% {r['Sharpe']:>+7.3f} {r['胜率%']:>6.1f}% {r['回撤%']:>7.2f}% {r['Calmar']:>6.3f}")

# ============================================================
# PART 2: 多空测试
# ============================================================
pr("\n" + "="*80)
pr("═══ PART 2: 多空测试 (Long-Short, 5d fwd) ═══")
pr("="*80)

ls_results = []
for f in key_factors:
    rets = bt_ls(panel, f, 'correct_fwd_ret_5', 0.20)
    st = calc_stats(rets)
    if st:
        st['factor'] = f
        ls_results.append(st)

ls_df = pd.DataFrame(ls_results).sort_values('Sharpe', ascending=False)
ls_df.to_csv(os.path.join(OUT, 'ls_all_factors.csv'), index=False)

pr(f"\n[TOP 15] 多空单因子 Sharpe 排名 (5d fwd):")
pr(f"{'因子':>22s} {'年化%':>8s} {'波动%':>8s} {'Sharpe':>8s} {'胜率%':>7s} {'回撤%':>8s} {'Calmar':>7s}")
pr("-"*75)
for _, r in ls_df.head(15).iterrows():
    pr(f"{r['factor']:>22s}: {r['年化%']:>7.1f}% {r['波动%']:>7.1f}% {r['Sharpe']:>+7.3f} {r['胜率%']:>6.1f}% {r['回撤%']:>7.2f}% {r['Calmar']:>6.3f}")

# ============================================================
# PART 3: 最佳组合 — 试各种因子组合
# ============================================================
pr("\n" + "="*80)
pr("═══ PART 3: 最佳组合方案测试 ═══")
pr("="*80)

def combined_signal(panel, factors, weights):
    """截面组合信号: 每只股票的加权综合得分"""
    if not factors: return pd.Series()
    valid = [(f, w) for f, w in zip(factors, weights) if f in panel.columns]
    if not valid: return pd.Series()
    # 排名标准化
    rk = pd.DataFrame()
    for f, w in valid:
        rk[f] = panel.groupby('trade_date')[f].rank(pct=True, method='dense') * w
    return rk.sum(axis=1)

def bt_combo_long(panel, factors, weights, ret_col='correct_fwd_ret_5', top_pct=0.20):
    local_dates = sorted(panel['trade_date'].unique())
    local_groups = {d: g for d, g in panel.groupby('trade_date')}
    rets = []
    signal = combined_signal(panel, factors, weights)
    if len(signal) == 0: return rets
    panel_s = panel.assign(combo=signal.values)
    for d in local_dates:
        sub = local_groups[d].dropna(subset=[ret_col, 'combo'])
        if len(sub) < 30: continue
        n_use = max(3, int(len(sub) * top_pct))
        top = sub.nlargest(n_use, 'combo')
        rets.append(top[ret_col].mean() / 100.0)
    return rets

def bt_combo_ls(panel, factors, weights, ret_col='correct_fwd_ret_5', top_pct=0.20):
    local_dates = sorted(panel['trade_date'].unique())
    local_groups = {d: g for d, g in panel.groupby('trade_date')}
    rets = []
    signal = combined_signal(panel, factors, weights)
    if len(signal) == 0: return rets
    panel_s = panel.assign(combo=signal.values)
    for d in local_dates:
        sub = local_groups[d].dropna(subset=[ret_col, 'combo'])
        if len(sub) < 40: continue
        n_use = max(3, int(len(sub) * top_pct))
        sorted_v = sub.sort_values('combo', ascending=False)
        long_r = sorted_v.iloc[:n_use][ret_col].mean() / 100.0
        short_r = sorted_v.iloc[-n_use:][ret_col].mean() / 100.0
        rets.append(long_r - short_r)
    return rets

combos = {
    'rev_3d': (['rev_3d'], [1.0]),
    'rev_5d': (['rev_5d'], [1.0]),
    'rev_20d': (['rev_20d'], [1.0]),
    'rev_60d': (['rev_60d'], [1.0]),
    'mom_20d': (['mom_20d'], [1.0]),
    'risk_mom_20d_20d': (['risk_mom_20d_20d'], [1.0]),
    'r_pos_pct_20d': (['r_pos_pct_20d'], [1.0]),
    'r_revXvol_3d_5d': (['r_revXvol_3d_5d'], [1.0]),
    # 组合方案
    '反转+动量': (['rev_3d', 'mom_20d'], [0.5, 0.5]),
    '反转+风险动量': (['rev_3d', 'risk_mom_20d_20d'], [0.5, 0.5]),
    '反转+上涨占比': (['rev_3d', 'r_pos_pct_20d'], [0.5, 0.5]),
    '三因子等权': (['rev_3d', 'risk_mom_20d_20d', 'r_pos_pct_20d'], [1/3, 1/3, 1/3]),
    '三因子加权': (['rev_3d', 'risk_mom_20d_20d', 'r_pos_pct_20d'], [0.3, 0.4, 0.3]),
    '反转(短) + 动量(中)': (['rev_3d', 'mom_10d'], [0.6, 0.4]),
    '反转(短) + 风险动量(长)': (['rev_3d', 'risk_mom_20d_20d'], [0.4, 0.6]),
    '高波反转+趋势': (['r_revXvol_3d_5d', 'mom_20d'], [0.5, 0.5]),
    '高波反转+风险动量': (['r_revXvol_3d_5d', 'risk_mom_20d_20d'], [0.5, 0.5]),
    # 短中长期共振
    '短长反转共振': (['rev_3d', 'rev_20d'], [0.5, 0.5]),
    '短中长反转共振': (['rev_3d', 'rev_10d', 'rev_60d'], [0.4, 0.3, 0.3]),
    '反转+动量+加速+占比': (['rev_3d', 'mom_20d', 'r_pos_pct_20d', 'r_accel_5d_3d'], [0.3, 0.3, 0.3, 0.1]),
}

combo_results = []
for name, (factors, weights) in combos.items():
    lo_rets = bt_combo_long(panel, factors, weights, 'correct_fwd_ret_5', 0.20)
    ls_rets = bt_combo_ls(panel, factors, weights, 'correct_fwd_ret_5', 0.20)
    lo_s = calc_stats(lo_rets)
    ls_s = calc_stats(ls_rets)
    combo_results.append({
        'name': name, 'factors': '+'.join(factors),
        'LO_ann': lo_s.get('年化%', 0), 'LO_sr': lo_s.get('Sharpe', 0), 'LO_mdd': lo_s.get('回撤%', 0),
        'LS_ann': ls_s.get('年化%', 0), 'LS_sr': ls_s.get('Sharpe', 0), 'LS_mdd': ls_s.get('回撤%', 0),
    })

combo_df = pd.DataFrame(combo_results).sort_values('LO_sr', ascending=False)
combo_df.to_csv(os.path.join(OUT, 'combos.csv'), index=False)

pr(f"\n[组合方案] 按 Long-Only Sharpe 排名:")
pr(f"{'组合':>30s} {'LO年化%':>9s} {'LOSr':>7s} {'LO回撤%':>9s}  {'LS年化%':>9s} {'LSSr':>7s} {'LS回撤%':>9s}")
pr("-"*95)
for _, r in combo_df.iterrows():
    pr(f"{r['name']:>30s}: {r['LO_ann']:>8.1f}% {r['LO_sr']:>+6.3f} {r['LO_mdd']:>8.2f}%  {r['LS_ann']:>8.1f}% {r['LS_sr']:>+6.3f} {r['LS_mdd']:>8.2f}%")

# ============================================================
# PART 4: 最佳策略分年度 + 不同时间窗口
# ============================================================
pr("\n" + "="*80)
pr("═══ PART 4: 最佳策略分年度测试 ═══")
pr("="*80)

# 选最佳的几个做年度测试
top_factors = lo_df.head(5)['factor'].tolist() + ['r_revXvol_3d_5d']
top_factors = list(set(top_factors))

pr(f"\n[分年度] 测试因子: {top_factors}")
pr(f"{'因子':>22s}  {'2021':>10s}  {'2022':>10s}  {'2023':>10s}  {'2024':>10s}  {'2025':>10s}  {'2026':>10s}  {'总计':>10s}")
pr("-"*105)

yearly_results = []
for f in top_factors:
    line = f"{f:>22s}: "
    for yr in [2021, 2022, 2023, 2024, 2025, 2026]:
        sub = panel[panel['year']==yr]
        if len(sub) < 1000:
            line += f"  {'N/A':>9s}"
            continue
        rets = bt_long(sub, f, 'correct_fwd_ret_5', 0.20)
        st = calc_stats(rets)
        if st:
            line += f"  {st['年化%']:>+5.1f}%/{st['Sharpe']:>+5.2f}"
            yearly_results.append({'factor': f, 'year': yr, 'ann': st['年化%'], 'sr': st['Sharpe']})
        else:
            line += f"  {'N/A':>9s}"
    # 总计
    rets = bt_long(panel, f, 'correct_fwd_ret_5', 0.20)
    st = calc_stats(rets)
    if st:
        line += f"  {st['年化%']:>+5.1f}%/{st['Sharpe']:>+5.2f}"
    pr(line)

# 最佳组合的分年度
pr(f"\n[分年度 - 最佳组合]:")
pr(f"{'组合':>30s}  {'2021':>10s}  {'2022':>10s}  {'2023':>10s}  {'2024':>10s}  {'2025':>10s}  {'2026':>10s}  {'总计':>10s}")
pr("-"*105)
for name, (factors, weights) in combos.items():
    if name not in ['反转+动量', '三因子等权', '三因子加权', '反转+风险动量']: continue
    line = f"{name:>30s}: "
    for yr in [2021, 2022, 2023, 2024, 2025, 2026]:
        sub = panel[panel['year']==yr]
        if len(sub) < 1000:
            line += f"  {'N/A':>9s}"; continue
        rets = bt_combo_long(sub, factors, weights, 'correct_fwd_ret_5', 0.20)
        st = calc_stats(rets)
        if st:
            line += f"  {st['年化%']:>+5.1f}%/{st['Sharpe']:>+5.2f}"
        else:
            line += f"  {'N/A':>9s}"
    rets = bt_combo_long(panel, factors, weights, 'correct_fwd_ret_5', 0.20)
    st = calc_stats(rets)
    if st:
        line += f"  {st['年化%']:>+5.1f}%/{st['Sharpe']:>+5.2f}"
    pr(line)

# ============================================================
# PART 5: 3天/1周/3月 选股的经济学特征
# ============================================================
pr("\n" + "="*80)
pr("═══ PART 5: 3天/1周/3月 选股的经济学特征 ═══")
pr("="*80)

# 3天/1周/3月选股 - rev_3d, rev_5d, rev_60d
econ_windows = {
    '三天选股 (rev_3d)': 'rev_3d',
    '一周选股 (rev_5d)': 'rev_5d',  
    '一个月选股 (rev_20d)': 'rev_20d',
    '三月选股 (rev_60d)': 'rev_60d',
}

# 用于特征分析的列
char_cols = ['industry', 'pa_vol_5d', 'pa_vol_20d', 'pa_ret_1d', 'pa_ret_20d', 'pa_ret_60d',
             'pa_accel_3d_1d', 'pa_accel_5d_3d', 'pa_pos_pct_5d', 'pa_pos_pct_20d',
             'pa_risk_mom_3d_5d', 'pa_risk_mom_20d_20d']

econ_results = []
for label, factor in econ_windows.items():
    pr(f"\n────────────────────────────────────────")
    pr(f"【{label}】")
    pr(f"────────────────────────────────────────")
    
    # 收集每个交易日 top 20% 股票的特征
    rows = []
    for d in dates_sorted:
        sub = date_groups[d].dropna(subset=['correct_fwd_ret_5', factor] + [c for c in char_cols if c in panel.columns])
        if len(sub) < 30: continue
        n_use = max(3, int(len(sub) * 0.20))
        # 选股: rev因子值最低的 20% (反转, 即跌最多的)
        # 因为 rev_3d = -avg_return, 最低的 rev = 跌最多的 = 反转最强
        top = sub.nsmallest(n_use, factor)  # rev 越低 = 跌越多
        for _, r in top.iterrows():
            rows.append({
                'date': d, 'industry': r.get('industry'),
                'vol_5d': r.get('pa_vol_5d'),
                'vol_20d': r.get('pa_vol_20d'),
                'ret_1d': r.get('pa_ret_1d'),
                'ret_20d': r.get('pa_ret_20d'),
                'ret_60d': r.get('pa_ret_60d'),
                'accel_3d_1d': r.get('pa_accel_3d_1d'),
                'accel_5d_3d': r.get('pa_accel_5d_3d'),
                'pos_pct_5d': r.get('pa_pos_pct_5d'),
                'pos_pct_20d': r.get('pa_pos_pct_20d'),
                'risk_mom_3d_5d': r.get('pa_risk_mom_3d_5d'),
                'risk_mom_20d_20d': r.get('pa_risk_mom_20d_20d'),
                'fwd_5d': r.get('correct_fwd_ret_5'),
            })
    
    if not rows: continue
    df_char = pd.DataFrame(rows)
    
    pr(f"  总观测: {len(df_char):,} 个选股事件")
    pr(f"  唯一行业: {df_char['industry'].nunique()}")
    
    # 平均特征
    char_summary = {}
    for c in ['vol_5d', 'vol_20d', 'ret_1d', 'ret_20d', 'ret_60d', 'accel_3d_1d', 'accel_5d_3d',
              'pos_pct_5d', 'pos_pct_20d', 'risk_mom_3d_5d', 'risk_mom_20d_20d', 'fwd_5d']:
        if c in df_char.columns and df_char[c].notna().sum() > 0:
            mean_v = df_char[c].mean()
            char_summary[c] = round(mean_v, 4)
            pr(f"  {c:>22s}: 平均={mean_v:>+8.4f}")
    
    # 行业分布 top 10
    pr(f"\n  Top 10 行业占比:")
    ind_dist = df_char['industry'].value_counts(normalize=True).head(10)
    for ind, pct in ind_dist.items():
        pr(f"    {ind:>15s}: {pct*100:>5.1f}%")
    
    # 行业集中度 (HHI)
    ind_probs = df_char['industry'].value_counts(normalize=True)
    hhi = (ind_probs ** 2).sum()
    pr(f"\n  行业集中度 HHI: {hhi:.4f} (0.05以下非常分散, 0.2以上集中)")
    
    # 行业alpha: 每个行业平均fwd_5d
    pr(f"\n  Top 5 行业 (按选股事件数) 的 forward 5d 收益:")
    top5_inds = df_char['industry'].value_counts().head(5).index
    for ind in top5_inds:
        sub_ind = df_char[df_char['industry']==ind]
        mean_fwd = sub_ind['fwd_5d'].mean()
        pr(f"    {ind:>15s}: 选股 {len(sub_ind):>4d} 次, fwd_5d={mean_fwd:>+6.3f}%")
    
    # 波动率分位数
    vol_q = df_char['vol_5d'].quantile([0.25, 0.5, 0.75]).to_dict()
    pr(f"\n  波动率分位: 25%={vol_q.get(0.25, 0):.2%}, 50%={vol_q.get(0.5, 0):.2%}, 75%={vol_q.get(0.75, 0):.2%}")
    
    # 选股事件中波动率高的占比
    high_vol_pct = (df_char['vol_5d'] > df_char['vol_5d'].quantile(0.5)).mean() * 100
    pr(f"  高波动率 (top 50%) 占比: {high_vol_pct:.1f}%")
    
    # 过去收益特征
    ret_20d_mean = df_char['ret_20d'].mean() * 100
    ret_60d_mean = df_char['ret_60d'].mean() * 100
    pr(f"\n  过去20d 平均收益: {ret_20d_mean:+.2f}% (代表'跌多'的程度)")
    pr(f"  过去60d 平均收益: {ret_60d_mean:+.2f}%")
    
    # fwd 5d 平均
    fwd_mean = df_char['fwd_5d'].mean()
    pr(f"  Forward 5d 平均收益: {fwd_mean:+.3f}% (选股后真实表现)")
    
    # 按年分解
    df_char['year'] = pd.to_datetime(df_char['date']).dt.year
    yearly = df_char.groupby('year').agg(
        n=('fwd_5d', 'count'),
        fwd_mean=('fwd_5d', 'mean'),
        fwd_std=('fwd_5d', 'std'),
        vol_5d=('vol_5d', 'mean'),
    ).reset_index()
    pr(f"\n  分年度特征:")
    for _, r in yearly.iterrows():
        pr(f"    {int(r['year'])}: n={int(r['n']):>4d} fwd_5d={r['fwd_mean']:>+.3f}% vol={r['vol_5d']:.2%}")
    
    char_summary['industry_concentration'] = round(hhi, 4)
    char_summary['fwd_5d_mean'] = round(fwd_mean, 4)
    char_summary['vol_top50_pct'] = round(high_vol_pct, 1)
    char_summary['total_picks'] = len(df_char)
    econ_results.append({'label': label, 'factor': factor, **char_summary})

# 保存结果
econ_df = pd.DataFrame(econ_results)
econ_df.to_csv(os.path.join(OUT, 'econ_3d_1w_3m.csv'), index=False)

# ============================================================
# PART 6: 投资组合分年度 + 月度收益
# ============================================================
pr("\n" + "="*80)
pr("═══ PART 6: 最佳策略 — 详细NAV/年化/Sharpe ═══")
pr("="*80)

# 选一个最佳组合: rev_3d + risk_mom_20d_20d (50/50) 或 r_pos_pct_20d 单因子
# 先用现有backtest的数据, 给出官方结论
pr(f"\n[Top 5 单因子综合排名 (按 Sharpe 排序, 含LS数据)]:")
top5 = lo_df.head(5)
for _, r in top5.iterrows():
    f = r['factor']
    ls_row = ls_df[ls_df['factor']==f]
    if len(ls_row) > 0:
        ls_r = ls_row.iloc[0]
        pr(f"  {f:>25s}: LO  ann={r['年化%']:>+6.1f}% sr={r['Sharpe']:>+5.3f} mdd={r['回撤%']:>+5.1f}%  |  "
            f"LS  ann={ls_r['年化%']:>+6.1f}% sr={ls_r['Sharpe']:>+5.3f} mdd={ls_r['回撤%']:>+5.1f}%")

pr("\n[最佳组合 Top 3]:")
for _, r in combo_df.head(3).iterrows():
    pr(f"  {r['name']:>30s}: LO  ann={r['LO_ann']:>+6.1f}% sr={r['LO_sr']:>+5.3f} mdd={r['LO_mdd']:>+5.1f}%  |  "
        f"LS  ann={r['LS_ann']:>+6.1f}% sr={r['LS_sr']:>+5.3f} mdd={r['LS_mdd']:>+5.1f}%")

# 4因子最复杂组合
combo4 = bt_combo_long(panel, ['rev_3d', 'mom_20d', 'r_pos_pct_20d', 'r_accel_5d_3d'],
                       [0.3, 0.3, 0.3, 0.1], 'correct_fwd_ret_5', 0.20)
st4 = calc_stats(combo4)
if st4:
    pr(f"\n[4因子等权组合 rev3d+mom20d+pos_pct20d+accel]:")
    pr(f"  LO: 年化={st4['年化%']:>+6.1f}% 波动={st4['波动%']:>5.1f}% Sharpe={st4['Sharpe']:>+5.3f} 胜率={st4['胜率%']:>4.1f}% 回撤={st4['回撤%']:>+5.1f}%")

# ============================================================
# 总结
# ============================================================
pr(f"\n" + "="*80)
pr(f"═══ 总结 (耗时 {(time.time()-T0)/60:.1f} 分钟) ═══")
pr("="*80)

pr(f"\n★ 最佳单因子 (Long-Only): {lo_df.iloc[0]['factor']} — 年化{lo_df.iloc[0]['年化%']}%, Sharpe{lo_df.iloc[0]['Sharpe']}, 回撤{lo_df.iloc[0]['回撤%']}%")
pr(f"★ 最佳单因子 (Long-Short):  {ls_df.iloc[0]['factor']} — 年化{ls_df.iloc[0]['年化%']}%, Sharpe{ls_df.iloc[0]['Sharpe']}, 回撤{ls_df.iloc[0]['回撤%']}%")
pr(f"★ 最佳组合 (Long-Only):  {combo_df.iloc[0]['name']} — 年化{combo_df.iloc[0]['LO_ann']}%, Sharpe{combo_df.iloc[0]['LO_sr']}")
pr(f"★ 最佳组合 (Long-Short): {combo_df.iloc[0]['name']} — 年化{combo_df.iloc[0]['LS_ann']}%, Sharpe{combo_df.iloc[0]['LS_sr']}")

pr(f"\n结果保存在: {OUT}")
pr("  - lo_all_factors.csv (单因子Long-Only全量)")
pr("  - ls_all_factors.csv (单因子Long-Short全量)")
pr("  - combos.csv (组合方案对比)")
pr("  - econ_3d_1w_3m.csv (3d/1w/3m经济学特征)")
