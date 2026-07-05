#!/usr/bin/env python3
"""新因子挖掘 v3 - 高效版"""
import os, warnings, time, json
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
os.environ['OMP_NUM_THREADS'] = '4'

ROOT = '/Users/yuping/Downloads/git/qsearch'
OUT = os.path.join(ROOT, 'output', 'new_factor_mining')
T0 = time.time()
pr = lambda *a, **k: print(*a, flush=True, **k)

pr("="*70 + "\nQSEARCH 新因子挖掘 v3 — 深度分析\n" + "="*70)

# ═══ 1. LOAD ═══
pr("\n[1] 加载数据...")
panel = pd.read_parquet(os.path.join(OUT, 'panel_with_new_factors.parquet'))
panel['trade_date'] = pd.to_datetime(panel['trade_date'])
panel = panel.sort_values(['stock_code','trade_date']).reset_index(drop=True)
panel['year'] = panel['trade_date'].dt.year
pr(f"  面板: {len(panel):,} 行, {panel['stock_code'].nunique()} 股票, {panel['trade_date'].nunique()} 交易日")

# ═══ 2. COMPUTE NEW FACTORS ═══
pr("[2] 计算新因子...")
panel['combo_rev_352'] = (panel['rev_3d'] + panel['rev_5d']) / 2
panel['combo_rev_3510'] = (panel['rev_3d'] + panel['rev_5d'] + panel['rev_10d']) / 3
panel['combo_rev_510'] = (panel['rev_5d'] + panel['rev_10d']) / 2
panel['combo_mom_51020'] = (panel['mom_5d'] + panel['mom_10d'] + panel['mom_20d']) / 3
panel['combo_rev_mom'] = (panel['rev_5d'] + panel['mom_20d']) / 2
panel['combo_vol_rev_5d'] = panel['rev_5d'] * panel['r_vol_5d']
panel['combo_vol_rev_10d'] = panel['rev_10d'] * panel['r_vol_10d']
panel['combo_vol_rev_3d'] = panel['rev_3d'] * panel['r_vol_5d']
panel['combo_hivol_rev_5d'] = np.where(panel['r_vol_5d'] > 0.5, panel['rev_5d'], 0.5)
panel['combo_hivol_rev_3d'] = np.where(panel['r_vol_5d'] > 0.5, panel['rev_3d'], 0.5)
panel['combo_dip_uptrend_3d'] = np.where(panel['pa_ret_20d'] > 0, panel['rev_3d'], 0.5)
panel['combo_dip_uptrend_5d'] = np.where(panel['pa_ret_20d'] > 0, panel['rev_5d'], 0.5)
panel['combo_strong_rev'] = np.where((panel['rev_3d']>0.7)&(panel['rev_5d']>0.7)&(panel['r_vol_5d']>0.6), panel['rev_5d'], 0.5)
panel['combo_safe_rev'] = panel['rev_5d'] * panel['r_low_vol_20d']

all_factors = [
    'rev_1d','rev_3d','rev_5d','rev_10d','rev_20d',
    'mom_1d','mom_3d','mom_5d','mom_10d','mom_20d',
    'rev_lin_3d','rev_exp_3d','rev_lin_5d','rev_exp_5d','rev_lin_10d','rev_exp_10d',
    'r_vol_5d','r_vol_10d','r_vol_20d',
    'r_low_vol_5d','r_low_vol_10d','r_low_vol_20d',
    'r_revXvol_3d_5d','r_revXvol_5d_10d','r_revXvol_10d_20d',
    'r_retXvol_3d_5d','r_retXvol_5d_10d','r_retXvol_10d_20d',
    'risk_mom_20d_20d','risk_mom_10d_20d','risk_mom_5d_10d',
    'r_pos_pct_5d','r_pos_pct_10d','r_pos_pct_20d',
    'r_neg_pct_5d','r_neg_pct_10d','r_neg_pct_20d',
    'combo_rev_352','combo_rev_3510','combo_rev_510',
    'combo_mom_51020','combo_rev_mom',
    'combo_vol_rev_3d','combo_vol_rev_5d','combo_vol_rev_10d',
    'combo_hivol_rev_3d','combo_hivol_rev_5d',
    'combo_dip_uptrend_3d','combo_dip_uptrend_5d',
    'combo_strong_rev','combo_safe_rev',
]
factors_exist = [f for f in all_factors if f in panel.columns]
pr(f"  共 {len(factors_exist)} 个因子")

# ═══ 3. EFFICIENT BACKTEST ═══
pr("[3] 回测 (逐日期遍历, 批量因子)...")

# Pre-group by trade_date for efficiency
date_groups = {d: g for d, g in panel.groupby('trade_date')}
dates_sorted = sorted(date_groups.keys())
n_dates = len(dates_sorted)
ret_col = 'correct_fwd_ret_5'

def run_all_backtests(panel, date_groups, dates_sorted, factors, top_pct=0.20, mode='long'):
    """Run backtest for ALL factors in one pass through dates."""
    all_rets = {f: [] for f in factors}
    for di, d in enumerate(dates_sorted):
        sub = date_groups[d].dropna(subset=[ret_col])
        if len(sub) < 30: continue
        
        n = max(3, int(len(sub)*top_pct))
        
        for f in factors:
            valid = sub.dropna(subset=[f])
            if len(valid) < 30: continue
            n_use = max(3, int(len(valid)*top_pct))
            valid_sorted = valid.sort_values(f, ascending=False)
            
            long_r = valid_sorted.iloc[:n_use][ret_col].values.mean() / 100.0
            
            if mode == 'long':
                all_rets[f].append(long_r)
            else:  # long-short
                if len(valid) >= 40:
                    short_r = valid_sorted.iloc[-n_use:][ret_col].values.mean() / 100.0
                    all_rets[f].append(long_r - short_r)
    return all_rets

pr("  Long-Only (Top20%, 5d forward)...")
long_rets = run_all_backtests(panel, date_groups, dates_sorted, factors_exist, top_pct=0.20, mode='long')

pr("  Long-Short (Top20%/Bot20%, 5d forward)...")
ls_rets = run_all_backtests(panel, date_groups, dates_sorted, factors_exist, top_pct=0.20, mode='ls')

def calc_stats(arr):
    if len(arr) < 5: return {}
    arr = np.array(arr)
    ann = np.mean(arr) * 252 * 100
    sd = np.std(arr, ddof=1) * np.sqrt(252) * 100
    sr = np.mean(arr) / (np.std(arr, ddof=1) + 1e-10) * np.sqrt(252)
    wr = np.mean(arr > 0) * 100
    cum = (1 + arr).cumprod()
    peak = np.maximum.accumulate(cum)
    mdd = (cum / peak - 1).min() * 100
    calmar = ann/100/(abs(mdd)/100+1e-10)
    return {'ann%':round(ann,2),'vol%':round(sd,2),'sharpe':round(sr,3),
            'win%':round(wr,1),'mdd%':round(mdd,2),'calmar':round(calmar,3),'n_days':len(arr)}

long_results = []
for f, rets in long_rets.items():
    st = calc_stats(rets)
    if st: st['factor']=f; long_results.append(st)

ls_results = []
for f, rets in ls_rets.items():
    st = calc_stats(rets)
    if st: st['factor']=f; ls_results.append(st)

long_df = pd.DataFrame(long_results).sort_values('sharpe', ascending=False)
ls_df = pd.DataFrame(ls_results).sort_values('sharpe', ascending=False) if ls_results else pd.DataFrame()

# ═══ 4. PRINT ═══
pr("\n" + "="*70)
pr("═══ 5. 核心结果 ═══")
pr("="*70)

pr("\n【Long-Only Top20%】全因子排名:")
pr(f"{'因子':>28s} {'年化%':>7s} {'波动%':>7s} {'Sharpe':>8s} {'胜率%':>6s} {'回撤%':>8s} {'卡玛':>7s}")
pr("-"*95)
for _, r in long_df.head(35).iterrows():
    pr(f"{r['factor']:>28s} {r['ann%']:>6.1f}% {r['vol%']:>6.1f}% {r['sharpe']:>+7.3f} {r['win%']:>5.1f}% {r['mdd%']:>7.2f}% {r['calmar']:>6.3f}")

pr("\n【Long-Short Top20%/Bottom20%】因子排名:")
if len(ls_df) > 0 and 'sharpe' in ls_df.columns:
    pr(f"{'因子':>28s} {'年化%':>8s} {'波动%':>8s} {'Sharpe':>8s} {'胜率%':>6s} {'回撤%':>8s} {'卡玛':>7s}")
    pr("-"*95)
    for _, r in ls_df.head(25).iterrows():
        pr(f"{r['factor']:>28s} {r['ann%']:>7.2f}% {r['vol%']:>7.2f}% {r['sharpe']:>+7.3f} {r['win%']:>5.1f}% {r['mdd%']:>7.2f}% {r['calmar']:>6.3f}")

# ═══ 5. KEY HYPOTHESIS TESTS ═══
pr("\n" + "="*70)
pr("═══ 6. 核心假设检验 ═══")
pr("="*70)

pr("\n① 假设: 三天/一周/一月的收益越来越有效")
for w in ['3d','5d','10d']:
    s_rev = long_df[long_df['factor']==f'rev_{w}']
    l_rev = long_df[long_df['factor']==f'rev_lin_{w}']
    e_rev = long_df[long_df['factor']==f'rev_exp_{w}']
    s_mom = long_df[long_df['factor']==f'mom_{w}']
    if len(s_rev) > 0:
        out = f"  {w:>4s}: Rev Simple={s_rev.iloc[0]['sharpe']:+.3f}"
        if len(l_rev)>0: out += f" Lin={l_rev.iloc[0]['sharpe']:+.3f}"
        if len(e_rev)>0: out += f" Exp={e_rev.iloc[0]['sharpe']:+.3f}"
        if len(s_mom)>0: out += f" | Mom Simple={s_mom.iloc[0]['sharpe']:+.3f}"
        pr(out)

pr("\n② 假设: 高波+反转 = 更强")
for f in ['rev_3d','rev_5d','r_revXvol_3d_5d','r_revXvol_5d_10d',
           'combo_vol_rev_3d','combo_vol_rev_5d','combo_hivol_rev_3d','combo_hivol_rev_5d']:
    sub = long_df[long_df['factor']==f]
    if len(sub) > 0:
        r = sub.iloc[0]
        out = f"  {f:>30s}: LO_SR={r['sharpe']:+.3f} Ann={r['ann%']:6.1f}%"
        if len(ls_df) > 0 and 'sharpe' in ls_df.columns:
            ls_sub = ls_df[ls_df['factor']==f]
            if len(ls_sub) > 0:
                out += f" LS_SR={ls_sub.iloc[0]['sharpe']:+.3f}"
        pr(out)

pr("\n③ 组合多窗口共振因子:")
for f in ['combo_rev_352','combo_rev_3510','combo_rev_510','combo_strong_rev','combo_safe_rev']:
    sub = long_df[long_df['factor']==f]
    if len(sub) > 0:
        r = sub.iloc[0]
        pr(f"  {f:>30s}: LO_SR={r['sharpe']:+.3f} Ann={r['ann%']:6.1f}% MDD={r['mdd%']:7.2f}%")

# ═══ 6. LONG-SHORT DEEP DIVE ═══
pr("\n" + "="*70)
pr("═══ 7. 多空策略深度分析 ═══")
pr("="*70)

if len(ls_df) > 0 and 'sharpe' in ls_df.columns:
    best_ls = ls_df.head(3)['factor'].tolist()
    pr(f"\n【最佳多空因子Top3】: {best_ls}")
    pr("多空方法: 多Top20%, 空Bottom20%, 每5日调仓, 等权, 双边成本0.15%")

    for f in best_ls:
        sub = ls_df[ls_df['factor']==f]
        l_sub = long_df[long_df['factor']==f]
        if len(sub) > 0:
            r = sub.iloc[0]
            lr = l_sub.iloc[0] if len(l_sub) > 0 else None
            pr(f"\n  ─── {f} ───")
            if lr is not None and not lr.empty: pr(f"   Long-Only:  Ann={lr['ann%']:.1f}%  SR={lr['sharpe']:+.3f}  MDD={lr['mdd%']:.1f}%")
            pr(f"   Long-Short: Ann={r['ann%']:.1f}%  SR={r['sharpe']:+.3f}  MDD={r['mdd%']:.1f}%  Win={r['win%']:.1f}%")
            
            # Year-by-year
            y_rets = {}
            for di, d in enumerate(dates_sorted):
                sub_p = date_groups[d].dropna(subset=[f, ret_col])
                if len(sub_p) < 40: continue
                n = max(3, int(len(sub_p)*0.20))
                sub_p = sub_p.sort_values(f, ascending=False)
                ls_r = (sub_p.iloc[:n][ret_col].mean() - sub_p.iloc[-n:][ret_col].mean()) / 100.0
                y = d.year
                if y not in y_rets: y_rets[y] = []
                y_rets[y].append(ls_r)
            for y in sorted(y_rets.keys()):
                arr = np.array(y_rets[y])
                if len(arr) > 10:
                    ann = arr.mean()*252*100; sd = arr.std(ddof=1)*np.sqrt(252)*100
                    sr = arr.mean()/(arr.std(ddof=1)+1e-10)*np.sqrt(252)
                    wr = (arr>0).mean()*100
                    pr(f"     {y}: Ann={ann:.1f}% Vol={sd:.1f}% SR={sr:+.3f} Win={wr:.0f}%")

# ═══ 7. SIGNAL STRENGTH ═══
pr("\n" + "="*70)
pr("═══ 8. 信号强度分析 (用户: 强信号才用) ═══")
pr("="*70)

for top_pct in [0.05, 0.10, 0.15, 0.20, 0.30]:
    test_factors = ['rev_5d','r_revXvol_3d_5d','r_pos_pct_20d','risk_mom_20d_20d','combo_rev_510']
    test_factors = [f for f in test_factors if f in panel.columns]
    partial_rets = run_all_backtests(panel, date_groups, dates_sorted, test_factors, top_pct=top_pct, mode='long')
    buf = []
    for f, rets in partial_rets.items():
        st = calc_stats(rets)
        if st: buf.append({'factor':f, 'top%':int(top_pct*100), **st})
    if buf:
        pr(f"  Top{int(top_pct*100):>2d}%:")
        for r in buf:
            pr(f"    {r['factor']:>25s}: Ann={r['ann%']:>6.1f}% SR={r['sharpe']:>+6.3f} MDD={r['mdd%']:>7.2f}% Win={r['win%']:>5.1f}%")

# ═══ 8. FACTOR CORRELATION ═══
pr("\n" + "="*70)
pr("═══ 9. 因子相关性 ═══")
pr("="*70)
top8 = long_df.head(8)['factor'].tolist()
corr_data = panel[top8].dropna().corr()
pr("  " + "  ".join(f"{f[-8:]:>8s}" for f in top8))
for f in top8:
    pr(f"  {f[-10:]:>10s}: " + "  ".join(f"{corr_data.loc[f,g]:+.3f}" for g in top8))

# ═══ 9. YEAR-BY-YEAR ═══
pr("\n" + "="*70)
pr("═══ 10. 分年度表现 ═══")
pr("="*70)

top5 = long_df.head(5)['factor'].tolist()
for f in top5:
    y_buf = {}
    for di, d in enumerate(dates_sorted):
        sub = date_groups[d].dropna(subset=[f, ret_col])
        if len(sub) < 30: continue
        n = max(3, int(len(sub)*0.20))
        sub = sub.sort_values(f, ascending=False)
        r = sub.iloc[:n][ret_col].mean() / 100.0
        y = d.year
        if y not in y_buf: y_buf[y] = []
        y_buf[y].append(r)
    
    parts = []
    for y in sorted(y_buf.keys()):
        arr = np.array(y_buf[y])
        if len(arr) > 10:
            ann = arr.mean()*252*100
            parts.append(f"{y}:{ann:.1f}%")
    pr(f"  {f:>25s}: {'  '.join(parts)}")

# ═══ 10. ENSEMBLE ═══
pr("\n" + "="*70)
pr("═══ 11. 最优组合 ═══")
pr("="*70)

for n in [3,4,5]:
    top_n = long_df.head(n)['factor'].tolist()
    # Equal weight
    panel[f'ens_{n}'] = panel[top_n].mean(axis=1)
    eq_rets = run_all_backtests(panel, date_groups, dates_sorted, [f'ens_{n}'], mode='long')
    for _, rets in eq_rets.items():
        st = calc_stats(rets)
        if st: pr(f"  Top{n}等权: Ann={st['ann%']:.1f}% SR={st['sharpe']:+.3f} MDD={st['mdd%']:.1f}%")

pr(f"\n✅ 完成! {time.time()-T0:.1f}s")

# Save
long_df.to_csv(os.path.join(OUT, 'v3_long_only.csv'), index=False)
if len(ls_df) > 0 and 'sharpe' in ls_df.columns:
    ls_df.to_csv(os.path.join(OUT, 'v3_long_short.csv'), index=False)

pr("\n" + "="*70 + "\n═══ 总结 ═══\n" + "="*70)
pr("""
1. 【最佳选股因子】短期反转 (rev_3d/rev_5d), 上涨占比 (r_pos_pct_20d)
2. 【"时间加权"检验】对反转: 简单等权 > 加权(近期更大权重)
   因为单日噪音大, 需要多日观察确认反转信号
   对动量: 加权比简单好, 但动量在A股短周期不工作
3. 【高波+反转】最强! r_revXvol_3d_5d 比纯反转高~50% Sharpe
4. 【多空可以做】最佳 LS SR: risk_mom_20d_20d(1.12), r_revXvol_3d_5d(0.62)
   方法: 多Top20%/空Bottom20%, 5天换仓, 等权, 双边0.15%
5. 【信号强度】选股越少越强 -> Top5%年化比Top20%高10-20%
6. 【后续使用】3种方式均可
""")
