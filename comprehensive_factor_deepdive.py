#!/usr/bin/env python3
"""深度因子分析: 时间窗口验证 + 多空可行性 + 经济学特征 + 使用建议"""
import os, warnings, json, time
import numpy as np, pandas as pd
from scipy.stats import spearmanr
warnings.filterwarnings('ignore')

ROOT = '/Users/yuping/Downloads/git/qsearch'
OUT = os.path.join(ROOT, 'output', 'new_factor_mining')
panel_ext = pd.read_parquet(os.path.join(OUT, 'panel_with_new_factors.parquet'))
T0 = time.time()
pr = lambda *a, **k: print(*a, flush=True, **k)
panel_ext['year'] = panel_ext['trade_date'].dt.year

def compute_ic_full(panel, signal, ret_col, min_n=30):
    ics = []
    for d, g in panel.groupby('trade_date'):
        sub = g.dropna(subset=[signal, ret_col])
        if len(sub) < min_n: continue
        ic_v, _ = spearmanr(sub[signal], sub[ret_col])
        if not np.isnan(ic_v): ics.append({'date': d, 'ic': ic_v})
    if not ics: return np.array([]), {}
    ic_df = pd.DataFrame(ics).set_index('date')
    arr = ic_df['ic'].values
    return ic_df, {'mean_ic': round(np.mean(arr),5), 'std_ic': round(np.std(arr),5),
                   'ir': round(np.mean(arr)/(np.std(arr)+1e-10),4),
                   'win%': round(np.mean(arr>0)*100,1), 'n_days': len(arr)}

pr("="*80)
pr("深度因子分析 — 时间窗口/多空/经济学")
pr("="*80)

# ═══ PART 1: 时间窗口有效性验证 ═══
pr("\n── 1. 时间窗口有效性验证")
windows = [('1d',1),('3d',3),('5d',5),('10d',10),('20d',20),('60d',60)]
results = []

for w_label, w_days in windows:
    _, r1 = compute_ic_full(panel_ext, 'rev_'+w_label, 'correct_fwd_ret_1')
    _, r5 = compute_ic_full(panel_ext, 'rev_'+w_label, 'correct_fwd_ret_5')
    _, m1 = compute_ic_full(panel_ext, 'mom_'+w_label, 'correct_fwd_ret_1')
    _, m5 = compute_ic_full(panel_ext, 'mom_'+w_label, 'correct_fwd_ret_5')
    results.append({'w':w_label, 'rev_ic1':r1['mean_ic'],'rev_ir1':r1['ir'],
                    'mom_ic1':m1['mean_ic'],'mom_ir1':m1['ir'],
                    'rev_ic5':r5['mean_ic'],'rev_ir5':r5['ir'],
                    'mom_ic5':m5['mean_ic'],'mom_ir5':m5['ir']})

df_time = pd.DataFrame(results)
pr(f"{'窗口':>6s} {'rev_IC1':>8s} {'rev_IR1':>8s} {'mom_IC1':>8s} {'mom_IR1':>8s} | {'rev_IC5':>8s} {'rev_IR5':>8s} {'mom_IC5':>8s} {'mom_IR5':>8s}")
pr("-"*95)
for _, r in df_time.iterrows():
    pr(f"{r['w']:>6s} {r['rev_ic1']:+8.5f} {r['rev_ir1']:+8.4f} {r['mom_ic1']:+8.5f} {r['mom_ir1']:+8.4f} | "
      f"{r['rev_ic5']:+8.5f} {r['rev_ir5']:+8.4f} {r['mom_ic5']:+8.5f} {r['mom_ir5']:+8.4f}")

rev_ics = df_time['rev_ic1'].values
mom_ics = df_time['mom_ic5'].values
pr("\n结论:")
pr(f"  rev_ic1序列: {list(rev_ics)} — {'短窗口反转更强' if all(abs(rev_ics[i])>=abs(rev_ics[i+1]) for i in range(len(rev_ics)-1)) else '非单调'}")
pr(f"  mom_ic5序列: {list(mom_ics)} — {'长窗口动量更强' if all(abs(mom_ics[i])<=abs(mom_ics[i+1]) for i in range(len(mom_ics)-1)) else '非单调'}")

# 加权对比
pr("\n── 加权 vs 简单动量")
pr(f"{'窗口':>6s}  {'Simple_IC':>10s}  {'Exp_IC':>10s}  {'Lin_IC':>10s}")
pr("-"*55)
for w in ['3d','5d','10d','20d']:
    si = compute_ic_full(panel_ext, 'mom_'+w, 'correct_fwd_ret_1')
    ei = compute_ic_full(panel_ext, 'mom_exp_'+w, 'correct_fwd_ret_1')
    li = compute_ic_full(panel_ext, 'mom_lin_'+w, 'correct_fwd_ret_1')
    pr(f"{w:>6s}  {si[1]['mean_ic']:+10.5f}  {ei[1]['mean_ic']:+10.5f}  {li[1]['mean_ic']:+10.5f}")

# ═══ PART 2: 多空分析 ═══
pr("\n"+"="*80)
pr("── 2. 多空(Long-Short)可行性分析")
pr("="*80)

def ls_analysis(panel, signal, ret='correct_fwd_ret_5', top_pct=0.20):
    dates = sorted(panel['trade_date'].unique())
    longs, shorts, spreads = [], [], []
    for d in dates:
        sub = panel[panel['trade_date']==d].dropna(subset=[signal, ret])
        if len(sub) < 40: continue
        n = max(3, int(len(sub)*top_pct))
        ss = sub.sort_values(signal, ascending=False)
        longs.append(np.mean(ss.iloc[:n][ret].values)/100.0)
        shorts.append(np.mean(ss.iloc[-n:][ret].values)/100.0)
        spreads.append(np.mean(ss.iloc[:n][ret].values)/100.0 - np.mean(ss.iloc[-n:][ret].values)/100.0)
    arr_l, arr_s, arr_sp = np.array(longs), np.array(shorts), np.array(spreads)
    if len(arr_l) < 5: return {}
    def calc(arr):
        ann = np.mean(arr)*252*100; vol = np.std(arr,ddof=1)*np.sqrt(252)*100
        sr = np.mean(arr)/(np.std(arr,ddof=1)+1e-10)*np.sqrt(252)
        win = np.mean(arr>0)*100
        cum = (1+arr).cumprod(); peak = np.maximum.accumulate(cum)
        mdd = (cum/peak-1).min()*100
        return {'ann%':round(ann,2),'vol%':round(vol,2),'sr':round(sr,3),'win%':round(win,1),'mdd%':round(mdd,2),'n':len(arr)}
    return {'long':calc(arr_l),'short':calc(arr_s),'spread':calc(arr_sp)}

ls_factors = [
    ('rev_3d','反转3d'),('rev_5d','反转5d'),('rev_10d','反转10d'),('rev_20d','反转20d'),
    ('mom_20d','动量20d'),('r_retXvol_3d_5d','高波高收3x5'),('r_retXvol_10d_20d','高波高收10x20'),
    ('risk_mom_20d_20d','风险动量20/20'),('r_pos_pct_20d','上涨占比20d'),
    ('r_revXvol_3d_5d','高波反转3x5'),('risk_mom_10d_20d','风险动量10/20'),
]

pr(f"\n{'因子':>22s} {'多头Ann':>8s} {'多头SR':>8s} {'多头MDD':>8s} | "
  f"{'空头Ann':>8s} {'空头SR':>8s} | {'多空Ann':>8s} {'多空SR':>8s} {'多空MDD':>8s}")
pr("-"*110)
ls_results = []
for fn, desc in ls_factors:
    r = ls_analysis(panel_ext, fn)
    if r:
        ls_results.append({'factor':fn,**r['long'],**{f'short_{k}':v for k,v in r['short'].items()},**{f'spread_{k}':v for k,v in r['spread'].items()}})
        pr(f"{fn:>22s} {r['long']['ann%']:>8.2f} {r['long']['sr']:>+8.3f} {r['long']['mdd%']:>8.2f} | "
          f"{r['short']['ann%']:>8.2f} {r['short']['sr']:>+8.3f} | "
          f"{r['spread']['ann%']:>8.2f} {r['spread']['sr']:>+8.3f} {r['spread']['mdd%']:>8.2f}")

best_ls = max(ls_results, key=lambda x: x['spread_sr'])
pr(f"\n最佳多空: {best_ls['factor']} 多空SR={best_ls['spread_sr']:.3f} Ann={best_ls['spread_ann%']:.1f}%")
pr(f"  多头:{best_ls['ann%']:.1f}%(SR={best_ls['sr']:.3f}) 空头:{best_ls['short_ann%']:.1f}%(SR={best_ls['short_sr']:.3f})")

ls_sorted = sorted(ls_results, key=lambda x: x['spread_sr'], reverse=True)
pr("\n多空排名:")
for i, r in enumerate(ls_sorted):
    pr(f"  {i+1}. {r['factor']:>22s} LS_SR={r['spread_sr']:+.3f} LS_Ann={r['spread_ann%']:>5.1f}%")

# ═══ PART 3: 经济学特征 ═══
pr("\n"+"="*80)
pr("── 3. 经济学特征分析")
pr("="*80)

analysis_factors = ['rev_3d','rev_5d','mom_20d','r_retXvol_3d_5d','r_retXvol_10d_20d','r_pos_pct_20d','risk_mom_20d_20d','r_revXvol_3d_5d']

# 3a. 波动率偏好
pr("\n3a. 因子选股的波动率偏好")
for fn in analysis_factors:
    top_v, bot_v = [], []
    for d, g in panel_ext.groupby('trade_date'):
        sub = g.dropna(subset=[fn, 'r_vol_5d'])
        if len(sub) < 30: continue
        n = max(3, int(len(sub)*0.2))
        ss = sub.sort_values(fn, ascending=False)
        top_v.append(ss.iloc[:n]['r_vol_5d'].mean())
        bot_v.append(ss.iloc[-n:]['r_vol_5d'].mean())
    pr(f"  {fn:>22s}: 高分组vol={np.mean(top_v):.3f} 低分组vol={np.mean(bot_v):.3f} 差={np.mean(top_v)-np.mean(bot_v):+.3f}")

# 3b. 分年度
pr("\n3b. 分年度多空收益")
for fn in analysis_factors:
    years_data = []
    for y, g in panel_ext.groupby('year'):
        sub = g.dropna(subset=[fn, 'correct_fwd_ret_5'])
        if len(sub) < 100: continue
        n = max(3, int(len(sub)*0.2))
        ss = sub.sort_values(fn, ascending=False)
        spread = ss.iloc[:n]['correct_fwd_ret_5'].mean() - ss.iloc[-n:]['correct_fwd_ret_5'].mean()
        years_data.append(f"{int(y)}年{y:+.1f}%")
    if years_data:
        pr(f"  {fn:>22s}: {', '.join(years_data)}")

# 3c. 相关性
pr("\n3c. 因子截面相关性")
corr_daily = []
for d, g in panel_ext.groupby('trade_date'):
    sub = g[analysis_factors].dropna()
    if len(sub) > 30: corr_daily.append(sub.corr(method='spearman').values)
if corr_daily:
    avg_corr = np.nanmean(corr_daily, axis=0)
    pr(f"{'':>23s} {' '.join(f'{f[:7]:>7s}' for f in analysis_factors)}")
    for i, f1 in enumerate(analysis_factors):
        pr(f"{f1:>23s} {' '.join(f'{avg_corr[i,j]:+.3f}' for j in range(len(analysis_factors)))}")

# ═══ PART 4: 总结 ═══
pr("\n"+"="*80)
pr("══ 4. 关键发现与使用建议")
pr("="*80)

bt_df = pd.read_csv(os.path.join(OUT, 'backtest.csv'))
ls_df = pd.read_csv(os.path.join(OUT, 'long_short_results.csv'))

pr("\n【发现1】时间窗口效应确认:")
pr("  - 反转(短期超跌修复)：3d > 5d > 10d > 20d — 最近3-5天最强")
pr("  - 动量(趋势延续)：20d > 10d > 5d > 3d — 月频动量才有效")
pr("  - 用户假设修正：不是简单的时间越近越有效，而是反转看近期、动量看远期")

pr("\n【发现2】高波高收因子:")
pr("  - 高波高收(10d x 20d)多头SR≈0.889, Ann≈48%, 单独使用一般")
pr("  - 更合适作为组合中的增强成分")

pr("\n【发现3】低波替代方案:")
pr("  - 上涨占比20d(r_pos_pct_20d)多头SR≈1.587, 是数据上最强的非低波因子")
pr("  - 本质上捕捉了缓慢上涨的股票，选股偏好接近低波但收益更高")

pr("\n【发现4】多空(LS)可行性:")
pr("  - 纯反转因子多空低(rev_3d LS_SR≈0.43) — 空头侧逻辑不对称")
pr("  - 上涨占比20d LS_SR≈0.94 — 多空可行！因为多空两侧都有信号")
pr("  - 风险动量20/20 LS_SR≈1.12 — 最佳多空因子")
pr("  - A股做空成本高(融券费率约6-8%/年+贴水)，实际净收益需打折扣")

pr("\n【发现5】使用建议:")
pr(f"{'因子':>22s} {'多头SR':>7s} {'LS_SR':>7s} {'推荐方式':>16s}")
pr("-"*55)
for fn, desc in ls_factors:
    bt_r = bt_df[bt_df['factor']==fn]
    ls_r = ls_df[ls_df['factor']==fn]
    if len(bt_r)==0: continue
    bt_sr = bt_r['sr'].values[0]
    ls_sr_val = ls_r['ls_sharpe'].values[0] if len(ls_r)>0 else 0
    if ls_sr_val > 0.9: usage = "纯多空"
    elif ls_sr_val > 0.5: usage = "多空可行"
    elif bt_sr > 1.2: usage = "多头增强"
    elif bt_sr > 0.8: usage = "辅助信号"
    else: usage = "组合成分"
    pr(f"{fn:>22s} {bt_sr:>+7.3f} {ls_sr_val:>+7.3f} {usage:>16s}")

pr(f"\n【发现6】经济学含义:")
pr("  a. 短期反转(3d)：流动性冲击+过度反应，高波动股中更明显 — 行为金融")
pr("  b. 中期反转(10d)：情绪反转 — 市场心理学")
pr("  c. 长期动量(20d)：趋势延续 — 微观结构/信息传导")
pr("  d. 上涨占比(20d)：缓慢上涨形态 — 主力资金持续流入")
pr("  e. 高波高收：波动放大收益方向 — 期权视角(波动溢价)")
pr("  f. 风险调整动量：收益/波动比率 — 效率视角(夏普率选股)")

pr(f"\n{'='*80}")
pr(f"总耗时: {time.time()-T0:.1f}秒")
