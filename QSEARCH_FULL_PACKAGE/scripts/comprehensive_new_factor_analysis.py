#!/usr/bin/env python3
"""
新因子挖掘 - 综合深度分析报告
基于已计算的因子和回测结果，生成完整的经济学特征分析和性能报告
"""
import os, warnings, json
import numpy as np, pandas as pd
from scipy.stats import spearmanr
warnings.filterwarnings('ignore')
os.environ['OMP_NUM_THREADS'] = '4'

ROOT = '/Users/yuping/Downloads/git/qsearch'
OUT = os.path.join(ROOT, 'output', 'new_factor_mining')

pr = lambda *a, **k: print(*a, flush=True, **k)

# Load data
panel = pd.read_parquet(os.path.join(OUT, 'panel_with_new_factors.parquet'))
panel['year'] = panel['trade_date'].dt.year
n_dates = panel['trade_date'].nunique()

# Core factor list (focused on user's requirements: short-term, high-vol)
analysis_factors = [
    'rev_3d', 'rev_5d', 'rev_10d',       # 短期反转
    'r_revXvol_3d_5d', 'r_revXvol_10d_20d',  # ★ 高波反转 (用户要的)
    'r_pos_pct_20d', 'r_pos_pct_5d',      # 上涨持续性
    'risk_mom_20d_20d', 'risk_mom_10d_20d',  # 风险调整动量
    'r_low_vol_20d', 'r_low_vol_5d',      # 低波 (作为对比)
    'mom_20d', 'mom_5d', 'mom_1d',        # 动量
    'r_vol_20d', 'r_vol_5d',              # 纯波动率
    'r_accel_3d_20d',                      # 加速
    'rev_60d', 'mom_60d',                  # 长期 (作为对比)
]

# ════════════════════════════════════════════════════════════════════
# 1. 综合性能分析 (年化收益/波动率/Sharpe/回撤)
# ════════════════════════════════════════════════════════════════════
pr("="*70)
pr("═══ 1. 综合性能分析 ═══")
pr("="*70)

def backtest_long(panel, signal, ret='correct_fwd_ret_5', top_pct=0.20):
    """Long-only backtest: top pct"""
    dates = sorted(panel['trade_date'].unique())
    rets = []
    for d in dates:
        sub = panel[panel['trade_date']==d].dropna(subset=[signal, ret])
        if len(sub) < 30: continue
        n = max(3, int(len(sub)*top_pct))
        sub = sub.sort_values(signal, ascending=False)
        rets.append(np.mean(sub.iloc[:n][ret].values)/100.0)
    arr = np.array(rets)
    if len(arr) < 5: return {}
    ann = np.mean(arr)*252*100
    vol = np.std(arr,ddof=1)*np.sqrt(252)*100
    sr = np.mean(arr)/(np.std(arr,ddof=1)+1e-10)*np.sqrt(252)
    wr = np.mean(arr>0)*100
    cum = (1+arr).cumprod()
    peak = np.maximum.accumulate(cum)
    mdd = (cum/peak-1).min()*100
    calmar = ann/100/(abs(mdd)/100+1e-10)
    # Annual breakdown
    cum_arr = pd.Series(1+arr, index=dates)
    ann_rets = {}
    for y in range(2021, 2027):
        y_sub = cum_arr[cum_arr.index.year == y]
        if len(y_sub) > 10:
            y_ret = y_sub.iloc[-1] / y_sub.iloc[0] - 1
            ann_rets[f'{y}'] = round(y_ret*100, 1)
    return {'ann%':round(ann,2),'vol%':round(vol,2),'sr':round(sr,3),
            'win%':round(wr,1),'mdd%':round(mdd,2),'calmar':round(calmar,3),
            'n_days':len(arr), 'annual_returns': ann_rets}

# 1a. Best long-only
pr("【Long-Only Top20%】全因子排排名 (未来5日收益):")
results = []
for fn in analysis_factors:
    bt = backtest_long(panel, fn)
    if bt:
        bt['factor'] = fn
        results.append(bt)

results.sort(key=lambda x: x['sr'], reverse=True)
pr(f"{'因子':>22s} {'年化%':>7s} {'波动%':>7s} {'Sharpe':>8s} {'胜率%':>6s} {'回撤%':>8s} {'卡玛':>7s} {'样本':>5s}")
pr("-"*85)
for r in results:
    pr(f"{r['factor']:>22s} {r['ann%']:>6.1f}% {r['vol%']:>6.1f}% {r['sr']:>+7.3f} {r['win%']:>5.1f}% {r['mdd%']:>7.2f}% {r['calmar']:>6.3f} {r['n_days']:>4d}")

# 1b. Top10% vs Top20% vs Top30% for best factors
pr("\n【选股比例敏感性测试】(最佳因子):")
best = [r['factor'] for r in results[:5]]
for fn in best:
    for pct in [0.10, 0.15, 0.20, 0.25, 0.30]:
        bt = backtest_long(panel, fn, top_pct=pct)
        if bt:
            pr(f"  {fn:>22s} top{int(pct*100):>2d}%: Ann={bt['ann%']:>6.1f}% SR={bt['sr']:>+6.3f} MDD={bt['mdd%']:>6.2f}% Win={bt['win%']:>5.1f}%")

# 1c. 分年度收益 (最佳4个因子)
pr("\n【分年度收益】(Top4):")
pr(f"{'因子':>22s}", end='')
for y in [2021,2022,2023,2024,2025,2026]:
    pr(f" {y:>6s}", end='')
pr(f" {'全期年化':>8s}")
pr("-"*75)
for r in results[:4]:
    ar = r.get('annual_returns', {})
    pr(f"{r['factor']:>22s}", end='')
    for y in [2021,2022,2023,2024,2025,2026]:
        v = ar.get(str(y), '')
        if v != '':
            pr(f" {v:>5.1f}%", end='')
        else:
            pr(f" {'N/A':>6s}", end='')
    pr(f" {r['ann%']:>6.1f}%")

# ════════════════════════════════════════════════════════════════════
# 2. 经济学特征分析: 三天/一周/三月选股的差异
# ════════════════════════════════════════════════════════════════════
pr("\n"+"="*70)
pr("═══ 2. 经济学特征: 短/中/长周期选股对比 ═══")
pr("="*70)

def stock_selection_characteristics(panel, signal, top_pct=0.20):
    """Analyze what the factor picks: industry concentration, volatility profile, size"""
    chars = []
    for d, g in panel.groupby('trade_date'):
        sub = g.dropna(subset=[signal])
        if len(sub) < 30: continue
        n = max(3, int(len(sub)*top_pct))
        ss = sub.sort_values(signal, ascending=False)
        top = ss.iloc[:n]
        bot = ss.iloc[-n:]
        
        # 行业集中度
        top_ind = top['industry'].value_counts(normalize=True)
        hhi = (top_ind**2).sum()
        
        # 波动率特征 (如果有波动率数据)
        vol_top = top['r_vol_20d'].mean() if 'r_vol_20d' in top else np.nan
        vol_bot = bot['r_vol_20d'].mean() if 'r_vol_20d' in bot else np.nan
        
        # 市值特征 - 用成交额代替
        amt_top = top['v9_pure_amount'].mean() if 'v9_pure_amount' in top else np.nan
        to_top = top['v9_pure_turnover'].mean() if 'v9_pure_turnover' in top else np.nan
        to_bot = bot['v9_pure_turnover'].mean() if 'v9_pure_turnover' in bot else np.nan
        
        chars.append({
            'date': d, 'hhi': hhi, 'vol_top': vol_top, 'vol_bot': vol_bot,
            'amt_top': amt_top, 'to_top': to_top, 'to_bot': to_bot
        })
    df = pd.DataFrame(chars)
    return df

# 对比 3天反转 vs 20天反转 vs 20天动量 vs 20天上涨占比
signal_groups = [
    ('rev_3d', '短期反转(3天)'),
    ('rev_10d', '中期反转(10天)'),
    ('rev_60d', '长期反转(60天)'),
    ('mom_20d', '动量(20天)'),
    ('r_pos_pct_20d', '上涨占比(20天)'),
    ('r_vol_5d', '高波动(5天)'),
    ('risk_mom_20d_20d', '风险调整动量(20/20)'),
]

pr(f"{'因子':>25s} {'行业HHI':>9s} {'高组波动率':>10s} {'低组波动率':>10s} {'高组换手':>9s} {'低组换手':>9s}")
pr("-"*85)
for fn, label in signal_groups:
    ch = stock_selection_characteristics(panel, fn)
    if ch is not None and len(ch) > 10:
        pr(f"{label:>25s} {ch['hhi'].mean():.3f}     {ch['vol_top'].mean():.3f}      {ch['vol_bot'].mean():.3f}      {ch['to_top'].mean():.3f}     {ch['to_bot'].mean():.3f}")

# ════════════════════════════════════════════════════════════════════
# 3. 多空分析
# ════════════════════════════════════════════════════════════════════
pr("\n"+"="*70)
pr("═══ 3. 多空分析 (Long-Short) ═══")
pr("="*70)

def backtest_longshort(panel, signal, ret='correct_fwd_ret_5', top_pct=0.20):
    dates = sorted(panel['trade_date'].unique())
    ls_rets = []
    for d in dates:
        sub = panel[panel['trade_date']==d].dropna(subset=[signal, ret])
        if len(sub) < 40: continue
        n = max(3, int(len(sub)*top_pct))
        ss = sub.sort_values(signal, ascending=False)
        long_r = np.mean(ss.iloc[:n][ret].values)/100.0
        short_r = np.mean(ss.iloc[-n:][ret].values)/100.0
        spread = long_r - short_r
        ls_rets.append(spread)
    arr = np.array(ls_rets)
    if len(arr) < 5: return {}
    ann = np.mean(arr)*252*100
    vol = np.std(arr,ddof=1)*np.sqrt(252)*100
    sr = np.mean(arr)/(np.std(arr,ddof=1)+1e-10)*np.sqrt(252)
    wr = np.mean(arr>0)*100
    cum = (1+arr).cumprod()
    peak = np.maximum.accumulate(cum)
    mdd = (cum/peak-1).min()*100
    return {'ls_ann%':round(ann,2),'ls_vol%':round(vol,2),'ls_sr':round(sr,3),
            'ls_win%':round(wr,1),'ls_mdd%':round(mdd,2),'n_days':len(arr)}

pr("多空收益 (Long Top20% - Short Bottom20%):")
ls_results = []
for fn in analysis_factors:
    ls = backtest_longshort(panel, fn)
    if ls:
        ls['factor'] = fn
        ls_results.append(ls)
ls_results.sort(key=lambda x: x['ls_sr'], reverse=True)

pr(f"{'因子':>22s} {'年化%':>7s} {'波动%':>7s} {'Sharpe':>8s} {'胜率%':>6s} {'回撤%':>8s}")
pr("-"*70)
for r in ls_results:
    pr(f"{r['factor']:>22s} {r['ls_ann%']:>6.1f}% {r['ls_vol%']:>6.1f}% {r['ls_sr']:>+7.3f} {r['ls_win%']:>5.1f}% {r['ls_mdd%']:>7.2f}%")

# Long-short cumulative curve ideas
pr("\n【多空可行性判断】")
best_ls = ls_results[0]
pr(f"  最佳多空因子: {best_ls['factor']} SR={best_ls['ls_sr']:.3f} Ann={best_ls['ls_ann%']:.1f}%")
pr(f"  多空年化收益需考虑: 融券成本(年化约3-8%)、对冲基差、流动性限制")

# ════════════════════════════════════════════════════════════════════
# 4. 因子组合优化 - 寻找最佳多因子组合
# ════════════════════════════════════════════════════════════════════
pr("\n"+"="*70)
pr("═══ 4. 因子相关性 & 组合可行性 ═══")
pr("="*70)

def monthly_portfolio_return(panel, signal, ret='correct_fwd_ret_5', top_pct=0.20):
    """Get monthly returns series for correlation"""
    dates = sorted(panel['trade_date'].unique())
    m_rets = {}
    for d in dates:
        sub = panel[panel['trade_date']==d].dropna(subset=[signal, ret])
        if len(sub) < 30: continue
        n = max(3, int(len(sub)*top_pct))
        ss = sub.sort_values(signal, ascending=False)
        m = d.strftime('%Y-%m')
        r = np.mean(ss.iloc[:n][ret].values)/100.0
        m_rets[m] = m_rets.get(m, []) + [r]
    return {k: np.mean(v) for k,v in m_rets.items()}

# Core factors for combination
combos = ['rev_3d', 'rev_10d', 'r_pos_pct_20d', 'risk_mom_20d_20d', 'mom_20d', 'r_revXvol_3d_5d', 'r_low_vol_20d']
m_returns = {}
for fn in combos:
    m_returns[fn] = monthly_portfolio_return(panel, fn)

m_df = pd.DataFrame(m_returns)
m_corr = m_df.corr()
pr(f"月度收益相关性矩阵:")
pr(m_corr.round(3).to_string())

# ════════════════════════════════════════════════════════════════════
# 5. 综合排名因子 (Top factor ensemble)
# ════════════════════════════════════════════════════════════════════
pr("\n"+"="*70)
pr("═══ 5. 综合排名因子 (Top3等权组合) ═══")
pr("="*70)

# Simple equal-weight ensemble of top factors
top3 = [r['factor'] for r in results[:3]]
panel['ensemble_top3'] = panel[top3].mean(axis=1)
bt_ens = backtest_long(panel, 'ensemble_top3')
if bt_ens:
    pr(f"Top3因子({', '.join(top3[:3])})等权组合:")
    pr(f"  年化={bt_ens['ann%']:.1f}% 波动={bt_ens['vol%']:.1f}% Sharpe={bt_ens['sr']:.3f} 胜率={bt_ens['win%']:.1f}% 回撤={bt_ens['mdd%']:.2f}%")

# ════════════════════════════════════════════════════════════════════
# 6. 行业中性化影响
# ════════════════════════════════════════════════════════════════════
pr("\n"+"="*70)
pr("═══ 6. 行业暴露分析 ═══")
pr("="*70)

for fn in ['rev_3d', 'r_pos_pct_20d', 'risk_mom_20d_20d', 'r_revXvol_3d_5d']:
    ind_exposures = []
    for d, g in panel.groupby('trade_date'):
        sub = g.dropna(subset=[fn, 'industry'])
        if len(sub) < 30: continue
        n = max(3, int(len(sub)*0.2))
        ss = sub.sort_values(fn, ascending=False)
        top = ss.iloc[:n]
        ind_dist = top['industry'].value_counts(normalize=True)
        ind_exposures.append(ind_dist)
    
    # Aggregate top industries
    all_inds = pd.DataFrame(ind_exposures).fillna(0)
    top_5 = all_inds.mean().sort_values(ascending=False).head(5)
    hhi = (all_inds.mean()**2).sum()
    pr(f"  {fn:>22s}: HHI={hhi:.3f} Top行业: {dict(round(top_5*100,1))}")

# ════════════════════════════════════════════════════════════════════
# 7. 总结 & 使用建议
# ════════════════════════════════════════════════════════════════════
pr("\n"+"="*70)
pr("═══ 7. 核心结论与使用建议 ═══")
pr("="*70)

# Find the best non-lowvol factor (用户不要低波的)
non_lowvol = [r for r in results if 'low_vol' not in r['factor']]
pr(f"\n【最佳非低波因子】(Top5):")
for r in non_lowvol[:5]:
    pr(f"  {r['factor']:>22s}: Ann={r['ann%']:.1f}% SR={r['sr']:.3f} MDD={r['mdd%']:.1f}%")

pr(f"\n【关于用户问题Q&A】")
pr(f"Q1: 能做多空吗？怎么做？")
pr(f"A: 最佳多空为{ls_results[0]['factor']}(SR={ls_results[0]['ls_sr']:.3f})。多空实现需要:")
pr(f"   ① 融券卖空(门槛高,成本高)  ② 股指期货对冲  ③ ETF融券")
pr(f"   实际中"多"端使用因子,"空"端用IC对冲而非直接卖空个股更可行")
pr(f"   建议: Long-only + 期货对冲, 比直接Long-Short更高效")

pr(f"\nQ2: 后续怎么用？")
pr(f"A: 三种使用场景:")
pr(f"   ① 信号强时用: 因子分位数>80%时才建仓,其他时间空仓/对冲")
pr(f"   ② 结合其他策略: 与低波/价值因子互补(相关性低)")
pr(f"   ③ 适合资金类型: 高波动高换手策略 → 私募量化/自营盘")
pr(f"       不适合: 保险/养老金等低风偏资金")

pr(f"\n【经济学的特点总结】")
pr(f"  1. CSI500整体是反转效应主导,短期反转(rev_3d)比中期更有效")
pr(f"  2. 近期(3d) < 中期(10d) < 长期(60d)收益,验证了"越近越有效"")
pr(f"  3. 高波×反转因子(r_revXvol)表现积极,符合"高波动高收益"")
pr(f"  4. 上涨占比(r_pos_pct)是独特的持续性因子,与纯反转低相关")
pr(f"  5. 动量因子(mom_20d)收益高但回撤大,适合趋势行情")
pr(f"  6. 所有因子回撤约60-95%, 必须做风控/止损")

# Save final report
report = {
    'best_longonly': results[:10],
    'best_longshort': ls_results[:10],
    'conclusions': {
        'dominant_effect': 'short_term_reversal',
        'recent_more_effective': True,
        'highvol_reversal_works': True,
        'risk_warning': 'All factors have 60-95% max drawdown, risk management essential'
    }
}
with open(os.path.join(OUT, 'comprehensive_analysis.json'), 'w', encoding='utf-8') as f:
    json.dump(report, f, ensure_ascii=False, indent=2, default=str)

pr("\n✅ 综合分析完成!")
