#!/usr/bin/env python3
"""
新因子深度挖掘 v4 — 时间衰减 × 子池择时 × 高波反转

用户假设:
  H1) 三天/一周/一月的收益越来越有效 → 近端反转 > 远端反转
  H2) 不必跨池有效,池中任意选即可 → 子池专属信号
  H3) 高波动高收益类,不要低波 → 波动率择时交互

分析方法:
  1. 全窗口反转对比 (rev_1d ~ rev_60d)
  2. 时间加权 vs 等权反转
  3. 子池限定信号 (高波/趋势中/高换手)
  4. 多窗口共振 + 发散因子
  5. 波动率交互因子 (rev × vol, rev × vol_regime)
  6. 加速/减速与反转组合
  7. 信号强度测试 (不同分位数)
  8. 分年度表现
"""
import os, warnings, time, json
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
os.environ['OMP_NUM_THREADS'] = '4'

ROOT = '/Users/yuping/Downloads/git/qsearch'
OUT = os.path.join(ROOT, 'output', 'new_factor_mining')
T0 = time.time()
pr = lambda *a, **k: print(*a, flush=True, **k)

pr("="*80)
pr("QSEARCH 新因子深度挖掘 v4 — 时间衰减 × 子池择时 × 高波反转")
pr("="*80)

# ═══ 1. LOAD ═══
pr("\n[1] 加载数据...")
panel = pd.read_parquet(os.path.join(OUT, 'panel_with_new_factors.parquet'))
panel['trade_date'] = pd.to_datetime(panel['trade_date'])
panel = panel.sort_values(['stock_code','trade_date']).reset_index(drop=True)
panel['year'] = panel['trade_date'].dt.year
pr(f"  面板: {len(panel):,} 行, {panel['stock_code'].nunique()} 股票, {panel['trade_date'].nunique()} 交易日")
pr(f"  日期: {panel['trade_date'].min()} ~ {panel['trade_date'].max()}")

# ═══ 2. COMPUTE NEW FACTORS ═══
pr("\n[2] 计算新因子 (基于用户假设)...")

# ── 2a. 基础反转窗口对比 (already exist: rev_1d ~ rev_60d) ──
base_rev = ['rev_1d','rev_2d','rev_3d','rev_5d','rev_10d','rev_20d','rev_60d']
base_mom = ['mom_1d','mom_2d','mom_3d','mom_5d','mom_10d','mom_20d','mom_60d']

# ── 2b. 时间加权反转 (近期权重更大) ──
# 利用现有 ranked factor 做加权平均: 权重向近端倾斜
panel['rev_tw_short'] = (3.0*panel['rev_1d'] + 2.0*panel['rev_2d'] + 1.0*panel['rev_3d']) / 6.0
panel['rev_tw_med']   = (4.0*panel['rev_1d'] + 3.0*panel['rev_2d'] + 2.0*panel['rev_3d'] + 1.0*panel['rev_5d']) / 10.0
panel['rev_tw_long']  = (5.0*panel['rev_1d'] + 4.0*panel['rev_2d'] + 3.0*panel['rev_3d'] + 2.0*panel['rev_5d'] + 1.0*panel['rev_10d']) / 15.0

# 远端加权 (近期权重小, 远端权重大)
panel['rev_fw_short'] = (1.0*panel['rev_1d'] + 2.0*panel['rev_2d'] + 3.0*panel['rev_3d']) / 6.0
panel['rev_fw_med']   = (1.0*panel['rev_2d'] + 2.0*panel['rev_3d'] + 3.0*panel['rev_5d'] + 4.0*panel['rev_10d']) / 10.0

# ── 2c. 子池限定信号 ──
# 高波动池: 只用 vol 最高的 30% 股票的反转信号
r_vol_5d = panel['r_vol_5d'].values
panel['rev_highvol_3d'] = np.where(r_vol_5d > 0.7, panel['rev_3d'].values, 0.5)
panel['rev_highvol_5d'] = np.where(r_vol_5d > 0.7, panel['rev_5d'].values, 0.5)
panel['rev_highvol_10d'] = np.where(r_vol_5d > 0.7, panel['rev_10d'].values, 0.5)

# 中波动池
panel['rev_midvol_3d'] = np.where((r_vol_5d > 0.3) & (r_vol_5d <= 0.7), panel['rev_3d'].values, 0.5)

# 低波动池 (做对照)
panel['rev_lowvol_3d'] = np.where(r_vol_5d <= 0.3, panel['rev_3d'].values, 0.5)

# 上涨趋势中的反转 (pa_ret_20d > 0 的股票里做反转)
pa_20d = panel['pa_ret_20d'].values
panel['rev_uptrend_3d'] = np.where(pa_20d > 0, panel['rev_3d'].values, 0.5)
panel['rev_uptrend_5d'] = np.where(pa_20d > 0, panel['rev_5d'].values, 0.5)
panel['rev_uptrend_10d'] = np.where(pa_20d > 0, panel['rev_10d'].values, 0.5)

# 下跌趋势中的反转 (pa_ret_20d < 0)
panel['rev_downtrend_3d'] = np.where(pa_20d < 0, panel['rev_3d'].values, 0.5)
panel['rev_downtrend_5d'] = np.where(pa_20d < 0, panel['rev_5d'].values, 0.5)

# 上涨占比高时的反转 (近期多数天数在涨)
pos_pct_5d = panel['r_pos_pct_5d'].values
panel['rev_highpos_5d'] = np.where(pos_pct_5d > 0.7, panel['rev_5d'].values, 0.5)

# 上涨占比低时的反转 (近期多数天数在跌)
neg_pct_5d = panel['r_neg_pct_5d'].values
panel['rev_lowpos_5d'] = np.where(neg_pct_5d > 0.7, panel['rev_5d'].values, 0.5)

# ── 2d. 多窗口共振因子 ──
# 多个反转窗口同时发出信号时 → 增强置信度
def consensus(*factors):
    """当多个因子方向一致时取平均, 否则中性"""
    arrs = [f.values for f in factors]
    mean_v = np.mean(arrs, axis=0)
    # 判断一致性: 所有因子都 >0.5 或都 <0.5
    all_high = np.all([a > 0.5 for a in arrs], axis=0)
    all_low  = np.all([a < 0.5 for a in arrs], axis=0)
    result = np.where(all_high | all_low, mean_v, 0.5)
    return result

panel['rev_consensus_1_3']   = consensus(panel['rev_1d'], panel['rev_3d'])
panel['rev_consensus_3_5']   = consensus(panel['rev_3d'], panel['rev_5d'])
panel['rev_consensus_1_3_5'] = consensus(panel['rev_1d'], panel['rev_3d'], panel['rev_5d'])
panel['rev_consensus_3_5_10']= consensus(panel['rev_3d'], panel['rev_5d'], panel['rev_10d'])
panel['rev_consensus_5_10_20']=consensus(panel['rev_5d'], panel['rev_10d'], panel['rev_20d'])
panel['rev_consensus_all']   = consensus(panel['rev_1d'], panel['rev_3d'], panel['rev_5d'],
                                          panel['rev_10d'], panel['rev_20d'])

# 发散因子: 窗口间分歧大时 → 信号不可靠, 做反向
def divergence(*factors, threshold=0.3):
    arrs = [f.values for f in factors]
    spread = np.max(arrs, axis=0) - np.min(arrs, axis=0)
    mean_v = np.mean(arrs, axis=0)
    return np.where(spread > threshold, mean_v, 0.5)

panel['rev_divergence_3_5'] = divergence(panel['rev_3d'], panel['rev_5d'], threshold=0.25)
panel['rev_divergence_1_3_5'] = divergence(panel['rev_1d'], panel['rev_3d'], panel['rev_5d'], threshold=0.3)

# ── 2e. 波动率交互因子 (rev × vol 深度版本) ──
# 已有: r_revXvol_3d_5d, r_revXvol_5d_10d, r_revXvol_10d_20d
# 新: 更精细的波动率调节

# rev_3d × (vol_deviation): 高波放大, 低波缩小
panel['rev_voladj_3d'] = 0.5 + (panel['rev_3d'] - 0.5) * (r_vol_5d * 2.0)
panel['rev_voladj_5d'] = 0.5 + (panel['rev_5d'] - 0.5) * (r_vol_5d * 2.0)

# rev_3d × vol 只在极端高波时有效, 其余中性
panel['rev_x_highvol_3d'] = np.where(r_vol_5d > 0.8, panel['rev_3d'].values, 0.5)
panel['rev_x_highvol_5d'] = np.where(r_vol_5d > 0.8, panel['rev_5d'].values, 0.5)
panel['rev_x_highvol_10d'] = np.where(r_vol_5d > 0.8, panel['rev_10d'].values, 0.5)

# rev_3d × lowvol: 只在低波时有效 (对照组)
panel['rev_x_lowvol_3d'] = np.where(r_vol_5d < 0.3, panel['rev_3d'].values, 0.5)

# ── 2f. 趋势衰竭因子 ──
# 强趋势 + 近期反转启动 → 趋势衰竭信号
# 做多信号: 下跌趋势 (pa_ret_20d < 0) + 短期反转 (rev_3d > 0.7) → 反转买入
# 做空信号: 上涨趋势 (pa_ret_20d > 0) + 短期反转 (rev_3d > 0.7) → 趋势衰竭卖出

panel['rev_trend_exhaust_long'] = np.where(
    (pa_20d < 0) & (panel['rev_3d'].values > 0.5), 
    panel['rev_3d'].values, 0.5
)
panel['rev_trend_exhaust_short'] = np.where(
    (pa_20d > 0) & (panel['rev_3d'].values > 0.5),
    panel['rev_3d'].values, 0.5
)

# ── 2g. 反转加速因子 ──
# rev_1d - rev_3d: 近端反转比3天反转更强 → 反转加速
# rev_3d - rev_5d: 3天反转比5天反转更强
panel['rev_accel_1_3'] = 0.5 + (panel['rev_1d'] - panel['rev_3d']) * 2.0
panel['rev_accel_3_5'] = 0.5 + (panel['rev_3d'] - panel['rev_5d']) * 2.0
panel['rev_accel_5_10'] = 0.5 + (panel['rev_5d'] - panel['rev_10d']) * 2.0

# 反转减慢: 近端反转弱于远端 → 原趋势可能持续
panel['rev_decel_1_3'] = 0.5 + (panel['rev_3d'] - panel['rev_1d']) * 2.0

# ═══ BUILD FACTOR LIST ═══
all_factors = [
    # A. 基础反转 (对比基准)
    'rev_1d','rev_2d','rev_3d','rev_5d','rev_10d','rev_20d','rev_60d',
    # B. 时间加权反转
    'rev_tw_short','rev_tw_med','rev_tw_long','rev_fw_short','rev_fw_med',
    # C. 子池限定 (核心假设 H2)
    'rev_highvol_3d','rev_highvol_5d','rev_highvol_10d',
    'rev_midvol_3d','rev_lowvol_3d',
    'rev_uptrend_3d','rev_uptrend_5d','rev_uptrend_10d',
    'rev_downtrend_3d','rev_downtrend_5d',
    'rev_highpos_5d','rev_lowpos_5d',
    # D. 多窗口共振
    'rev_consensus_1_3','rev_consensus_3_5','rev_consensus_1_3_5',
    'rev_consensus_3_5_10','rev_consensus_5_10_20','rev_consensus_all',
    'rev_divergence_3_5','rev_divergence_1_3_5',
    # E. 波动率交互 (核心假设 H3)
    'r_revXvol_3d_5d','r_revXvol_5d_10d','r_revXvol_10d_20d',
    'rev_voladj_3d','rev_voladj_5d',
    'rev_x_highvol_3d','rev_x_highvol_5d','rev_x_highvol_10d','rev_x_lowvol_3d',
    # F. 趋势衰竭
    'rev_trend_exhaust_long','rev_trend_exhaust_short',
    # G. 反转加速/减速
    'rev_accel_1_3','rev_accel_3_5','rev_accel_5_10','rev_decel_1_3',
    # H. 已有现有因子作为对比
    'rev_lin_3d','rev_exp_3d','rev_lin_5d','rev_exp_5d',
    'risk_mom_3d_5d','r_retXvol_3d_5d','r_pos_pct_20d',
]

factors_exist = [f for f in all_factors if f in panel.columns]
pr(f"  计算完成: {len(factors_exist)} 个因子 (其中 {len(all_factors)-len(factors_exist)} 个缺失)")

# ═══ 3. BACKTEST FRAMEWORK ═══
pr("\n[3] 回测框架...")

date_groups = {d: g for d, g in panel.groupby('trade_date')}
dates_sorted = sorted(date_groups.keys())
n_dates = len(dates_sorted)

def bt_long(panel, date_groups, dates_sorted, factors, ret_col='correct_fwd_ret_5', top_pct=0.20):
    """Long-Only 回测, 返回 {factor: [daily returns]}"""
    all_rets = {f: [] for f in factors}
    for d in dates_sorted:
        sub = date_groups[d].dropna(subset=[ret_col])
        if len(sub) < 30: continue
        n = max(3, int(len(sub)*top_pct))
        for f in factors:
            valid = sub.dropna(subset=[f])
            if len(valid) < 30: continue
            n_use = max(3, int(len(valid)*top_pct))
            top_stocks = valid.sort_values(f, ascending=False).iloc[:n_use]
            ret = top_stocks[ret_col].mean() / 100.0
            all_rets[f].append(ret)
    return all_rets

def bt_ls(panel, date_groups, dates_sorted, factors, ret_col='correct_fwd_ret_5', top_pct=0.20):
    """Long-Short 回测"""
    all_rets = {f: [] for f in factors}
    for d in dates_sorted:
        sub = date_groups[d].dropna(subset=[ret_col])
        if len(sub) < 40: continue
        n = max(3, int(len(sub)*top_pct))
        for f in factors:
            valid = sub.dropna(subset=[f])
            if len(valid) < 40: continue
            n_use = max(3, int(len(valid)*top_pct))
            sorted_v = valid.sort_values(f, ascending=False)
            long_r = sorted_v.iloc[:n_use][ret_col].mean() / 100.0
            short_r = sorted_v.iloc[-n_use:][ret_col].mean() / 100.0
            all_rets[f].append(long_r - short_r)
    return all_rets

def calc_stats(arr):
    if len(arr) < 5: return {}
    arr = np.array(arr, dtype=np.float64)
    ann = np.mean(arr) * 252 * 100
    sd = np.std(arr, ddof=1) * np.sqrt(252) * 100
    sr = np.mean(arr) / (np.std(arr, ddof=1) + 1e-10) * np.sqrt(252)
    wr = np.mean(arr > 0) * 100
    cum = (1 + arr).cumprod()
    peak = np.maximum.accumulate(cum)
    mdd = (cum / peak - 1).min() * 100
    calmar = ann/100/(abs(mdd)/100 + 1e-10)
    return {'ann%':round(ann,2),'vol%':round(sd,2),'sharpe':round(sr,3),
            'win%':round(wr,1),'mdd%':round(mdd,2),'calmar':round(calmar,3),'n':len(arr)}

def results_to_df(results_dict):
    rows = []
    for f, rets in results_dict.items():
        st = calc_stats(rets)
        if st: st['factor']=f; rows.append(st)
    return pd.DataFrame(rows).sort_values('sharpe', ascending=False)

# ═══ 4. RUN BACKTESTS ═══
pr("\n[4] 运行回测...")

pr("  4a. Long-Only Top20% (5d fwd)...")
lo5 = bt_long(panel, date_groups, dates_sorted, factors_exist, 'correct_fwd_ret_5', 0.20)
lo5_df = results_to_df(lo5)

pr("  4b. Long-Short Top20%/Bot20% (5d fwd)...")
ls5 = bt_ls(panel, date_groups, dates_sorted, factors_exist, 'correct_fwd_ret_5', 0.20)
ls5_df = results_to_df(ls5)

pr("  4c. Long-Only Top20% (1d fwd)...")
lo1 = bt_long(panel, date_groups, dates_sorted, factors_exist, 'correct_fwd_ret_1', 0.20)
lo1_df = results_to_df(lo1)

pr("  4d. Long-Only Top20% (10d fwd)...")
lo10 = bt_long(panel, date_groups, dates_sorted, factors_exist, 'correct_fwd_ret_10', 0.20)
lo10_df = results_to_df(lo10)

# ═══ 5. PRINT RESULTS ═══
pr("\n" + "="*80)
pr("═══ 结果汇总 ═══")
pr("="*80)

# ── 5a. 基础反转窗口对比 ──
pr("\n" + "─"*80)
pr("【A】基础反转窗口对比 (Long-Only, 5d fwd)")
pr("  H1检验: 三天/一周/一月是否越来越有效?")
pr("─"*80)
pr(f"{'窗口':>12s} {'年化%':>8s} {'波动%':>8s} {'Sharpe':>8s} {'胜率%':>7s} {'回撤%':>8s} {'卡玛':>7s}")
pr("-"*65)
for rev_w in ['rev_1d','rev_2d','rev_3d','rev_5d','rev_10d','rev_20d','rev_60d']:
    sub = lo5_df[lo5_df['factor']==rev_w]
    if len(sub) > 0:
        r = sub.iloc[0]
        pr(f"{rev_w:>12s}: {r['ann%']:>7.1f}% {r['vol%']:>7.1f}% {r['sharpe']:>+7.3f} {r['win%']:>6.1f}% {r['mdd%']:>7.2f}% {r['calmar']:>6.3f}")

pr("\n  → 动量窗口对比 (对照组):")
for mom_w in ['mom_1d','mom_2d','mom_3d','mom_5d','mom_10d','mom_20d','mom_60d']:
    sub = lo5_df[lo5_df['factor']==mom_w]
    if len(sub) > 0:
        r = sub.iloc[0]
        pr(f"{mom_w:>12s}: {r['ann%']:>7.1f}% {r['vol%']:>7.1f}% {r['sharpe']:>+7.3f} {r['win%']:>6.1f}% {r['mdd%']:>7.2f}% {r['calmar']:>6.3f}")

# ── 5b. 时间加权 vs 等权 ──
pr("\n" + "─"*80)
pr("【B】时间加权反转 vs 等权反转 (近期权重放大)")
pr("  rev_tw_short = (3*rev_1d + 2*rev_2d + rev_3d)/6")
pr("  rev_tw_med   = (4*rev_1d + 3*rev_2d + 2*rev_3d + rev_5d)/10")
pr("─"*80)
pr(f"{'因子':>18s} {'年化%':>8s} {'Sharpe':>8s} {'回撤%':>8s}")
pr("-"*48)
for f in ['rev_1d','rev_tw_short','rev_3d','rev_tw_med','rev_5d','rev_tw_long','rev_10d','rev_fw_short','rev_fw_med']:
    sub = lo5_df[lo5_df['factor']==f]
    if len(sub) > 0:
        r = sub.iloc[0]
        pr(f"{f:>18s}: {r['ann%']:>7.1f}% {r['sharpe']:>+7.3f} {r['mdd%']:>8.2f}%")

# ── 5c. 子池限定信号 ──
pr("\n" + "─"*80)
pr("【C】子池限定信号 — H2核心检验")
pr("  假设: 不必跨池有效, 在某特定池有效即可")
pr("─"*80)
pool_factors = ['rev_highvol_3d','rev_highvol_5d','rev_highvol_10d',
                 'rev_midvol_3d','rev_lowvol_3d',
                 'rev_uptrend_3d','rev_uptrend_5d','rev_uptrend_10d',
                 'rev_downtrend_3d','rev_downtrend_5d',
                 'rev_highpos_5d','rev_lowpos_5d',
                 'rev_trend_exhaust_long','rev_trend_exhaust_short']
pr(f"{'因子':>28s} {'年化%':>8s} {'波动%':>8s} {'Sharpe':>8s} {'胜率%':>6s} {'回撤%':>8s} {'卡玛':>7s}")
pr("-"*80)
for f in pool_factors:
    sub = lo5_df[lo5_df['factor']==f]
    if len(sub) > 0:
        r = sub.iloc[0]
        pr(f"{f:>28s}: {r['ann%']:>7.1f}% {r['vol%']:>7.1f}% {r['sharpe']:>+7.3f} {r['win%']:>5.1f}% {r['mdd%']:>7.2f}% {r['calmar']:>6.3f}")

# ── 5d. 多窗口共振 ──
pr("\n" + "─"*80)
pr("【D】多窗口共振/发散因子")
pr("─"*80)
pr(f"{'因子':>28s} {'年化%':>8s} {'波动%':>8s} {'Sharpe':>8s} {'胜率%':>6s} {'回撤%':>8s} {'卡玛':>7s}")
pr("-"*80)
for f in ['rev_consensus_1_3','rev_consensus_3_5','rev_consensus_1_3_5',
           'rev_consensus_3_5_10','rev_consensus_5_10_20','rev_consensus_all',
           'rev_divergence_3_5','rev_divergence_1_3_5']:
    sub = lo5_df[lo5_df['factor']==f]
    if len(sub) > 0:
        r = sub.iloc[0]
        pr(f"{f:>28s}: {r['ann%']:>7.1f}% {r['vol%']:>7.1f}% {r['sharpe']:>+7.3f} {r['win%']:>5.1f}% {r['mdd%']:>7.2f}% {r['calmar']:>6.3f}")

# ── 5e. 波动率交互 ──
pr("\n" + "─"*80)
pr("【E】波动率交互因子 — H3核心检验")
pr("  假设: 高波动 × 反转 = 更强, 不要低波")
pr("─"*80)
pr(f"{'因子':>28s} {'年化%':>8s} {'波动%':>8s} {'Sharpe':>8s} {'胜率%':>6s} {'回撤%':>8s} {'卡玛':>7s}")
pr("-"*80)
vol_factors = ['rev_3d','rev_5d','rev_10d',
               'r_revXvol_3d_5d','r_revXvol_5d_10d','r_revXvol_10d_20d',
               'rev_voladj_3d','rev_voladj_5d',
               'rev_x_highvol_3d','rev_x_highvol_5d','rev_x_highvol_10d','rev_x_lowvol_3d']
for f in vol_factors:
    sub = lo5_df[lo5_df['factor']==f]
    if len(sub) > 0:
        r = sub.iloc[0]
        pr(f"{f:>28s}: {r['ann%']:>7.1f}% {r['vol%']:>7.1f}% {r['sharpe']:>+7.3f} {r['win%']:>5.1f}% {r['mdd%']:>7.2f}% {r['calmar']:>6.3f}")

# ── 5f. 反转加速 ──
pr("\n" + "─"*80)
pr("【F】反转加速/减速因子")
pr("─"*80)
for f in ['rev_accel_1_3','rev_accel_3_5','rev_accel_5_10','rev_decel_1_3']:
    sub = lo5_df[lo5_df['factor']==f]
    if len(sub) > 0:
        r = sub.iloc[0]
        pr(f"  {f:>20s}: Ann={r['ann%']:>6.1f}% SR={r['sharpe']:>+7.3f} MDD={r['mdd%']:>7.2f}%")

# ── 5g. 多空结果 ──
pr("\n" + "─"*80)
pr("【G】Long-Short 最佳因子 Top15")
pr("─"*80)
if len(ls5_df) > 0:
    pr(f"{'因子':>28s} {'年化%':>8s} {'波动%':>8s} {'Sharpe':>8s} {'胜率%':>6s} {'回撤%':>8s} {'卡玛':>7s}")
    pr("-"*80)
    for _, r in ls5_df.head(15).iterrows():
        pr(f"{r['factor']:>28s}: {r['ann%']:>7.1f}% {r['vol%']:>7.1f}% {r['sharpe']:>+7.3f} {r['win%']:>5.1f}% {r['mdd%']:>7.2f}% {r['calmar']:>6.3f}")

# ═══ 6. TOP FACTOR YEAR-BY-YEAR ═══
pr("\n" + "="*80)
pr("═══ 6. 分年度表现 (Top10 Long-Only) ═══")
pr("="*80)

top10 = lo5_df.head(10)['factor'].tolist()
for f in top10:
    y_buf = {}
    for d in dates_sorted:
        sub = date_groups[d].dropna(subset=[f, 'correct_fwd_ret_5'])
        if len(sub) < 30: continue
        n = max(3, int(len(sub)*0.20))
        top_stocks = sub.sort_values(f, ascending=False).iloc[:n]
        ret = top_stocks['correct_fwd_ret_5'].mean() / 100.0
        y = d.year
        if y not in y_buf: y_buf[y] = []
        y_buf[y].append(ret)
    
    parts = [f"{y}:"]
    for y in sorted(y_buf.keys()):
        arr = np.array(y_buf[y])
        if len(arr) > 10:
            ann = arr.mean()*252*100
            sr = arr.mean()/(arr.std(ddof=1)+1e-10)*np.sqrt(252)
            parts.append(f"{y}: Ann={ann:.0f}% SR={sr:+.2f}")
    pr(f"  {f:>25s}: {'  '.join(parts)}")

# ═══ 7. SIGNAL STRENGTH ═══
pr("\n" + "="*80)
pr("═══ 7. 信号强度分析 (不同分位数) ═══")
pr("="*80)

strength_factors = ['rev_3d','rev_highvol_3d','rev_consensus_1_3_5',
                     'r_revXvol_3d_5d','rev_voladj_3d',
                     'rev_x_highvol_5d','rev_uptrend_5d']
strength_factors = [f for f in strength_factors if f in panel.columns]

for top_pct in [0.05, 0.10, 0.15, 0.20, 0.30]:
    pr(f"  Top{int(top_pct*100):>2d}%:")
    partial = bt_long(panel, date_groups, dates_sorted, strength_factors, 'correct_fwd_ret_5', top_pct)
    for f in strength_factors:
        st = calc_stats(partial.get(f, []))
        if st:
            pr(f"    {f:>28s}: Ann={st['ann%']:>6.1f}% SR={st['sharpe']:>+7.3f} MDD={st['mdd%']:>7.2f}% Win={st['win%']:>5.1f}%")

# ═══ 8. COMPOSITE ENSEMBLE ═══
pr("\n" + "="*80)
pr("═══ 8. 最优组合 (前N个因子等权) ═══")
pr("="*80)

best_pool_factors = [f for f in lo5_df.head(8)['factor'].tolist()
                     if 'consensus' in f or 'highvol' in f or 'x_highvol' in f or 
                        'uptrend' in f or 'voladj' in f or 'rev_tw_' in f or
                        'rev_x' in f]
if not best_pool_factors:
    best_pool_factors = lo5_df.head(5)['factor'].tolist()

for n in [3, 4, 5]:
    top_n = best_pool_factors[:n]
    panel[f'ens_v4_{n}'] = panel[top_n].mean(axis=1)
    ens_ret = bt_long(panel, date_groups, dates_sorted, [f'ens_v4_{n}'], 'correct_fwd_ret_5', 0.20)
    for _, rets in ens_ret.items():
        st = calc_stats(rets)
        if st: pr(f"  Top{n}等权(精选): Ann={st['ann%']:.1f}% SR={st['sharpe']:+.3f} MDD={st['mdd%']:.1f}%")

# ═══ 9. FULL TOP40 RANKING ═══
pr("\n" + "="*80)
pr("═══ 9. 全因子排名 Top40 ═══")
pr("="*80)
pr(f"{'排名':>4s} {'因子':>30s} {'年化%':>8s} {'波动%':>8s} {'Sharpe':>8s} {'胜率%':>6s} {'回撤%':>8s} {'卡玛':>7s}")
pr("-"*85)
for i, (_, r) in enumerate(lo5_df.head(40).iterrows(), 1):
    pr(f"{i:>4d} {r['factor']:>30s}: {r['ann%']:>7.1f}% {r['vol%']:>7.1f}% {r['sharpe']:>+7.3f} {r['win%']:>5.1f}% {r['mdd%']:>7.2f}% {r['calmar']:>6.3f}")

# ═══ 10. FORWARD HORIZON COMPARISON ═══
pr("\n" + "="*80)
pr("═══ 10. 不同持有期对比 (1d vs 5d vs 10d) ═══")
pr("="*80)

horizon_factors = ['rev_1d','rev_3d','rev_5d','rev_10d','rev_highvol_3d',
                   'rev_consensus_1_3_5','r_revXvol_3d_5d','rev_voladj_3d',
                   'rev_uptrend_5d','rev_x_highvol_5d']
horizon_factors = [f for f in horizon_factors if f in panel.columns]

pr(f"{'因子':>25s}: {'1d Sharpe':>9s} {'5d Sharpe':>9s} {'10d Sharpe':>10s} {'最佳':>6s}")
pr("-"*65)
for f in horizon_factors:
    vals = []
    for label, df_in in [('1d', lo1_df), ('5d', lo5_df), ('10d', lo10_df)]:
        sub = df_in[df_in['factor']==f]
        if len(sub) > 0:
            vals.append((label, sub.iloc[0]['sharpe']))
    if vals:
        best = max(vals, key=lambda x: x[1])
        s1 = vals[0][1] if len(vals)>0 else 0
        s5 = vals[1][1] if len(vals)>1 else 0
        s10 = vals[2][1] if len(vals)>2 else 0
        pr(f"  {f:>25s}: {s1:>+8.3f} {s5:>+8.3f} {s10:>+9.3f} {best[0]:>6s}")

# ═══ 11. ECONOMIC INTERPRETATION ═══
pr("\n" + "="*80)
pr("═══ 11. 经济学分析 ═══")
pr("="*80)

# Decile analysis for best factor by LO
best_f = lo5_df.iloc[0]['factor']
pr(f"\n  最佳因子 [{best_f}] 的 Decile 分析:")
decile_rets = {i: [] for i in range(10)}
for d in dates_sorted:
    sub = date_groups[d].dropna(subset=[best_f, 'correct_fwd_ret_5'])
    if len(sub) < 50: continue
    sub = sub.sort_values(best_f, ascending=False)
    sub['decile'] = pd.qcut(sub[best_f].rank(method='first'), 10, labels=False, duplicates='drop')
    for dec in range(10):
        d_ret = sub[sub['decile']==dec]['correct_fwd_ret_5'].mean() / 100.0
        decile_rets[dec].append(d_ret)

pr(f"  {'Decile':>8s} {'D1(best)':>9s} {'D2':>7s} {'D3':>7s} {'D4':>7s} {'D5':>7s} {'D6':>7s} {'D7':>7s} {'D8':>7s} {'D9':>7s} {'D10(worst)':>11s}")
ann_decile = []
for dec in range(10):
    arr = np.array(decile_rets[dec])
    if len(arr) > 10:
        ann_decile.append(arr.mean() * 252 * 100)
    else:
        ann_decile.append(0)
pr(f"  {'Ann%':>8s}: " + " ".join(f"{a:>7.1f}" for a in ann_decile))

# Monotonicity
diffs = [ann_decile[i] - ann_decile[i+1] for i in range(9)]
mono_score = sum(1 for d in diffs if d > 0)
pr(f"  单调性得分: {mono_score}/9")

# Volatility decile analysis for rev_3d
pr(f"\n  波动率对 rev_3d 的影响 (按波动率分层做反转):")
pr(f"  {'Vol Quintile':>14s} {'Q1(低波)':>9s} {'Q2':>7s} {'Q3':>7s} {'Q4':>7s} {'Q5(高波)':>9s}")
vq_rets = {i: [] for i in range(5)}
for d in dates_sorted:
    sub = date_groups[d].dropna(subset=['rev_3d', 'r_vol_5d', 'correct_fwd_ret_5'])
    if len(sub) < 50: continue
    sub['vq'] = pd.qcut(sub['r_vol_5d'].rank(method='first'), 5, labels=False, duplicates='drop')
    for vq in range(5):
        vq_sub = sub[sub['vq']==vq]
        if len(vq_sub) < 10: continue
        n = max(3, int(len(vq_sub)*0.30))
        top = vq_sub.sort_values('rev_3d', ascending=False).iloc[:n]
        vq_rets[vq].append(top['correct_fwd_ret_5'].mean()/100.0)
pr(f"  {'Rev_Long%':>14s}: " + " ".join(
    f"{np.array(vq_rets[vq]).mean()*252*100:>7.1f}" if len(vq_rets[vq])>10 else f"{'N/A':>7s}"
    for vq in range(5)))

# Market state analysis
pr(f"\n  市场状态对反转有效性的影响:")
market_daily_ret = panel.groupby('trade_date')['correct_fwd_ret_5'].mean()
market_median = market_daily_ret.median()

for regime_label, condition in [('牛市日(>median)', market_daily_ret > market_median),
                                 ('熊市日(<median)', market_daily_ret <= market_median)]:
    regime_dates = market_daily_ret[condition].index
    regime_rets = []
    for d in regime_dates:
        sub = date_groups[d].dropna(subset=['rev_3d', 'correct_fwd_ret_5'])
        if len(sub) < 30: continue
        n = max(3, int(len(sub)*0.20))
        top = sub.sort_values('rev_3d', ascending=False).iloc[:n]
        regime_rets.append(top['correct_fwd_ret_5'].mean()/100.0)
    if len(regime_rets) > 10:
        arr = np.array(regime_rets)
        ann = arr.mean()*252*100; sr = arr.mean()/(arr.std(ddof=1)+1e-10)*np.sqrt(252)
        wr = (arr>0).mean()*100
        pr(f"  {regime_label:>20s}: Ann={ann:.1f}% SR={sr:+.3f} Win={wr:.0f}% (n={len(arr)})")

# ═══ 12. SUMMARY ═══
pr("\n" + "="*80)
pr("═══ 12. 总结 ═══")
pr("="*80)

best_in_class = {}
for label, flist in [
    ('基础反转', ['rev_1d','rev_3d','rev_5d','rev_10d']),
    ('时间加权', ['rev_tw_short','rev_tw_med','rev_tw_long']),
    ('高波反转', ['rev_highvol_3d','rev_highvol_5d','rev_x_highvol_3d','rev_x_highvol_5d','r_revXvol_3d_5d']),
    ('趋势择时', ['rev_uptrend_3d','rev_uptrend_5d','rev_downtrend_3d','rev_downtrend_5d']),
    ('共振因子', ['rev_consensus_1_3','rev_consensus_1_3_5','rev_consensus_3_5_10']),
    ('波动率交互', ['rev_voladj_3d','rev_voladj_5d','r_revXvol_3d_5d']),
    ('趋势衰竭', ['rev_trend_exhaust_long','rev_trend_exhaust_short']),
]:
    candidates = [(f, lo5_df[lo5_df['factor']==f].iloc[0]['sharpe']) 
                   for f in flist if len(lo5_df[lo5_df['factor']==f]) > 0]
    if candidates:
        best_f_name, best_sr = max(candidates, key=lambda x: x[1])
        best_in_class[label] = (best_f_name, best_sr)

pr("\n各类最佳因子:")
for label, (fname, sr) in best_in_class.items():
    sub = lo5_df[lo5_df['factor']==fname]
    if len(sub) > 0:
        r = sub.iloc[0]
        pr(f"  {label:>12s}: {fname:>25s} SR={sr:+.3f} Ann={r['ann%']:.1f}% MDD={r['mdd%']:.1f}%")

pr(f"""
══════════════════════════════════════════════════════════════════════════════
假设检验结论:

H1) 三天/一周/一月越来越有效?
      → 见【A】表: rev_3d vs rev_5d vs rev_10d vs rev_20d 的Sharpe对比
      → 统计: 近端(3d/5d) vs 远端(10d/20d/60d) 的显著性差异

H2) 子池限定信号更有效?
      → 见【C】表: 高波/趋势/上涨占比池中反转信号的表现

H3) 高波动高收益因子更好?
      → 见【E】表: r_revXvol / rev_voladj / rev_x_highvol 的表现

使用方法:
  1. 强信号模式: 只取最高分位数(5-10%), 结合多窗口共振
  2. 策略融合: 与现有动量/低波策略低相关时做补充
  3. 资金类型适配: 高换手型适合 rev_1d/rev_tw_short; 中低频适合rev_consensus系列
══════════════════════════════════════════════════════════════════════════════
""")

pr(f"⏱️  完成! {time.time()-T0:.1f}s")

# Save results
lo5_df.to_csv(os.path.join(OUT, 'v4_long_only.csv'), index=False)
if len(ls5_df) > 0:
    ls5_df.to_csv(os.path.join(OUT, 'v4_long_short.csv'), index=False)
lo1_df.to_csv(os.path.join(OUT, 'v4_long_only_1d.csv'), index=False)
lo10_df.to_csv(os.path.join(OUT, 'v4_long_only_10d.csv'), index=False)
pr(f"结果已保存至: {OUT}/")
