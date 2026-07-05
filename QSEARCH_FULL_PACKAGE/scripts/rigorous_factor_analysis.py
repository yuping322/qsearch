#!/usr/bin/env python3
"""
严格因子分析 v3 — 修正方法论缺陷
修正点:
1. 非重叠T+5换仓回测 (真实交易模拟)
2. 交易成本 (30bp round-trip)
3. 正确年化 (252/5 而非 252)
4. 5分组单调性检验
5. 分年度/分市场状态稳定性
6. 因子组合测试
7. Newey-West修正的每日重叠回测 (对比用)
"""
import os, warnings, json, time
import numpy as np, pandas as pd
from scipy.stats import spearmanr
warnings.filterwarnings('ignore')

ROOT = '/Users/yuping/Downloads/git/qsearch'
OUT = os.path.join(ROOT, 'output', 'new_factor_mining')
os.makedirs(OUT, exist_ok=True)
T0 = time.time()
pr = lambda *a, **k: print(*a, flush=True, **k)

np.random.seed(42)

# ═══ 1. LOAD DATA ═══
pr("="*80)
pr("严格因子分析 v3 — 修正方法论")
pr("="*80)

pr("\n[1] 加载数据...")
panel = pd.read_parquet(os.path.join(OUT, 'panel_with_new_factors.parquet'))
panel['trade_date'] = pd.to_datetime(panel['trade_date'])
panel = panel.sort_values(['trade_date']).reset_index(drop=True)
panel['year'] = panel['trade_date'].dt.year

dates = sorted(panel['trade_date'].unique())
n_dates = len(dates)
pr(f"  {len(panel):,} 行, {panel['stock_code'].nunique()} 股票, {n_dates} 交易日")
pr(f"  日期: {dates[0].date()} -> {dates[-1].date()}")

# Load benchmark for market regime
bm = pd.read_parquet(os.path.join(ROOT, 'data', 'benchmark', 'benchmark_zz500.parquet'))
bm['trade_date'] = pd.to_datetime(bm['trade_date'])
bm_ret = bm.set_index('trade_date')['daily_return']

# ═══ 2. TARGET FACTORS ═══
TARGET_FACTORS = [
    'rev_3d', 'rev_5d', 'rev_10d', 'rev_20d', 'rev_60d',
    'r_revXvol_3d_5d', 'r_revXvol_5d_10d', 'r_revXvol_10d_20d',
    'r_retXvol_3d_5d', 'r_retXvol_10d_20d',
    'risk_mom_20d_20d', 'risk_mom_10d_20d', 'risk_mom_5d_10d',
    'r_pos_pct_20d', 'r_pos_pct_5d',
    'r_neg_pct_20d',
    'r_low_vol_5d', 'r_low_vol_20d', 'r_low_vol_60d',
    'mom_20d', 'mom_10d',
    'r_vol_5d',
    'r_accel_3d_20d', 'r_decel_5d_20d',
]

# Filter to factors that exist
available = [f for f in TARGET_FACTORS if f in panel.columns]
pr(f"  目标因子: {len(available)}/{len(TARGET_FACTORS)} 可用")

RET5 = 'correct_fwd_ret_5'
RET1 = 'correct_fwd_ret_1'
TCOST = 0.003  # 30bp round-trip

# ═══ 3. IC COMPUTATION (proper, with both 1d and 5d) ═══
pr("\n[3] IC/IR 计算 (1日 & 5日前瞻)")

def compute_ic_series(panel, signal, ret_col, min_n=30):
    ics = []
    for d, g in panel.groupby('trade_date'):
        sub = g.dropna(subset=[signal, ret_col])
        if len(sub) < min_n:
            continue
        ic_v, _ = spearmanr(sub[signal], sub[ret_col])
        if not np.isnan(ic_v):
            ics.append({'date': d, 'ic': ic_v})
    return pd.DataFrame(ics).set_index('date') if ics else pd.DataFrame()

def ic_summary(ic_df):
    if ic_df.empty:
        return {'ic': 0, 'ir': 0, 'win': 0, 'n': 0, 'ic_std': 0}
    arr = ic_df['ic'].values
    return {
        'ic': round(np.mean(arr), 6),
        'ic_std': round(np.std(arr, ddof=1), 6),
        'ir': round(np.mean(arr) / (np.std(arr, ddof=1) + 1e-10), 4),
        'win': round(np.mean(arr > 0) * 100, 1),
        'n': len(arr),
    }

ic_table = []
for f in available:
    ic1 = ic_summary(compute_ic_series(panel, f, RET1))
    ic5 = ic_summary(compute_ic_series(panel, f, RET5))
    ic_table.append({'factor': f, 'ic1': ic1['ic'], 'ir1': ic1['ir'], 'win1': ic1['win'],
                     'ic5': ic5['ic'], 'ir5': ic5['ir'], 'win5': ic5['win']})
ic_df = pd.DataFrame(ic_table)
pr(f"\n{'因子':>22s} {'IC1':>9s} {'IR1':>8s} {'W1%':>5s} | {'IC5':>9s} {'IR5':>8s} {'W5%':>5s}")
pr("-"*75)
for _, r in ic_df.sort_values('ir5', ascending=False).iterrows():
    pr(f"{r['factor']:>22s} {r['ic1']:+9.6f} {r['ir1']:+8.4f} {r['win1']:5.1f} | {r['ic5']:+9.6f} {r['ir5']:+8.4f} {r['win5']:5.1f}")

# ═══ 4. QUINTILE BACKTEST (5-group monotonicity) ═══
pr("\n" + "="*80)
pr("[4] 5分组回测 — 单调性检验 (T+5 非重叠)")
pr("="*80)

def quintile_backtest(panel, signal, ret_col=RET5, n_groups=5, hold_days=5, tcost=TCOST):
    """
    非重叠T+5换仓: 每5个交易日选股, 持有5天.
    返回各组的真实收益序列 (含交易成本).
    """
    dates_sorted = sorted(panel['trade_date'].unique())
    # Rebalance every hold_days
    rebalance_dates = dates_sorted[::hold_days]

    group_returns = {g: [] for g in range(n_groups)}
    group_dates = {g: [] for g in range(n_groups)}
    ls_returns = []
    ls_dates = []
    turnover_records = []

    prev_long_stocks = set()

    for i, d in enumerate(rebalance_dates):
        sub = panel[panel['trade_date'] == d].dropna(subset=[signal, ret_col])
        if len(sub) < n_groups * 10:
            continue

        # Rank into groups
        sub = sub.sort_values(signal, ascending=False).reset_index(drop=True)
        group_size = len(sub) // n_groups

        # Top group = group 0 (highest signal), bottom = group n-1
        for g in range(n_groups):
            start = g * group_size
            end = (g + 1) * group_size if g < n_groups - 1 else len(sub)
            grp = sub.iloc[start:end]
            # Average 5-day forward return, in decimal
            avg_ret = grp[ret_col].mean() / 100.0
            group_returns[g].append(avg_ret)
            group_dates[g].append(d)

        # Long-Short: group 0 - group n-1
        long_ret = group_returns[0][-1]
        short_ret = group_returns[n_groups - 1][-1]

        # Transaction cost for long leg
        long_stocks = set(sub.iloc[:group_size]['stock_code'].values)
        if prev_long_stocks:
            turnover = 1 - len(long_stocks & prev_long_stocks) / len(long_stocks) if long_stocks else 1
        else:
            turnover = 1.0
        turnover_records.append(turnover)

        # LS return net of costs (only long leg pays full turnover; short leg similar)
        ls_net = (long_ret - short_ret) - tcost * turnover * 2  # both legs
        long_net = long_ret - tcost * turnover

        ls_returns.append(ls_net)
        ls_dates.append(d)

        prev_long_stocks = long_stocks

    results = {}
    for g in range(n_groups):
        arr = np.array(group_returns[g])
        if len(arr) < 5:
            results[f'g{g}'] = {}
            continue
        results[f'g{g}'] = _compute_metrics(arr, hold_days)

    # Long-only net of costs
    long_arr = np.array(group_returns[0])
    long_net_arr = long_arr - np.array([tcost * t * 2 for t in turnover_records] if len(turnover_records) == len(long_arr) else [tcost]*len(long_arr))
    results['long_net'] = _compute_metrics(long_net_arr, hold_days)

    # LS net
    ls_arr = np.array(ls_returns)
    results['ls_net'] = _compute_metrics(ls_arr, hold_days)

    # Monotonicity score: fraction of adjacent pairs where g[k] > g[k+1] (expected for good factor)
    group_anns = [results[f'g{g}'].get('ann', 0) for g in range(n_groups)]
    mono_pairs = sum(1 for k in range(n_groups - 1) if group_anns[k] > group_anns[k + 1])
    results['monotonicity'] = mono_pairs / (n_groups - 1)
    results['avg_turnover'] = np.mean(turnover_records) if turnover_records else 0
    results['group_anns'] = group_anns

    return results

def _compute_metrics(arr, hold_days=5):
    """Compute annualized metrics for non-overlapping hold_days returns."""
    if len(arr) < 5:
        return {}
    periods_per_year = 252 / hold_days
    ann = np.mean(arr) * periods_per_year * 100
    vol = np.std(arr, ddof=1) * np.sqrt(periods_per_year) * 100
    sr = np.mean(arr) / (np.std(arr, ddof=1) + 1e-10) * np.sqrt(periods_per_year)
    win = np.mean(arr > 0) * 100
    cum = np.cumprod(1 + arr)
    peak = np.maximum.accumulate(cum)
    mdd = (cum / peak - 1).min() * 100
    calmar = ann / 100 / (abs(mdd) / 100 + 1e-10)
    return {
        'ann': round(ann, 2),
        'vol': round(vol, 2),
        'sr': round(sr, 3),
        'win': round(win, 1),
        'mdd': round(mdd, 2),
        'calmar': round(calmar, 3),
        'n': len(arr),
    }

pr(f"\n{'因子':>22s} | {'G0(多)':>7s} {'G1':>7s} {'G2':>7s} {'G3':>7s} {'G4(空)':>7s} | "
   f"{'多头Net':>8s} {'LS Net':>8s} {'换手':>5s} {'单调':>4s}")
pr("-"*110)

quintile_results = []
for f in available:
    r = quintile_backtest(panel, f)
    if not r.get('long_net'):
        continue
    g_anns = r.get('group_anns', [0]*5)
    pr(f"{f:>22s} | {g_anns[0]:>+7.1f} {g_anns[1]:>+7.1f} {g_anns[2]:>+7.1f} {g_anns[3]:>+7.1f} {g_anns[4]:>+7.1f} | "
       f"{r['long_net']['ann']:>+8.1f} {r['ls_net']['ann']:>+8.1f} {r['avg_turnover']*100:>5.1f}% {r['monotonicity']:>4.2f}")
    quintile_results.append({
        'factor': f,
        'g0_ann': g_anns[0], 'g1_ann': g_anns[1], 'g2_ann': g_anns[2],
        'g3_ann': g_anns[3], 'g4_ann': g_anns[4],
        'long_net_ann': r['long_net']['ann'], 'long_net_sr': r['long_net']['sr'],
        'long_net_mdd': r['long_net']['mdd'],
        'ls_net_ann': r['ls_net']['ann'], 'ls_net_sr': r['ls_net']['sr'],
        'ls_net_mdd': r['ls_net']['mdd'],
        'monotonicity': r['monotonicity'],
        'avg_turnover': r['avg_turnover'],
    })

qdf = pd.DataFrame(quintile_results).sort_values('ls_net_sr', ascending=False)
qdf.to_csv(os.path.join(OUT, 'rigorous_quintile.csv'), index=False)

# ═══ 5. OVERLAPPING DAILY BACKTEST WITH NEWEY-WEST CORRECTION ═══
pr("\n" + "="*80)
pr("[5] 每日重叠回测 + Newey-West修正 (对比)")
pr("="*80)

def overlapping_ls_nw(panel, signal, ret_col=RET5, top_pct=0.20, hold_days=5):
    """
    每日采样top/bottom的hold_days日前瞻收益,
    用Newey-West(lag=hold_days-1)修正Sharpe.
    """
    dates_sorted = sorted(panel['trade_date'].unique())
    longs, shorts = [], []
    for d in dates_sorted:
        sub = panel[panel['trade_date'] == d].dropna(subset=[signal, ret_col])
        if len(sub) < 40:
            continue
        n = max(3, int(len(sub) * top_pct))
        sub = sub.sort_values(signal, ascending=False)
        longs.append(sub.iloc[:n][ret_col].mean() / 100.0)
        shorts.append(sub.iloc[-n:][ret_col].mean() / 100.0)

    arr_l = np.array(longs)
    arr_s = np.array(shorts)
    arr_sp = arr_l - arr_s

    if len(arr_l) < 20:
        return {}

    # Naive (inflated) Sharpe
    naive_sr = np.mean(arr_sp) / (np.std(arr_sp, ddof=1) + 1e-10) * np.sqrt(252)

    # Newey-West adjusted
    lag = hold_days - 1
    n = len(arr_sp)
    mean_r = np.mean(arr_sp)
    gamma0 = np.var(arr_sp, ddof=1)

    # Newey-West long-run variance
    lr_var = gamma0
    for l in range(1, lag + 1):
        weight = 1 - l / (lag + 1)
        gamma_l = np.mean((arr_sp[l:] - mean_r) * (arr_sp[:-l] - mean_r))
        lr_var += 2 * weight * gamma_l

    nw_sr = mean_r / np.sqrt(lr_var + 1e-10) * np.sqrt(252)

    # Annualized return (correct: each observation is a 5-day return, observed daily)
    # Real annualized = mean * (252/hold_days) since you have 252/hold_days independent bets
    ann_correct = mean_r * (252 / hold_days) * 100
    ann_naive = mean_r * 252 * 100  # what the old code did (5x inflated)

    # Proper MDD using non-overlapping subsequence
    non_overlap = arr_sp[::hold_days]
    cum_no = np.cumprod(1 + non_overlap)
    peak_no = np.maximum.accumulate(cum_no)
    mdd_no = (cum_no / peak_no - 1).min() * 100

    return {
        'naive_sr': round(naive_sr, 3),
        'nw_sr': round(nw_sr, 3),
        'ann_correct': round(ann_correct, 2),
        'ann_naive_inflated': round(ann_naive, 2),
        'mdd_nonoverlap': round(mdd_no, 2),
        'n_obs': n,
        'inflation_factor': round(naive_sr / (nw_sr + 1e-10), 2),
    }

pr(f"\n{'因子':>22s} | {'旧Sharpe':>8s} {'NW修正':>8s} {'虚高倍数':>8s} | {'旧年化':>8s} {'真实年化':>8s} | {'真实MDD':>8s}")
pr("-"*95)

nw_results = []
for f in available:
    r = overlapping_ls_nw(panel, f)
    if not r:
        continue
    pr(f"{f:>22s} | {r['naive_sr']:>+8.3f} {r['nw_sr']:>+8.3f} {r['inflation_factor']:>8.1f}x | "
       f"{r['ann_naive_inflated']:>+8.1f} {r['ann_correct']:>+8.1f} | {r['mdd_nonoverlap']:>8.1f}")
    nw_results.append({'factor': f, **r})

nw_df = pd.DataFrame(nw_results)
nw_df.to_csv(os.path.join(OUT, 'rigorous_newey_west.csv'), index=False)

# ═══ 6. YEAR-BY-YEAR ANALYSIS ═══
pr("\n" + "="*80)
pr("[6] 分年度稳定性分析 (T+5非重叠, 扣成本)")
pr("="*80)

def yearly_backtest(panel, signal, ret_col=RET5, hold_days=5, tcost=TCOST):
    results = {}
    for year, yg in panel.groupby('year'):
        dates_y = sorted(yg['trade_date'].unique())
        rebalance_dates = dates_y[::hold_days]
        long_rets = []
        ls_rets = []
        prev_stocks = set()

        for d in rebalance_dates:
            sub = yg[yg['trade_date'] == d].dropna(subset=[signal, ret_col])
            if len(sub) < 50:
                continue
            n = max(3, int(len(sub) * 0.20))
            sub = sub.sort_values(signal, ascending=False)
            long_ret = sub.iloc[:n][ret_col].mean() / 100.0
            short_ret = sub.iloc[-n:][ret_col].mean() / 100.0

            cur_stocks = set(sub.iloc[:n]['stock_code'].values)
            turnover = 1 - len(cur_stocks & prev_stocks) / len(cur_stocks) if prev_stocks else 1
            long_rets.append(long_ret - tcost * turnover)
            ls_rets.append((long_ret - short_ret) - tcost * turnover * 2)
            prev_stocks = cur_stocks

        if len(long_rets) < 3:
            continue
        la = np.array(long_rets)
        lsa = np.array(ls_rets)
        results[year] = {
            'long_ann': round(np.mean(la) * (252/hold_days) * 100, 2),
            'long_sr': round(np.mean(la) / (np.std(la, ddof=1) + 1e-10) * np.sqrt(252/hold_days), 3),
            'ls_ann': round(np.mean(lsa) * (252/hold_days) * 100, 2),
            'ls_sr': round(np.mean(lsa) / (np.std(lsa, ddof=1) + 1e-10) * np.sqrt(252/hold_days), 3),
            'n_obs': len(la),
        }
    return results

key_factors = ['rev_3d', 'r_revXvol_3d_5d', 'risk_mom_20d_20d', 'r_pos_pct_20d',
               'r_low_vol_5d', 'mom_20d', 'r_neg_pct_20d']

pr(f"\n{'因子':>22s}", end='')
years = sorted(panel['year'].unique())
for y in years:
    pr(f" {int(y)}_LS", end='')
pr(f"  {'一致率':>6s}")
pr("-"*80)

yearly_all = {}
for f in key_factors:
    if f not in panel.columns:
        continue
    yr = yearly_backtest(panel, f)
    yearly_all[f] = yr
    pr(f"{f:>22s}", end='')
    positive_years = 0
    total_years = 0
    for y in years:
        if y in yr:
            pr(f" {yr[y]['ls_sr']:>+6.2f}", end='')
            total_years += 1
            if yr[y]['ls_sr'] > 0:
                positive_years += 1
        else:
            pr(f" {'--':>6s}", end='')
    pr(f"  {positive_years}/{total_years}")

# ═══ 7. MARKET REGIME ANALYSIS ═══
pr("\n" + "="*80)
pr("[7] 市场状态分析")
pr("="*80)

# Define market regime: rolling 20-day benchmark return
bm_ret_20d = bm_ret.rolling(20, min_periods=10).sum()
bm_vol_20d = bm_ret.rolling(20, min_periods=10).std()

# Classify: bull (20d ret > 2%), bear (< -2%), sideways (between)
regime_map = {}
for d in dates:
    if d in bm_ret_20d.index:
        r20 = bm_ret_20d[d]
        if r20 > 2:
            regime_map[d] = 'bull'
        elif r20 < -2:
            regime_map[d] = 'bear'
        else:
            regime_map[d] = 'sideways'

panel['regime'] = panel['trade_date'].map(regime_map)
regime_counts = panel.dropna(subset=['regime']).groupby('regime')['trade_date'].nunique()
pr(f"\n市场状态分布: {dict(regime_counts)}")

pr(f"\n{'因子':>22s} | {'牛市LS':>8s} {'熊市LS':>8s} {'震荡LS':>8s} | {'牛天数':>6s} {'熊天数':>6s} {'震天数':>6s}")
pr("-"*80)

for f in key_factors:
    if f not in panel.columns:
        continue
    pr(f"{f:>22s}", end='')
    regime_srs = {}
    for regime in ['bull', 'bear', 'sideways']:
        rg = panel[panel['regime'] == regime]
        if len(rg) < 100:
            pr(f" {'--':>8s}", end='')
            continue
        dates_r = sorted(rg['trade_date'].unique())
        reb_r = dates_r[::5]
        ls_rets = []
        for d in reb_r:
            sub = rg[rg['trade_date'] == d].dropna(subset=[f, RET5])
            if len(sub) < 40:
                continue
            n = max(3, int(len(sub) * 0.20))
            sub = sub.sort_values(f, ascending=False)
            ls_rets.append((sub.iloc[:n][RET5].mean() - sub.iloc[-n:][RET5].mean()) / 100.0)
        if len(ls_rets) < 5:
            pr(f" {'--':>8s}", end='')
            continue
        arr = np.array(ls_rets)
        sr = np.mean(arr) / (np.std(arr, ddof=1) + 1e-10) * np.sqrt(252/5)
        regime_srs[regime] = sr
        pr(f" {sr:>+8.3f}", end='')
    for regime in ['bull', 'bear', 'sideways']:
        cnt = regime_counts.get(regime, 0)
        pr(f" {cnt:>6d}", end='')
    pr()

# ═══ 8. FACTOR COMBINATION TEST ═══
pr("\n" + "="*80)
pr("[8] 因子组合测试")
pr("="*80)

# Compute daily cross-sectional rank correlation between factors
combo_factors = ['rev_3d', 'r_revXvol_3d_5d', 'risk_mom_20d_20d', 'r_pos_pct_20d',
                 'r_low_vol_5d', 'mom_20d']

pr("\n8a. 因子间截面相关性 (平均Spearman)")
corr_list = []
for d, g in panel.groupby('trade_date'):
    sub = g[combo_factors].dropna()
    if len(sub) > 30:
        corr_list.append(sub.corr(method='spearman').values)
if corr_list:
    avg_corr = np.nanmean(corr_list, axis=0)
    pr(f"{'':>22s}", end='')
    for f in combo_factors:
        pr(f" {f[:10]:>10s}", end='')
    pr()
    for i, f1 in enumerate(combo_factors):
        pr(f"{f1:>22s}", end='')
        for j in range(len(combo_factors)):
            pr(f" {avg_corr[i,j]:>+10.3f}", end='')
        pr()

# 8b. Equal-weight combination
pr("\n8b. 等权组合回测 (T+5非重叠, 扣成本)")

def combo_backtest(panel, signals, weights=None, ret_col=RET5, hold_days=5, tcost=TCOST):
    """Combine multiple factor signals into one, then backtest."""
    if weights is None:
        weights = [1.0 / len(signals)] * len(signals)

    dates_sorted = sorted(panel['trade_date'].unique())
    rebalance_dates = dates_sorted[::hold_days]

    long_rets = []
    short_rets = []
    ls_rets = []
    prev_long = set()

    for d in rebalance_dates:
        sub = panel[panel['trade_date'] == d].dropna(subset=signals + [ret_col])
        if len(sub) < 50:
            continue

        # Combine: average of percentile ranks
        composite = np.zeros(len(sub))
        for sig, w in zip(signals, weights):
            composite += w * sub[sig].rank(pct=True).values
        sub = sub.assign(composite=composite)

        n = max(3, int(len(sub) * 0.20))
        sub = sub.sort_values('composite', ascending=False)

        long_ret = sub.iloc[:n][ret_col].mean() / 100.0
        short_ret = sub.iloc[-n:][ret_col].mean() / 100.0

        cur_long = set(sub.iloc[:n]['stock_code'].values)
        turnover = 1 - len(cur_long & prev_long) / len(cur_long) if prev_long else 1
        long_rets.append(long_ret - tcost * turnover)
        short_rets.append(short_ret - tcost * turnover)
        ls_rets.append((long_ret - short_ret) - tcost * turnover * 2)
        prev_long = cur_long

    la, sa, lsa = np.array(long_rets), np.array(short_rets), np.array(ls_rets)
    pp = 252 / hold_days
    return {
        'long_ann': round(np.mean(la) * pp * 100, 2),
        'long_sr': round(np.mean(la) / (np.std(la, ddof=1) + 1e-10) * np.sqrt(pp), 3),
        'long_mdd': round((np.cumprod(1+la) / np.maximum.accumulate(np.cumprod(1+la)) - 1).min() * 100, 2),
        'ls_ann': round(np.mean(lsa) * pp * 100, 2),
        'ls_sr': round(np.mean(lsa) / (np.std(lsa, ddof=1) + 1e-10) * np.sqrt(pp), 3),
        'ls_mdd': round((np.cumprod(1+lsa) / np.maximum.accumulate(np.cumprod(1+lsa)) - 1).min() * 100, 2),
        'n': len(la),
    }

combos = [
    ('rev_3d + risk_mom_20d', ['rev_3d', 'risk_mom_20d_20d']),
    ('rev_3d + r_pos_pct_20d', ['rev_3d', 'r_pos_pct_20d']),
    ('r_revXvol_3d_5d + risk_mom_20d', ['r_revXvol_3d_5d', 'risk_mom_20d_20d']),
    ('r_revXvol_3d_5d + r_pos_pct_20d', ['r_revXvol_3d_5d', 'r_pos_pct_20d']),
    ('rev_3d + risk_mom + r_low_vol', ['rev_3d', 'risk_mom_20d_20d', 'r_low_vol_5d']),
    ('rev_3d + risk_mom + pos_pct + low_vol', ['rev_3d', 'risk_mom_20d_20d', 'r_pos_pct_20d', 'r_low_vol_5d']),
    ('rev_3d + r_revXvol_3d_5d', ['rev_3d', 'r_revXvol_3d_5d']),
    ('r_revXvol_3d_5d + r_pos_pct + risk_mom', ['r_revXvol_3d_5d', 'r_pos_pct_20d', 'risk_mom_20d_20d']),
]

pr(f"\n{'组合':>40s} | {'多头Ann':>8s} {'SR':>6s} {'MDD':>7s} | {'LS Ann':>8s} {'SR':>6s} {'MDD':>7s}")
pr("-"*95)

combo_results = []
for name, signals in combos:
    valid = [s for s in signals if s in panel.columns]
    if len(valid) < 2:
        continue
    r = combo_backtest(panel, valid)
    pr(f"{name:>40s} | {r['long_ann']:>+8.1f} {r['long_sr']:>+6.3f} {r['long_mdd']:>7.1f} | "
       f"{r['ls_ann']:>+8.1f} {r['ls_sr']:>+6.3f} {r['ls_mdd']:>7.1f}")
    combo_results.append({'combo': name, **r})

# IC-weighted combination
pr("\n8c. IC加权组合 (用5日IC作权重)")
ic_weights = {}
for f in available:
    ic5 = ic_summary(compute_ic_series(panel, f, RET5))
    ic_weights[f] = max(ic5['ic'], 0)  # only positive IC factors

# Normalize
total_ic = sum(ic_weights.values())
if total_ic > 0:
    ic_weighted_signals = [f for f, w in ic_weights.items() if w > 0]
    ic_weighted_weights = [ic_weights[f] / total_ic for f in ic_weighted_signals]
    pr(f"  正IC因子: {ic_weighted_signals}")
    pr(f"  权重: {[round(w,3) for w in ic_weighted_weights]}")
    r = combo_backtest(panel, ic_weighted_signals, ic_weighted_weights)
    pr(f"  IC加权组合: Long Ann={r['long_ann']:+.1f}% SR={r['long_sr']:+.3f} MDD={r['long_mdd']:.1f}% | "
       f"LS Ann={r['ls_ann']:+.1f}% SR={r['ls_sr']:+.3f} MDD={r['ls_mdd']:.1f}%")
    combo_results.append({'combo': 'IC_weighted_all_positive', **r})

# ═══ 9. SUMMARY ═══
pr("\n" + "="*80)
pr("[9] 总结: 旧结论 vs 修正后")
pr("="*80)

# Compare old vs new for key factors
old_results = pd.read_csv(os.path.join(OUT, 'long_short_results.csv'))
pr(f"\n{'因子':>22s} | {'旧LS_SR':>8s} {'NW_LS_SR':>9s} {'非重叠_LS_SR':>12s} | {'旧年化':>8s} {'真实年化':>8s} | {'旧MDD':>7s} {'真实MDD':>7s}")
pr("-"*110)

for f in key_factors:
    if f not in panel.columns:
        continue
    old = old_results[old_results['factor'] == f]
    nw = nw_df[nw_df['factor'] == f]
    quin = qdf[qdf['factor'] == f]

    old_sr = old['ls_sharpe'].values[0] if len(old) > 0 else 0
    old_ann = old['ls_ann_ret'].values[0] if len(old) > 0 else 0
    old_mdd = old['ls_mdd'].values[0] if len(old) > 0 else 0

    nw_sr = nw['nw_sr'].values[0] if len(nw) > 0 else 0
    nw_ann = nw['ann_correct'].values[0] if len(nw) > 0 else 0
    nw_mdd = nw['mdd_nonoverlap'].values[0] if len(nw) > 0 else 0

    q_sr = quin['ls_net_sr'].values[0] if len(quin) > 0 else 0
    q_ann = quin['ls_net_ann'].values[0] if len(quin) > 0 else 0
    q_mdd = quin['ls_net_mdd'].values[0] if len(quin) > 0 else 0

    pr(f"{f:>22s} | {old_sr:>+8.3f} {nw_sr:>+9.3f} {q_sr:>+12.3f} | {old_ann:>+8.1f} {nw_ann:>+8.1f} | {old_mdd:>+7.1f} {q_mdd:>+7.1f}")

# Save all results
qdf.to_csv(os.path.join(OUT, 'rigorous_quintile.csv'), index=False)
nw_df.to_csv(os.path.join(OUT, 'rigorous_newey_west.csv'), index=False)
pd.DataFrame(combo_results).to_csv(os.path.join(OUT, 'rigorous_combo.csv'), index=False)

# Yearly results
yearly_flat = []
for f, yr in yearly_all.items():
    for y, v in yr.items():
        yearly_flat.append({'factor': f, 'year': int(y), **v})
pd.DataFrame(yearly_flat).to_csv(os.path.join(OUT, 'rigorous_yearly.csv'), index=False)

pr(f"\n✅ 分析完成! 耗时 {time.time()-T0:.1f}s")
pr(f"  输出: rigorous_quintile.csv, rigorous_newey_west.csv, rigorous_combo.csv, rigorous_yearly.csv")
