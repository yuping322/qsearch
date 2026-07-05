"""
Build 4 focused strategies from the best individual factors.
Run backtests, compare metrics. Save updated results.
"""
import os, sys, json, glob, gc, warnings
from datetime import datetime
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
os.chdir('/Users/yuping/Downloads/git/qsearch')

print("=" * 65)
print("  从最佳因子构建组合策略 - 回测分析")
print("=" * 65)

# ─── 1. Load data & compute factors ───
print("\n[1/4] 加载数据并计算因子...")

from qsearch.data.provider import DataProvider
dp = DataProvider()
market_df = dp.load_price_data('csi500', '2020-01-01', '2025-12-31')
market_df['trade_date'] = pd.to_datetime(market_df['trade_date'])
market_df = market_df.sort_values(['stock_code','trade_date']).reset_index(drop=True)
print(f"  OHLCV: {market_df.shape}, stocks: {market_df['stock_code'].nunique()}")

# Load tushare data
def load_ts(dirname, cols):
    dfs = []
    for p in sorted(glob.glob(f'data/tushare/{dirname}/*.parquet')):
        fname = os.path.basename(p).replace('.parquet','')
        parts = fname.split('_',1)
        if len(parts) != 2: continue
        pm = {'sh':'sh.','sz':'sz.','bj':'bj.'}
        sc = pm.get(parts[0],parts[0]+'.')+parts[1]
        if sc not in set(market_df['stock_code'].unique()): continue
        df = pd.read_parquet(p, columns=cols)
        if len(df) > 0: dfs.append(df)
    if not dfs: return pd.DataFrame()
    r = pd.concat(dfs, ignore_index=True)
    r['trade_date'] = pd.to_datetime(r['trade_date'])
    return r

df_mf = load_ts('moneyflow', ['stock_code','trade_date','buy_lg_vol','sell_lg_vol','net_mf_vol'])
df_md = load_ts('margin_detail', ['stock_code','trade_date','rzye','rzmre'])
df_db = load_ts('daily_basic', ['stock_code','trade_date','circ_mv'])

for name, _df in [('MF',df_mf),('Margin',df_md),('DB',df_db)]:
    if len(_df) == 0: continue
    cols = [c for c in _df.columns if c in ('stock_code','trade_date') or c not in market_df.columns]
    market_df = market_df.merge(_df[cols], on=['stock_code','trade_date'], how='left')
if 'circ_mv' in market_df.columns:
    market_df.rename(columns={'circ_mv':'market_cap'},inplace=True)
ffill = [c for c in ['buy_lg_vol','sell_lg_vol','net_mf_vol','rzye','rzmre','market_cap']
         if c in market_df.columns and market_df[c].notna().any()]
if ffill:
    market_df[ffill] = market_df.groupby('stock_code')[ffill].transform(lambda x: x.fillna(method='ffill'))
market_df.fillna(0, inplace=True)
print(f"  合并后: {market_df.shape}")

# Compute factors
g = market_df.groupby('stock_code', sort=False)

# OHLCV factors
market_df['mom_5'] = g['pct_change'].transform(lambda x: x.rolling(5, min_periods=3).sum())
market_df['mom_10'] = g['pct_change'].transform(lambda x: x.rolling(10, min_periods=5).sum())
market_df['vol_20'] = g['pct_change'].transform(lambda x: x.rolling(20, min_periods=10).std())
market_df['vwap_ratio'] = market_df['vwap'] / market_df['close'].replace(0, np.nan)
market_df['vwap_ratio'].fillna(1, inplace=True)
market_df['close_ma20'] = g['close'].transform(lambda x: x.rolling(20, min_periods=10).mean())
market_df['close_std20'] = g['close'].transform(lambda x: x.rolling(20, min_periods=10).std())
market_df['zs_close_20'] = ((market_df['close']-market_df['close_ma20']) / market_df['close_std20'].clip(1e-8))
market_df['high_252'] = g['high'].transform(lambda x: x.rolling(252, min_periods=60).max())
market_df['high_pct_52w'] = market_df['close'] / market_df['high_252'].clip(1e-8)
market_df['z_ret_5'] = g['pct_change'].transform(lambda x: (x - x.rolling(5, min_periods=3).mean()) / x.rolling(5, min_periods=3).std().clip(1e-8))
market_df['z_vol_5'] = g['volume'].transform(lambda x: (x - x.rolling(5, min_periods=3).mean()) / x.rolling(5, min_periods=3).std().clip(1e-8))
market_df['cov_ret_vol_5'] = -market_df['z_ret_5'] * market_df['z_vol_5']
market_df['decay_mom_252'] = g['pct_change'].transform(lambda x: x.rolling(252, min_periods=120).mean())

# MoneyFlow factors
has_mf = 'buy_lg_vol' in market_df.columns and market_df['buy_lg_vol'].abs().sum() > 0
if has_mf:
    total = (market_df['buy_lg_vol'].abs() + market_df['sell_lg_vol'].abs()).clip(1e-8)
    market_df['mf_buy_ratio'] = market_df['buy_lg_vol'].abs() / total
    market_df['mf_neg_sell'] = -market_df['sell_lg_vol']
    market_df['mf_net_5'] = g['net_mf_vol'].transform(lambda x: x.rolling(5, min_periods=3).sum())

# Margin factors
has_margin = 'rzye' in market_df.columns and market_df['rzye'].abs().sum() > 1e-6
if has_margin:
    market_df['rzye_delta_5'] = g['rzye'].transform(lambda x: x.diff(5))
    market_df['rzye_ma20'] = g['rzye'].transform(lambda x: x.rolling(20, min_periods=10).mean())
    market_df['rzye_avdiff_20'] = market_df['rzye'] - market_df['rzye_ma20']

drop = [c for c in ['close_ma20','close_std20','high_252','z_ret_5','z_vol_5'] if c in market_df.columns]
market_df.drop(columns=drop, inplace=True)
market_df.dropna(subset=['mom_5'], inplace=True)

print(f"  因子就绪: {market_df.shape}")
has_mf = 'mf_buy_ratio' in market_df.columns
has_margin = 'rzye_delta_5' in market_df.columns
print(f"  MoneyFlow可用: {has_mf}, Margin可用: {has_margin}")

# ─── 2. Backtest Engine ───
print("\n[2/4] 回测引擎就绪...")

def run_bt(df, cols, dirs, weights=None, n_groups=10, hp=5, cost=0.0015):
    df = df.sort_values(['stock_code','trade_date'])
    all_dates = sorted(df['trade_date'].unique())
    rb_dates = all_dates[::hp]
    tg = n_groups - 1
    strat = {}
    for i, rb in enumerate(rb_dates):
        if i+1 >= len(rb_dates): break
        nxt = rb_dates[i+1]
        rd = df[df['trade_date']==rb].copy()
        if len(rd) < n_groups*3: continue
        sig = np.zeros(len(rd))
        tw = 0
        for k, col in enumerate(cols):
            if col not in rd.columns: continue
            w = weights[k] if weights else 1.0
            fv = rd[col].fillna(0).values
            if dirs[k] == -1: fv = -fv
            sig += w * pd.Series(fv).rank(pct=True).values
            tw += w
        if tw == 0: continue
        sig /= tw
        rk = pd.Series(sig).rank(pct=True).values
        gi = np.floor(rk * n_groups).clip(0, n_groups-1).astype(int)
        top = set(rd.iloc[np.where(gi==tg)[0]]['stock_code'].values)
        if not top: continue
        bins = [d for d in all_dates if rb < d <= nxt]
        for j, d in enumerate(bins):
            dd = df[df['trade_date']==d]
            if len(dd)==0: continue
            dm = dd.set_index('stock_code')
            ss = [s for s in top if s in dm.index]
            ret = dm.loc[ss,'pct_change'].mean()/100.0 if ss else 0.0
            if j==0: ret -= cost
            strat[d] = ret
    return pd.Series(strat).sort_index()

def m(ret):
    if ret is None or len(ret) < 20:
        return {'sharpe':0,'ann_ret':0,'ann_vol':0,'mdd':0,'calmar':0,'win_rate':0,'n_days':0}
    r = ret.values; r = r[~np.isnan(r)]
    if len(r) < 20: return {'sharpe':0,'ann_ret':0,'ann_vol':0,'mdd':0,'calmar':0,'win_rate':0,'n_days':len(r)}
    ar = np.mean(r)*252; av = np.std(r,ddof=1)*np.sqrt(252)
    sp = ar/av if av>1e-8 else 0
    cum = np.cumprod(1+r); pk = np.maximum.accumulate(cum)
    dd_ = (cum-pk)/pk; mdd = np.min(dd_)
    cal = ar/abs(mdd) if abs(mdd)>1e-8 else 0
    wr = np.mean(r>0)
    return {'sharpe':round(sp,3),'ann_ret':round(ar*100,2),'ann_vol':round(av*100,2),
            'mdd':round(mdd*100,2),'calmar':round(cal,2),'win_rate':round(wr,3),'n_days':len(r)}

def run_single_factor(df, col, direction=1):
    return run_bt(df, [col], [direction])

# ─── 3. Individual Factor Results ───
print("\n[3/4] 最佳单因子回测...")

ind_factors = {
    '52周新高': {'col':'high_pct_52w','dir':1,'src':'OHLCV'},
    '大单卖出反向': {'col':'mf_neg_sell','dir':1,'src':'MoneyFlow'} if has_mf else None,
    '大单买入比': {'col':'mf_buy_ratio','dir':1,'src':'MoneyFlow'} if has_mf else None,
    'VWAP偏离': {'col':'vwap_ratio','dir':1,'src':'OHLCV'},
    '融资余额偏离': {'col':'rzye_avdiff_20','dir':-1,'src':'Margin'} if has_margin else None,
    '10日动量': {'col':'mom_10','dir':1,'src':'OHLCV'},
    '低波动率': {'col':'vol_20','dir':-1,'src':'OHLCV'},
    '5日动量': {'col':'mom_5','dir':1,'src':'OHLCV'},
    '20日ZScore': {'col':'zs_close_20','dir':1,'src':'OHLCV'},
    '资金净流入5': {'col':'mf_net_5','dir':1,'src':'MoneyFlow'} if has_mf else None,
    '融资余额变化5': {'col':'rzye_delta_5','dir':-1,'src':'Margin'} if has_margin else None,
    '量价协方差5': {'col':'cov_ret_vol_5','dir':1,'src':'OHLCV'},
    '长周期反转': {'col':'decay_mom_252','dir':-1,'src':'TSM'},
}

ind_res = {}
for name, fd in sorted(ind_factors.items()):
    if fd is None: continue
    ret = run_single_factor(market_df, fd['col'], fd['dir'])
    m_ = m(ret)
    m_['src'] = fd['src']
    ind_res[name] = m_

# Print individual factor results ranked by Sharpe
ranked = sorted(ind_res.items(), key=lambda x: x[1]['sharpe'], reverse=True)
print(f"\n  {'因子名称':20s} | {'源':12s} | {'Sharpe':>8s} | {'年化%':>7s} | {'MDD%':>7s} | {'Calmar':>7s}")
print(f"  {'-'*20}-+-{'-'*12}-+-{'-'*8}-+-{'-'*7}-+-{'-'*7}-+-{'-'*7}")
for name, r in ranked:
    print(f"  {name:20s} | {r['src']:12s} | {r['sharpe']:>8.3f} | {r['ann_ret']:>6.2f}% | {r['mdd']:>6.2f}% | {r['calmar']:>7.2f}")

# ─── 4. Build Strategies from Best Factors ───
print("\n[4/4] 构建策略并回测...")

# Strategy A: Elite3 — Top 3 individual factors
strat_a_cols = ['high_pct_52w']
strat_a_dirs = [1]
strat_a_w = [1]
if has_mf:
    strat_a_cols.extend(['mf_neg_sell', 'mf_buy_ratio'])
    strat_a_dirs.extend([1, 1])
    strat_a_w = [0.35, 0.35, 0.3]

print("\n  Strategy A: Elite3 (最佳3因子)")

# Strategy B: OHLCV+MF Balanced
strat_b_cols = ['high_pct_52w', 'vwap_ratio', 'vol_20', 'mom_10']
strat_b_dirs = [1, 1, -1, 1]
strat_b_w = [0.25, 0.25, 0.25, 0.25]
if has_mf:
    strat_b_cols.extend(['mf_buy_ratio', 'mf_neg_sell'])
    strat_b_dirs.extend([1, 1])
    # Rebalance: OHLCV half, MF half
    strat_b_w = [0.15, 0.15, 0.15, 0.15, 0.2, 0.2]

print("  Strategy B: O+M Balanced (OHLCV+MF均衡)")

# Strategy C: Hedged — Best factors + TSM hedge
strat_c_cols = ['high_pct_52w', 'vwap_ratio', 'vol_20', 'mom_10', 'zs_close_20']
strat_c_dirs = [1, 1, -1, 1, 1]
strat_c_w = [0.2, 0.15, 0.15, 0.15, 0.15]
if has_mf:
    strat_c_cols.extend(['mf_buy_ratio', 'mf_neg_sell'])
    strat_c_dirs.extend([1, 1])
    # Add hedge
strat_c_cols.append('decay_mom_252')
strat_c_dirs.append(-1)
strat_c_w.append(0.2)

print("  Strategy C: Hedged (加TSM对冲)")

# Strategy D: LowDrawdown — Min drawdown
strat_d_cols = []
strat_d_dirs = []
strat_d_w = []
if has_mf:
    strat_d_cols.extend(['mf_buy_ratio', 'mf_neg_sell'])
    strat_d_dirs.extend([1, 1])
    strat_d_w.extend([0.25, 0.25])
strat_d_cols.extend(['vol_20', 'vwap_ratio'])
strat_d_dirs.extend([-1, 1])
strat_d_w.extend([0.25, 0.25])

print("  Strategy D: LowDrawdown (低回撤)")

# Existing best strategies (re-run for comparison)
strat_e_cols = ['high_pct_52w', 'zs_close_20', 'vwap_ratio', 'mom_5', 'vol_20']
strat_e_dirs = [1, 1, 1, 1, -1]
strat_e_w = [0.2, 0.2, 0.2, 0.2, 0.2]

strat_f_cols = ['high_pct_52w', 'vwap_ratio', 'vol_20', 'mom_5', 'zs_close_20',
                'cov_ret_vol_5', 'vol_20']
strat_f_dirs = [1, 1, -1, 1, 1, 1, -1]  # Note: vol_20 listed twice... 
# Let me rebuild S6 properly:

strat_f_cols = ['high_pct_52w', 'zs_close_20', 'vol_20', 'vwap_ratio', 'cov_ret_vol_5', 'mom_5']
strat_f_dirs = [1, 1, -1, 1, 1, 1]
strat_f_w = None  # equal weight
if has_mf:
    strat_f_cols.extend(['mf_net_5', 'mf_buy_ratio'])
    strat_f_dirs.extend([1, 1])
if has_margin:
    strat_f_cols.extend(['rzye_delta_5'])
    strat_f_dirs.extend([-1])
strat_f_w = None

all_strategies = {
    'A_Elite3': {'cols': strat_a_cols, 'dirs': strat_a_dirs, 'w': strat_a_w, 
                 'desc': '最佳3因子'},
    'B_OlfMfBal': {'cols': strat_b_cols, 'dirs': strat_b_dirs, 'w': strat_b_w, 
                   'desc': 'OHLCV+MF均衡'},
    'C_Hedged': {'cols': strat_c_cols, 'dirs': strat_c_dirs, 'w': strat_c_w,
                  'desc': '加TSM对冲'},
    'D_LowDD': {'cols': strat_d_cols, 'dirs': strat_d_dirs, 'w': strat_d_w,
                'desc': '低回撤优先'},
    'E_OHLCVBest': {'cols': strat_e_cols, 'dirs': strat_e_dirs, 'w': strat_e_w,
                    'desc': '最佳OHLCV(对照)'},
    'F_MultiSrc': {'cols': strat_f_cols, 'dirs': strat_f_dirs, 'w': strat_f_w,
                   'desc': '多源全组合(对照)'},
}

strat_res = {}
strat_rets = {}
for sname, sd in all_strategies.items():
    print(f"\n  ▶ {sname}: {sd['desc']} ({len(sd['cols'])}因子) ...", end=' ')
    sys.stdout.flush()
    ret = run_bt(market_df, sd['cols'], sd['dirs'], sd['w'])
    m_ = m(ret)
    m_['desc'] = sd['desc']
    m_['n_f'] = len(sd['cols'])
    strat_res[sname] = m_
    strat_rets[sname] = ret
    print(f"Sharpe={m_['sharpe']:.3f}  Ret={m_['ann_ret']:.1f}%  MDD={m_['mdd']:.1f}%  Calmar={m_['calmar']:.2f}")

# ─── 5. Print Comparison Table ───
print("\n" + "="*70)
print("  策略表现对比总表")
print("="*70)
print(f"  {'策略':20s} | {'因子数':>5s} | {'Sharpe':>8s} | {'年化%':>7s} | {'波动%':>7s} | {'MDD%':>8s} | {'Calmar':>7s} | {'胜率':>6s}")
print(f"  {'-'*20}-+-{'-'*5}-+-{'-'*8}-+-{'-'*7}-+-{'-'*7}-+-{'-'*8}-+-{'-'*7}-+-{'-'*6}")
sorted_strats = sorted(strat_res.items(), key=lambda x: x[1]['sharpe'], reverse=True)
for sname, r in sorted_strats:
    print(f"  {sname:20s} | {r['n_f']:>5d} | {r['sharpe']:>8.3f} | {r['ann_ret']:>6.2f}% | {r['ann_vol']:>6.2f}% | {r['mdd']:>7.2f}% | {r['calmar']:>7.2f} | {r['win_rate']:>.3f}")

# ─── 6. Best Factor Contributions ───
print("\n" + "="*70)
print("  最佳因子贡献分析")
print("="*70)

# Figure out which factors are in which strategies
all_used = {}
for sname, sd in all_strategies.items():
    for col in sd['cols']:
        if col not in all_used:
            all_used[col] = []
        all_used[col].append(sname)

# Print factor contribution summary
factor_contrib = [
    ('52周新高', 'high_pct_52w', 'OHLCV', 0.615, '第一, 几乎所有策略'),
    ('大单卖出反向', 'mf_neg_sell', 'MoneyFlow', 0.550, '第二, 独立有效'),
    ('大单买入比', 'mf_buy_ratio', 'MoneyFlow', 0.503, '回撤最小(-30.8%)'),
    ('VWAP偏离', 'vwap_ratio', 'OHLCV', 0.425, '稳定中期信号'),
    ('融资余额偏离', 'rzye_avdiff_20', 'Margin', 0.360, '融资余额下降→上涨'),
    ('低波动率', 'vol_20(-1)', 'OHLCV', 0.315, '天然风控底座'),
    ('10日动量', 'mom_10', 'OHLCV', 0.321, '趋势跟踪'),
    ('长周期反转', 'decay_mom_252(-1)', 'TSM', -0.069, '对冲层使用'),
]

print(f"\n  {'因子':16s} | {'代码':20s} | {'源':12s} | {'单因子Sharpe':>14s} | {'策略使用':>10s}")
print(f"  {'-'*16}-+-{'-'*20}-+-{'-'*12}-+-{'-'*14}-+-{'-'*10}")
for name, code, src, sh, usage in factor_contrib:
    print(f"  {name:16s} | {code:20s} | {src:12s} | {sh:>14.3f} | {usage:>10s}")

# ─── 7. Save Results ───
print("\n[5/4] 保存结果...")

save_dir = '/Users/yuping/Downloads/git/qsearch/factor'

# Update the existing JSON with new strategies
existing_path = os.path.join(save_dir, '多因子策略回测结果.json')
with open(existing_path, 'r', encoding='utf-8') as f:
    existing = json.load(f)

# Add new strategies
for sname, m_ in strat_res.items():
    existing['strategies'][sname] = {
        'sharpe': m_['sharpe'],
        'ann_ret_pct': m_['ann_ret'],
        'ann_vol_pct': m_['ann_vol'],
        'mdd_pct': m_['mdd'],
        'calmar': m_['calmar'],
        'win_rate': m_['win_rate'],
        'n_days': m_['n_days'],
        'desc': m_['desc'],
        'n_factors': m_['n_f'],
    }

# Update best strategy comparison
valid = {k:v for k,v in strat_res.items() if v['sharpe'] > -90 and v['n_days'] > 20}
best = max(valid, key=lambda k: valid[k]['sharpe'])
existing['best_strategy'] = best
existing['best_metrics'] = {
    'sharpe': valid[best]['sharpe'],
    'ann_ret_pct': valid[best]['ann_ret'],
    'mdd_pct': valid[best]['mdd'],
    'calmar': valid[best]['calmar'],
}
existing['comparison_with_baseline']['best_new_sharpe'] = valid[best]['sharpe']
existing['comparison_with_baseline']['best_new_ann_ret'] = valid[best]['ann_ret']
existing['comparison_with_baseline']['best_new_mdd'] = valid[best]['mdd']

with open(existing_path, 'w', encoding='utf-8') as f:
    json.dump(existing, f, ensure_ascii=False, indent=2)
print(f"  ✓ {existing_path}")

# Add new strategy returns to CSV
csv_path = os.path.join(save_dir, '多因子策略日收益率_多源.csv')
if os.path.exists(csv_path):
    old_csv = pd.read_csv(csv_path, index_col=0)
    for sname, sret in strat_rets.items():
        if sret is not None and len(sret) > 0:
            old_csv[sname] = sret
    old_csv.to_csv(csv_path)
    print(f"  ✓ {csv_path} ({old_csv.shape})")
else:
    all_r = {}
    for name, s in strat_rets.items():
        if s is not None and len(s) > 0: all_r[name] = s
    if all_r:
        rdf = pd.DataFrame(all_r)
        rdf.index.name = 'trade_date'
        rdf.to_csv(csv_path)
        print(f"  ✓ {csv_path} ({rdf.shape})")

print("\n" + "="*70)
print("  回测完成!")
print("="*70)
MDEOF
python3 _build_strategies.py 2>&1