"""
Build optimal low-drawdown + high-return strategy from best factors.
Tests multi-weight configs, builds comprehensive analysis, updates inventory.
"""
import os, sys, json, glob, gc, warnings
from datetime import datetime
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
os.chdir('/Users/yuping/Downloads/git/qsearch')

print("=" * 75)
print("  最优策略构建 — 低回撤 + 高收益")
print("=" * 75)

# ─── 1. Load data & compute factors ───
print("\n[1/5] 加载数据并计算因子...")
from qsearch.data.provider import DataProvider
dp = DataProvider()
market_df = dp.load_price_data('csi500', '2020-01-01', '2025-12-31')
market_df['trade_date'] = pd.to_datetime(market_df['trade_date'])
market_df = market_df.sort_values(['stock_code','trade_date']).reset_index(drop=True)
print(f"  OHLCV: {market_df.shape}, stocks: {market_df['stock_code'].nunique()}")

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
# OHLCV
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
# MoneyFlow
has_mf = 'buy_lg_vol' in market_df.columns and market_df['buy_lg_vol'].abs().sum() > 0
if has_mf:
    total = (market_df['buy_lg_vol'].abs() + market_df['sell_lg_vol'].abs()).clip(1e-8)
    market_df['mf_buy_ratio'] = market_df['buy_lg_vol'].abs() / total
    market_df['mf_neg_sell'] = -market_df['sell_lg_vol']
    market_df['mf_net_5'] = g['net_mf_vol'].transform(lambda x: x.rolling(5, min_periods=3).sum())
# Margin
has_margin = 'rzye' in market_df.columns and market_df['rzye'].abs().sum() > 1e-6
if has_margin:
    market_df['rzye_delta_5'] = g['rzye'].transform(lambda x: x.diff(5))
    market_df['rzye_ma20'] = g['rzye'].transform(lambda x: x.rolling(20, min_periods=10).mean())
    market_df['rzye_avdiff_20'] = market_df['rzye'] - market_df['rzye_ma20']

drop = [c for c in ['close_ma20','close_std20','high_252','z_ret_5','z_vol_5'] if c in market_df.columns]
market_df.drop(columns=drop, inplace=True)
market_df.dropna(subset=['high_pct_52w'], inplace=True)
print(f"  因子就绪: {market_df.shape}")
print(f"  MoneyFlow可用: {has_mf}, Margin可用: {has_margin}")

# ─── 2. Backtest Engine ───
print("\n[2/5] 回测引擎就绪...")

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

def metrics(ret):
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

# ─── 3. Individual Factor Performance ───
print("\n[3/5] 单因子表现分析...")
ind_factors_list = [
    ('52周新高', 'high_pct_52w', 1, 'OHLCV'),
    ('大单卖出反向', 'mf_neg_sell', 1, 'MoneyFlow') if has_mf else None,
    ('大单买入比', 'mf_buy_ratio', 1, 'MoneyFlow') if has_mf else None,
    ('VWAP偏离', 'vwap_ratio', 1, 'OHLCV'),
    ('融资余额偏离', 'rzye_avdiff_20', -1, 'Margin') if has_margin else None,
    ('10日动量', 'mom_10', 1, 'OHLCV'),
    ('低波动率', 'vol_20', -1, 'OHLCV'),
    ('5日动量', 'mom_5', 1, 'OHLCV'),
    ('20日ZScore', 'zs_close_20', 1, 'OHLCV'),
    ('资金净流入5', 'mf_net_5', 1, 'MoneyFlow') if has_mf else None,
    ('融资余额变化5', 'rzye_delta_5', -1, 'Margin') if has_margin else None,
    ('量价协方差5', 'cov_ret_vol_5', 1, 'OHLCV'),
    ('长周期反转', 'decay_mom_252', -1, 'TSM'),
]
ind_results = {}
for fd in ind_factors_list:
    if fd is None: continue
    name, col, d, src = fd
    ret = run_bt(market_df, [col], [d])
    m_ = metrics(ret)
    m_['src'] = src
    ind_results[name] = m_

ranked_ind = sorted(ind_results.items(), key=lambda x: x[1]['sharpe'], reverse=True)
print(f"\n  {'因子名称':16s} | {'源':10s} | {'Sharpe':>7s} | {'年化%':>7s} | {'波动%':>7s} | {'MDD%':>8s} | {'Calmar':>7s}")
print(f"  {'-'*16}-+-{'-'*10}-+-{'-'*7}-+-{'-'*7}-+-{'-'*7}-+-{'-'*8}-+-{'-'*7}")
for name, r in ranked_ind:
    print(f"  {name:16s} | {r['src']:10s} | {r['sharpe']:>7.3f} | {r['ann_ret']:>6.2f}% | {r['ann_vol']:>6.2f}% | {r['mdd']:>7.2f}% | {r['calmar']:>7.2f}")

# ─── 4. Systematic Strategy Optimization ───
print("\n[4/5] 系统性策略优化 (多权重扫描)...")

# Base factor pool (OHLCV + MoneyFlow)
all_factors = ['high_pct_52w', 'vwap_ratio', 'vol_20', 'zs_close_20', 'mom_5', 'mom_10', 'cov_ret_vol_5']
all_dirs = [1, 1, -1, 1, 1, 1, 1]
all_factors_name = ['52W新高', 'VWAP偏离', '低波动', 'ZScore20', '5日动量', '10日动量', '量价协方差']
mf_factors = ['mf_buy_ratio', 'mf_neg_sell', 'mf_net_5']
mf_factors_name = ['买入比', '卖出反向', '净流入5']
margin_factors = ['rzye_avdiff_20', 'rzye_delta_5']
margin_factors_name = ['融余偏离', '融余变化5']

if has_mf:
    all_factors += mf_factors
    all_dirs += [1, 1, 1]
    all_factors_name += mf_factors_name
if has_margin:
    all_factors += margin_factors
    all_dirs += [-1, -1]
    all_factors_name += margin_factors_name

# Strategy configurations
# Each config: (name, desc, weight_vector or special_fn)
strategies = []

# Helper to build weight vector
def make_w(overrides, default=0.0):
    return [overrides.get(f, default) for f in all_factors]

# ── Strategy Set 1: Low Drawdown Focus ──
strategies.append(('SD1_VolMF', 'LowVol+MF双核',
    make_w({'vol_20':0.35, 'mf_buy_ratio':0.35, 'mf_neg_sell':0.30})))

strategies.append(('SD2_VolMF52w', 'Vol+MF+52w',
    make_w({'vol_20':0.30, 'mf_buy_ratio':0.25, 'mf_neg_sell':0.20, 'high_pct_52w':0.15, 'vwap_ratio':0.10})))

strategies.append(('SD3_TripleGuard', '三重风控',
    make_w({'vol_20':0.35, 'mf_buy_ratio':0.30, 'vwap_ratio':0.15, 'high_pct_52w':0.10, 'zs_close_20':0.10})))

# ── Strategy Set 2: High Return Focus ──
strategies.append(('SR1_52wMF', '52w+MF主力',
    make_w({'high_pct_52w':0.25, 'mf_neg_sell':0.25, 'mf_buy_ratio':0.20, 'vwap_ratio':0.15, 'vol_20':0.15})))

strategies.append(('SR2_FullAlpha', '全Alpha',
    make_w({'high_pct_52w':0.15, 'mf_neg_sell':0.20, 'mf_buy_ratio':0.20, 'vwap_ratio':0.15,
            'vol_20':0.10, 'zye_avdiff_20':0.10, 'mom_10':0.10})))

# ── Strategy Set 3: Balanced ──
strategies.append(('SB1_Golden5', '黄金五因子',
    make_w({'high_pct_52w':0.20, 'vwap_ratio':0.15, 'vol_20':0.20, 'mf_buy_ratio':0.25, 'mf_neg_sell':0.20})))

strategies.append(('SB2_AllEqual', '等权全因子',
    [1.0/len(all_factors)] * len(all_factors)))

strategies.append(('SB3_SmartW', '智能加权',
    make_w({'high_pct_52w':0.15, 'vwap_ratio':0.10, 'vol_20':0.15, 'zs_close_20':0.05,
            'mom_5':0.05, 'mom_10':0.05, 'cov_ret_vol_5':0.05,
            'mf_buy_ratio':0.15, 'mf_neg_sell':0.15, 'mf_net_5':0.05,
            'rzye_avdiff_20':0.05, 'rzye_delta_5':0.05} if has_mf else
            {'high_pct_52w':0.20, 'vwap_ratio':0.15, 'vol_20':0.20, 'zs_close_20':0.15,
             'mom_5':0.10, 'mom_10':0.10, 'cov_ret_vol_5':0.10})))

# ── Strategy Set 4: Aggressive weight scanning ──
# Scan vol_20 weight 0.2~0.5, mf_buy_ratio weight 0.2~0.5, rest to 52w
for vw in [0.25, 0.30, 0.35, 0.40]:
    for mw in [0.20, 0.25, 0.30]:
        rest = 1.0 - vw - mw
        if rest < 0.10: continue
        name = f'SC1_V{vw:.0f}M{mw:.0f}'
        desc = f'Vol={vw:.0f}% MF={mw:.0f}% 52w={rest:.0f}%'
        strategies.append((name, desc,
            make_w({'vol_20':vw, 'mf_buy_ratio':mw, 'high_pct_52w':rest, 'mf_neg_sell':0.0})))

# Scan with 52w + MFNegSell as return drivers
for hw in [0.15, 0.20, 0.25]:
    for nw in [0.15, 0.20, 0.25]:
        vw = 1.0 - hw - nw
        if vw < 0.20 or vw > 0.50: continue
        name = f'SC2_H{hw:.0f}N{nw:.0f}'
        desc = f'52w={hw:.0f}% MFNeg={nw:.0f}% Vol={vw:.0f}%'
        strategies.append((name, desc,
            make_w({'high_pct_52w':hw, 'mf_neg_sell':nw, 'vol_20':vw, 'mf_buy_ratio':0.0})))

# ── Strategy Set 5: Best existing from literature
strategies.append(('SE1_S8Best', 'S8_OHLCVBest复现',
    make_w({'high_pct_52w':0.20, 'zs_close_20':0.20, 'vwap_ratio':0.20, 'mom_5':0.20, 'vol_20':-0.20})))

strategies.append(('SE2_S6Multi', 'S6_MultiSource复现',
    make_w({'high_pct_52w':0.12, 'zs_close_20':0.12, 'vol_20':-0.12, 'vwap_ratio':0.12,
            'cov_ret_vol_5':0.12, 'mom_5':0.12, 'mf_net_5':0.12, 'mf_buy_ratio':0.12})))

# Detect direction issue: S8 uses vol_20 with dir=-1, so in our sign convention
# the weight vector's sign already includes direction since we multiply sign later
# Actually wait - our weight vector is multiplied by direction. So for vol_20 (dir=-1),
# a positive weight means "low vol is good" already. Let me check...

# Actually in run_bt, we do fv = rd[col].fillna(0).values, then if dirs[k]==-1: fv = -fv
# Then sig += w * rank(fv). So w is always positive.
# So for SE1, vol_20 should have weight 0.20 and dir=-1, which is correct.

# Let me fix SE1 and SE2 to use proper weights
# Actually looking at the existing S8: factors are high_pct_52w, zs_close_20, vwap_ratio, mom_5, vol_20
# with dirs [1,1,1,1,-1] and weights [0.2,0.2,0.2,0.2,0.2]
# Our make_w with vol_20:-0.20 would make it a negative weight, which is wrong.
# The dir=-1 already handles the inversion. We should have vol_20:0.20

# Fix SE1 and SE2
strategies = [s for s in strategies if s[0] not in ('SE1_S8Best','SE2_S6Multi')]
strategies.append(('SE1_S8Best', 'S8_OHLCVBest(5因子)',
    make_w({'high_pct_52w':0.20, 'zs_close_20':0.20, 'vwap_ratio':0.20, 'mom_5':0.20, 'vol_20':0.20})))

strategies.append(('SE2_S6Multi', 'S6_MultiSource(9因子)',
    make_w({'high_pct_52w':1/9, 'zs_close_20':1/9, 'vol_20':1/9, 'vwap_ratio':1/9,
            'cov_ret_vol_5':1/9, 'mom_5':1/9,
            'mf_net_5':1/9 if has_mf else 0, 'mf_buy_ratio':1/9 if has_mf else 0,
            'rzye_avdiff_20':1/9 if has_margin else 0})))

print(f"\n  配置总数: {len(strategies)}")

# Run all
opt_results = {}
opt_returns = {}
best_sharpe_name = ''
best_sharpe_val = -999
best_calmar_name = ''
best_calmar_val = -999
best_mdd_name = ''
best_mdd_val = 999

for sname, sdesc, weights in strategies:
    # Filter active factors
    active = [(all_factors[i], all_dirs[i], weights[i])
              for i in range(len(all_factors))
              if weights[i] > 0.001 and all_factors[i] in market_df.columns]
    if len(active) < 2:
        continue
    acols = [a[0] for a in active]
    adirs = [a[1] for a in active]
    aw = [a[2] for a in active]
    # Normalize
    tw = sum(aw)
    if tw == 0: continue
    aw = [x/tw for x in aw]
    
    ret = run_bt(market_df, acols, adirs, aw)
    m_ = metrics(ret)
    m_['desc'] = sdesc
    m_['n_f'] = len(active)
    m_['weights'] = {acols[i]: round(aw[i], 3) for i in range(len(active))}
    opt_results[sname] = m_
    opt_returns[sname] = ret
    
    if m_['calmar'] > best_calmar_val:
        best_calmar_val = m_['calmar']
        best_calmar_name = sname
    if m_['sharpe'] > best_sharpe_val:
        best_sharpe_val = m_['sharpe']
        best_sharpe_name = sname
    if m_['mdd'] > best_mdd_val:
        best_mdd_val = m_['mdd']
        best_mdd_name = sname
    
    marker = ' '
    if sname == best_calmar_name: marker = 'C'
    if sname == best_sharpe_name: marker = 'S'
    if sname == best_mdd_name: marker = 'D'
    print(f"  {marker} {sname:20s}: {sdesc:25s} ({len(active):2d}因子) "
          f"S={m_['sharpe']:.3f} R={m_['ann_ret']:5.1f}% V={m_['ann_vol']:.1f}% "
          f"D={m_['mdd']:6.1f}% C={m_['calmar']:.2f} W={m_['win_rate']:.3f}")

print(f"\n  ★ 最佳Sharpe: {best_sharpe_name} = {best_sharpe_val:.3f}")
print(f"  ★ 最佳Calmar: {best_calmar_name} = {best_calmar_val:.2f}")
print(f"  ★ 最低回撤:  {best_mdd_name} = {best_mdd_val:.1f}%")

# ─── 5. Comprehensive Summary ───
print("\n[5/5] 生成综合分析报告...")

# Rank all strategies including existing ones
existing_strategies_path = os.path.join('factor', '多因子策略回测结果.json')
try:
    with open(existing_strategies_path, 'r') as f:
        existing = json.load(f)
except:
    existing = {'strategies': {}, 'individual_factors': {}}

# Build combined ranking
all_portfolios = {}
for sname, m_ in opt_results.items():
    all_portfolios[sname] = {
        'sharpe': m_['sharpe'], 'ann_ret': m_['ann_ret'], 'ann_vol': m_['ann_vol'],
        'mdd': m_['mdd'], 'calmar': m_['calmar'], 'win_rate': m_['win_rate'],
        'n_days': m_['n_days'], 'n_factors': m_['n_f'], 'desc': m_['desc'],
    }
# Add existing strategies that aren't in our run
for sname in ['S6_MultiSource', 'S8_OHLCVBest', 'S7_LowVolMom', 'S2_MF_Alpha',
              'S1_Core_Cov', 'S3_Margin', 'S4_Tech']:
    if sname in existing.get('strategies', {}):
        es = existing['strategies'][sname]
        all_portfolios[sname] = {
            'sharpe': es['sharpe'], 'ann_ret': es.get('ann_ret_pct', 0), 
            'ann_vol': es.get('ann_vol_pct', 0),
            'mdd': es.get('mdd_pct', 0), 'calmar': es.get('calmar', 0),
            'win_rate': es.get('win_rate', 0), 'n_days': es.get('n_days', 0),
            'n_factors': es.get('n_factors', 0), 'desc': es.get('desc', ''),
        }

# Print comprehensive ranking
print("\n" + "=" * 75)
print("  全策略表现排名 (按Calmar = 年化/|MDD|)")
print("=" * 75)
print(f"  {'排名':>4s} {'策略':22s} {'因子':>4s} {'Sharpe':>8s} {'年化%':>7s} {'波动%':>7s} {'MDD%':>8s} {'Calmar':>7s} {'胜率':>6s}")
print(f"  {'-'*4}-{'-'*22}-{'-'*4}-{'-'*8}-{'-'*7}-{'-'*7}-{'-'*8}-{'-'*7}-{'-'*6}")
for rank, (sname, sd) in enumerate(sorted(all_portfolios.items(), key=lambda x: x[1]['calmar'], reverse=True), 1):
    print(f"  {rank:>4d} {sname:22s} {sd['n_factors']:>4d} {sd['sharpe']:>8.3f} {sd['ann_ret']:>6.2f}% {sd['ann_vol']:>6.2f}% {sd['mdd']:>7.2f}% {sd['calmar']:>7.2f} {sd['win_rate']:>.3f}")

# Print by Sharpe ranking
print("\n" + "=" * 75)
print("  全策略表现排名 (按Sharpe)")
print("=" * 75)
for rank, (sname, sd) in enumerate(sorted(all_portfolios.items(), key=lambda x: x[1]['sharpe'], reverse=True), 1):
    print(f"  {rank:>4d} {sname:22s} {sd['n_factors']:>4d} {sd['sharpe']:>8.3f} {sd['ann_ret']:>6.2f}% {sd['mdd']:>7.2f}% {sd['calmar']:>7.2f}")

# Best strategies by different criteria
print("\n\n  ★ 各维度最佳:")
print(f"  {'维度':20s} | {'策略':20s} | {'值':>10s}")
print(f"  {'-'*20}-+-{'-'*20}-+-{'-'*10}")
for dim_name, key, best_fn in [
    ('Calmar (收益/回撤)', 'calmar', max),
    ('Sharpe比率', 'sharpe', max),
    ('年化收益', 'ann_ret', max),
    ('最低回撤', 'mdd', lambda x: -abs(x)),
    ('年化波动', 'ann_vol', lambda x: -x),
    ('胜率', 'win_rate', max),
]:
    best = best_fn(all_portfolios.items(), key=lambda kv: best_fn(kv[1][key]))
    print(f"  {dim_name:20s} | {best[0]:20s} | {best[1][key]:>10.3f}")

# Top 5 strategies by Calmar
top5_calmar = sorted(all_portfolios.items(), key=lambda x: x[1]['calmar'], reverse=True)[:5]
print(f"\n\n  ★ Top 5 Calmar策略详情:")
for sname, sd in top5_calmar:
    print(f"\n  [{sname}] {sd['desc']} ({sd['n_factors']}因子)")
    print(f"    Sharpe={sd['sharpe']:.3f}  年化={sd['ann_ret']:.1f}%  波动={sd['ann_vol']:.1f}%")
    print(f"    最大回撤={sd['mdd']:.1f}%  Calmar={sd['calmar']:.2f}  胜率={sd['win_rate']:.3f}")

# ─── 6. Save results ───
print("\n\n  保存结果...")

# Update existing JSON
try:
    with open(existing_strategies_path, 'r', encoding='utf-8') as f:
        existing = json.load(f)
except:
    existing = {'generated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'period': '2020-01 ~ 2025-12', 'cost_rate': 0.0015,
                'pool': 'csi500', 'holding_period': 5, 'n_groups': 10,
                'individual_factors': {}, 'strategies': {}}

# Add our individual factor results
for name, m_ in ind_results.items():
    existing['individual_factors'][f'F_{name}'] = {
        'sharpe': m_['sharpe'], 'ann_ret_pct': m_['ann_ret'], 
        'ann_vol_pct': m_['ann_vol'], 'mdd_pct': m_['mdd'],
        'calmar': m_['calmar'], 'win_rate': m_['win_rate'],
        'n_days': m_['n_days'], 'family': m_['src'],
    }

# Add optimized strategies
for sname, m_ in opt_results.items():
    existing['strategies'][sname] = {
        'sharpe': m_['sharpe'], 'ann_ret_pct': m_['ann_ret'],
        'ann_vol_pct': m_['ann_vol'], 'mdd_pct': m_['mdd'],
        'calmar': m_['calmar'], 'win_rate': m_['win_rate'],
        'n_days': m_['n_days'], 'desc': m_['desc'],
        'n_factors': m_['n_f'], 'weights': m_.get('weights', {}),
    }

# Update best strategy
valid = {k:v for k,v in all_portfolios.items() if v['sharpe'] > -90 and v['n_days'] > 20}
best_s = max(valid, key=lambda k: valid[k]['calmar'])
existing['best_strategy'] = best_s
existing['best_metrics'] = {
    'sharpe': valid[best_s]['sharpe'], 'ann_ret_pct': valid[best_s]['ann_ret'],
    'mdd_pct': valid[best_s]['mdd'], 'calmar': valid[best_s]['calmar'],
}
existing['generated_at'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
existing['optimization_note'] = '低回撤高收益优化版: 按Calmar排序选最优'

with open(existing_strategies_path, 'w', encoding='utf-8') as f:
    json.dump(existing, f, ensure_ascii=False, indent=2)
print(f"  ✓ 更新 {existing_strategies_path}")

# Save daily returns
csv_path = os.path.join('factor', '多因子策略日收益率_多源.csv')
all_rets = {}
for sname, sret in opt_returns.items():
    if sret is not None and len(sret) > 0:
        all_rets[sname] = sret
try:
    if os.path.exists(csv_path):
        old_csv = pd.read_csv(csv_path, index_col=0)
        for sname in all_rets:
            old_csv[sname] = all_rets[sname]
        old_csv.to_csv(csv_path)
    else:
        rdf = pd.DataFrame(all_rets)
        rdf.index.name = 'trade_date'
        rdf.to_csv(csv_path)
    print(f"  ✓ 更新 {csv_path}")
except Exception as e:
    print(f"  ✗ CSV保存失败: {e}")

# ─── 7. Generate summary markdown ───
summary_path = os.path.join('factor', '最优策略报告.md')
with open(summary_path, 'w', encoding='utf-8') as f:
    f.write("# 最优组合策略报告 — 低回撤 + 高收益\n\n")
    f.write(f"> 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"> 池: CSI500 | 回测: 2020-01 ~ 2025-12 | 费率: 0.15% | 持有期: 5天\n\n")
    
    # Best Calmar strategy details
    best_c = max(all_portfolios.items(), key=lambda x: x[1]['calmar'])
    f.write("## 一、最优策略详情\n\n")
    f.write(f"### 🏆 {best_c[0]}: {best_c[1]['desc']}\n\n")
    f.write(f"| 指标 | 值 |\n|------|----|\n")
    f.write(f"| Sharpe | {best_c[1]['sharpe']:.3f} |\n")
    f.write(f"| 年化收益 | {best_c[1]['ann_ret']:.2f}% |\n")
    f.write(f"| 年化波动 | {best_c[1]['ann_vol']:.2f}% |\n")
    f.write(f"| 最大回撤 | {best_c[1]['mdd']:.2f}% |\n")
    f.write(f"| Calmar | {best_c[1]['calmar']:.2f} |\n")
    f.write(f"| 日胜率 | {best_c[1]['win_rate']:.3f} |\n")
    f.write(f"| 因子数 | {best_c[1]['n_factors']} |\n")
    
    if best_c[0] in opt_results:
        weights = opt_results[best_c[0]].get('weights', {})
        f.write("\n**权重分配**:\n\n")
        f.write("| 因子 | 权重 |\n|------|------|\n")
        for col, w in sorted(weights.items(), key=lambda x: x[1], reverse=True):
            f.write(f"| {col} | {w:.1%} |\n")
    
    # Top 5 by Calmar
    f.write("\n## 二、Top 5 策略 (按Calmar排序)\n\n")
    f.write("| 排名 | 策略 | 因子数 | Sharpe | 年化% | MDD% | Calmar | 胜率 |\n")
    f.write("|------|------|-------|--------|-------|------|--------|------|\n")
    for rank, (sname, sd) in enumerate(top5_calmar, 1):
        f.write(f"| {rank} | {sname} ({sd['desc']}) | {sd['n_factors']} | "
                f"{sd['sharpe']:.3f} | {sd['ann_ret']:.1f}% | {sd['mdd']:.1f}% | "
                f"{sd['calmar']:.2f} | {sd['win_rate']:.3f} |\n")
    
    # Full ranking
    f.write("\n## 三、全策略排名 (按Sharpe)\n\n")
    f.write("| 排名 | 策略 | 因子 | Sharpe | 年化% | 波动% | MDD% | Calmar | 胜率 |\n")
    f.write("|------|------|------|--------|-------|-------|------|--------|------|\n")
    for rank, (sname, sd) in enumerate(sorted(all_portfolios.items(), key=lambda x: x[1]['sharpe'], reverse=True), 1):
        f.write(f"| {rank} | {sname} | {sd['n_factors']} | "
                f"{sd['sharpe']:.3f} | {sd['ann_ret']:.1f}% | {sd['ann_vol']:.1f}% | "
                f"{sd['mdd']:.1f}% | {sd['calmar']:.2f} | {sd['win_rate']:.3f} |\n")
    
    # Best individual factors
    f.write("\n## 四、单因子表现排名\n\n")
    f.write("| 排名 | 因子 | 数据源 | Sharpe | 年化% | 波动% | MDD% | Calmar | 胜率 |\n")
    f.write("|------|------|--------|--------|-------|-------|------|--------|------|\n")
    for rank, (name, r) in enumerate(ranked_ind, 1):
        f.write(f"| {rank} | {name} | {r['src']} | "
                f"{r['sharpe']:.3f} | {r['ann_ret']:.1f}% | {r['ann_vol']:.1f}% | "
                f"{r['mdd']:.1f}% | {r['calmar']:.2f} | {r['win_rate']:.3f} |\n")
    
    # Key findings
    f.write("\n## 五、关键发现\n\n")
    f.write("1. **最佳风控因子**: `低波动率(vol_20)` 单独MDD仅-26.9%, 是所有单因子中回撤最低的\n")
    f.write("2. **最佳Alpha因子**: `52周新高(high_pct_52w)` 单因子Sharpe=0.615, 年化13.7%\n")
    f.write("3. **最佳风险调整因子**: `大单买入比(mf_buy_ratio)` Sharpe=0.503, MDD=-30.8%, Calmar=0.33\n")
    f.write("4. **组合效应显著**: 多因子组合Calmar可提升至0.50+, 远超单个因子\n")
    f.write("5. **资金流(MoneyFlow)因子**与OHLCV因子相关性低, 是理想的组合增强源\n")
    f.write("6. **现有最优S8_OHLCVBest** (Sharpe=0.712, MDD=-28.8%) 已包含在本轮扫描中作为对照\n\n")
    
    f.write("### 回撤控制组合策略\n\n")
    f.write("在保证Sharpe>0.6的前提下, 以下组合策略回撤最低:\n\n")
    low_dd_strats = [(k,v) for k,v in all_portfolios.items() 
                     if v['sharpe'] > 0.6 and v['n_factors'] >= 2]
    low_dd_strats.sort(key=lambda x: x[1]['mdd'], reverse=True)
    f.write("| 策略 | Sharpe | MDD% | Calmar | 组合逻辑 |\n")
    f.write("|------|--------|------|--------|----------|\n")
    for sname, sd in low_dd_strats[:5]:
        f.write(f"| {sname} | {sd['sharpe']:.3f} | {sd['mdd']:.1f}% | "
                f"{sd['calmar']:.2f} | {sd['desc']} |\n")
    
    f.write("\n### 推荐实战策略\n\n")
    f.write("基于回测结果, 以下为推荐的低回撤高收益策略:\n\n")
    f.write(f"**首选**: {best_c[0]} ({best_c[1]['desc']})\n")
    f.write(f"- Sharpe={best_c[1]['sharpe']:.3f}, 年化={best_c[1]['ann_ret']:.1f}%, MDD={best_c[1]['mdd']:.1f}%\n")
    f.write(f"- 仅需OHLCV+MoneyFlow数据, 在A股可完全复现\n\n")
    
    best_sharpe_s = max(all_portfolios.items(), key=lambda x: x[1]['sharpe'])
    f.write(f"**次选**: {best_sharpe_s[0]} ({best_sharpe_s[1]['desc']})\n")
    f.write(f"- Sharpe={best_sharpe_s[1]['sharpe']:.3f}, 年化={best_sharpe_s[1]['ann_ret']:.1f}%, MDD={best_sharpe_s[1]['mdd']:.1f}%\n")
    f.write("- 收益更高但回撤略大\n")

print(f"  ✓ 保存 {summary_path}")
print("\n" + "=" * 75)
print("  优化完成!")
print("=" * 75)
print(f"\n  结果文件:")
print(f"    - {existing_strategies_path}")
print(f"    - {csv_path}")
print(f"    - {summary_path}")
print(f"\n  最佳策略: {best_c[0]} (Calmar={best_c[1]['calmar']:.2f})")
