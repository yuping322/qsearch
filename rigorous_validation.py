#!/usr/bin/env python3
"""Rigorous factor strategy validation - CSI500 2021-2026"""
import pandas as pd, numpy as np, warnings, time, json
from pathlib import Path
warnings.filterwarnings('ignore')
np.seterr(all='ignore')

ROOT = Path(__file__).resolve().parent
START, END = '2021-01-01', '2026-06-22'
COST_BPS = 0.0015
t0 = time.time()

print("="*70)
print("  Factor Strategy Rigorous Validation")
print(f"  CSI500 | {START} ~ {END}")
print("="*70)

# ===== 1. LOAD RAW DATA =====
print("\n[1] Loading raw stock data...")
univ = sorted(l.strip() for l in open(ROOT/'data'/'universe'/'csi500_2026-06.txt') if l.strip())
parts = []
n = 0
for code in univ:
    fp = ROOT/'data'/'stocks'/f"{code.replace('.','_')}.parquet"
    if not fp.exists(): continue
    try:
        d = pd.read_parquet(fp, columns=['trade_date','stock_code','close','high','low','volume','pct_change'])
        d['trade_date'] = pd.to_datetime(d['trade_date'])
        d = d[(d['trade_date']>=START)&(d['trade_date']<=END)].copy()
        if len(d):
            d = d.sort_values('trade_date').reset_index(drop=True)
            parts.append(d); n += 1
    except: pass

px = pd.concat(parts, ignore_index=True).sort_values(['stock_code','trade_date']).reset_index(drop=True)
print(f"  {n} stocks, {len(px):,} rows, {px['trade_date'].nunique()} days [{time.time()-t0:.1f}s]")

# ===== 2. COMPUTE FORWARD RETURNS + FACTORS =====
print("\n[2] Computing factors...")
g = px.groupby('stock_code')

# Forward returns (properly sorted)
for h in [5, 10, 20]:
    fwd = g['close'].transform(lambda x: x.shift(-h) / x - 1)
    # Winsorize at 99.5% to remove extreme outliers
    lo, hi = fwd.quantile(0.005), fwd.quantile(0.995)
    px[f'fwd_{h}d'] = fwd.clip(lo, hi)

# Factors
px['ret'] = px['pct_change'].fillna(0)
px['st_rev1'] = -px['ret']
px['mom_5'] = g['ret'].transform(lambda x: x.rolling(5).sum())
px['st_rev5'] = -px['mom_5']
px['mom_20'] = g['ret'].transform(lambda x: x.rolling(20).sum())
px['low_vol_20'] = -g['ret'].transform(lambda x: x.rolling(20,10).std())
px['anti_beta'] = -g['ret'].transform(lambda x: x.rolling(60,30).std())
px['h52w'] = px['close'] / g['close'].transform(lambda x: x.rolling(252,60).max()).clip(0.01)
px['vol_ratio'] = g['volume'].transform(lambda x: x.rolling(5).mean()) / g['volume'].transform(lambda x: x.rolling(60).mean()).clip(1)
px['close_ma20'] = px['close'] / g['close'].transform(lambda x: x.rolling(20,10).mean()).clip(0.01)
# Price-volume correlation
def roll_corr(a, b, w):
    return a.rolling(w).corr(b)
px['ret_vol_corr'] = g.apply(lambda g: roll_corr(g['ret'], g['volume'], 5)).values

for c in ['ret','mom_5']:
    if c in px.columns: px.drop(columns=[c], inplace=True)

factors = ['st_rev1','st_rev5','mom_20','low_vol_20','anti_beta','h52w','vol_ratio','close_ma20','ret_vol_corr']
f_labels = {'st_rev1':'短期反转1d','st_rev5':'短期反转5d','mom_20':'动量20d','low_vol_20':'低波动20d',
            'anti_beta':'AntiBeta','h52w':'52周新高','vol_ratio':'成交量比','close_ma20':'收盘/MA20',
            'ret_vol_corr':'价量相关'}

print(f"  {len(factors)} factors, {len(px):,} rows [{time.time()-t0:.1f}s]")

# Verify fwd returns look sane
print(f"  fwd_5d: mean={px['fwd_5d'].mean():.4f}, std={px['fwd_5d'].std():.4f}, "
      f"p01={px['fwd_5d'].quantile(.01):.4f}, p99={px['fwd_5d'].quantile(.99):.4f}")

# ===== 3. BACKTEST =====
print("\n[3] Running backtests (top-50, rebal 5d, 0.15% cost)...")

def backtest(df, signal, hold=5, top_n=50, cost=COST_BPS):
    dates = sorted(df['trade_date'].unique())
    rebal = dates[::5]
    rets, tos = [], []
    prev = set()
    fwd = f'fwd_{hold}d'
    for rd in rebal:
        day = df[df['trade_date']==rd].dropna(subset=[signal, fwd]).copy()
        if len(day) < 50: continue
        day['rk'] = day[signal].rank(ascending=False)
        picks = day.nsmallest(top_n, 'rk')
        r = picks[fwd].mean()
        # Transaction cost: full portfolio turnover
        cur = set(picks['stock_code'].values)
        if prev:
            new = len(cur - prev)
            tos.append(new / len(cur))
            r -= cost * 2 * new / len(cur)  # buy + sell for new positions
        else:
            tos.append(1.0)
        prev = cur.copy()
        rets.append(r)
    return pd.Series(rets), pd.Series(tos) if tos else pd.Series([0])

def stats(r, ppy=252//5):
    r = r.dropna()
    if len(r) < 5: return {'n':0}
    n = len(r)
    tr = float((1+r).prod() - 1)
    ar = float((1+tr)**(ppy/n) - 1)
    av = float(r.std() * np.sqrt(ppy))
    sp = ar/av if av>1e-10 else 0
    cum = (1+r).cumprod()
    mdd = float((cum/cum.expanding().max() - 1).min())
    return {'n':n, 'total_ret':round(tr*100,2), 'ann_ret':round(ar*100,2),
            'ann_vol':round(av*100,2), 'sharpe':round(sp,3), 'mdd':round(mdd*100,2),
            'win_rate':round(float((r>0).mean()),3), 'profit_factor':round(float(r[r>0].sum()/abs(r[r<0].sum())),2)
            if (r<0).sum()>0 else 'inf'}

results = {}
for f in factors:
    r, to = backtest(px, f)
    s = stats(r)
    s['avg_turnover'] = float(to.mean()) if len(to)>0 else 0
    s['factor'] = f_labels[f]
    results[f] = (s, r)
    print(f"  {f_labels[f]:<12} Ann={s['ann_ret']:>+7.2f}%  Sharpe={s['sharpe']:<8.3f}  "
          f"MDD={s['mdd']:>7.2f}%  Win={s['win_rate']:<6.1%}  Turn={s['avg_turnover']:.1%}")

# ===== 4. COMPOSITE STRATEGIES =====
print("\n[4] Testing composites...")
# Daily z-score for each factor
for f in factors:
    px[f'{f}_z'] = px.groupby('trade_date')[f].transform(lambda s: (s - s.mean())/(s.std(ddof=0)+1e-10))

# Rank factors by individual Sharpe
ranked = sorted(factors, key=lambda f: results[f][0]['sharpe'], reverse=True)
print(f"  Factor ranking: {[f_labels[f] for f in ranked]}")

composites = [
    ('best1', [ranked[0]], [1]),
    ('best2', ranked[:2], [1,1]),
    ('best3', ranked[:3], [1,1,1]),
    ('best4', ranked[:4], [1,1,1,1]),
    ('lowvol_strev5', ['low_vol_20','st_rev5'], [1,1]),
    ('lowvol_mom20', ['low_vol_20','mom_20'], [1,1]),
    ('strev5_mom20', ['st_rev5','mom_20'], [1,1]),
    ('mom20_lowvol20', ['mom_20','low_vol_20'], [1,1]),
]

for name, facs, wts in composites:
    sig = sum(w * px[f'{f}_z'] for w, f in zip(wts, facs))
    px[f'comp_{name}'] = sig
    r, to = backtest(px, f'comp_{name}')
    s = stats(r)
    s['avg_turnover'] = float(to.mean()) if len(to)>0 else 0
    results[f'comp_{name}'] = (s, r)
    label = '+'.join(f_labels.get(f,f) for f in facs)
    print(f"  {label:<30} Ann={s['ann_ret']:>+7.2f}%  Sharpe={s['sharpe']:<8.3f}  "
          f"MDD={s['mdd']:>7.2f}%  Win={s['win_rate']:<6.1%}  Turn={s['avg_turnover']:.1%}")

# ===== 5. YEAR-BY-YEAR =====
best_key = max(results, key=lambda k: results[k][0]['sharpe'])
best_stats, best_rets = results[best_key]
print(f"\n[5] Year-by-year: {best_stats.get('factor', best_key)} (Sharpe={best_stats['sharpe']})")

# Track which signal to use
best_signal = f'comp_{best_key.split("comp_")[1]}' if best_key.startswith('comp_') else best_key

for yr in [2021,2022,2023,2024,2025,2026]:
    mask = (px['trade_date'] >= f'{yr}-01-01') & (px['trade_date'] < f'{yr+1}-01-01')
    sub = px[mask].copy()
    if len(sub) < 100: continue
    r, to = backtest(sub, best_signal)
    s = stats(r)
    s['avg_turnover'] = float(to.mean()) if len(to)>0 else 0
    print(f"  {yr}: Ann={s['ann_ret']:>+7.2f}%  Sharpe={s['sharpe']:<8.3f}  "
          f"MDD={s['mdd']:>7.2f}%  Win={s['win_rate']:<6.1%}  n={s['n']}")

# ===== 6. BENCHMARK =====
bm = pd.read_parquet('data/benchmark/benchmark_zz500.parquet')
bm['trade_date'] = pd.to_datetime(bm['trade_date'])
bm = bm[(bm['trade_date']>=START)&(bm['trade_date']<=END)].sort_values('trade_date').reset_index(drop=True)
bm_cum = (1+bm['daily_return']).cumprod()
bm_ar = float(bm_cum.iloc[-1]**(252/len(bm))-1)
bm_av = float(bm['daily_return'].std()*np.sqrt(252))
bm_sp = bm_ar/bm_av if bm_av>1e-10 else 0
bm_mdd = float((bm_cum/bm_cum.expanding().max()-1).min())

print(f"\n[6] Benchmark ZZZ500:")
print(f"  Ann ret: {bm_ar*100:+.2f}%  Sharpe: {bm_sp:.3f}  MDD: {bm_mdd*100:.2f}%")

# ===== 7. SENSITIVITY =====
print(f"\n[7] Sensitivity ({best_stats.get('factor', best_key)})...")
for top_n in [10,20,30,50,100]:
    r, to = backtest(px, best_signal, top_n=top_n)
    s = stats(r)
    print(f"  Top-{top_n:<4} Ann={s['ann_ret']:>+7.2f}%  Sharpe={s['sharpe']:<8.3f}  MDD={s['mdd']:>7.2f}%")

for hold in [5,10,20]:
    r, to = backtest(px, best_signal, hold=hold)
    s = stats(r, ppy=252//hold)
    print(f"  Hold {hold:>2}d  Ann={s['ann_ret']:>+7.2f}%  Sharpe={s['sharpe']:<8.3f}  MDD={s['mdd']:>7.2f}%")

# ===== 8. PRODUCTION STRATEGY SPEC =====
print(f"\n[8] Production-ready strategy specification...")

# The best strategy is a z-score weighted composite 
best_factor_names = [f_labels.get(f,f) for f in ((ranked[:4] if 'best4' in best_key else ranked[:2]))]
best_weights = [1] * len(best_factor_names)

config = {
    'strategy_name': 'QSearch Factor Ensemble v1',
    'version': '1.0',
    'universe': 'CSI500 (top 500 A-shares by market cap)',
    'signal': f"Equal-weight z-score composite: {' + '.join(best_factor_names)}",
    'factors': {f: f_labels.get(f,f) for f in factors},
    'best_factors': ranked[:4],
    'weights': best_weights,
    'rebalance_frequency': 'Every 5 trading days (weekly)',
    'holding_period': '5 trading days',
    'portfolio_size': 'Top 50 stocks by composite z-score',
    'cost_per_trade': '0.15% per side (0.3% round trip)',
    'expected_annual_return_pct': best_stats['ann_ret'],
    'expected_sharpe': best_stats['sharpe'],
    'expected_max_dd_pct': best_stats['mdd'],
    'expected_win_rate': best_stats['win_rate'],
    'expected_annual_turnover': best_stats.get('avg_turnover',0),
    'benchmark_comparison': {
        'ann_return_pct': round(bm_ar*100,2),
        'sharpe': round(bm_sp,3),
        'mdd_pct': round(bm_mdd*100,2),
    },
    'yearly_performance': {},
    'generated': time.strftime('%Y-%m-%d %H:%M:%S'),
}

for yr in [2021,2022,2023,2024,2025,2026]:
    mask = (px['trade_date'] >= f'{yr}-01-01') & (px['trade_date'] < f'{yr+1}-01-01')
    sub = px[mask].copy()
    if len(sub) < 100: continue
    r, to = backtest(sub, best_signal)
    s = stats(r)
    config['yearly_performance'][str(yr)] = s

with open('output/best_strategy_config.json','w') as f:
    json.dump(config, f, indent=2, ensure_ascii=False)
print(f"  Saved: output/best_strategy_config.json")
print(f"  Best factors: {best_factor_names}")
print(f"  Expected Ann: {best_stats['ann_ret']:+.2f}%  Sharpe: {best_stats['sharpe']}  MDD: {best_stats['mdd']:.2f}%")

print(f"\n{'='*70}")
print(f"  Time: {time.time()-t0:.1f}s")
print(f"{'='*70}")
