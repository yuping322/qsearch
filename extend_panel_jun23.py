#!/usr/bin/env python3
"""Extend daily_factors_v9_csi500.parquet to include June 23 pure factors."""
import pandas as pd, numpy as np, os, time, warnings
from scipy.stats import rankdata
warnings.filterwarnings('ignore')
os.chdir('/Users/yuping/Downloads/git/qsearch')
t0 = time.time()

print('[1] Loading existing daily_factors...')
df = pd.read_parquet('output/daily_factors_v9_csi500.parquet')
df['trade_date'] = pd.to_datetime(df['trade_date'])

if not df[df['trade_date']=='2026-06-23'].empty:
    print('June 23 data already exists in daily_factors')
    exit(0)

codes = sorted(df['stock_code'].unique())
new_date = pd.Timestamp('2026-06-23')
print(f'[2] Computing 8 pure factors for {new_date.date()} ({len(codes)} stocks)...')

raw_data = []
for i, code in enumerate(codes):
    fp = 'data/stocks/' + code.replace('.','_') + '.parquet'
    try:
        s = pd.read_parquet(fp)
        s['trade_date'] = pd.to_datetime(s['trade_date'])
        if s[s['trade_date']=='2026-06-23'].empty:
            continue
        s = s.sort_values('trade_date')
        s['pct'] = s['pct_change'].fillna(0)
        s['mom20'] = s['pct'].rolling(20).sum()
        s['vol20'] = s['pct'].rolling(20).std()
        s['ma20'] = s['close'].rolling(20).mean()
        s['closema20'] = s['close'] / s['ma20']
        s['ma_vol20'] = s['volume'].rolling(20).mean()
        s['turnover'] = s['volume'] / s['ma_vol20'].replace(0, np.nan)
        s['stre1'] = -s['pct'].shift(1)
        s['stre5'] = -s['pct'].rolling(5).sum().shift(1)
        s['ret'] = s['pct_change']
        s['price_chg'] = s['close'].pct_change()
        # Rolling 20d price-return correlation
        def pvcorr(x):
            if len(x) < 20: return np.nan
            pc = x['price_chg']
            r = x['ret']
            return pc.corr(r) if pc.std()>0 and r.std()>0 else np.nan
        s['vpretcorr20'] = s.rolling(20).apply(lambda x: pvcorr(x) if len(x)==20 else np.nan)
        
        d = s[s['trade_date']==new_date]
        if len(d) == 0: continue
        r = d.iloc[0]
        raw_data.append({
            'stock_code': code, 'trade_date': new_date,
            'amount': r['amount'],
            'lowvol20_raw': -r['vol20'] if r['vol20'] > 0 else np.nan,
            'mom20_raw': r['mom20'],
            'stre1_raw': r['stre1'],
            'stre5_raw': r['stre5'],
            'turnover_raw': r['turnover'],
            'vpretcorr20_raw': r.get('vpretcorr20', np.nan),
            'closema20_raw': r['closema20'],
        })
    except: pass
    
    if (i+1) % 100 == 0:
        elapsed = time.time() - t0
        print('  Progress: {}/{} ({:.0f}s)'.format(i+1, len(codes), elapsed))

print('  Got data for {} stocks'.format(len(raw_data)))

if len(raw_data) < 50:
    print('ERROR: Too few stocks, aborting')
    exit(1)

fdf = pd.DataFrame(raw_data)

def rank_pct(s):
    valid = s.notna()
    result = np.full(len(s), np.nan)
    result[valid] = rankdata(s[valid].values) / (valid.sum() + 1)
    return result

factor_map = {
    'amount': 'v9_pure_amount', 'lowvol20_raw': 'v9_pure_lowvol20',
    'mom20_raw': 'v9_pure_mom20', 'stre1_raw': 'v9_pure_strev1',
    'stre5_raw': 'v9_pure_strev5', 'turnover_raw': 'v9_pure_turnover',
    'vpretcorr20_raw': 'v9_pure_vpretcorr20', 'closema20_raw': 'v9_pure_closema20'
}
pure_cols = list(factor_map.values())

for col, fname in factor_map.items():
    fdf[fname] = rank_pct(fdf[col])

# Build ensemble v9_ens_top3 (signed IC weighted)
ic_amount, ic_lowvol, ic_mom20 = -0.0455, 0.0402, -0.0184

def zscore(series):
    return (series - series.mean()) / (series.std() + 1e-10)

combo = pd.Series(0.0, index=fdf.index)
for fn, w in [('v9_pure_amount', ic_amount), ('v9_pure_lowvol20', ic_lowvol), ('v9_pure_mom20', ic_mom20)]:
    if fn in fdf.columns:
        combo += zscore(fdf[fn]) * w
total_abs = abs(ic_amount) + abs(ic_lowvol) + abs(ic_mom20)
fdf['v9_ens_top3'] = combo / total_abs

# Prepare new rows matching existing schema
keep_cols = ['stock_code', 'trade_date'] + pure_cols + ['v9_ens_top3']
new_rows = fdf[keep_cols].copy()
for c in df.columns:
    if c not in new_rows.columns:
        new_rows[c] = np.nan

# Reorder columns to match existing df
new_rows = new_rows[df.columns]

# Append
df_updated = pd.concat([df, new_rows], ignore_index=True)
df_updated = df_updated.sort_values(['stock_code','trade_date']).reset_index(drop=True)

print('[3] Saving updated daily_factors...')
print('  Rows: {:,} (added {})'.format(len(df_updated), len(new_rows)))
print('  Date range: {} ~ {}'.format(df_updated['trade_date'].min().strftime('%Y-%m-%d'),
                                      df_updated['trade_date'].max().strftime('%Y-%m-%d')))
print('  Stocks: {:,}'.format(df_updated['stock_code'].nunique()))

df_updated.to_parquet('output/daily_factors_v9_csi500.parquet', index=False)

print('[4] June 23 pure factor stats:')
for c in pure_cols:
    if c in new_rows.columns:
        v = new_rows[c].dropna()
        print('  {:30s}: n={:3d}, mean={:.4f}, std={:.4f}'.format(c, len(v), v.mean(), v.std()))

print('\nDone in {:.1f}s'.format(time.time() - t0))
