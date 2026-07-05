#!/usr/bin/env python3
"""Composite 6-factor signal backtest on CSI500."""
import pandas as pd, numpy as np, warnings, os, glob, time
warnings.filterwarnings('ignore')
from pathlib import Path
import sys; sys.path.insert(0, str(Path(__file__).resolve().parent))
from qsearch.data.provider import DataProvider

DATA_DIR = Path("data/tushare")
POOL, START, END = 'csi500', '2021-01-01', '2026-06-20'
_CSI500_CODES = None

def load_parquet(pattern, cols, filter_date=True):
    global _CSI500_CODES
    if _CSI500_CODES is None:
        return pd.DataFrame()
    files_to_load = []
    for code in _CSI500_CODES:
        fname = code.replace('.', '_') + '.parquet'
        fdir = pattern.split('/*')[0]  # e.g. 'daily_basic'
        fpath = DATA_DIR / fdir / fname
        if fpath.exists():
            files_to_load.append(str(fpath))
    if not files_to_load:
        return pd.DataFrame()
    parts = []
    for f in sorted(files_to_load):
        try:
            pdf = pd.read_parquet(f)
            if len(pdf) == 0: continue
            if filter_date and 'trade_date' in pdf.columns:
                pdf['trade_date'] = pd.to_datetime(pdf['trade_date'])
                pdf = pdf[(pdf['trade_date']>=START) & (pdf['trade_date']<=END)]
            if len(pdf) > 0: parts.append(pdf)
        except: pass
    if not parts: return pd.DataFrame()
    merged = pd.concat(parts, ignore_index=True)
    have = [c for c in cols if c in merged.columns]
    return merged[have]

print("Loading data...")
dp = DataProvider(cache_dir=str(Path("data")))
df = dp.load_price_data(POOL, START, END)
_CSI500_CODES = df['stock_code'].unique().tolist()
print(f"  Base: {len(df):,} rows, {df['stock_code'].nunique()} stocks")

# daily_basic → pb
pb_df = load_parquet('daily_basic/*.parquet', ['stock_code','trade_date','pb'])
if len(pb_df): df = df.merge(pb_df, on=['stock_code','trade_date'], how='left')
print(f"  PB: {df['pb'].notna().sum()}/{len(df)} ({df['pb'].notna().mean()*100:.0f}%)")

# margin_detail → rzye
mg_df = load_parquet('margin_detail/*.parquet', ['stock_code','trade_date','rzye'])
if len(mg_df): df = df.merge(mg_df, on=['stock_code','trade_date'], how='left')
print(f"  rzye: {df['rzye'].notna().sum()}/{len(df)} ({df['rzye'].notna().mean()*100:.0f}%)")

# GDHS
gdhs = pd.read_parquet("data/tushare/gdhs_daily_rebuilt.parquet")
gdhs['trade_date'] = pd.to_datetime(gdhs['trade_date'])
gdhs = gdhs[(gdhs['trade_date']>=START) & (gdhs['trade_date']<=END)]
df = df.merge(gdhs[['stock_code','trade_date','gdhs_count_current','gdhs_change_pct']], on=['stock_code','trade_date'], how='left')
print(f"  gdhs: {df['gdhs_count_current'].notna().sum()}/{len(df)} ({df['gdhs_count_current'].notna().mean()*100:.0f}%)")

# ESG MSCI
msci = pd.read_parquet("data/tushare/esg/esg_msci_sina.parquet")
msci['stock_code'] = msci['股票代码'].apply(lambda x: x.split('.')[0] if '.' in str(x) else x)
msci['stock_code'] = msci['stock_code'].apply(lambda x: f"sh.{x}" if str(x).startswith('6') else f"sz.{x}")
score_map = {'AAA':7,'AA':6,'A':5,'BBB':4,'BB':3,'B':2,'CCC':1}
msci['esg_msci_score'] = msci['ESG评分'].map(score_map)
df = df.merge(msci[['stock_code','esg_msci_score']], on='stock_code', how='left')
print(f"  esg: {df['esg_msci_score'].notna().sum()}/{len(df)} ({df['esg_msci_score'].notna().mean()*100:.0f}%)")

if 'close_x' in df.columns:
    df['close'] = df['close_x']; df = df.drop(columns=['close_x','close_y'], errors='ignore')
df = df.sort_values(['stock_code','trade_date']).reset_index(drop=True)
print(f"  Final: {len(df):,} rows x {len(df.columns)} cols")

# Ffill
for c in ['gdhs_count_current','gdhs_change_pct','gdhs_count_current','gdhs_change_pct']:
    if c in df.columns: df[c] = df.groupby('stock_code')[c].ffill()

# Compute
g = df.groupby('stock_code')
df['returns'] = df['pct_change']
df['ret_fwd_5d'] = g['close'].transform(lambda x: x.pct_change(-5).shift(-5))

# 6 factors
df['low_vol_20'] = -g['returns'].transform(lambda x: x.rolling(20).std())
df['high_pct_52w'] = df['close'] / g['high'].transform(lambda x: x.rolling(252).max()).clip(lower=0.01)
df['gdhs_count'] = -df['gdhs_count_current']
rzye_20 = g['rzye'].transform(lambda x: x.rolling(20).mean())
rzye_60 = g['rzye'].transform(lambda x: x.rolling(60).mean())
df['rzye_mom_20'] = (rzye_20 / rzye_60.clip(lower=1) - 1)
df['esg_msci'] = df['esg_msci_score'] / 7.0
df['pb_inv'] = 1.0 / df['pb'].clip(lower=1)

# Rank normalize
for name in ['low_vol_20','high_pct_52w','gdhs_count','rzye_mom_20','esg_msci','pb_inv']:
    df[name+'_rnk'] = df.groupby('trade_date')[name].transform(
        lambda s: 2 * s.rank(pct=True) - 1)

# Composite
fcols = [n+'_rnk' for n in ['low_vol_20','high_pct_52w','gdhs_count','rzye_mom_20','esg_msci','pb_inv']]
active = df[fcols].notna().sum(axis=1)
df['composite'] = df[fcols].sum(axis=1) / active.clip(lower=1)
df['composite'] = df['composite'].where(active >= 3)
print(f"  Composite: {df['composite'].notna().sum():,} ({df['composite'].notna().mean()*100:.0f}%)")

# Backtest
portfolio = df[['trade_date','stock_code','ret_fwd_5d','composite']].dropna(subset=['ret_fwd_5d','composite'])
dates = sorted(portfolio['trade_date'].unique())

rows = []
for t in dates:
    today = portfolio[portfolio['trade_date'] == t]
    if len(today) < 50: continue
    today = today.sort_values('composite')
    n = len(today)
    top = today.tail(int(n*0.2))
    bot = today.head(int(n*0.2))
    for _, r in top.iterrows():
        rows.append({'trade_date':t,'stock_code':r['stock_code'],'group':'long','ret':r['ret_fwd_5d']})
    for _, r in bot.iterrows():
        rows.append({'trade_date':t,'stock_code':r['stock_code'],'group':'short','ret':r['ret_fwd_5d']})

port = pd.DataFrame(rows)
daily = port.groupby(['trade_date','group'])['ret'].mean().unstack()
daily['ls'] = daily['long'] - daily['short']
daily['cum_ls'] = (1 + daily['ls']).cumprod()
daily['cum_long'] = (1 + daily['long']).cumprod()

total = len(daily)
ann_ls = (daily['cum_ls'].iloc[-1] - 1) * 242 / total
sharpe_ls = daily['ls'].mean() / daily['ls'].std() * np.sqrt(242) if daily['ls'].std() > 0 else 0
cum = daily['cum_ls'].values
dd = (cum - np.maximum.accumulate(cum)) / np.maximum.accumulate(cum)
max_dd = dd.min()
win = (daily['ls'] > 0).mean()

# IC
ic = portfolio.groupby('trade_date').apply(
    lambda x: x['composite'].corr(x['ret_fwd_5d']) if len(x) > 30 else np.nan, include_groups=False
)
ic_mean = ic.mean()
ic_ir = ic.mean() / ic.std() * np.sqrt(242) if ic.std() > 0 else 0

print(f"\n{'='*50}")
print("COMPOSITE 6-FACTOR BACKTEST (CSI500)")
print(f"{'='*50}")
print(f"  Period:      {START} ~ {END}  ({total} days)")
print(f"  Universe:    CSI500 ({df['stock_code'].nunique()} stocks)")
print(f"  Factors:     low_vol_20, high_pct_52w, gdhs_count, rzye_mom_20, esg_msci, pb_inv")
print(f"  Portfolio:   Long top20% / Short bottom20%")
print(f"  Hold:        5-day forward return")
print(f"  ---")
print(f"  Long  cum:   {daily['cum_long'].iloc[-1]-1:+.1%}")
print(f"  LS    cum:   {daily['cum_ls'].iloc[-1]-1:+.1%}")
print(f"  LS ann ret:  {ann_ls:+.1%}")
print(f"  LS Sharpe:   {sharpe_ls:.2f}")
print(f"  Max DD:      {max_dd:.1%}")
print(f"  Win rate:    {win:.1%}")
print(f"  Mean daily IC: {ic_mean:+.4f}")
print(f"  IC IR:       {ic_ir:.2f}")

daily.to_csv("output/composite_backtest.csv")
print(f"\nSaved: output/composite_backtest.csv")
print("Done!")
