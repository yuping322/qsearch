#!/usr/bin/env python3
"""
Weekly Stock Selection Analysis — v11 Ensemble Factors (CSI500 Universe)
Last 3 months: 2026-03-06 to 2026-06-18 (16 weeks)
"""

import pandas as pd
import numpy as np
import os, sys, time, warnings
warnings.filterwarnings('ignore')

OUTPUT_DIR = '/Users/yuping/Downloads/git/qsearch/output'
DATA_DIR = '/Users/yuping/Downloads/git/qsearch/data'
FACTORS_FILE = os.path.join(OUTPUT_DIR, 'daily_factors_v11_csi500.csv')
RETURNS_FILE = os.path.join(OUTPUT_DIR, 'stock_returns_v9.parquet')
INDEX_FILE = os.path.join(DATA_DIR, 'cross_asset/index_data.parquet')

# --- 1. Load Returns & Winsorize ---
print("=" * 70)
print("Loading returns data and winsorizing fwd_ret_5...")
print("=" * 70)

ret_cols = ['trade_date', 'stock_code', 'close', 'fwd_ret_5']
ret = pd.read_parquet(RETURNS_FILE, columns=ret_cols)

# Winsorize: clip at 1st and 99th percentile
q_low_5 = ret['fwd_ret_5'].quantile(0.01)
q_high_5 = ret['fwd_ret_5'].quantile(0.99)
ret['fwd_ret_5_w'] = ret['fwd_ret_5'].clip(q_low_5, q_high_5)
print(f"  fwd_ret_5 winsorize bounds: [{q_low_5:.2f}, {q_high_5:.2f}]")

# --- 2. Load Factors & Weekly Dates ---
print("\n" + "=" * 70)
print("Loading factors and identifying weekly dates...")
print("=" * 70)

# Load only trade_date and stock_code to get date list
df = pd.read_csv(FACTORS_FILE, usecols=['trade_date', 'stock_code'])
all_dates = pd.to_datetime(df['trade_date'].unique())
all_dates = pd.Series(all_dates.sort_values())

# Identify weekly ending dates (last trading day of each ISO week)
weekly_groups = all_dates.dt.isocalendar()
weekly_dates = all_dates.groupby(
    weekly_groups.year.astype(str) + '-' + weekly_groups.week.astype(str)
).max().sort_values()

# Filter to last 3 months (from ~March 2026)
target_dates = weekly_dates[weekly_dates >= '2026-03-01']
print(f"  Weekly dates (>=2026-03): {len(target_dates)} weeks")
for d in target_dates:
    print(f"    {d.date()}")

# --- 3. Load Ensemble Scores ---
print("\n" + "=" * 70)
print("Loading ensemble scores...")
print("=" * 70)

ens_cols = ['v11_ens_all', 'v11_ens_pure', 'v11_ens_bc', 'v11_ens_abc',
            'v11_ens_top10', 'v11_ens_top20', 'v11_ens_top50']
all_cols = ['trade_date', 'stock_code'] + ens_cols

# Load factors for target dates only (chunked if needed)
date_strs = [d.strftime('%Y-%m-%d') for d in target_dates]
print(f"  Loading data for {len(date_strs)} dates...")
chunks = pd.read_csv(FACTORS_FILE, usecols=all_cols, chunksize=200000)
factors = pd.concat([chunk[chunk['trade_date'].isin(date_strs)] for chunk in chunks])
print(f"  Loaded {len(factors)} rows")

# --- 4. Load Stock Names ---
print("\n" + "=" * 70)
print("Loading stock names...")
print("=" * 70)

# Try to load from cache first
names_cache = os.path.join(DATA_DIR, 'stock_names.parquet')
if os.path.exists(names_cache):
    stock_names = pd.read_parquet(names_cache)
    print(f"  Loaded {len(stock_names)} names from cache")
else:
    # Fetch from Tushare
    try:
        import tushare as ts
        pro = ts.pro_api('4b33969578cd316eb788f60605711745360834aded78ac672f2a0537')
        codes = factors['stock_code'].unique()
        codes_ts = [c.replace('.', '').upper() for c in codes]
        all_stocks = pro.stock_basic()
        stock_names = {}
        for _, row in all_stocks.iterrows():
            code = row['ts_code'][:6]
            name = row['name']
            stock_names[code] = name
        # Map to our format
        name_map = {}
        for c in codes:
            parts = c.split('.')
            code_num = parts[1].upper()
            ex = parts[0].upper()
            if code_num in stock_names:
                name_map[c] = stock_names[code_num]
        stock_names = pd.Series(name_map, name='name')
        stock_names.index.name = 'stock_code'
        stock_names = stock_names.reset_index()
        stock_names.to_parquet(names_cache)
        print(f"  Fetched {len(stock_names)} names from Tushare")
    except Exception as e:
        print(f"  Tushare fetch failed: {e}")
        stock_names = pd.DataFrame({'stock_code': [], 'name': []})

# --- 5. CSI500 Index Returns ---
print("\n" + "=" * 70)
print("Loading CSI500 index data...")
print("=" * 70)

idx = pd.read_parquet(INDEX_FILE)
csi500 = idx[idx['index_key'] == 'csi500'][['trade_date', 'close']].copy()
csi500 = csi500.sort_values('trade_date')
print(f"  CSI500 data: {csi500['trade_date'].min().date()} to {csi500['trade_date'].max().date()}")

# --- 6. Weekly Analysis ---
print("\n" + "=" * 70)
print("Running weekly analysis...")
print("=" * 70)

results = []
TOP_N = 15

for i, week_date in enumerate(target_dates):
    date_str = week_date.strftime('%Y-%m-%d')
    
    # Get ensemble scores for this date
    week_factors = factors[factors['trade_date'] == date_str].copy()
    if len(week_factors) == 0:
        print(f"  [{date_str}] No factor data, skipping")
        continue
    
    # Sort by ens_all descending and pick top N
    week_factors = week_factors.sort_values('v11_ens_all', ascending=False)
    top_n = week_factors.head(TOP_N).copy()
    
    # Get forward returns
    week_returns = ret[ret['trade_date'] == pd.Timestamp(date_str)].copy()
    # Merge top stocks with returns
    merged = top_n.merge(week_returns[['stock_code', 'fwd_ret_5_w', 'fwd_ret_5', 'close']], on='stock_code', how='left')
    
    # Get stock names
    merged = merged.merge(stock_names, on='stock_code', how='left')
    
    # Calculate average forward return (winsorized)
    valid_returns = merged['fwd_ret_5_w'].dropna()
    
    if len(valid_returns) >= 5:
        avg_ret = valid_returns.mean()
        # CSI500 benchmark return
        try:
            entry_idx = csi500[csi500['trade_date'] <= pd.Timestamp(date_str)].iloc[-1]
            entry_price = entry_idx['close']
            # Find exit price 5 trading days later
            future_idx = csi500[csi500['trade_date'] > pd.Timestamp(date_str)].iloc[4:5]
            if len(future_idx) > 0:
                exit_price = future_idx.iloc[0]['close']
                csi500_ret = (exit_price / entry_price - 1) * 100
            else:
                csi500_ret = np.nan
        except:
            csi500_ret = np.nan
        
        excess = avg_ret - csi500_ret if not np.isnan(csi500_ret) else np.nan
        
        # Hit rate: % of stocks with positive return
        hit_rate = (valid_returns > 0).mean() * 100
        
        # % stocks beating CSI500
        if not np.isnan(csi500_ret):
            beat_rate = (valid_returns > csi500_ret).mean() * 100
        else:
            beat_rate = np.nan
        
        # Top 5 stocks details
        top5 = merged.head(5)
        top5_details = []
        for _, r in top5.iterrows():
            name = r.get('name', r['stock_code'])
            ret_val = r['fwd_ret_5_w'] if not pd.isna(r['fwd_ret_5_w']) else (r.get('fwd_ret_5', np.nan))
            top5_details.append(f"{name}({ret_val:.1f}%)")
        
        results.append({
            'week_num': i + 1,
            'entry_date': date_str,
            'avg_ret': avg_ret,
            'csi500_ret': csi500_ret if not np.isnan(csi500_ret) else np.nan,
            'excess': excess if not np.isnan(excess) else np.nan,
            'hit_rate': hit_rate,
            'beat_rate': beat_rate if not np.isnan(beat_rate) else np.nan,
            'n_valid': len(valid_returns),
            'max_ret': merged['fwd_ret_5_w'].max(),
            'min_ret': merged['fwd_ret_5_w'].min(),
            'std_ret': merged['fwd_ret_5_w'].std(),
            'top5_summary': ' | '.join(top5_details),
        })
        
        print(f"  [{date_str}] Week {i+1}: avg={avg_ret:.2f}%, csi500={csi500_ret:.1f}%, excess={excess:.1f}%, hit={hit_rate:.0f}% (n={len(valid_returns)})")
    else:
        print(f"  [{date_str}] Only {len(valid_returns)}/{TOP_N} valid fwd_ret_5 values")
        results.append({
            'week_num': i + 1,
            'entry_date': date_str,
            'avg_ret': np.nan,
            'csi500_ret': np.nan,
            'excess': np.nan,
            'hit_rate': np.nan,
            'beat_rate': np.nan,
            'n_valid': 0,
            'max_ret': np.nan,
            'min_ret': np.nan,
            'std_ret': np.nan,
            'top5_summary': '',
        })

# --- 7. Results DataFrame ---
print("\n" + "=" * 70)
print("Building results table...")
print("=" * 70)

results_df = pd.DataFrame(results)

# Summary stats
valid_weeks = results_df[results_df['n_valid'] >= 5].copy()
if len(valid_weeks) > 0:
    avg_win_rate = valid_weeks['hit_rate'].mean()
    avg_excess = valid_weeks['excess'].mean()
    avg_return = valid_weeks['avg_ret'].mean()
    total_avg_return = valid_weeks['avg_ret'].sum()
    win_weeks = (valid_weeks['avg_ret'] > 0).sum()
    total_weeks = len(valid_weeks)
    
    print("\n" + "-" * 70)
    print(f"SUMMARY (over {total_weeks} weeks with >=5 valid stocks)")
    print("-" * 70)
    print(f"  Avg weekly return (top {TOP_N}):       {avg_return:>8.2f}%")
    print(f"  Cumulative return:                     {total_avg_return:>8.2f}%")
    if valid_weeks['csi500_ret'].notna().any():
        avg_bench = valid_weeks['csi500_ret'].mean()
        total_bench = valid_weeks['csi500_ret'].sum()
        print(f"  Avg CSI500 weekly return:              {avg_bench:>8.2f}%")
        print(f"  Avg excess return:                     {avg_excess:>8.2f}%")
        print(f"  Total excess:                          {valid_weeks['excess'].sum():>8.2f}%")
    print(f"  Avg hit rate (positive return):        {avg_win_rate:>8.1f}%")
    if 'beat_rate' in valid_weeks.columns:
        avg_beat = valid_weeks['beat_rate'].mean()
        print(f"  Avg beat CSI500 rate:                  {avg_beat:>8.1f}%")
    print(f"  Win weeks (avg_ret > 0):               {win_weeks}/{total_weeks} ({win_weeks/total_weeks*100:.0f}%)")

# --- 8. Display Full Table ---
print("\n" + "=" * 70)
print("DETAILED WEEKLY RESULTS")
print("=" * 70)

for _, row in results_df.iterrows():
    print(f"\nWeek {int(row['week_num']):2d} | Entry: {row['entry_date']}")
    print(f"  Top{TOP_N} avg return: {row['avg_ret']:>6.2f}%" if not pd.isna(row['avg_ret']) else f"  Top{TOP_N} avg return:    N/A")
    print(f"  CSI500:           {row['csi500_ret']:>6.2f}%" if not pd.isna(row['csi500_ret']) else f"  CSI500:              N/A")
    print(f"  Excess:           {row['excess']:>6.2f}%" if not pd.isna(row['excess']) else f"  Excess:              N/A")
    print(f"  Hit rate:         {row['hit_rate']:>6.1f}%" if not pd.isna(row['hit_rate']) else f"  Hit rate:             N/A")
    if not pd.isna(row['beat_rate']):
        print(f"  Beat CSI500:      {row['beat_rate']:>6.1f}%")
    print(f"  Valid stocks:     {int(row['n_valid'])}/{TOP_N}")
    if row['top5_summary']:
        print(f"  Top 5: {row['top5_summary']}")

# Save results
output_file = os.path.join(OUTPUT_DIR, 'weekly_v11_analysis.parquet')
results_df.to_parquet(output_file)
print(f"\n  Results saved to {output_file}")

# --- 9. Extended: Handle June 18 Week with Tushare ---
print("\n" + "=" * 70)
print("SPECIAL HANDLING: June 18 Week (no fwd_ret_5 data)")
print("=" * 70)

jun18_date = '2026-06-18'
jun18_factors = factors[factors['trade_date'] == jun18_date].copy()

if len(jun18_factors) > 0:
    jun18_factors = jun18_factors.sort_values('v11_ens_all', ascending=False)
    jun18_top15 = jun18_factors.head(15).copy()
    
    # Try to get latest prices via Tushare
    try:
        import tushare as ts
        pro = ts.pro_api('4b33969578cd316eb788f60605711745360834aded78ac672f2a0537')
        
        prices = []
        for _, row in jun18_top15.iterrows():
            code = row['stock_code']
            parts = code.split('.')
            ts_code = f"{parts[1]}.{parts[0].upper()}"
            
            # Get daily prices from June 18 to latest
            try:
                daily = pro.daily(ts_code=ts_code, start_date='20260618', end_date='20260623')
                if len(daily) > 0:
                    latest_price = daily.iloc[0]['close']
                    entry_price = daily[daily['trade_date'] == '20260618']['close'].values
                    if len(entry_price) > 0:
                        ret_pct = (latest_price / entry_price[0] - 1) * 100
                    else:
                        ret_pct = np.nan
                    prices.append({'stock_code': code, 'ret': ret_pct, 'latest_close': latest_price, 'latest_date': daily.iloc[0]['trade_date']})
                else:
                    prices.append({'stock_code': code, 'ret': np.nan, 'latest_close': np.nan, 'latest_date': np.nan})
            except:
                prices.append({'stock_code': code, 'ret': np.nan, 'latest_close': np.nan, 'latest_date': np.nan})
        
        jun18_returns = pd.DataFrame(prices)
        jun18_top15 = jun18_top15.merge(jun18_returns, on='stock_code', how='left')
        
        # Get CSI500 latest value from cross-asset data
        ca = pd.read_parquet(os.path.join(DATA_DIR, 'cross_asset/cross_asset.parquet'))
        ca_latest = ca[ca['trade_date'] == ca['trade_date'].max()]
        print(f"  Latest cross-asset date: {ca['trade_date'].max().date()}")
        
        # Get CSI500 index prices for the period
        csi500_jun18 = csi500[csi500['trade_date'] == pd.Timestamp('2026-06-18')]
        latest_idx_close = csi500_jun18['close'].values[0] if len(csi500_jun18) > 0 else np.nan
        print(f"  CSI500 close on Jun 18: {latest_idx_close}")
        
        valid_ret = jun18_top15['ret'].dropna()
        if len(valid_ret) > 0:
            print(f"\n  June 18 Week Results (via Tushare daily prices):")
            print(f"  Top 15 avg return (thru latest): {valid_ret.mean():.2f}%")
            print(f"  Hit rate: {(valid_ret>0).mean()*100:.0f}%")
            print(f"  Max: {valid_ret.max():.2f}%, Min: {valid_ret.min():.2f}%")
            
            # Stock names
            jun18_top15 = jun18_top15.merge(stock_names, on='stock_code', how='left')
            print("\n  Top 5 Stocks:")
            for _, r in jun18_top15.head(5).iterrows():
                name = r.get('name', r['stock_code'])
                ret_v = r['ret'] if not pd.isna(r['ret']) else 0
                print(f"    {name} ({r['stock_code']}): {ret_v:+.2f}%")
        else:
            print("  No valid returns from Tushare")
            
    except Exception as e:
        print(f"  Tushare API error: {e}")
        import traceback
        traceback.print_exc()
else:
    print("  No factor data for June 18")

print("\n" + "=" * 70)
print("Analysis complete!")
print("=" * 70)
