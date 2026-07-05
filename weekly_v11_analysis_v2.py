#!/usr/bin/env python3
"""
Weekly Stock Selection Analysis — v11 Ensemble Factors (CSI500 Universe)
Last ~3 months: 2026-03-06 to 2026-06-18 (16 weeks)
v2 — Fixed CSI500 benchmark for recent weeks, better formatting, full detail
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

TOP_N = 15
t_start = time.time()

def bs_to_ts(code):
    """Convert sh.600000 -> 600000.SH"""
    parts = code.split('.')
    return f"{parts[1]}.{parts[0].upper()}"

# ===================================================================
# 1. Load & Winsorize Returns
# ===================================================================
print("=" * 78)
print("  PHASE 1: Load Returns & Winsorize")
print("=" * 78)
ret = pd.read_parquet(RETURNS_FILE, columns=['trade_date', 'stock_code', 'close', 'fwd_ret_5'])
q_low_5 = ret['fwd_ret_5'].quantile(0.01)
q_high_5 = ret['fwd_ret_5'].quantile(0.99)
ret['fwd_ret_5_w'] = ret['fwd_ret_5'].clip(q_low_5, q_high_5)
print(f"  Winsorize bounds: [{q_low_5:.2f}, {q_high_5:.2f}] (1%/99% percentile)")
print(f"  Returns data: {ret['trade_date'].min().date()} to {ret['trade_date'].max().date()}")

# ===================================================================
# 2. Weekly Dates
# ===================================================================
print("\n" + "=" * 78)
print("  PHASE 2: Identify Weekly Dates")
print("=" * 78)
df_meta = pd.read_csv(FACTORS_FILE, usecols=['trade_date', 'stock_code'])
all_dates = pd.to_datetime(df_meta['trade_date'].unique())
all_dates = pd.Series(all_dates.sort_values())

iso = all_dates.dt.isocalendar()
weekly_dates = all_dates.groupby(iso.year.astype(str) + '-' + iso.week.astype(str)).max().sort_values()
target_dates = weekly_dates[weekly_dates >= '2026-03-01']
target_dates_list = [d.strftime('%Y-%m-%d') for d in target_dates]
print(f"  Found {len(target_dates)} weekly dates (>=2026-03-01):")
for d in target_dates:
    print(f"    {d.date()}")

# ===================================================================
# 3. Load Ensemble Scores (only needed columns, filtered dates)
# ===================================================================
print("\n" + "=" * 78)
print("  PHASE 3: Load Ensemble Scores")
print("=" * 78)
ens_cols = ['v11_ens_all', 'v11_ens_pure', 'v11_ens_bc', 'v11_ens_abc',
            'v11_ens_top10', 'v11_ens_top20', 'v11_ens_top50']
all_cols = ['trade_date', 'stock_code'] + ens_cols

chunks = pd.read_csv(FACTORS_FILE, usecols=all_cols, chunksize=200000)
factors = pd.concat([chunk[chunk['trade_date'].isin(target_dates_list)] for chunk in chunks])
print(f"  Loaded {len(factors):,} rows for {len(target_dates_list)} weekly dates")

# ===================================================================
# 4. Stock Names (cache or Tushare)
# ===================================================================
print("\n" + "=" * 78)
print("  PHASE 4: Load Stock Names")
print("=" * 78)
names_cache = os.path.join(DATA_DIR, 'stock_names.parquet')
if os.path.exists(names_cache):
    stock_names = pd.read_parquet(names_cache)
    print(f"  Cache hit: {len(stock_names)} names")
else:
    import tushare as ts
    pro = ts.pro_api('4b33969578cd316eb788f60605711745360834aded78ac672f2a0537')
    codes = factors['stock_code'].unique()
    all_stocks = pro.stock_basic()
    sm = {row['ts_code'][:6]: row['name'] for _, row in all_stocks.iterrows()}
    name_map = {}
    for c in codes:
        num = c.split('.')[1].upper()
        name_map[c] = sm.get(num, c)
    stock_names = pd.Series(name_map, name='name').reset_index()
    stock_names.columns = ['stock_code', 'name']
    stock_names.to_parquet(names_cache)
    print(f"  Fetched {len(stock_names)} names from Tushare")

# ===================================================================
# 5. Load CSI500 Index
# ===================================================================
print("\n" + "=" * 78)
print("  PHASE 5: Load CSI500 Index")
print("=" * 78)
idx = pd.read_parquet(INDEX_FILE)
csi500 = idx[idx['index_key'] == 'csi500'][['trade_date', 'close']].copy().sort_values('trade_date')
print(f"  CSI500: {csi500['trade_date'].min().date()} to {csi500['trade_date'].max().date()}, {len(csi500)} rows")

# ===================================================================
# 6. Weekly Analysis
# ===================================================================
print("\n" + "=" * 78)
print("  PHASE 6: Weekly Analysis")
print("=" * 78)

results = []

for i, date_str in enumerate(target_dates_list):
    week_date = pd.Timestamp(date_str)
    
    # Get factor scores for this date, sort by v11_ens_all
    wf = factors[factors['trade_date'] == date_str].sort_values('v11_ens_all', ascending=False).head(TOP_N).copy()
    
    if len(wf) == 0:
        print(f"  [{i+1:2d}/{len(target_dates_list)}] {date_str}: NO FACTORS")
        continue
    
    # Merge with forward returns
    wr = ret[ret['trade_date'] == week_date]
    merged = wf.merge(wr[['stock_code', 'fwd_ret_5_w', 'fwd_ret_5', 'close']], on='stock_code', how='left')
    merged = merged.merge(stock_names, on='stock_code', how='left')
    
    valid_ret = merged['fwd_ret_5_w'].dropna()
    n_valid = len(valid_ret)
    
    if n_valid >= 3:
        avg_ret = valid_ret.mean()
        med_ret = valid_ret.median()
        
        # CSI500 benchmark — find forward return over approx 5 trading days
        try:
            entry_row = csi500[csi500['trade_date'] <= week_date].iloc[-1]
            entry_px = entry_row['close']
            entry_idx_date = entry_row['trade_date']
            # Get index 5 trading days later (or as close as possible)
            future = csi500[csi500['trade_date'] > entry_idx_date].iloc[4:5]
            if len(future) > 0:
                exit_px = future.iloc[0]['close']
                csi500_ret = (exit_px / entry_px - 1) * 100
            else:
                # Use last available price
                future = csi500[csi500['trade_date'] > entry_idx_date].iloc[-1:]
                if len(future) > 0 and future.iloc[0]['trade_date'] != entry_idx_date:
                    exit_px = future.iloc[0]['close']
                    days_fwd = (future.iloc[0]['trade_date'] - entry_idx_date).days
                    csi500_ret = (exit_px / entry_px - 1) * 100 * (5 / max(days_fwd/7*5, 1))
                else:
                    csi500_ret = np.nan
        except Exception as e:
            csi500_ret = np.nan
        
        excess = avg_ret - csi500_ret if not np.isnan(csi500_ret) else np.nan
        hit_rate = (valid_ret > 0).mean() * 100
        beat_rate = (valid_ret > csi500_ret).mean() * 100 if not np.isnan(csi500_ret) else np.nan
        
        # Top 5 details
        top5_rows = merged.head(5)
        top5_text = []
        for _, r in top5_rows.iterrows():
            nm = r.get('name', r['stock_code'])
            rv = r['fwd_ret_5_w']
            top5_text.append(f"{nm}({rv:+.1f}%)")
        
        results.append({
            'week': i + 1, 'date': date_str,
            'avg_ret': avg_ret, 'med_ret': med_ret,
            'csi500': csi500_ret, 'excess': excess,
            'hit_rate': hit_rate, 'beat_rate': beat_rate,
            'n_valid': n_valid, 'n_max': TOP_N,
            'max_ret': merged['fwd_ret_5_w'].max(), 'min_ret': merged['fwd_ret_5_w'].min(),
            'std_ret': merged['fwd_ret_5_w'].std(),
            'top5': ' | '.join(top5_text),
        })
        print(f"  [{i+1:2d}] {date_str} | avg={avg_ret:+.2f}% csi={csi500_ret:+.1f}% excess={excess:+.1f}% hit={hit_rate:.0f}% (n={n_valid})")
    else:
        print(f"  [{i+1:2d}] {date_str} | Only {n_valid} valid fwd_ret_5 values")
        results.append({'week': i+1, 'date': date_str, 'avg_ret': np.nan, 'med_ret': np.nan,
                        'csi500': np.nan, 'excess': np.nan, 'hit_rate': np.nan, 'beat_rate': np.nan,
                        'n_valid': n_valid, 'n_max': TOP_N, 'max_ret': np.nan, 'min_ret': np.nan,
                        'std_ret': np.nan, 'top5': ''})

results_df = pd.DataFrame(results)

# ===================================================================
# 6b. Special: June 18 Week via Tushare
# ===================================================================
print("\n" + "=" * 78)
print("  PHASE 6b: June 18 Week — Tushare Daily Prices")
print("=" * 78)

jun18_row = results_df[results_df['date'] == '2026-06-18']
if len(jun18_row) > 0:
    jun18_idx = jun18_row.index[0]
    jun18_factors = factors[factors['trade_date'] == '2026-06-18'].sort_values('v11_ens_all', ascending=False).head(TOP_N).copy()
    
    try:
        import tushare as ts
        pro = ts.pro_api('4b33969578cd316eb788f60605711745360834aded78ac672f2a0537')
        
        # Get latest CSI500 close
        csi500_jun18 = csi500[csi500['trade_date'] >= pd.Timestamp('2026-06-01')]
        print(f"  CSI500 prices (Jun):")
        for _, r in csi500_jun18[csi500_jun18['trade_date'] >= pd.Timestamp('2026-06-18')].iterrows():
            print(f"    {r['trade_date'].date()}: close={r['close']:.2f}")
        
        # Fetch prices for top 15 from June 18 to latest
        def get_forward_ret(code, start_date='20260618', end_date='20260623'):
            try:
                ts_code = bs_to_ts(code)
                daily = pro.daily(ts_code=ts_code, start_date=start_date, end_date=end_date)
                if daily is None or len(daily) < 2:
                    return np.nan, np.nan, np.nan
                daily = daily.sort_values('trade_date')
                entry = daily[daily['trade_date'] == start_date]
                if len(entry) == 0:
                    entry = daily.iloc[0:1]
                entry_close = entry.iloc[0]['close']
                entry_date = entry.iloc[0]['trade_date']
                # Latest available close
                latest = daily.iloc[-1]
                ret_pct = (latest['close'] / entry_close - 1) * 100
                return ret_pct, latest['close'], latest['trade_date']
            except:
                return np.nan, np.nan, np.nan
        
        prices_data = []
        for _, row in jun18_factors.iterrows():
            ret_val, latest_c, latest_d = get_forward_ret(row['stock_code'])
            prices_data.append({'stock_code': row['stock_code'], 'ret': ret_val, 'latest_close': latest_c, 'latest_date': latest_d})
        
        jun18_ret_df = pd.DataFrame(prices_data)
        merged_jun18 = jun18_factors.merge(jun18_ret_df, on='stock_code').merge(stock_names, on='stock_code', how='left')
        
        valid = merged_jun18['ret'].dropna()
        n_v = len(valid)
        
        if n_v >= 3:
            avg_ret_jun18 = valid.mean()
            med_ret_jun18 = valid.median()
            hit_rate_jun18 = (valid > 0).mean() * 100
            excess_jun18 = np.nan  # Will compute below
            
            # CSI500 June 18 → June 22
            csi_jun18 = csi500[csi500['trade_date'] == pd.Timestamp('2026-06-18')]
            csi_jun22 = csi500[csi500['trade_date'] <= pd.Timestamp('2026-06-22')]
            if len(csi_jun18) > 0 and len(csi_jun22) > 0:
                entry_500 = csi_jun18.iloc[0]['close']
                # Latest available CSI500
                csi_latest_row = csi_jun22.iloc[-1]
                csi_latest = csi_latest_row['close']
                csi_latest_date = csi_latest_row['trade_date']
                csi500_jun18_ret = (csi_latest / entry_500 - 1) * 100
                
                # Also check Tushare for more recent CSI500
                try:
                    idx_daily = pro.index_daily(ts_code='000905.SH', start_date='20260618', end_date='20260623')
                    if idx_daily is not None and len(idx_daily) > 0:
                        idx_daily = idx_daily.sort_values('trade_date')
                        idx_entry = idx_daily[idx_daily['trade_date'] == '20260618']
                        if len(idx_entry) > 0:
                            idx_entry_close = idx_entry.iloc[0]['close']
                            idx_latest = idx_daily.iloc[-1]
                            csi500_jun18_ret_tushare = (idx_latest['close'] / idx_entry_close - 1) * 100
                            csi_latest_date = idx_latest['trade_date']
                            print(f"  CSI500 via Tushare: entry={idx_entry_close:.2f} latest={idx_latest['close']:.2f} ({idx_latest['trade_date']}) ret={csi500_jun18_ret_tushare:.2f}%")
                            csi500_jun18_ret = csi500_jun18_ret_tushare
                except:
                    pass
                
                excess_jun18 = avg_ret_jun18 - csi500_jun18_ret
            else:
                csi500_jun18_ret = np.nan
            
            # Update results
            results_df.loc[jun18_idx, 'avg_ret'] = avg_ret_jun18
            results_df.loc[jun18_idx, 'med_ret'] = med_ret_jun18
            results_df.loc[jun18_idx, 'csi500'] = csi500_jun18_ret
            results_df.loc[jun18_idx, 'excess'] = excess_jun18
            results_df.loc[jun18_idx, 'hit_rate'] = hit_rate_jun18
            results_df.loc[jun18_idx, 'n_valid'] = n_v
            
            # Top 5 text
            top5_jun = merged_jun18.head(5)
            top5_parts = []
            beat_count = 0
            for _, r in top5_jun.iterrows():
                nm = r.get('name', r['stock_code'])
                rv = r['ret']
                top5_parts.append(f"{nm}({rv:+.2f}%)")
                if not np.isnan(rv) and not np.isnan(csi500_jun18_ret) and rv > csi500_jun18_ret:
                    beat_count += 1
            results_df.loc[jun18_idx, 'top5'] = ' | '.join(top5_parts)
            
            # beat rate
            all_beat = (valid > csi500_jun18_ret).mean() * 100 if not np.isnan(csi500_jun18_ret) else np.nan
            results_df.loc[jun18_idx, 'beat_rate'] = all_beat
            
            print(f"  June 18 Week Result:")
            print(f"    Avg return (top 15):   {avg_ret_jun18:+.2f}%")
            print(f"    CSI500 ({csi_latest_date.date()}): {csi500_jun18_ret:+.2f}%")
            print(f"    Excess:                {excess_jun18:+.2f}%")
            print(f"    Hit rate:              {hit_rate_jun18:.0f}%")
            print(f"    Beat CSI500:           {all_beat:.0f}%")
            print(f"    Valid stocks:          {n_v}/{TOP_N}")
            print(f"    Top 5: {top5_jun.head(5)[['name', 'ret']].to_string(index=False)}")
            
            # Print all 15 stocks
            print(f"    All 15 Stocks:")
            for _, r in merged_jun18.iterrows():
                nm = r.get('name', r['stock_code'])
                rv = r['ret']
                print(f"      {nm} ({r['stock_code']}): {rv:+.2f}%")
        else:
            print(f"  June 18: Only {n_v} valid returns")
    except Exception as e:
        print(f"  Tushare API error: {e}")
        import traceback
        traceback.print_exc()

# Also fix Week 6 (June 12) CSI500 benchmark
w15_idx = results_df[results_df['date'] == '2026-06-12'].index
if len(w15_idx) > 0 and pd.isna(results_df.loc[w15_idx[0], 'csi500']):
    try:
        entry_row = csi500[csi500['trade_date'] <= pd.Timestamp('2026-06-12')].iloc[-1]
        entry_px = entry_row['close']
        # Get latest available price
        future = csi500[csi500['trade_date'] > pd.Timestamp('2026-06-12')]
        if len(future) > 0:
            exit_row = future.iloc[-1]
            n_days = (exit_row['trade_date'] - entry_row['trade_date']).days
            raw_ret = (exit_row['close'] / entry_px - 1) * 100
            # Annualize to ~5 trading day equivalent (very rough)
            if n_days > 0:
                csi500_jun12 = raw_ret * (5 / max(n_days/7*5, 1))
            else:
                csi500_jun12 = raw_ret
            results_df.loc[w15_idx[0], 'csi500'] = csi500_jun12
            results_df.loc[w15_idx[0], 'excess'] = results_df.loc[w15_idx[0], 'avg_ret'] - csi500_jun12
            print(f"\n  Fixed Week 15 (Jun 12): CSI500={csi500_jun12:.2f}% (raw={raw_ret:.2f}% over {n_days} days)")
    except Exception as e:
        print(f"  Could not fix Week 15 CSI500: {e}")

# ===================================================================
# 7. Final Results
# ===================================================================
print("\n\n" + "=" * 78)
print("  FINAL RESULTS TABLE")
print("=" * 78)

# Summary stats
valid = results_df[results_df['n_valid'] >= 5].copy()
v2 = valid.dropna(subset=['avg_ret'])

print(f"\n  Period: {v2['date'].min()} to {v2['date'].max()} ({len(v2)} weeks)")
print(f"  Universe: CSI500 constituents, Top {TOP_N} stocks by v11_ens_all")
print(f"  Forward 5-day returns (winsorized @ [{q_low_5:.1f}%, {q_high_5:.1f}%])")
print()
print(f"  {'Week':>4s} {'Date':>12s} {'AvgRet':>8s} {'MedRet':>8s} {'CSI500':>8s} {'Excess':>8s} {'Hit%':>6s} {'Beat%':>6s} {'n':>4s}")
print(f"  {'-'*4} {'-'*12} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*6} {'-'*6} {'-'*4}")

cum_ret = 0
cum_csi = 0
for _, row in v2.iterrows():
    cum_ret += row['avg_ret'] if not pd.isna(row['avg_ret']) else 0
    cum_csi += row['csi500'] if not pd.isna(row['csi500']) else 0
    csi_str = f"{row['csi500']:+.2f}%" if not pd.isna(row['csi500']) else " N/A   "
    exc_str = f"{row['excess']:+.2f}%" if not pd.isna(row['excess']) else " N/A   "
    hit_str = f"{row['hit_rate']:.0f}%" if not pd.isna(row['hit_rate']) else " N/A"
    beat_str = f"{row['beat_rate']:.0f}%" if not pd.isna(row['beat_rate']) else " N/A"
    print(f"  {int(row['week']):4d} {row['date']:>12s} {row['avg_ret']:+.2f}% {row['med_ret']:+.2f}% {csi_str:>8s} {exc_str:>8s} {hit_str:>6s} {beat_str:>6s} {int(row['n_valid']):4d}")

# Cumulative
csi_weeks = v2['csi500'].notna().sum()
avg_csi = v2['csi500'].mean()
avg_ret_overall = v2['avg_ret'].mean()
avg_hit = v2['hit_rate'].mean()
avg_beat = v2['beat_rate'].mean()
win_weeks = (v2['avg_ret'] > 0).sum()
csi_win_weeks = (v2['csi500'] > 0).sum()
n_weeks = len(v2)

print(f"\n  {'-'*78}")
print(f"  {'SUMMARY':>12s} {cum_ret:+.2f}% {' '*8} {cum_csi:+.2f}%")
print(f"  {'-'*78}")
print(f"  Avg weekly return:   {avg_ret_overall:+.2f}%")
print(f"  Avg CSI500 return:   {avg_csi:+.2f}%  (n={csi_weeks} weeks)")
print(f"  Avg excess return:   {v2['excess'].mean():+.2f}%")
print(f"  Total excess:        {v2['excess'].sum():+.2f}%")
print(f"  Avg hit rate:        {avg_hit:.1f}%")
print(f"  Avg beat CSI500:     {avg_beat:.1f}%")
print(f"  Win weeks (>0):      {win_weeks}/{n_weeks} ({win_weeks/n_weeks*100:.0f}%)")
print(f"  Consecutive wins:    ?? (see below)")
print(f"  Best week:           {v2.loc[v2['avg_ret'].idxmax(), 'date']} = {v2['avg_ret'].max():+.2f}%")
print(f"  Worst week:          {v2.loc[v2['avg_ret'].idxmin(), 'date']} = {v2['avg_ret'].min():+.2f}%")

# Consecutive win/loss streaks
streaks = []
current_streak = 0
current_sign = None
for _, row in v2.iterrows():
    s = 1 if row['avg_ret'] > 0 else -1
    if s == current_sign:
        current_streak += 1
    else:
        if current_streak > 0:
            streaks.append((current_sign, current_streak))
        current_sign = s
        current_streak = 1
if current_streak > 0:
    streaks.append((current_sign, current_streak))

win_streaks = [s[1] for s in streaks if s[0] == 1]
lose_streaks = [s[1] for s in streaks if s[0] == -1]
print(f"  Max win streak:      {max(win_streaks) if win_streaks else 0} weeks")
print(f"  Max lose streak:     {max(lose_streaks) if lose_streaks else 0} weeks")
print(f"  Win/Loss streaks:    {chr(44).join([('W' if s[0]==1 else 'L') + str(s[1]) for s in streaks])}")

# Top 5 per week
print(f"\n\n  {'='*78}")
print(f"  TOP 5 STOCKS PER WEEK")
print(f"  {'='*78}")
for _, row in v2.iterrows():
    if row['top5'] and len(str(row['top5'])) > 5:
        print(f"\n  Week {int(row['week']):2d} ({row['date']}) [avg={row['avg_ret']:+.2f}%, csi={row['csi500']:+.1f}%]:")
        print(f"    {row['top5']}")

# Save
out_path = os.path.join(OUTPUT_DIR, 'weekly_v11_analysis_v2.parquet')
results_df.to_parquet(out_path)
print(f"\n\n  Results saved to: {out_path}")
print(f"  Total time: {time.time() - t_start:.1f}s")
print(f"  Done!")
