#!/usr/bin/env python3
"""
修复 panel_with_returns_v9.parquet 中的 fwd_ret_5 错误

Bug: 原 panel 的 fwd_ret_5 向前偏移了 4 个交易日
修复方法: 从原始股票 parquet 文件重新计算正确的 forward returns
"""

import numpy as np
import pandas as pd
import time, os, sys, shutil
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')
os.chdir('/Users/yuping/Downloads/git/qsearch')

OUTPUT = 'output'
BASE = '.'
T0 = time.time()

print("=" * 70)
print("V9 Panel 修复 --- 重新计算正确的 fwd_ret")
print("=" * 70)

# ═══ 1. Load existing daily_factors (correct) ═══
print("\n[1] 加载现有 daily_factors...")
daily = pd.read_parquet(f'{OUTPUT}/daily_factors_v9_csi500.parquet')
daily['trade_date'] = pd.to_datetime(daily['trade_date'])
daily = daily.sort_values(['stock_code', 'trade_date']).reset_index(drop=True)
print(f"  {len(daily):,} rows, {daily['trade_date'].nunique()} dates, {daily['stock_code'].nunique()} stocks")
print(f"  Date range: {daily['trade_date'].min():%Y-%m-%d} ~ {daily['trade_date'].max():%Y-%m-%d}")

# ═══ 2. Compute correct fwd_ret from raw stock data ═══
print("\n[2] 从原始股票数据计算正确的 fwd_ret...")
t0 = time.time()

codes = sorted(daily['stock_code'].unique())
print(f"  共 {len(codes)} 只股票")

fwd_records = []
batch_size = max(1, len(codes) // 20)
for i, code in enumerate(codes):
    if i % batch_size == 0:
        print(f"    进度: {i}/{len(codes)} ({100*i//len(codes)}%)")
    
    fp = f'{BASE}/data/stocks/{code.replace(".", "_")}.parquet'
    try:
        raw = pd.read_parquet(fp, columns=['trade_date', 'stock_code', 'pct_change'])
        raw['trade_date'] = pd.to_datetime(raw['trade_date'])
        raw = raw.sort_values('trade_date')
        
        # 正确计算 fwd_ret_1 = pct_change[t+1] (1日前瞻收益)
        raw['fwd_ret_1'] = raw['pct_change'].shift(-1)
        
        # 正确计算 fwd_ret_5 = sum(pct_change[t+1:t+6]) (5日累计前瞻收益)
        # 使用已验证正确的公式: shift(-1).rolling(5).sum().shift(-4)
        raw['fwd_ret_5'] = raw['pct_change'].shift(-1).rolling(5, min_periods=5).sum().shift(-4)
        
        fwd_records.append(raw[['trade_date', 'stock_code', 'fwd_ret_1', 'fwd_ret_5']])
    except Exception as e:
        print(f"    跳过 {code}: {e}")
        continue

fwd_df = pd.concat(fwd_records, ignore_index=True)
fwd_df['trade_date'] = pd.to_datetime(fwd_df['trade_date'])
print(f"\n  fwd_df: {len(fwd_df):,} rows ({time.time()-t0:.1f}s)")

# ═══ 3. Merge into daily factors ═══
print("\n[3] 合并 forward returns 到因子数据...")
# Filter fwd_df to only matching dates+codes in daily
daily_keys = daily[['trade_date', 'stock_code']]
fwd_matched = daily_keys.merge(fwd_df, on=['trade_date', 'stock_code'], how='left')
panel = daily.copy()
panel['fwd_ret_1'] = fwd_matched['fwd_ret_1']
panel['fwd_ret_5'] = fwd_matched['fwd_ret_5']
print(f"  Panel after merge: {len(panel):,} rows")
print(f"  fwd_ret_1 non-NA: {panel['fwd_ret_1'].notna().sum():,}")
print(f"  fwd_ret_5 non-NA: {panel['fwd_ret_5'].notna().sum():,}")

# ═══ 4. Verification ═══
print("\n[4] 验证新的 fwd_ret...")

# 4a. Check fwd_ret_1 vs raw data
print("  验证 fwd_ret_1 (随机抽取 3 只股票)...")
for code in np.random.choice(codes, min(3, len(codes)), replace=False):
    fp = f'{BASE}/data/stocks/{code.replace(".", "_")}.parquet'
    raw = pd.read_parquet(fp)
    raw['trade_date'] = pd.to_datetime(raw['trade_date'])
    raw = raw.sort_values('trade_date')
    raw['expected_fwd1'] = raw['pct_change'].shift(-1)
    
    m = pd.merge(raw[['trade_date', 'expected_fwd1']], 
                  panel[panel['stock_code']==code][['trade_date', 'fwd_ret_1']],
                  on='trade_date', how='inner')
    m = m.dropna()
    if len(m) > 0:
        pct_match = (m['fwd_ret_1'].round(6) == m['expected_fwd1'].round(6)).mean() * 100
        print(f"    {code}: {pct_match:.1f}% match ({len(m)} samples)")

# 4b. Check fwd_ret_5
print("  验证 fwd_ret_5...")
for code in np.random.choice(codes, min(3, len(codes)), replace=False):
    fp = f'{BASE}/data/stocks/{code.replace(".", "_")}.parquet'
    raw = pd.read_parquet(fp)
    raw['trade_date'] = pd.to_datetime(raw['trade_date'])
    raw = raw.sort_values('trade_date')
    raw['expected_fwd5'] = raw['pct_change'].shift(-1).rolling(5, min_periods=5).sum().shift(-4)
    
    m = pd.merge(raw[['trade_date', 'expected_fwd5']],
                  panel[panel['stock_code']==code][['trade_date', 'fwd_ret_5']],
                  on='trade_date', how='inner')
    m = m.dropna()
    if len(m) > 0:
        pct_match = (m['fwd_ret_5'].round(6) == m['expected_fwd5'].round(6)).mean() * 100
        diff = (m['fwd_ret_5'] - m['expected_fwd5']).abs().max()
        print(f"    {code}: {pct_match:.1f}% match, max_diff={diff:.6f} ({len(m)} samples)")

# ═══ 5. Backup old and save new ═══
print("\n[5] 保存修复后的 panel...")
old_path = Path(f'{OUTPUT}/panel_with_returns_v9.parquet')
bak_path = Path(f'{OUTPUT}/panel_with_returns_v9_bak.parquet')
if old_path.exists() and not bak_path.exists():
    shutil.copy(str(old_path), str(bak_path))
    print(f"  备份旧 panel: {bak_path}")

panel.to_parquet(f'{OUTPUT}/panel_with_returns_v9.parquet', index=False)
print(f"  保存新 panel: {OUTPUT}/panel_with_returns_v9.parquet ({len(panel):,} rows)")

# ═══ 6. Quick IC sanity check ═══
print("\n[6] 快速 IC 检查 (基于修复后的 fwd_ret_5)...")
from scipy.stats import spearmanr

for ensemble_col in ['v9_ensemble_stock', 'v9_ensemble_ca', 'v9_ensemble_all', 
                      'v9_strong_ensemble', 'v9_mega_ensemble']:
    if ensemble_col not in panel.columns:
        continue
    valid = panel[ensemble_col].notna() & panel['fwd_ret_5'].notna()
    if valid.sum() < 500:
        ic = 0
    else:
        sub = panel[valid]
        ic, pval = spearmanr(sub[ensemble_col], sub['fwd_ret_5'])
    print(f"  {ensemble_col:30s} IC(5d)={ic:+.4f}  (n={valid.sum():,})")

elapsed = time.time() - T0
print(f"\n{'='*70}")
print(f"  完成! 耗时: {elapsed:.1f}s")
print(f"  新 panel saved.")
print(f"{'='*70}")
