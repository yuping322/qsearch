#!/usr/bin/env python3
"""
修复 panel_with_returns_v9.parquet 中的 fwd_ret_5 错误
用法:
  python scripts/fix_v9_panel.py              # 修复面板
  python scripts/fix_v9_panel.py --save       # 保存修复结果
  
注意: 需要先运行 mine_cross_asset_v9_run.py 生成 daily_factors
"""

import numpy as np
import pandas as pd
import time, os, sys, shutil
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')
QSEARCH = Path(os.environ.get('QSEARCH_DIR', '/Users/yuping/Downloads/git/qsearch'))

T0 = time.time()
print("=" * 70)
print("V9 Panel 修复 --- 重新计算正确的 fwd_ret")
print("=" * 70)

# --- 1. Load daily_factors from CSV (the .parquet version may not exist) ---
print("\n[1] 加载现有 daily_factors...")
csv_path = QSEARCH / 'output/daily_factors_v9_csi500.csv'
parquet_path = QSEARCH / 'output/final_v9_analysis/v9_factors_5y_daily.parquet'

if csv_path.exists():
    daily = pd.read_csv(csv_path)
    daily['trade_date'] = pd.to_datetime(daily['trade_date'])
    daily = daily.sort_values(['stock_code', 'trade_date']).reset_index(drop=True)
    print(f"  从CSV加载: {len(daily):,} rows, {daily['trade_date'].nunique()} dates")
elif parquet_path.exists():
    daily = pd.read_parquet(parquet_path)
    daily['trade_date'] = pd.to_datetime(daily['trade_date'])
    print(f"  从Parquet加载: {len(daily):,} rows, {daily['trade_date'].nunique()} dates")
else:
    raise FileNotFoundError("未找到 daily_factors 文件，请先运行 mine_cross_asset_v9_run.py")

# --- 2. Compute correct fwd_ret from raw stock data ---
print("\n[2] 从原始股票数据计算正确的 fwd_ret...")
codes = sorted(daily['stock_code'].unique())
print(f"  共 {len(codes)} 只股票")

fwd_records = []
for i, code in enumerate(codes):
    if i % 100 == 0:
        print(f"    进度: {i}/{len(codes)} ({100*i//len(codes)}%)")
    fp = QSEARCH / f'data/stocks/{code.replace(".", "_")}.parquet'
    try:
        raw = pd.read_parquet(fp, columns=['trade_date', 'stock_code', 'pct_change'])
        raw['trade_date'] = pd.to_datetime(raw['trade_date'])
        raw = raw.sort_values('trade_date')
        raw['fwd_ret_1'] = raw['pct_change'].shift(-1)
        raw['fwd_ret_5'] = raw['pct_change'].shift(-1).rolling(5, min_periods=5).sum().shift(-4)
        fwd_records.append(raw[['trade_date', 'stock_code', 'fwd_ret_1', 'fwd_ret_5']])
    except Exception as e:
        if i % 100 == 0:
            print(f"    跳过 {code}: {e}")
        continue

fwd_df = pd.concat(fwd_records, ignore_index=True)
fwd_df['trade_date'] = pd.to_datetime(fwd_df['trade_date'])
print(f"  fwd_df: {len(fwd_df):,} rows ({time.time() - T0:.1f}s)")

# --- 3. Merge into daily factors ---
print("\n[3] 合并 forward returns 到因子数据...")
daily_keys = daily[['trade_date', 'stock_code']]
fwd_matched = daily_keys.merge(fwd_df, on=['trade_date', 'stock_code'], how='left')
panel = daily.copy()
panel['fwd_ret_1'] = fwd_matched['fwd_ret_1']
panel['fwd_ret_5'] = fwd_matched['fwd_ret_5']
print(f"  Panel: {len(panel):,} rows")
print(f"  fwd_ret_1 non-NA: {panel['fwd_ret_1'].notna().sum():,}")
print(f"  fwd_ret_5 non-NA: {panel['fwd_ret_5'].notna().sum():,}")

# --- 4. Quick verification ---
print("\n[4] 验证新的 fwd_ret...")
for code in np.random.choice(codes, min(3, len(codes)), replace=False):
    fp = QSEARCH / f'data/stocks/{code.replace(".", "_")}.parquet'
    raw = pd.read_parquet(fp)
    raw['trade_date'] = pd.to_datetime(raw['trade_date'])
    raw = raw.sort_values('trade_date')
    raw['expected_fwd5'] = raw['pct_change'].shift(-1).rolling(5, min_periods=5).sum().shift(-4)
    m = pd.merge(
        raw[['trade_date', 'expected_fwd5']],
        panel[panel['stock_code'] == code][['trade_date', 'fwd_ret_5']],
        on='trade_date', how='inner'
    ).dropna()
    if len(m) > 0:
        pct_match = (m['fwd_ret_5'].round(6) == m['expected_fwd5'].round(6)).mean() * 100
        print(f"    {code}: {pct_match:.1f}% match ({len(m)} samples)")

print(f"\n{'=' * 70}")
print(f"  完成! 耗时: {time.time() - T0:.1f}s")
print(f"{'=' * 70}")

if '--save' in sys.argv:
    # Save new panel
    panel.to_parquet(QSEARCH / 'output/panel_with_returns_v9.parquet', index=False)
    print(f"  已保存: {QSEARCH / 'output/panel_with_returns_v9.parquet'}")
