 #!/usr/bin/env python3
 """
 v4 发布验证脚本
 ===============
 验证发布的因子信号数据可加载、策略配置可解析、绩效基准可读取。
 独立运行：无需本仓库依赖，仅需pandas/numpy。
 """
 
 import pandas as pd
 import numpy as np
 import json
 import os
 
 RELEASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
 
 def verify_data():
     """验证所有数据文件的完整性"""
     errors = []
     ok = []
 
     # 1. 验证parquet
     parquet_path = os.path.join(RELEASE_DIR, 'daily_data', 'FACTOR_SIGNALS_CSI500.parquet')
     assert os.path.exists(parquet_path), f"Missing: {parquet_path}"
     signals = pd.read_parquet(parquet_path)
     assert signals.shape[0] > 100000, f"Too few rows: {signals.shape[0]}"
     assert signals.shape[1] == 49, f"Expected 49 columns, got {signals.shape[1]}"
     ok.append(f"✅ FACTOR_SIGNALS_CSI500.parquet: {signals.shape[0]:,} rows × {signals.shape[1]} cols")
 
     # 2. 验证因子列
     meta_path = os.path.join(RELEASE_DIR, 'factors', 'factor_families.json')
     assert os.path.exists(meta_path)
     with open(meta_path) as f:
         families = json.load(f)
     all_factors = []
     for fam, info in families.items():
         all_factors.extend(info['factors'])
     n_expected = len(all_factors)
     factor_cols = [c for c in signals.columns if c not in ('trade_date', 'stock_code', 'universe')]
     assert len(factor_cols) == n_expected, f"Factor count mismatch: {len(factor_cols)} vs {n_expected}"
     ok.append(f"✅ Factor families: {len(families)} families, {n_expected} factors")
 
     # 3. 验证信号值都在[0, 1]范围内
     for col in factor_cols:
         col_min = signals[col].min()
         col_max = signals[col].max()
         assert col_min >= 0.0 and col_max <= 1.0, f"{col}: min={col_min}, max={col_max}"
     ok.append(f"✅ All factor signals in [0, 1] range")
 
     # 4. 验证benchmark
     bench_path = os.path.join(RELEASE_DIR, 'daily_data', 'FACTOR_BENCHMARK.csv')
     assert os.path.exists(bench_path)
     bench = pd.read_csv(bench_path)
     assert bench.shape[0] >= 40, f"Benchmark too few rows: {bench.shape[0]}"
     ok.append(f"✅ FACTOR_BENCHMARK.csv: {bench.shape[0]} factors, {bench.shape[1]} metrics")
 
     # 5. 验证抽样CSV
     sample_path = os.path.join(RELEASE_DIR, 'daily_data', 'FACTOR_SIGNALS_SAMPLE.csv')
     assert os.path.exists(sample_path)
     sample_df = pd.read_csv(sample_path)
     assert sample_df.shape[0] > 1000
     ok.append(f"✅ FACTOR_SIGNALS_SAMPLE.csv: {sample_df.shape[0]} rows")
 
     # 6. 验证strategy.json
     strat_path = os.path.join(RELEASE_DIR, 'strategy.json')
     assert os.path.exists(strat_path)
     with open(strat_path) as f:
         strategy = json.load(f)
     assert 'factors' in strategy
     assert len(strategy['factors']) >= 5
     ok.append(f"✅ strategy.json: {len(strategy['factors'])} factors configured")
 
     # 7. 验证top15_factors.json
     top15_path = os.path.join(RELEASE_DIR, 'factors', 'top15_factors.json')
     assert os.path.exists(top15_path)
     with open(top15_path) as f:
         top15 = json.load(f)
     assert len(top15) == 15
     ok.append(f"✅ top15_factors.json: {len(top15)} factors")
 
     # 8. Verify sample factor calculation
     # Check cross-sectional rank distribution: mean should be ~0.5 per day
     daily_means = signals.groupby('trade_date')[factor_cols].mean().mean(axis=1)
     assert abs(float(daily_means.mean()) - 0.5) < 0.05, f"Factor mean off: {daily_means.mean():.4f}"
     ok.append(f"✅ Cross-sectional rank distribution correct (mean ~0.5)")
 
     # Print summary
     print(f"\n{'='*50}")
     print(f"  v4 发布验证 - 全部通过 ✅")
     print(f"{'='*50}")
     for msg in ok:
         print(f"  {msg}")
     print(f"\n  🔑 使用方式: pd.read_parquet('daily_data/FACTOR_SIGNALS_CSI500.parquet')")
     print(f"  📊 {signals['trade_date'].nunique()} 个交易日, {signals['stock_code'].nunique()} 只股票")
     print(f"  📅 {signals['trade_date'].min().date()} ~ {signals['trade_date'].max().date()}")
     print(f"  🧩 最优策略: {n_expected} 因子中选择 {len(strategy['factors'])} 因子等权加权\n")
     return True
 
 def quick_start():
     """快速使用示例"""
     parquet_path = os.path.join(RELEASE_DIR, 'daily_data', 'FACTOR_SIGNALS_CSI500.parquet')
     signals = pd.read_parquet(parquet_path)
     factor_cols = [c for c in signals.columns if c not in ('trade_date', 'stock_code', 'universe')]
     
     # 等权复合信号
     signals['composite'] = signals[factor_cols].mean(axis=1)
     
     # 每日Top 10%选股
     top_picks = signals.groupby('trade_date').apply(
         lambda g: g.nlargest(int(len(g)*0.1), 'composite')[['stock_code', 'composite']],
         include_groups=False
     )
     return top_picks
 
 
 if __name__ == '__main__':
     verify_data()
     print("快速示例 - 最新Top Picks:")
     top = quick_start()
     print(top.groupby('stock_code').size().sort_values(ascending=False).head(10).to_string())
