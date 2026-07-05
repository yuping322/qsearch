#!/usr/bin/env python3
"""
V20+ Alpha System — Live Trading Quick Script
只选股, 不回测, 快速输出最新持仓
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from run import (
    load_all_data, load_benchmark_data, compute_factors,
    load_forward_returns, _compute_factor_cache_path,
    FactorEngine, pick_stocks, factor_compute_worker,
    MAX_STOCKS_PER_INDUSTRY, N_PICKS, TARGET_DATE
)

def live():
    t0 = time.time()
    print(f"[V20+ LIVE] {time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Load data
    df_client = load_all_data()
    fwd = load_forward_returns(df_client)
    print("[✓] Data loaded")
    
    # Compute factors
    engine = FactorEngine(df_client)
    for f in FACTORS:
        engine.register_factor(f)
    factor_df = engine.compute_all()
    print(f"[✓] {len(FACTORS)} factors computed")
    
    # Skip backtest, go straight to picks
    target = pd.Timestamp(TARGET_DATE)
    picks = pick_stocks(factor_df, df_client, target, n_picks=N_PICKS)
    
    print(f"\n{'='*60}")
    print(f"  V20+ 实盘选股 — {TARGET_DATE}")
    print(f"{'='*60}")
    print(f"  代码       行业        价格    总分    D1    D2    D3    D4    D5    D6")
    print(f"  {'-'*60}")
    for _, row in picks.iterrows():
        print(f"  {row['stock_code']:<10s} {row['industry']:<10s} "
              f"¥{row['price']:>6.2f} {row['composite']:>6.3f} "
              f"{row['dir_d1']:>5.2f} {row['dir_d2']:>5.2f} {row['dir_d3']:>5.2f} "
              f"{row['dir_d4']:>5.2f} {row['dir_d5']:>5.2f} {row['dir_d6']:>5.2f}")
    
    print(f"\n[✓] Elapsed: {time.time()-t0:.1f}s")
    return picks

if __name__ == "__main__":
    live()
