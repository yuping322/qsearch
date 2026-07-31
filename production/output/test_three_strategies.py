#!/usr/bin/env python3
"""
三种投资取向方案的因子组合回测
使用 academic_portfolio_backtest 基础设施做单因子 + 组合模拟
"""

import os, sys, json, time, math, traceback, re
from datetime import datetime
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from strategies.academic_portfolio_backtest import (
    DataProvider, run_factor_backtest, compute_sharpe, compute_max_dd,
    FACTORS_TO_TEST, api_context, enable_api_context
)

# Enable API context for direct calls
enable_api_context()

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)))
QGPT = '/Users/fengzhi/Downloads/git2/QuantGPT/strategies/output/hybrid_v7'
PERIOD = "2020-01-01"
END = "2025-12-31"
POOLS = ["hs300", "csi500"]

# ===== 读取因子表现数据 =====
with open(f'{QGPT}/detail_records.json') as f: detail = json.load(f)
from collections import defaultdict
factor_by_name = defaultdict(list)
for r in detail:
    factor_by_name[r['name']].append(r)

def find_expression_by_name(name):
    """在FACTORS_TO_TEST中查找因子表达式"""
    for cat, n, expr, needs_funda in FACTORS_TO_TEST:
        if n == name:
            return expr, needs_funda
    return None, None

# ===== 方案A: 极限确定性 =====
a_candidates = []
for name, recs in factor_by_name.items():
    shs = [r['sharpe'] for r in recs]
    if (sum(1 for v in shs if v>0) == len(shs) and 
        min(shs) > 0.1 and 
        np.std(shs)/max(np.mean(shs),0.001) < 0.5):
        a_candidates.append((name, np.mean(shs), min(shs), recs[0].get('style','')))
a_candidates.sort(key=lambda x: -x[1])
a_top = a_candidates[:5]

# 查找表达式
a_factors = []
for fname, _, _, _ in a_top:
    expr, needs_funda = find_expression_by_name(fname)
    if expr:
        a_factors.append((fname, expr, needs_funda))
    else:
        print(f"  [WARN] 未找到 {fname} 的表达式")

# ===== 方案B: 均衡配置 =====
style_factors = defaultdict(list)
for name, recs in factor_by_name.items():
    st = recs[0].get('style','')
    shs = [r['sharpe'] for r in recs]
    style_factors[st].append((name, np.mean(shs)))

b_factors = []
for st in sorted(style_factors.keys()):
    best = sorted(style_factors[st], key=lambda x: -x[1])[0]
    expr, needs_funda = find_expression_by_name(best[0])
    if expr:
        b_factors.append((best[0], expr, needs_funda))

# ===== 方案C: 全因子增强 =====
c_factors = []
for cat, name, expr, needs_funda in FACTORS_TO_TEST:
    c_factors.append((name, expr, needs_funda))

# ===== 运行回测 =====
results_all = {}
for scheme_name, scheme_label, factors in [
    ('A', '极限确定性', a_factors),
    ('B', '均衡配置', b_factors),
    ('C', '全因子增强', c_factors),
]:
    print(f"\n{'='*80}")
    print(f"  [方案{scheme_name}] {scheme_label} — {len(factors)}因子")
    print(f"{'='*80}")
    
    provider = DataProvider()
    scheme_results = {}
    
    for pool in POOLS:
        print(f"\n  ── [{pool}] ──")
        
        df = provider.load_price_data(pool, PERIOD, END)
        if df is None or len(df) < 100:
            print(f"  无法加载 {pool}")
            continue
        
        # Check fundamental data availability
        has_funda = any(col in df.columns for col in
            ['assets_yoy', 'eps', 'roe', 'roa', 'pb', 'pe', 'ps', 'ocf_to_profit', 'equity_yoy'])
        
        pool_results = []
        total = len(factors)
        
        for idx, (fname, expr, needs_funda) in enumerate(factors, 1):
            if needs_funda and not has_funda:
                continue
                
            t_start = time.time()
            try:
                with api_context():
                    result = run_factor_backtest(
                        df, expression=expr, n_groups=10,
                        holding_period=5, cost_rate=0.0015,
                        neutralize_industry=True, neutralize_cap=True,
                    )
                
                if result.get("_insufficient_data", False):
                    continue
                    
                strategy_returns = result.get("strategy_returns", pd.Series(dtype=float))
                if len(strategy_returns) < 20:
                    continue
                
                ann_ret, ann_vol, sharpe = compute_sharpe(strategy_returns)
                mdd = compute_max_dd(strategy_returns)
                
                pool_results.append({
                    'name': fname,
                    'sharpe': round(sharpe, 3),
                    'ann_ret_pct': round(ann_ret * 100, 2),
                    'ann_vol_pct': round(ann_vol * 100, 1),
                    'mdd_pct': round(mdd * 100, 2),
                    'n_obs': len(strategy_returns),
                })
                
                if idx <= 5 or idx % 5 == 0:
                    print(f"    [{idx:2d}/{total}] {fname:25s} S={sharpe:.3f} ret={ann_ret*100:+.1f}%")
                    
            except Exception as e:
                print(f"    [{idx:2d}/{total}] {fname:25s} ERROR: {str(e)[:50]}")
                continue
        
        scheme_results[pool] = pool_results
    
    results_all[scheme_name] = scheme_results

# ===== 汇总报告 =====
print(f"\n{'='*80}")
print(f"  三种方案回测对比报告")
print(f"{'='*80}")

for scheme_name in ['A', 'B', 'C']:
    scheme_results = results_all[scheme_name]
    print(f"\n  方案{scheme_name}:")
    for pool in POOLS:
        if pool not in scheme_results or not scheme_results[pool]:
            print(f"    {pool}: 无结果")
            continue
        res = scheme_results[pool]
        sharpes = [r['sharpe'] for r in res if r['sharpe'] > -10]
        if not sharpes:
            continue
        print(f"    {pool:8s}: {len(res):2d}因子  "
              f"均值S={np.mean(sharpes):.3f}  "
              f"中位数S={np.median(sharpes):.3f}  "
              f"正占比={sum(1 for v in sharpes if v>0)/len(sharpes)*100:.0f}%  "
              f"最佳={max(sharpes):.3f}  "
              f"最差={min(sharpes):.3f}")

# 保存
ts = datetime.now().strftime("%Y%m%d_%H%M%S")
save_path = os.path.join(OUTPUT_DIR, f"three_strategies_backtest_{ts}.json")
with open(save_path, 'w') as f:
    json.dump(results_all, f, indent=2, ensure_ascii=False, default=str)
print(f"\n结果保存: {save_path}")
