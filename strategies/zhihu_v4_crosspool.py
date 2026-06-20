#!/usr/bin/env python3
"""Cross-pool validation for top zhihu v4 factor expressions.

Evaluates CSI500 top factors across CSI1000, CSI2000, HS300 pools.
"""
import sys, os, json, time, warnings
from datetime import datetime

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

V4_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "output", "zhihu_v4", "zhihu_v4_csi500_h5.json")
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "output", "zhihu_v4")
os.makedirs(OUTPUT_DIR, exist_ok=True)

with open(V4_PATH) as f:
    v4_data = json.load(f)

results = v4_data['results']
full_results = [r for r in results if r['metric_path'] == 'full']
full_results.sort(key=lambda r: -abs(r['rank_ic']))

seen = set()
top_exprs = []
for r in full_results:
    if r['expression'] not in seen:
        seen.add(r['expression'])
        top_exprs.append((r['name'], r['family'], r['expression']))
    if len(top_exprs) >= 25:
        break

print(f"Top 25 expressions extracted from CSI500 v4 results")
print()

POOLS = ['csi1000', 'csi2000', 'hs300']

from qsearch.engine.evaluator import Evaluator
from qsearch.data.provider import DataProvider

dp = DataProvider()
all_crosspool_results = {}

for pool in POOLS:
    print(f"\n{'='*60}")
    print(f"  Evaluating on {pool} h=5")
    print(f"{'='*60}")
    
    ev = Evaluator(data_provider=dp, universe=pool,
                   start_date="2024-01-01", end_date="2025-06-01",
                   horizon=5, use_mock_fallback=True)
    
    formulas = [e for _, _, e in top_exprs]
    names = [n for n, _, _ in top_exprs]
    families = [f for _, f, _ in top_exprs]
    
    t0 = time.time()
    batch_results = ev.batch_evaluate(formulas, stock_pool=pool, horizon=5, max_workers=8)
    elapsed = time.time() - t0
    print(f"  Complete: {elapsed:.1f}s ({elapsed/len(batch_results):.1f}s avg)")
    
    pool_results = []
    for i, ri in enumerate(batch_results):
        m = ri.metrics if hasattr(ri, 'metrics') else {}
        pool_results.append({
            "name": names[i] if i < len(names) else f"var_{i}",
            "family": families[i] if i < len(families) else "unknown",
            "expression": formulas[i] if i < len(formulas) else "",
            "rank_ic": m.get("rank_ic", 0) or 0,
            "ic_ir": m.get("ic_ir", 0) or 0,
            "sharpe": m.get("sharpe", 0) or 0,
            "turnover": m.get("turnover", 1.0) or 1.0,
            "metric_path": m.get("metric_path", "mock"),
        })
    
    full_pool = [r for r in pool_results if r['metric_path'] == 'full']
    mock_pool = [r for r in pool_results if r['metric_path'] == 'mock']
    print(f"  Full: {len(full_pool)}/{len(pool_results)}  Mock: {len(mock_pool)}")
    
    full_pool.sort(key=lambda r: -abs(r['rank_ic']))
    print(f"\n  Top 10 on {pool}:")
    print(f"  {'Name':30s} {'IC':>8s} {'ICIR':>8s} {'TO':>6s}")
    for r in full_pool[:10]:
        print(f"  {r['name']:30s} {r['rank_ic']:8.4f} {r['ic_ir']:8.4f} {r['turnover']:5.2f}")
    
    all_crosspool_results[pool] = pool_results

# Build cross-pool comparison
csi500_results = {r['name']: r for r in full_results}
print(f"\n\n{'='*80}")
print(f"  CROSS-POOL COMPARISON (CSI500 Top 25)")
print(f"{'='*80}")
print(f"  {'Name':28s} {'CSI500':>8s} {'CSI1000':>8s} {'CSI2000':>8s} {'HS300':>8s}  {'AvgIC':>8s}  {'Family':12s}")
print(f"  {'-'*80}")
crosspool_data = {}
for n, f, e in top_exprs:
    csi500_ic = csi500_results.get(n, {}).get('rank_ic', 0)
    ics = {'csi500': csi500_ic}
    for pool in POOLS:
        pool_res = all_crosspool_results.get(pool, [])
        match = next((r for r in pool_res if r['name'] == n), None)
        ics[pool] = match['rank_ic'] if match and match['metric_path'] == 'full' else None
    
    valid_ics = [v for v in ics.values() if v is not None]
    avg_ic = sum(valid_ics) / len(valid_ics) if valid_ics else 0
    
    print(f"  {n:28s} {ics['csi500']:8.4f} {ics.get('csi1000', 0) or 0:8.4f} {ics.get('csi2000', 0) or 0:8.4f} {ics.get('hs300', 0) or 0:8.4f}  {avg_ic:8.4f}  {f:12s}")
    crosspool_data[n] = {'csi500': ics['csi500'], 'csi1000': ics.get('csi1000'), 'csi2000': ics.get('csi2000'), 'hs300': ics.get('hs300'), 'avg_ic': avg_ic, 'family': f}

out_path = os.path.join(OUTPUT_DIR, "zhihu_v4_crosspool.json")
with open(out_path, 'w') as f:
    json.dump({
        "generated_at": datetime.now().isoformat(),
        "n_pools": 4,
        "pools": ['csi500', 'csi1000', 'csi2000', 'hs300'],
        "top_expressions": top_exprs,
        "csi500_full": {r['name']: {k: r[k] for k in ['rank_ic', 'ic_ir', 'sharpe', 'turnover', 'family']} for r in full_results if r['metric_path'] == 'full'},
        "crosspool": {p: {r['name']: {k: r[k] for k in ['rank_ic', 'ic_ir', 'sharpe', 'turnover', 'family', 'metric_path']} for r in results_pool} for p, results_pool in all_crosspool_results.items()},
        "comparison": crosspool_data,
    }, f, indent=2, ensure_ascii=False)

print(f"\n  Saved: {out_path}")
print(f"  Done.")
