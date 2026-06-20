#!/usr/bin/env python3
"""Long-horizon validation for top zhihu v4 factor expressions.

Evaluates CSI500 top 25 expressions at h=10 and h=20.
"""
import sys, os, json, time, warnings
from datetime import datetime

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

V4_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "output", "zhihu_v4")
V4_PATH = os.path.join(V4_DIR, "zhihu_v4_csi500_h5.json")
OUTPUT_DIR = V4_DIR

with open(V4_PATH) as f:
    v4_data = json.load(f)

results = v4_data['results']
full_results = [r for r in results if r['metric_path'] == 'full']
full_results.sort(key=lambda r: -abs(r['rank_ic']))

seen = set()
top_exprs = []  # list of (name, family, expression)
for r in full_results:
    if r['expression'] not in seen:
        seen.add(r['expression'])
        top_exprs.append((r['name'], r['family'], r['expression']))
    if len(top_exprs) >= 25:
        break

print(f"Top 25 expressions extracted from CSI500 v4 results")
for n, f, e in top_exprs:
    print(f"  {n:30s} [{f:15s}] {e[:50]}...")

# Build h=5 baseline dict: name -> rank_ic
h5_baseline = {}
for r in results:
    if r['expression'] in seen and r['metric_path'] == 'full':
        h5_baseline[r['name']] = r['rank_ic']

from qsearch.engine.evaluator import Evaluator
from qsearch.data.provider import DataProvider

dp = DataProvider()
HORIZONS = [10, 20]
all_results = {}

for h in HORIZONS:
    print(f"\n{'='*60}")
    print(f"  Evaluating on CSI500 h={h}")
    print(f"{'='*60}")
    
    ev = Evaluator(data_provider=dp, universe="csi500",
                   start_date="2024-01-01", end_date="2025-06-01",
                   horizon=h, use_mock_fallback=True)
    
    formulas = [e for _, _, e in top_exprs]
    names = [n for n, _, _ in top_exprs]
    families = [f for _, f, _ in top_exprs]
    
    t0 = time.time()
    batch_results = ev.batch_evaluate(formulas, stock_pool="csi500", horizon=h, max_workers=8)
    elapsed = time.time() - t0
    print(f"  Elapsed: {elapsed:.1f}s")
    
    # Convert AlphaEntry -> dict
    indexed = {}
    for i, ri in enumerate(batch_results):
        m = ri.metrics if hasattr(ri, 'metrics') else {}
        name = names[i] if i < len(names) else f"var_{i}"
        indexed[name] = {
            'rank_ic': m.get("rank_ic", 0) or 0,
            'ic_ir': m.get("ic_ir", 0) or 0,
            'sharpe': m.get("sharpe", 0) or 0,
            'turnover': m.get("turnover", 1.0) or 1.0,
            'family': families[i] if i < len(families) else "unknown",
            'metric_path': m.get("metric_path", "mock"),
        }
    
    all_results[h] = indexed
    
    # Print sorted full-eval results
    full_this = {n: r for n, r in indexed.items() if r['metric_path'] == 'full'}
    sorted_results = sorted(full_this.items(), key=lambda x: -abs(x[1]['rank_ic']))
    mock_count = sum(1 for r in indexed.values() if r['metric_path'] == 'mock')
    print(f"  Full: {len(full_this)}/{len(indexed)}  Mock: {mock_count}")
    
    if sorted_results:
        print(f"\n  Top 15 at h={h}:")
        print(f"  {'Name':30s} {'Family':15s} {'IC':>8s} {'ICIR':>8s} {'Sharpe':>8s} {'TO':>6s}")
        print(f"  {'─'*80}")
        for name, r in sorted_results[:15]:
            print(f"  {name[:28]:30s} {r['family'][:13]:15s} {r['rank_ic']:8.4f} {r['ic_ir']:8.4f} {r['sharpe']:8.4f} {r['turnover']:5.2f}")
        
        # Compare with h=5 baseline
        print(f"\n  Comparison with h=5 baseline (top 10):")
        print(f"  {'Name':25s} {'h5':>8s} → {'h'+str(h):>8s} | {'Δ':>8s}")
        for name, r in sorted_results[:10]:
            h5_ic = h5_baseline.get(name, 999)
            if h5_ic == 999:
                print(f"  {name[:25]:25s}  (no h5 baseline)")
                continue
            delta = r['rank_ic'] - h5_ic
            arrow = "▲" if delta > 0.005 else ("▼" if delta < -0.005 else "→")
            print(f"  {name[:25]:25s} {h5_ic:8.4f} → {r['rank_ic']:8.4f} | {delta:+8.4f} {arrow}")
    else:
        print(f"  No full-eval results at h={h}")

# Save results
output = {
    'generated_at': datetime.now().isoformat(),
    'config': {'pool': 'csi500', 'horizons': HORIZONS, 'n_expressions': len(top_exprs)},
    'top_expressions': [{'name': n, 'family': f, 'expression': e} for n, f, e in top_exprs],
    'h5_baseline': h5_baseline,
    'results': all_results,
}
out_path = os.path.join(OUTPUT_DIR, 'zhihu_v4_longhorizon.json')
with open(out_path, 'w') as f:
    json.dump(output, f, indent=2, ensure_ascii=False)

print(f"\n{'='*60}")
print(f"  LONG-HORIZON SUMMARY")
print(f"{'='*60}")
for h in HORIZONS:
    idx = all_results[h]
    full_this = {n: r for n, r in idx.items() if r['metric_path'] == 'full'}
    if not full_this:
        print(f"  h={h}: No full evaluation results")
        continue
    vals = list(full_this.values())
    avg_ic = sum(abs(r['rank_ic']) for r in vals) / len(vals)
    pos_count = sum(1 for r in vals if r['rank_ic'] > 0)
    neg_count = sum(1 for r in vals if r['rank_ic'] < 0)
    top_item = max(full_this.items(), key=lambda x: abs(x[1]['rank_ic']))
    print(f"  h={h}: avg|IC|={avg_ic:.4f} | pos/neg={pos_count}/{neg_count} | top={top_item[0]} IC={top_item[1]['rank_ic']:.4f}")
    
    # Improvement vs h=5
    if h5_baseline:
        improved = sum(1 for n, r in full_this.items() if n in h5_baseline and r['rank_ic'] > h5_baseline[n])
        worsened = sum(1 for n, r in full_this.items() if n in h5_baseline and r['rank_ic'] < h5_baseline[n])
        print(f"  vs h=5: {improved} improved, {worsened} worsened")

print(f"\nSaved: {out_path}")
