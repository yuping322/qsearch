#!/usr/bin/env python3
"""Final optimization: 120-day drawdown + crash weight sweep, cross-pool/cross-horizon validation."""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "zhihu_push")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def C1(): return "zscore(ts_mean(returns,20) * negate(ts_std(returns,15)))"
def C2(): return "zscore(negate(div(volume,ts_mean(volume,5))) * zscore(div(close,ts_mean(close,180))))"
def C4e2_120():
    """C4e2 but with 120-day drawdown instead of 20-day"""
    return "zscore(negate(ts_min(returns,3)) + negate(ts_delta(close,120)/ts_mean(close,120)) + negate(ts_mean(turnover_rate_f,5)))"
def BW(): return "zscore(negate(div(sub(boll_upper(15,2), boll_lower(15,2)), ts_mean(close,15))))"
CRASH = "negate(ts_corr(returns,qvix_300,20))"

# Also keep the original C4e2 (20-day) for comparison
def C4e2_20():
    return "zscore(negate(ts_min(returns,3)) + negate(ts_delta(close,20)/ts_mean(close,20)) + negate(ts_mean(turnover_rate_f,5)))"


def run(variants, pool, h, label):
    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider
    try:
        dp = DataProvider()
        ev = Evaluator(data_provider=dp, universe=pool,
                       start_date="2024-01-01", end_date="2025-06-01",
                       horizon=h, use_mock_fallback=True)
    except Exception as e:
        ev = Evaluator(use_mock_fallback=True)
    names = [n for n, e in variants]
    formulas = [e for n, e in variants]
    t0 = time.time()
    results = ev.batch_evaluate(formulas, stock_pool=pool, horizon=h, max_workers=8)
    elapsed = time.time() - t0
    output = []
    for i, r in enumerate(results):
        m = r.metrics if hasattr(r, 'metrics') else {}
        output.append({
            "name": names[i],
            "rank_ic": m.get("rank_ic", 0) or 0,
            "ic_ir": m.get("ic_ir", 0) or 0,
            "sharpe": m.get("sharpe", 0) or 0,
            "turnover": m.get("turnover", 1.0) or 1.0,
            "metric_path": m.get("metric_path", "mock")
        })
    full = [r for r in output if r.get('metric_path') == 'full']
    full.sort(key=lambda x: -x['rank_ic'])
    print("  [%s] %s h=%d  %d/%d  %ds" % (label, pool, h, len(full), len(output), elapsed))
    for r in full:
        print("    %-30s IC=%7.4f IR=%7.4f TO=%7.4f" % (r['name'][:28], r['rank_ic'], r['ic_ir'], r['turnover']))
    return output

def gen_sweep():
    """120-day drawdown + crash weight sweep on csi1000"""
    c1, c2, c4_120, bw = C1(), C2(), C4e2_120(), BW()
    
    # Baseline on csi1000: 20-day drawdown (P_c1_c2p180_c4e_bw from earlier)
    c4_20 = C4e2_20()
    
    variants = [
        ("ref_20dd", "rank(0.35*%s + 0.30*%s + 0.20*%s + 0.15*%s)" % (c1, c2, c4_20, bw)),
        ("baseline_120dd", "rank(0.35*%s + 0.30*%s + 0.20*%s + 0.15*%s)" % (c1, c2, c4_120, bw)),
    ]
    
    # Crash weight sweep on top of 120dd version
    for crash_w in [0.03, 0.05, 0.07, 0.10, 0.15]:
        # Adjust proportionally: reduce C1/C2/C4 by (1-crash_w) relative to their shares
        scale = 1.0 - crash_w
        orig_total = 0.35 + 0.30 + 0.20 + 0.15  # = 1.0
        w1 = 0.35 * scale
        w2 = 0.30 * scale
        w4 = 0.20 * scale
        wb = 0.15 * scale
        variants.append(("crash%03d_120dd" % (crash_w*100),
            "rank(%f*%s + %f*%s + %f*%s + %f*%s + %f*%s)" % (w1, c1, w2, c2, w4, c4_120, wb, bw, crash_w, CRASH)))
    
    return variants


def main():
    print("\n%s" % ("=" * 70))
    print("  FINAL OPTIMIZATION: 120-day drawdown + crash weight sweep")
    print("%s" % ("=" * 70))
    
    all_results = {}
    
    # Step 1: Sweep on csi1000 (where 120dd shines)
    print("\n--- Step 1: Weight Sweep on csi1000 h=20 ---")
    r1 = run(gen_sweep(), "csi1000", 20, "sweep_csi1000")
    all_results["sweep_csi1000"] = r1
    
    # Step 2: Sweep on csi2000 (primary pool)
    print("\n--- Step 2: Weight Sweep on csi2000 h=20 ---")
    r2 = run(gen_sweep(), "csi2000", 20, "sweep_csi2000")
    all_results["sweep_csi2000"] = r2
    
    # Step 3: Best crash weight from sweep -> cross-pool/cross-horizon
    # Find best crash weight on csi2000 (primary pool concern)
    full_r2 = [r for r in r2 if r.get('metric_path') == 'full']
    full_r2.sort(key=lambda x: -x['rank_ic'])
    
    # Find the best crash variant (not baseline)
    best_csi2000 = [r for r in full_r2 if r['name'] != 'ref_20dd' and r['name'] != 'baseline_120dd']
    best_csi2000_name = best_csi2000[0]['name'] if best_csi2000 else 'crash005_120dd'
    best_csi2000_ic = best_csi2000[0]['rank_ic'] if best_csi2000 else 0
    
    # Also find best on csi1000
    full_r1 = [r for r in r1 if r.get('metric_path') == 'full']
    full_r1.sort(key=lambda x: -x['rank_ic'])
    best_csi1000 = [r for r in full_r1 if r['name'] != 'ref_20dd' and r['name'] != 'baseline_120dd']
    best_csi1000_name = best_csi1000[0]['name'] if best_csi1000 else 'crash005_120dd'
    best_csi1000_ic = best_csi1000[0]['rank_ic'] if best_csi1000 else 0
    
    print("\n  Best on csi2000: %s  IC=%.4f" % (best_csi2000_name if best_csi2000 else "none", best_csi2000_ic))
    print("  Best on csi1000: %s  IC=%.4f" % (best_csi1000_name if best_csi1000 else "none", best_csi1000_ic))
    
    # Step 3: Cross-validation on best variant(s)
    best_for_cv = best_csi2000_name
    c1, c2, c4_120, bw = C1(), C2(), C4e2_120(), BW()
    
    # Find the formula for the best variant
    formula_map = {r['name']: r['expression'] for r in full_r2 + full_r1}
    
    print("\n--- Step 3: Cross-Pool Validation (best on each pool's best variant) ---")
    
    # Test both leaders across all pools
    test_variants = []
    for vname in ['ref_20dd', 'baseline_120dd']:
        # Add best crash variants
        for crash_w in [0.05, 0.07, 0.10, 0.15]:
            v = [r for r in (r2 + r1) if r['name'] == ('crash%03d_120dd' % (crash_w*100))]
            if v:
                test_variants.append((v[0]['name'], v[0]['expression']))
    
    # Deduplicate
    seen = set()
    uniq = []
    for n, e in test_variants:
        if e not in seen:
            seen.add(e)
            uniq.append((n, e))
    
    for pool in ["hs300", "csi500", "csi1000", "csi2000"]:
        r = run(uniq[:6], pool, 20, "xpool_final")
        all_results["xpool_%s" % pool] = r
    
    print("\n--- Step 4: Cross-Horizon (csi2000, best variant) ---")
    for h in [5, 10]:
        r = run(uniq[:6], "csi2000", h, "xhorizon_final")
        all_results["xhorizon_h%d" % h] = r
    
    # Save all
    out_file = os.path.join(OUTPUT_DIR, "zhihu_push6_final_best.json")
    with open(out_file, "w") as f:
        json.dump({"generated_at": datetime.now().isoformat(), "results": all_results}, f, indent=2)
    print("\n  Saved:", out_file)
    print("Done!")

if __name__ == '__main__':
    main()
