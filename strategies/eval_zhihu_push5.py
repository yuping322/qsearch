#!/usr/bin/env python3
"""Zhihu Push Round 5: Cross-validate D1 and weight-optimize crash signal."""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "zhihu_push")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def C1(mw=20, lw=15):
    return "zscore(ts_mean(returns,%d) * negate(ts_std(returns,%d)))" % (mw, lw)

def C2(vol_win=5, prc_win=120):
    return "zscore(negate(div(volume,ts_mean(volume,%d))) * zscore(div(close,ts_mean(close,%d))))" % (vol_win, prc_win)

def C4e2():
    return "zscore(negate(ts_min(returns,3)) + negate(ts_delta(close,20)/ts_mean(close,20)) + negate(ts_mean(turnover_rate_f,5)))"

def BW():
    return "zscore(negate(div(sub(boll_upper(15,2), boll_lower(15,2)), ts_mean(close,15))))"

CRASH = "negate(ts_corr(returns,qvix_300,20))"


def gen_weight_sweep():
    """Sweep crash weight from 0 to 0.15, adjusting other weights proportionally."""
    variants = []
    c1 = C1()
    c2 = C2(5, 180)
    c4 = C4e2()
    bw = BW()
    
    # baseline (no crash)
    variants.append(("R_baseline", 
        "rank(0.35*%s + 0.30*%s + 0.20*%s + 0.15*%s)" % (c1, c2, c4, bw)))
    
    # crash weight 0.03
    variants.append(("R_crash003",
        "rank(0.34*%s + 0.29*%s + 0.19*%s + 0.15*%s + 0.03*%s)" % (c1, c2, c4, bw, CRASH)))
    
    # crash weight 0.05 (what D1 used)
    variants.append(("R_crash005",
        "rank(0.33*%s + 0.28*%s + 0.19*%s + 0.15*%s + 0.05*%s)" % (c1, c2, c4, bw, CRASH)))
    
    # crash weight 0.07
    variants.append(("R_crash007",
        "rank(0.32*%s + 0.28*%s + 0.18*%s + 0.15*%s + 0.07*%s)" % (c1, c2, c4, bw, CRASH)))
    
    # crash weight 0.10
    variants.append(("R_crash010",
        "rank(0.30*%s + 0.27*%s + 0.18*%s + 0.15*%s + 0.10*%s)" % (c1, c2, c4, bw, CRASH)))
    
    # crash weight 0.15
    variants.append(("R_crash015",
        "rank(0.28*%s + 0.25*%s + 0.17*%s + 0.15*%s + 0.15*%s)" % (c1, c2, c4, bw, CRASH)))
    
    return variants


def gen_cross_validation():
    """D1 best variant + variants on other pools and horizons."""
    c1 = C1()
    c2 = C2(5, 180)
    c4 = C4e2()
    bw = BW()
    
    # D1 best from round 4: crash weight 0.05, aggregated by adjusting others proportionally
    # D1 formula: rank(0.35*C1 + 0.30*C2_p180 + 0.20*C4e2 + 0.10*BW + 0.05*crash)
    # Wait, let me check D1 exactly:
    d1 = "rank(0.35*%s + 0.30*%s + 0.20*%s + 0.10*%s + 0.05*negate(ts_corr(returns,qvix_300,20)))" % (c1, c2, c4, bw)
    
    baseline = "rank(0.35*%s + 0.30*%s + 0.20*%s + 0.15*%s)" % (c1, c2, c4, bw)
    
    # Also test with 120-day drawdown replacing C4's 20-day
    c4_ext = "zscore(negate(ts_min(returns,3)) + negate(ts_delta(close,120)/ts_mean(close,120)))"
    b4 = "rank(0.35*%s + 0.30*%s + 0.20*%s + 0.15*%s)" % (c1, c2, c4_ext, bw)
    
    # Try best of all worlds: 120-day drawdown + crash
    d1b4 = "rank(0.35*%s + 0.28*%s + 0.17*%s + 0.15*%s + 0.05*%s)" % (c1, c2, c4_ext, bw, CRASH)
    
    return [("baseline", baseline), ("D1_best_plus_crash", d1), ("B4_120dd", b4), ("D1B4_crash_120dd", d1b4)]


def run_variants(variants, pool, h, label):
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
        print("    %-25s IC=%7.4f IR=%7.4f TO=%7.4f" % (r['name'][:23], r['rank_ic'], r['ic_ir'], r['turnover']))
    
    return output


def main():
    print("\n%s" % ("=" * 70))
    print("  Round 5: Crash Weight Sweep + Cross-Pool/Horizon Validation")
    print("%s" % ("=" * 70))
    
    all_results = {}
    
    # === Phase 1: Weight Sweep (csi2000, h=20) ===
    print("\n--- Weight Sweep (csi2000, h=20) ---")
    ws = run_variants(gen_weight_sweep(), "csi2000", 20, "weightsweep")
    all_results["weight_sweep"] = ws
    
    full_ws = [r for r in ws if r['metric_path'] == 'full']
    full_ws.sort(key=lambda x: -x['rank_ic'])
    best_ws = full_ws[0] if full_ws else None
    best_crash_weight = best_ws['name'] if best_ws else "unknown"
    print("  Best weight: %s  IC=%.4f" % (best_crash_weight, best_ws['rank_ic'] if best_ws else 0))
    
    # === Phase 2: Cross-pool (h=20) ===
    print("\n--- Cross-Pool (h=20, D1 variant) ---")
    cv = gen_cross_validation()
    for pool in ["hs300", "csi500", "csi1000", "csi2000"]:
        r = run_variants(cv, pool, 20, "xpool")
        all_results["xpool_%s" % pool] = r
    
    # === Phase 3: Cross-horizon (csi2000) ===
    print("\n--- Cross-Horizon (csi2000, D1 variant) ---")
    for h in [5, 10, 20]:
        r = run_variants(cv, "csi2000", h, "xhorizon")
        all_results["xhorizon_h%d" % h] = r
    
    # === Summarize ===
    print("\n" + "=" * 60)
    print("  FINAL SUMMARY")
    print("=" * 60)
    
    # Find best overall
    flat = []
    for k, v in all_results.items():
        for r in v:
            if r.get('metric_path') == 'full':
                flat.append((k, r))
    
    # Group by name, average across pools/horizons
    from collections import defaultdict
    by_name = defaultdict(list)
    for k, r in flat:
        by_name[r['name']].append(r)
    
    for name, results in sorted(by_name.items()):
        avg_ic = sum(r['rank_ic'] for r in results) / len(results)
        avg_ir = sum(r['ic_ir'] for r in results) / len(results)
        print("  %-25s avg IC=%.4f  avg IR=%.4f  (n=%d)" % (name, avg_ic, avg_ir, len(results)))
    
    # Save
    out_file = os.path.join(OUTPUT_DIR, "zhihu_push5_final.json")
    with open(out_file, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "results": {k: v for k, v in all_results.items()}
        }, f, indent=2)
    print("\n  Saved:", out_file)
    print("Done!")


if __name__ == '__main__':
    main()
