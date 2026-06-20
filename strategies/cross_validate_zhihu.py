#!/usr/bin/env python3
"""Cross-validate top Zhihu factors across pools, test longer horizons, and build enhanced composites.

Steps:
  1. Cross-validate top ~25 expressions from csi2000 on hs300 and vice versa
  2. Also test on csi1000 for medium-cap validation
  3. Build enhanced composites from best individual signals
  4. Test best factors on longer horizons (h=10, h=20)
"""
import sys, os, json, time, warnings
from datetime import datetime

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "zhihu_mutate")
PREV_RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "zhihu_mutate")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_top_expressions(pool_name, n=25):
    """Load top N expressions by |IC| from a previous run."""
    path = os.path.join(PREV_RESULTS, f"zhihu_deep2_{pool_name}_h5.json")
    if not os.path.exists(path):
        print(f"  WARNING: {path} not found")
        return []
    with open(path) as f:
        data = json.load(f)["results"]
    full = [r for r in data if r["metric_path"] == "full"]
    full.sort(key=lambda r: -abs(r["rank_ic"]))
    top = full[:n]
    print(f"  Loaded top {len(top)} from {pool_name}")
    return top


def run_evaluation(formulas, pool, horizon=5, workers=8, label=""):
    """Evaluate a list of formulas on a given pool/horizon."""
    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider

    t0 = time.time()
    dp = DataProvider()
    ev = Evaluator(data_provider=dp, universe=pool,
                   start_date="2024-01-01", end_date="2025-06-01",
                   horizon=horizon, use_mock_fallback=True)
    print(f"  Init evaluator ({pool} h={horizon}): {time.time()-t0:.1f}s")

    t0 = time.time()
    results = ev.batch_evaluate(formulas, stock_pool=pool, horizon=horizon, max_workers=workers)
    elapsed = time.time() - t0
    print(f"  Evaluated {len(results)} formulas: {elapsed:.1f}s ({elapsed/len(results):.1f}s avg)")

    output = []
    for i, result_info in enumerate(results):
        m = result_info.metrics if hasattr(result_info, "metrics") else {}
        output.append({
            "rank_ic": m.get("rank_ic", 0) or 0,
            "ic_ir": m.get("ic_ir", 0) or 0,
            "sharpe": m.get("sharpe", 0) or 0,
            "turnover": m.get("turnover", 1.0) or 1.0,
            "metric_path": m.get("metric_path", "mock"),
            "expression": formulas[i] if i < len(formulas) else "",
        })
    return output


def build_composites(best_signals):
    """Build enhanced composite factors from best-performing signals."""
    composites = []

    # The best patterns from csi2000 and hs300 analysis:
    # Low turnover works on BOTH pools (positive IC)
    # Low vol works on hs300 (positive IC), mixed on csi2000
    # Industry-neutral reversion works on csi2000 (negative IC)
    # Volatility compression (high-low/close) works on BOTH (negative IC)

    # Pattern 1: Low turnover + low volatility
    for tw in [5, 10]:
        for vw in [5, 8, 10]:
            comp = f"negate(ts_mean(turnover_rate_f, {tw})) + negate(ts_std(returns, {vw}))"
            composites.append(("low_to_low_vol", comp))

    # Pattern 2: Low turnover + oversold (min returns)
    for tw in [5, 10]:
        for ow in [5, 8, 10]:
            comp = f"negate(ts_mean(turnover_rate_f, {tw})) + negate(ts_min(returns, {ow}))"
            composites.append(("low_to_oversold", comp))

    # Pattern 3: Low turnover + narrow range (vol compression)
    for tw in [5, 10]:
        for vw in [5, 10, 20]:
            comp = f"negate(ts_mean(turnover_rate_f, {tw})) + negate(div(ts_mean(high-low,{vw}), ts_mean(close,{vw})))"
            composites.append(("low_to_narrow_range", comp))

    # Pattern 4: Industry-neutral reversion + low turnover
    for rw in [10, 20]:
        for tw in [5, 10]:
            comp = f"add(indneutralize(rank(ts_mean(returns,{rw})), industry), rank(negate(ts_mean(turnover_rate_f,{tw}))))"
            composites.append(("ind_rev_low_to", comp))

    # Pattern 5: Stagnation (low vol) + oversold
    for vw in [5, 8, 10]:
        for ow in [5, 8, 10]:
            comp = f"negate(ts_std(returns,{vw})) + negate(ts_min(returns,{ow}))"
            composites.append(("low_vol_oversold", comp))

    # Pattern 6: Triple combo: low TO + low vol + oversold
    for tw in [5, 10]:
        for vw in [5, 8]:
            for ow in [5, 8]:
                comp = f"add(add(negate(ts_mean(turnover_rate_f,{tw})), negate(ts_std(returns,{vw}))), negate(ts_min(returns,{ow})))"
                composites.append(("triple_defensive", comp))

    # Pattern 7: Rank-based combos (less sensitive to signs)
    for tw in [5, 10]:
        for vw in [5, 8, 10]:
            comp = f"rank(negate(ts_mean(turnover_rate_f,{tw}))) + rank(negate(ts_std(returns,{vw})))"
            composites.append(("rank_low_to_low_vol", comp))

    # Pattern 8: Low vol + oversold + drawdown from high
    for vw in [5, 8]:
        for ow in [5, 8]:
            for hw in [40, 60]:
                comp = f"add(negate(ts_std(returns,{vw})), add(negate(ts_min(returns,{ow})), negate(div(close,ts_max(close,{hw}))-1)))"
                composites.append(("low_vol_oversold_dd", comp))

    # Pattern 9: Narrow range + low turnover (quantitative tightening)
    for vw in [5, 10]:
        for tw in [5, 10]:
            comp = f"negate(div(ts_mean(high-low,{vw}), ts_mean(close,{vw}))) + negate(ts_mean(turnover_rate_f,{tw}))"
            composites.append(("narrow_low_to", comp))

    # Pattern 10: Industry-reversion trend (dragon) + low turnover
    for rw in [10, 20]:
        for tw in [5, 10]:
            for dw in [20, 40]:
                comp = f"add(add(indneutralize(rank(ts_mean(returns,{rw})), industry), indneutralize(rank(ts_delta(close,{dw})), industry)), rank(negate(ts_mean(turnover_rate_f,{tw}))))"
                composites.append(("dragon_low_to", comp))

    print(f"  Generated {len(composites)} composite variants")
    return composites


def analyze_results(results, label=""):
    """Analyze and print summary of evaluation results."""
    full = [r for r in results if r["metric_path"] == "full"]
    if not full:
        print(f"  [{label}] No full evaluations!")
        return full

    full_sorted = sorted(full, key=lambda r: -abs(r["rank_ic"]))

    strong = [r for r in full if abs(r["rank_ic"]) >= 0.04 and r["turnover"] <= 0.15]
    decent = [r for r in full if abs(r["rank_ic"]) >= 0.03 and r["turnover"] <= 0.15]

    print(f"\n  ┌─ Results: {label} ({len(full)} full evals) ──────────────────────")
    print(f"  ├ Strong (|IC|>=0.04, TO<=0.15): {len(strong)}")
    print(f"  ├ Decent (|IC|>=0.03, TO<=0.15): {len(decent)}")
    print(f"  ├ Top 8 by |IC|:")
    for d in full_sorted[:8]:
        print(f"  │   IC={d['rank_ic']:+.6f} IR={d['ic_ir']:+.4f} TO={d['turnover']:.3f}  {d['expression'][:70]}")

    if len(full_sorted) > 8:
        print(f"  │   ... (+{len(full_sorted)-8} more)")
    print(f"  └─────────────────────────────────────────────────────────────")
    return full


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Cross-validate Zhihu factors")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    print("="*80)
    print("  STEP 1: Cross-validate top expressions across pools")
    print("="*80)

    csi2000_top = load_top_expressions("csi2000", 25)
    hs300_top = load_top_expressions("hs300", 25)

    csi2000_exprs = [d["expression"] for d in csi2000_top]
    hs300_exprs = [d["expression"] for d in hs300_top]

    # Also load from previous csi1000 run if exists
    csi1000_path = os.path.join(PREV_RESULTS, "zhihu_mutate_csi1000_h5.json")
    csi1000_top_exprs = []
    if os.path.exists(csi1000_path):
        with open(csi1000_path) as f:
            csi1000_data = json.load(f)["results"]
        csi1000_full = [r for r in csi1000_data if r["metric_path"] == "full"]
        csi1000_full.sort(key=lambda r: -abs(r["rank_ic"]))
        csi1000_top_exprs = [d["expression"] for d in csi1000_full[:25]]
        print(f"  Loaded top {len(csi1000_top_exprs)} from csi1000 previous run")
    else:
        print(f"  No csi1000 previous results found")

    # Cross-validate: csi2000 expressions on hs300
    print(f"\n  --- Cross-validate: csi2000 expressions on hs300 ---")
    cp01_results = run_evaluation(csi2000_exprs, "hs300", horizon=5, workers=args.workers, label="csi2000→hs300")
    cp01_full = analyze_results(cp01_results, "csi2000→hs300")

    # Cross-validate: hs300 expressions on csi2000
    print(f"\n  --- Cross-validate: hs300 expressions on csi2000 ---")
    cp02_results = run_evaluation(hs300_exprs, "csi2000", horizon=5, workers=args.workers, label="hs300→csi2000")
    cp02_full = analyze_results(cp02_results, "hs300→csi2000")

    # Cross-validate: csi2000 expressions on csi1000
    print(f"\n  --- Cross-validate: csi2000 expressions on csi1000 ---")
    cp03_results = run_evaluation(csi2000_exprs, "csi1000", horizon=5, workers=args.workers, label="csi2000→csi1000")
    cp03_full = analyze_results(cp03_results, "csi2000→csi1000")

    # Cross-validate: hs300 expressions on csi1000
    print(f"\n  --- Cross-validate: hs300 expressions on csi1000 ---")
    cp04_results = run_evaluation(hs300_exprs, "csi1000", horizon=5, workers=args.workers, label="hs300→csi1000")
    cp04_full = analyze_results(cp04_results, "hs300→csi1000")

    # Cross-validate csi1000 expressions too if available
    if csi1000_top_exprs:
        print(f"\n  --- Cross-validate: csi1000 expressions on csi2000 ---")
        cp05_results = run_evaluation(csi1000_top_exprs, "csi2000", horizon=5, workers=args.workers, label="csi1000→csi2000")
        cp05_full = analyze_results(cp05_results, "csi1000→csi2000")

        print(f"\n  --- Cross-validate: csi1000 expressions on hs300 ---")
        cp06_results = run_evaluation(csi1000_top_exprs, "hs300", horizon=5, workers=args.workers, label="csi1000→hs300")
        cp06_full = analyze_results(cp06_results, "csi1000→hs300")

    # Cross-pool robust factors
    print(f"\n{'='*80}")
    print("  CROSS-POOL ROBUST FACTORS (work on both csi2000 AND hs300)")
    print(f"{'='*80}")

    all_cp = {"csi2000→hs300": cp01_full, "hs300→csi2000": cp02_full,
              "csi2000→csi1000": cp03_full, "hs300→csi1000": cp04_full}

    expr_perf = {}
    for label, results_list in all_cp.items():
        for r in results_list:
            expr = r["expression"]
            if expr not in expr_perf:
                expr_perf[expr] = {}
            expr_perf[expr][label] = r

    print(f"\n  Expressions with |IC|>=0.02 on BOTH csi2000 and hs300:")
    count_robust = 0
    for expr, perf in sorted(expr_perf.items()):
        ic_hs300 = perf.get("csi2000→hs300", {}).get("rank_ic", 0) or 0
        ic_csi2000 = perf.get("hs300→csi2000", {}).get("rank_ic", 0) or 0

        if abs(ic_hs300) >= 0.02 and abs(ic_csi2000) >= 0.02:
            count_robust += 1
            to_hs300 = perf.get("csi2000→hs300", {}).get("turnover", 1) or 1
            to_csi2000 = perf.get("hs300→csi2000", {}).get("turnover", 1) or 1
            print(f"  [{count_robust:2d}] IC(csi2000)={ic_csi2000:+.4f} IC(hs300)={ic_hs300:+.4f} "
                  f"TO(csi2000)={to_csi2000:.3f} TO(hs300)={to_hs300:.3f}  {expr[:70]}")
    print(f"\n  Total robust at |IC|>=0.02: {count_robust}")

    # STEP 2: Build enhanced composites
    print(f"\n{'='*80}")
    print("  STEP 2: Enhanced Composite Factors")
    print(f"{'='*80}")

    all_best = []
    for d in csi2000_top:
        all_best.append(d["expression"])
    for d in hs300_top:
        if d["expression"] not in all_best:
            all_best.append(d["expression"])

    composites = build_composites(all_best)
    composite_exprs = [e for _, e in composites]

    print(f"\n  Evaluating {len(composite_exprs)} composites on csi2000 (h=5)...")
    comp_csi2000_results = run_evaluation(composite_exprs, "csi2000", horizon=5, workers=args.workers)
    comp_csi2000_full = analyze_results(comp_csi2000_results, "Composites on csi2000")

    print(f"\n  Evaluating {len(composite_exprs)} composites on hs300 (h=5)...")
    comp_hs300_results = run_evaluation(composite_exprs, "hs300", horizon=5, workers=args.workers)
    comp_hs300_full = analyze_results(comp_hs300_results, "Composites on hs300")

    print(f"\n  Evaluating {len(composite_exprs)} composites on csi1000 (h=5)...")
    comp_csi1000_results = run_evaluation(composite_exprs, "csi1000", horizon=5, workers=args.workers)
    comp_csi1000_full = analyze_results(comp_csi1000_results, "Composites on csi1000")

    # STEP 3: Longer horizon tests
    print(f"\n{'='*80}")
    print("  STEP 3: Longer Horizon Tests")
    print(f"{'='*80}")

    all_candidates = []
    seen_exprs = set()
    for d in csi2000_top:
        if d["expression"] not in seen_exprs and abs(d["rank_ic"]) >= 0.06:
            all_candidates.append(d["expression"])
            seen_exprs.add(d["expression"])
    for d in hs300_top:
        if d["expression"] not in seen_exprs and abs(d["rank_ic"]) >= 0.06:
            all_candidates.append(d["expression"])
            seen_exprs.add(d["expression"])

    print(f"\n  Testing {len(all_candidates)} top candidates on h=10 and h=20...")

    horizon_results = {}
    for h in [10, 20]:
        for pool in ["csi2000", "hs300"]:
            results = run_evaluation(all_candidates, pool, horizon=h, workers=args.workers)
            full = analyze_results(results, f"h={h} {pool}")
            horizon_results[f"h{h}_{pool}"] = results

    # Save all results
    print(f"\n{'='*80}")
    print("  STEP 4: Saving results")
    print(f"{'='*80}")

    all_output = {
        "generated_at": datetime.now().isoformat(),
        "steps": {}
    }

    all_output["steps"]["cross_validate"] = {
        "csi2000_on_hs300": cp01_results,
        "hs300_on_csi2000": cp02_results,
        "csi2000_on_csi1000": cp03_results,
        "hs300_on_csi1000": cp04_results,
    }
    if csi1000_top_exprs:
        all_output["steps"]["cross_validate"]["csi1000_on_csi2000"] = cp05_results
        all_output["steps"]["cross_validate"]["csi1000_on_hs300"] = cp06_results

    all_output["steps"]["composites"] = {
        "names": [n for n, _ in composites],
        "expressions": composite_exprs,
        "csi2000": comp_csi2000_results,
        "hs300": comp_hs300_results,
        "csi1000": comp_csi1000_results,
    }

    all_output["steps"]["horizon_tests"] = horizon_results

    out_path = os.path.join(OUTPUT_DIR, "zhihu_cross_validate_and_composites.json")
    with open(out_path, "w") as f:
        json.dump(all_output, f, indent=2, ensure_ascii=False)
    print(f"\n  Results saved to: {out_path}")

    print(f"\n{'='*80}")
    print("  DONE! Summary of top results per step:")
    print(f"{'='*80}")

    all_steps = [
        ("Cross-val csi2000→hs300", cp01_full),
        ("Cross-val hs300→csi2000", cp02_full),
        ("Cross-val csi2000→csi1000", cp03_full),
        ("Cross-val hs300→csi1000", cp04_full),
        ("Composites csi2000", comp_csi2000_full),
        ("Composites hs300", comp_hs300_full),
        ("Composites csi1000", comp_csi1000_full),
    ]
    for step_label, results in all_steps:
        if results:
            full_sorted = sorted(results, key=lambda r: -abs(r["rank_ic"]))
            top = full_sorted[0] if full_sorted else None
            if top:
                print(f"  Best in {step_label}: IC={top['rank_ic']:+.6f} IR={top['ic_ir']:+.4f} TO={top['turnover']:.3f}  {top['expression'][:60]}")

    return all_output


if __name__ == "__main__":
    main()
