#!/usr/bin/env python3
"""Evaluate top Zhihu factors on csi500 for fair comparison with existing factors.

Tests:
  1. Best individual signals (from deep2 + rank_zscore composites)
  2. Best composites (dual, triple, quad)
  3. Industry-neutralized versions
  4. Market-aware versions (using amount/volume as size proxy)
  5. Full rank(zscore(s1)+zscore(s2)+...) pattern
"""
import sys, os, json, time, warnings
from datetime import datetime

warnings.filterwarnings("ignore")
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output", "zhihu_mutate")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def build_formulas():
    """Build all formula variants to test."""
    formulas = []
    descriptions = []

    # === Part 1: Best individual signals (rank(zscore()) normalized) ===
    signals = [
        ("lto5", "negate(ts_mean(turnover_rate_f, 5))"),
        ("lto10", "negate(ts_mean(turnover_rate_f, 10))"),
        ("narr5", "negate(ts_mean(high-low, 5) / ts_mean(close, 5))"),
        ("narr10", "negate(ts_mean(high-low, 10) / ts_mean(close, 10))"),
        ("lvol8", "negate(ts_std(returns, 8))"),
        ("lvol5", "negate(ts_std(returns, 5))"),
        ("osold8", "negate(ts_min(returns, 8))"),
        ("dd60", "negate(div(close, ts_max(close, 60)) - 1)"),
    ]
    for name, expr in signals:
        formulas.append(f"rank(zscore({expr}))")
        descriptions.append(f"rz_{name}")

    # === Part 2: Best composites from previous rounds ===
    best_duals = [
        ("dual_lto5_narr5", f"rank(zscore({signals[0][1]}) + zscore({signals[2][1]}))"),
        ("dual_lto10_narr5", f"rank(zscore({signals[1][1]}) + zscore({signals[2][1]}))"),
        ("dual_lto5_narr10", f"rank(zscore({signals[0][1]}) + zscore({signals[3][1]}))"),
        ("dual_lto5_lvol8", f"rank(zscore({signals[0][1]}) + zscore({signals[4][1]}))"),
        ("dual_lto10_lvol8", f"rank(zscore({signals[1][1]}) + zscore({signals[4][1]}))"),
    ]
    for name, expr in best_duals:
        formulas.append(expr)
        descriptions.append(name)

    best_triples = [
        ("triple_lto5_lvol5_narr5", f"rank(zscore({signals[0][1]}) + zscore({signals[5][1]}) + zscore({signals[2][1]}))"),
    ]
    for name, expr in best_triples:
        formulas.append(expr)
        descriptions.append(name)

    # === Part 3: Industry-neutralized versions ===
    for name, expr in signals[:5]:  # top 5 signals
        f = f"indneutralize(rank(zscore({expr})), industry)"
        formulas.append(f)
        descriptions.append(f"ind_{name}")

    # Industry-neutralized composites
    for _, expr in best_duals[:3]:
        f = f"indneutralize({expr}, industry)"
        formulas.append(f)
        descriptions.append(f"ind_{_}")

    # === Part 4: Market-aware (amount proxy) ===
    # Use amount as a rough size proxy: negate(amount_rank) = favor small caps
    for name, expr in signals[:3]:
        # rank(zscore(signal) + zscore(negate(amount_rank)))
        f = f"rank(zscore({expr}) + zscore(negate(rank(amount))))"
        formulas.append(f)
        descriptions.append(f"size_{name}")

    # Also try negate(amount) as size adjustment
    f = f"rank(zscore(negate(rank(amount))))"
    formulas.append(f)
    descriptions.append("rz_size_only")

    # === Part 5: Rank-based (not zscore) composites for comparison ===
    # These match the "existing factor" pattern more closely:
    # rank(zscore(sig1) + zscore(sig2))  ← already tested above
    # Now test rank(zscore(sig1)) + rank(zscore(sig2))  ← different!
    f = f"rank(zscore({signals[0][1]})) + rank(zscore({signals[2][1]}))"
    formulas.append(f)
    descriptions.append("rank_add_lto5_narr5")

    return formulas, descriptions


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--pools", type=str, default="csi500")
    args = parser.parse_args()

    pools = [p.strip() for p in args.pools.split(",")]

    formulas, descriptions = build_formulas()
    print(f"Building verification formulas: {len(formulas)} total")
    for d, f in zip(descriptions, formulas):
        print(f"  {d:30s} | {f[:80]}")

    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider

    dp = DataProvider()
    all_results = {}

    for pool in pools:
        t0 = time.time()
        ev = Evaluator(data_provider=dp, universe=pool,
                       start_date="2024-01-01", end_date="2025-06-01",
                       horizon=5, use_mock_fallback=True)
        print(f"\nEvaluator init ({pool}): {time.time()-t0:.1f}s")

        t0 = time.time()
        res = ev.batch_evaluate(formulas, stock_pool=pool, horizon=5, max_workers=args.workers)
        eval_time = time.time() - t0

        pool_res = []
        for i, r in enumerate(res):
            m = r.metrics if hasattr(r, "metrics") else {}
            pool_res.append({
                "ic": m.get("rank_ic", 0) or 0,
                "ir": m.get("ic_ir", 0) or 0,
                "sharpe": m.get("sharpe", 0) or 0,
                "to": m.get("turnover", 1.0) or 1.0,
                "mp": m.get("metric_path", "mock"),
            })

        all_results[pool] = pool_res
        n_full = sum(1 for r in pool_res if r["mp"] == "full")
        print(f"  {pool}: {n_full}/{len(pool_res)} full evals in {eval_time:.1f}s")

    # Print results
    print(f"\n{'='*80}")
    print(f"  CSI500 VERIFICATION RESULTS")
    print(f"{'='*80}")
    print(f"  {'Desc':<30s} {'IC':>8s} {'IR':>8s} {'Sharpe':>8s} {'TO':>6s}")
    print(f"  {'─'*65}")

    ranked = []
    for i, (desc, formula) in enumerate(zip(descriptions, formulas)):
        r = all_results[pools[0]][i]
        if r["mp"] == "full":
            ranked.append((abs(r["ic"]), r["ic"], r["ir"], r["sharpe"], r["to"], desc, formula))

    ranked.sort(key=lambda x: -x[0])

    for _, ic, ir, sharpe, to, desc, formula in ranked:
        print(f"  {desc:<30s} {ic:+8.4f} {ir:+8.4f} {sharpe:+8.4f} {to:6.3f}")
        print(f"  {'':>30s} {formula[:70]}")

    # Save
    output = {
        "generated_at": datetime.now().isoformat(),
        "pools": pools,
        "n_formulas": len(formulas),
        "ranked": [
            {"desc": desc, "formula": formulas[i],
             "ic": all_results[pool][i]["ic"],
             "ir": all_results[pool][i]["ir"],
             "sharpe": all_results[pool][i]["sharpe"],
             "to": all_results[pool][i]["to"]}
            for i, desc in enumerate(descriptions)
            for pool in pools
            if all_results[pool][i]["mp"] == "full"
        ][:len(descriptions)]  # only keep first N (one per desc)
    }

    out_path = os.path.join(OUTPUT_DIR, "zhihu_csi500_verification.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {out_path}")

    # Compare with existing factors
    print(f"\n{'='*80}")
    print(f"  COMPARISON WITH EXISTING TOP FACTORS (csi500)")
    print(f"{'='*80}")
    master_path = os.path.join(PROJECT_ROOT, "output", "theme_eval", "factor_master_report.json")
    if os.path.exists(master_path):
        with open(master_path) as f:
            master = json.load(f)
        existing_csi500 = [f for f in master["top_30"] if f.get("pool") == "csi500"]
        if existing_csi500:
            print(f"  {'Factor':<35s} {'IC':>8s} {'IR':>8s} {'TO':>6s}")
            print(f"  {'─'*60}")
            for f in existing_csi500[:10]:
                print(f"  {f['factor'][:33]:<35s} {f['rank_ic']:>8.4f} {f['ic_ir']:>8.4f} {f['turnover']:>6.3f}")

    return output


if __name__ == "__main__":
    main()
