#!/usr/bin/env python3
"""Fast sequential runner for zhihu deep2 evaluation.

Pre-warms data cache, then runs evaluate() sequentially (no threading issues).

Usage:
    cd /Users/yuping/Downloads/git/qsearch && .venv/bin/python strategies/run_zhihu_deep2_fast.py --pool csi2000 --horizon 5 --max-variants 400 --workers 4
"""
import sys, os, json, time, warnings, argparse
from datetime import datetime
from collections import OrderedDict

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "zhihu_mutate")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Import the deep2 families
import importlib.util
spec = importlib.util.spec_from_file_location("deep2", os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_zhihu_deep2.py"))
deep2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(deep2)


def main():
    parser = argparse.ArgumentParser(description="Fast deep2 runner")
    parser.add_argument("--pool", default="csi2000", choices=["csi500", "csi1000", "csi2000", "hs300"])
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2025-06-01")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-variants", type=int, default=200)
    args = parser.parse_args()

    print(f"Generating variants (max={args.max_variants})...")
    families = deep2.generate_all_variants()
    all_variants = []
    for fname, fexprs in families.items():
        for e in fexprs:
            all_variants.append((fname, e))
    # Dedup
    seen = set()
    deduped = []
    for fname, e in all_variants:
        if e not in seen:
            seen.add(e)
            deduped.append((fname, e))
    all_variants = deduped
    print(f"Total generated: {len(all_variants)} unique variants")
    for fname, count in sorted([(f, len(families[f])) for f in families], key=lambda x: -x[1]):
        print(f"  {fname}: {count}")

    # Limit variants
    if args.max_variants > 0 and len(all_variants) > args.max_variants:
        n_per_family = max(1, args.max_variants // len(families))
        selected = []
        for fname in families:
            fexprs = [(f, e) for f, e in all_variants if f == fname]
            selected.extend(fexprs[:n_per_family])
        remaining = args.max_variants - len(selected)
        if remaining > 0:
            extras = [(f, e) for f, e in all_variants if (f, e) not in selected]
            selected.extend(extras[:remaining])
        all_variants = selected[:args.max_variants]
        print(f"  Selected {len(all_variants)} for evaluation")

    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider

    t0 = time.time()
    dp = DataProvider()
    ev = Evaluator(data_provider=dp, universe=args.pool,
                   start_date=args.start, end_date=args.end,
                   horizon=args.horizon, use_mock_fallback=True)
    print(f"Evaluator init: {time.time()-t0:.1f}s", flush=True)

    # Pre-warm: evaluate a dummy expression to cache data
    print("Pre-warming data cache...", flush=True)
    t0 = time.time()
    ev.evaluate("rank(zscore(negate(ts_mean(turnover_rate_f, 5))))")
    print(f"Pre-warm done: {time.time()-t0:.1f}s", flush=True)

    formulas = [e for _, e in all_variants]
    families_ref = [f for f, _ in all_variants]

    # Use batch_evaluate with workers=args.workers (works fine since data is pre-warmed)
    t0 = time.time()
    results = ev.batch_evaluate(formulas, stock_pool=args.pool, horizon=args.horizon, max_workers=args.workers)
    elapsed = time.time() - t0
    print(f"Batch evaluate {len(results)} formulas: {elapsed:.1f}s ({elapsed/len(results):.2f}s avg)", flush=True)

    output_results = []
    for i, result_info in enumerate(results):
        m = result_info.metrics if hasattr(result_info, 'metrics') else {}
        d = {
            "name": f"{families_ref[i]}_{i+1}",
            "family": families_ref[i],
            "expression": formulas[i],
            "rank_ic": m.get("rank_ic", 0) or 0,
            "ic_ir": m.get("ic_ir", 0) or 0,
            "sharpe": m.get("sharpe", 0) or 0,
            "turnover": m.get("turnover", 1.0) or 1.0,
            "metric_path": m.get("metric_path", "mock"),
        }
        output_results.append(d)

    out_path = os.path.join(OUTPUT_DIR, f"zhihu_deep2_{args.pool}_h{args.horizon}.json")
    with open(out_path, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "config": vars(args),
            "n_variants": len(output_results),
            "results": output_results,
        }, f, indent=2, ensure_ascii=False)
    print(f"Saved: {out_path}", flush=True)

    # Report
    full_results = [r for r in output_results if r['metric_path'] == 'full']
    full_results.sort(key=lambda r: -abs(r['rank_ic']))
    mock_results = [r for r in output_results if r['metric_path'] == 'mock']

    print(f"\n{'='*90}")
    print(f"  Zhihu Deep-Dive (Fast): pool={args.pool} h={args.horizon}")
    print(f"  Full eval: {len(full_results)}/{len(output_results)}  Mock: {len(mock_results)}")
    print(f"{'='*90}")
    print(f"\n  Top 20 by |IC| (full eval only):")
    print(f"  {'Family':<22s} {'IC':>8s} {'IR':>8s} {'Sharpe':>8s} {'TO':>6s}  {'Expression'}")
    print(f"  {'─'*90}")
    for d in full_results[:20]:
        expr_short = d['expression'][:55].replace('\n', ' ')
        print(f"  {d['family'][:20]:<22s} {d['rank_ic']: 8.4f} {d['ic_ir']: 8.4f} {d['sharpe']: 8.4f} {d['turnover']:5.2f}  {expr_short}")

    print(f"\n  Best per family (full eval, |IC|>=0.02):")
    best_per_family = OrderedDict()
    for d in full_results:
        f = d['family']
        if f not in best_per_family and abs(d['rank_ic']) >= 0.02:
            best_per_family[f] = d
    for f, d in best_per_family.items():
        expr_short = d['expression'][:55].replace('\n', ' ')
        print(f"  {f[:20]:<22s} IC={d['rank_ic']:+.4f} TO={d['turnover']:.2f}  {expr_short}")

    l0_pass = sum(1 for r in full_results if abs(r['rank_ic']) >= 0.02)
    strong = [r for r in full_results if abs(r['rank_ic']) >= 0.04 and r['turnover'] <= 0.15]
    print(f"\n  L0 passes (|IC|>=0.02): {l0_pass}/{len(full_results)}")
    print(f"  Strong (|IC|>=0.04, TO<=0.15): {len(strong)}")
    return output_results


if __name__ == "__main__":
    main()
