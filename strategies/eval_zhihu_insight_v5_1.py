#!/usr/bin/env python3
"""Zhihu article factor mining — v5.1 fine-tuning.

Targets gaps identified in v5 analysis:
  1. Fine weight grid for orthogonal pairs (Narrow+Exit, Narrow+Boll)
  2. Long-window Narrow+Exit for HS300
  3. Pure narrow window sweep (25-60d)
  4. Triple orthogonal: Narrow+Exit+Boll

Usage:
  python strategies/eval_zhihu_insight_v5_1.py --pool csi500 --horizon 5 --workers 8
  python strategies/eval_zhihu_insight_v5_1.py --pool all --horizon 5 --workers 8
"""
import sys, os, json, time, warnings
from datetime import datetime

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "zhihu_v5_1")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def generate_v51_variants():
    """Generate v5.1 fine-tuning variants."""
    variants = {}

    # Core signals used throughout
    core_n5 = "zscore(negate(div(ts_mean(high-low,5), ts_mean(close,5))))"
    core_n10 = "zscore(negate(div(ts_mean(high-low,10), ts_mean(close,10))))"
    core_n20 = "zscore(negate(div(ts_mean(high-low,20), ts_mean(close,20))))"
    core_n30 = "zscore(negate(div(ts_mean(high-low,30), ts_mean(close,30))))"
    orth_exit = "zscore(negate(div(volume, ts_mean(volume, 10))) * zscore(div(close, ts_mean(close, 40))))"
    orth_boll = "zscore(negate(div(close - boll_lower(20, 2), ts_mean(close, 20))))"

    # =========================================================
    # A1: Fine-grid Narrow(5d) + Exit
    #   Target pools: CSI1000, CSI2000 (where exit adds most value)
    #   Observed: lower narrow weight = higher IC in small/mid caps
    # =========================================================
    a1 = []
    for w_n in [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]:
        w_e = round(1.0 - w_n, 2)
        e = f"rank({w_n}*{core_n5} + {w_e}*{orth_exit})"
        a1.append((f"v51a_n5exit_w{w_n:.2f}v{w_e:.2f}", e))
    variants['a1_n5_exit'] = a1

    # =========================================================
    # A2: Fine-grid Narrow(10d) + Exit
    #   Target pools: CSI500 (where pure narrow already strong)
    # =========================================================
    a2 = []
    for w_n in [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]:
        w_e = round(1.0 - w_n, 2)
        e = f"rank({w_n}*{core_n10} + {w_e}*{orth_exit})"
        a2.append((f"v51a_n10exit_w{w_n:.2f}v{w_e:.2f}", e))
    variants['a2_n10_exit'] = a2

    # =========================================================
    # A3: Fine-grid Narrow(5d) + Boll
    #   Target pools: All (boll showed high IC_IR in v5)
    # =========================================================
    a3 = []
    for w_n in [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]:
        w_b = round(1.0 - w_n, 2)
        e = f"rank({w_n}*{core_n5} + {w_b}*{orth_boll})"
        a3.append((f"v51a_n5boll_w{w_n:.2f}v{w_b:.2f}", e))
    variants['a3_n5_boll'] = a3

    # =========================================================
    # B1: Long-window Narrow(20d,30d) + Exit
    #   Target pools: HS300, CSI500 (longer windows)
    # =========================================================
    b1 = []
    for core_n, nlab in [(core_n20, 'n20'), (core_n30, 'n30')]:
        for w_n in [0.50, 0.60, 0.70, 0.80, 0.90, 0.95]:
            w_e = round(1.0 - w_n, 2)
            e = f"rank({w_n}*{core_n} + {w_e}*{orth_exit})"
            b1.append((f"v51b_{nlab}exit_w{w_n:.2f}v{w_e:.2f}", e))
    variants['b1_long_exit'] = b1

    # =========================================================
    # B2: Long-window Narrow(30d) + Boll
    #   Target: HS300
    # =========================================================
    b2 = []
    for w_n in [0.70, 0.80, 0.90, 0.95]:
        w_b = round(1.0 - w_n, 2)
        e = f"rank({w_n}*{core_n30} + {w_b}*{orth_boll})"
        b2.append((f"v51b_n30boll_w{w_n:.2f}v{w_b:.2f}", e))
    variants['b2_n30_boll'] = b2

    # =========================================================
    # C: Pure narrow window sweep (closing gaps: 25,35,45,50,55,60)
    #   Target: HS300 (narrow_40d is best, but is 35/45/50 better?)
    # =========================================================
    c = []
    for w in [25, 35, 45, 50, 55, 60]:
        e = f"rank(zscore(negate(div(ts_mean(high-low,{w}), ts_mean(close,{w})))))"
        c.append((f"v51c_narrow_{w}d", e))
    variants['c_narrow_sweep'] = c

    # =========================================================
    # D: Triple orthogonal: Narrow + Exit + Boll
    # =========================================================
    d = []
    triples = [
        (0.50, 0.25, 0.25, 'bal'),
        (0.40, 0.30, 0.30, 'low_n'),
        (0.60, 0.20, 0.20, 'high_n'),
        (0.70, 0.15, 0.15, 'vhigh_n'),
        (0.33, 0.33, 0.34, 'equal'),
    ]
    for w_n, w_e, w_b, label in triples:
        e = f"rank({w_n}*{core_n5} + {w_e}*{orth_exit} + {w_b}*{orth_boll})"
        d.append((f"v51d_triple_{label}", e))
    variants['d_triple'] = d

    # =========================================================
    # E: Hybrid additive-multiplicative
    #   Narrow + Exit as additive base, crash as multiplicative boost
    #   expr = rank(zscore(narrow+exit) * zscore(crash))
    # =========================================================
    e = []
    crash_sig = "zscore(negate(ts_min(returns, 15)) * negate(ts_mean(turnover_rate_f, 5)))"
    e.append(("v51e_add_n5exit_mul_crash",
        f"rank(zscore(0.6*{core_n5} + 0.4*{orth_exit}) * {crash_sig})"))
    e.append(("v51e_add_narrow_mul_exit",
        f"rank({core_n5} * {orth_exit})"))
    variants['e_hybrid'] = e

    # =========================================================
    # F: Narrow(5d) + Industry-neutralized reversal + Exit
    #   Triple with indneu reversal for small caps
    # =========================================================
    f = []
    rev_sig = "zscore(negate(indneutralize(zscore(ts_mean(returns, 20)), industry)))"
    for w_n, w_r, w_e in [(0.4, 0.3, 0.3), (0.3, 0.4, 0.3), (0.5, 0.25, 0.25)]:
        e = f"rank({w_n}*{core_n5} + {w_r}*{rev_sig} + {w_e}*{orth_exit})"
        f.append((f"v51f_nar_rev_exit_w{w_n:.0f}{w_r:.0f}{w_e:.0f}", e))
    variants['f_nar_rev_exit'] = f

    return variants


def compute_v4_benchmark(pool):
    """Return v4 best IC for this pool, or fall back."""
    v4_benchmarks = {'csi500': 0.0815, 'csi1000': 0.0976, 'csi2000': 0.1146, 'hs300': 0.0924}
    return v4_benchmarks.get(pool, 0.08)


def compute_v5_benchmark(pool):
    """Return v5 best IC for this pool."""
    v5_path = f"output/zhihu_v5/zhihu_v5_{pool}_h5.json"
    if os.path.exists(v5_path):
        data = json.load(open(v5_path))
        full = [r for r in data['results'] if r['metric_path'] == 'full']
        if full:
            return sorted(full, key=lambda x: -x['rank_ic'])[0]['rank_ic']
    return 0.0


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Zhihu insight v5.1 fine-tuning")
    parser.add_argument("--pool", default="csi500", help="Pool or 'all'")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2025-06-01")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--families", default="all")
    args = parser.parse_args()

    if args.pool == "all":
        pools = ['csi500', 'csi1000', 'csi2000', 'hs300']
    else:
        pools = [args.pool]

    for pool in pools:
        print("=" * 90)
        print(f"  Zhihu Insight v5.1 — pool={pool} h={args.horizon}")
        print(f"  Period: {args.start} ~ {args.end}")
        print("=" * 90)

        print("\nGenerating v5.1 variants...")
        families = generate_v51_variants()

        # Flatten
        all_variants = []
        for fname, fexprs in families.items():
            for name, expr in fexprs:
                all_variants.append((fname, name, expr))

        print(f"\nPer-family counts:")
        total = 0
        for fname, count in sorted(
            [(f, len(families[f])) for f in families], key=lambda x: -x[1]
        ):
            print(f"  {fname}: {count}")
            total += count
        print(f"Total: {total} variants")

        names = [n for _, n, _ in all_variants]
        formulas = [e for _, _, e in all_variants]
        families_ref = [f for f, _, _ in all_variants]

        print("\nInitializing evaluator...")
        from qsearch.engine.evaluator import Evaluator
        from qsearch.data.provider import DataProvider

        t0 = time.time()
        dp = DataProvider()
        print(f"  DataProvider: {time.time()-t0:.1f}s")

        t0 = time.time()
        ev = Evaluator(data_provider=dp, universe=pool,
                       start_date=args.start, end_date=args.end,
                       horizon=args.horizon, use_mock_fallback=True)
        print(f"  Evaluator: {time.time()-t0:.1f}s")

        print(f"\nEvaluating {len(formulas)} variants...")
        t0 = time.time()
        results = ev.batch_evaluate(formulas, stock_pool=pool, horizon=args.horizon, max_workers=args.workers)
        elapsed = time.time() - t0
        print(f"  Complete: {elapsed:.1f}s")

        output_results = []
        for i, result_info in enumerate(results):
            m = result_info.metrics if hasattr(result_info, 'metrics') else {}
            d = {
                "name": names[i] if i < len(names) else f"var_{i}",
                "family": families_ref[i] if i < len(families_ref) else "unknown",
                "expression": formulas[i] if i < len(formulas) else "",
                "rank_ic": m.get("rank_ic", 0) or 0,
                "ic_ir": m.get("ic_ir", 0) or 0,
                "sharpe": m.get("sharpe", 0) or 0,
                "turnover": m.get("turnover", 1.0) or 1.0,
                "metric_path": m.get("metric_path", "mock"),
            }
            output_results.append(d)

        out_path = os.path.join(OUTPUT_DIR, f"zhihu_v51_{pool}_h{args.horizon}.json")
        with open(out_path, "w") as f:
            json.dump({
                "generated_at": datetime.now().isoformat(),
                "config": vars(args),
                "n_variants": len(output_results),
                "results": output_results,
            }, f, indent=2, ensure_ascii=False)

        full_results = [r for r in output_results if r['metric_path'] == 'full']
        full_results.sort(key=lambda r: -abs(r['rank_ic']))
        mock_results = [r for r in output_results if r['metric_path'] == 'mock']

        v4_best = compute_v4_benchmark(pool)
        v5_best = compute_v5_benchmark(pool)

        print(f"\n{'='*90}")
        print(f"  RESULTS: pool={pool} h={args.horizon}")
        print(f"  Full eval: {len(full_results)}/{len(output_results)}  Mock: {len(mock_results)}")
        print(f"  v4 baseline: {v4_best:.4f}")
        print(f"  v5 baseline: {v5_best:.4f}")
        print(f"{'='*90}")

        if full_results:
            print(f"\n  Top 20 by |IC|:")
            print(f"  {'Name':<35s} {'Family':<15s} {'IC':>8s} {'ICIR':>8s} {'Sharpe':>8s} {'TO':>6s}")
            print(f"  {'─'*80}")
            for d in full_results[:20]:
                print(f"  {d['name'][:33]:<35s} {d['family'][:13]:<15s} {d['rank_ic']: 8.4f} {d['ic_ir']: 8.4f} {d['sharpe']: 8.4f} {d['turnover']:5.2f}")

            best_ic = full_results[0]['rank_ic']
            best_name = full_results[0]['name']

            l0 = sum(1 for r in full_results if abs(r['rank_ic']) >= 0.02)
            l1 = sum(1 for r in full_results if abs(r['rank_ic']) >= 0.05)
            l2 = sum(1 for r in full_results if abs(r['rank_ic']) >= 0.08)

            print(f"\n  Quality:")
            print(f"    L0 pass (|IC|>=0.02): {l0}/{len(full_results)}")
            print(f"    L1 pass (|IC|>=0.05): {l1}/{len(full_results)}")
            print(f"    L2 pass (|IC|>=0.08): {l2}/{len(full_results)}")
            print(f"    Best IC: {best_ic:.4f} ({best_name})")
            print(f"    vs v4 best: {best_ic - v4_best:+.4f}")
            print(f"    vs v5 best: {best_ic - v5_best:+.4f}")
            beat_v5 = "✓" if best_ic > v5_best else "✗"
            print(f"    Beat v5? {beat_v5}")

        print(f"\n  Saved: {out_path}")
        print()

    if len(pools) > 1:
        # Cross-pool summary
        print("\n" + "=" * 90)
        print("  CROSS-POOL SUMMARY")
        print("=" * 90)
        print(f"  {'Pool':<12s} {'v5 Best':>10s} {'v5.1 Best':>10s} {'Diff':>10s} {'Beat?':>6s}")
        print(f"  {'─'*48}")
        for pool in pools:
            v5_best = compute_v5_benchmark(pool)
            fp = os.path.join(OUTPUT_DIR, f"zhihu_v51_{pool}_h{args.horizon}.json")
            if os.path.exists(fp):
                data = json.load(open(fp))
                full = [r for r in data['results'] if r['metric_path'] == 'full']
                if full:
                    v51_best = sorted(full, key=lambda x: -x['rank_ic'])[0]['rank_ic']
                    beat = "✓" if v51_best > v5_best else "✗"
                    print(f"  {pool:<12s} {v5_best:>10.4f} {v51_best:>10.4f} {v51_best-v5_best:>+10.4f} {beat:>6s}")


if __name__ == "__main__":
    main()
