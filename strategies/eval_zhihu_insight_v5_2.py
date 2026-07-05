#!/usr/bin/env python3
"""Zhihu article factor mining — v5.2 ultimate fine-tuning.

Focuses on:
  1. Fine-grid triple orthogonal: narrow+exit+boll at 0.02 step resolution
  2. Extreme weight search: n5+exit below 0.35 for CSI2000
  3. Long-window n40+exit for HS300 
  4. N10+exit fine grid for CSI500
  5. Cross-pool verification: run best v5.1 variants at all horizons

Usage:
  python strategies/eval_zhihu_insight_v5_2.py --pool all --horizon 5,10,20 --workers 8
"""
import sys, os, json, time, warnings
from datetime import datetime

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "zhihu_v5_2")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def generate_all_variants():
    """Generate all v5.2 variants."""
    v = {}
    
    # Core signal definitions (reused)
    core_n5 = "zscore(negate(div(ts_mean(high-low,5), ts_mean(close,5))))"
    core_n10 = "zscore(negate(div(ts_mean(high-low,10), ts_mean(close,10))))"
    core_n30 = "zscore(negate(div(ts_mean(high-low,30), ts_mean(close,30))))"
    core_n40 = "zscore(negate(div(ts_mean(high-low,40), ts_mean(close,40))))"
    orth_exit = "zscore(negate(div(volume, ts_mean(volume, 10))) * zscore(div(close, ts_mean(close, 40))))"
    orth_boll = "zscore(negate(div(close - boll_lower(20, 2), ts_mean(close, 20))))"
    
    # -----------------------------------------------------------------
    # Family A: Fine-grid triple orthogonal (narrow+exit+boll)
    #   CSI1000/CSI2000 sweet spot: narrow=0.28-0.50, exit=boll split
    #   v5.1 showed equal(0.33/0.33/0.34) is best
    #   Now test: 0.28/0.36/0.36, 0.30/0.35/0.35, 0.32/0.34/0.34,
    #             0.34/0.33/0.33, 0.36/0.32/0.32, 0.38/0.31/0.31,
    #             0.42/0.29/0.29, 0.44/0.28/0.28, 0.46/0.27/0.27,
    #             0.48/0.26/0.26
    # -----------------------------------------------------------------
    a = []
    # Fine grid: narrow 0.28-0.50 step 0.02, exit=boll equal split
    narrow_weights = [0.28, 0.30, 0.32, 0.34, 0.36, 0.38, 0.42, 0.44, 0.46, 0.48]
    for w_n in narrow_weights:
        w_remaining = 1.0 - w_n
        w_e = round(w_remaining / 2, 4)
        w_b = round(w_remaining / 2, 4)
        name = f"v52a_triple_n{w_n:.2f}"
        expr = f"rank({w_n}*{core_n5} + {w_e}*{orth_exit} + {w_b}*{orth_boll})"
        a.append((name, expr))
    
    # Also test narrow slightly > 0.50 (beyond what v5.1 tested)
    for w_n in [0.52, 0.55, 0.58]:
        w_remaining = 1.0 - w_n
        w_e = round(w_remaining / 2, 4)
        w_b = round(w_remaining / 2, 4)
        name = f"v52a_triple_n{w_n:.2f}"
        expr = f"rank({w_n}*{core_n5} + {w_e}*{orth_exit} + {w_b}*{orth_boll})"
        a.append((name, expr))
    
    # And test asymmetric triples where exit > boll
    triples_asym = [
        (0.30, 0.50, 0.20, "exit_heavy"),
        (0.30, 0.20, 0.50, "boll_heavy"),
        (0.35, 0.45, 0.20, "exit_heavy2"),
        (0.35, 0.20, 0.45, "boll_heavy2"),
        (0.40, 0.40, 0.20, "exit_heavy3"),
    ]
    for w_n, w_e, w_b, lbl in triples_asym:
        name = f"v52a_triple_{lbl}"
        expr = f"rank({w_n}*{core_n5} + {w_e}*{orth_exit} + {w_b}*{orth_boll})"
        a.append((name, expr))
    
    v['a_triple_fine'] = a

    # -----------------------------------------------------------------
    # Family B: Extreme Narrow+Exit for CSI2000
    #   v5.1 showed 0.35 > 0.40 > ... > 0.95 monotonically
    #   Test below 0.35: 0.30, 0.25, 0.20, 0.15
    # -----------------------------------------------------------------
    b = []
    for w_n in [0.20, 0.25, 0.30]:
        w_e = round(1.0 - w_n, 2)
        name = f"v52b_n5exit_w{w_n:.2f}v{w_e:.2f}"
        expr = f"rank({w_n}*{core_n5} + {w_e}*{orth_exit})"
        b.append((name, expr))
    
    # Also test N10+Exit for CSI2000 at extreme weights
    for w_n in [0.30, 0.40, 0.50]:
        w_e = round(1.0 - w_n, 2)
        name = f"v52b_n10exit_w{w_n:.2f}v{w_e:.2f}"
        expr = f"rank({w_n}*{core_n10} + {w_e}*{orth_exit})"
        b.append((name, expr))
    
    # N30+Exit for CSI2000 (longer narrow might work better at long horizon)
    for w_n in [0.40, 0.50]:
        w_e = round(1.0 - w_n, 2)
        name = f"v52b_n30exit_w{w_n:.2f}v{w_e:.2f}"
        expr = f"rank({w_n}*{core_n30} + {w_e}*{orth_exit})"
        b.append((name, expr))
    
    v['b_extreme_n5_exit'] = b

    # -----------------------------------------------------------------
    # Family C: Long-window + Exit for HS300
    #   v5.1 h=10 showed n30exit_w0.80v0.20 (IC=0.1189)
    #   Now test n40+exit at fine weights
    # -----------------------------------------------------------------
    c = []
    for w_n in [0.75, 0.78, 0.82, 0.85, 0.88, 0.92]:
        w_e = round(1.0 - w_n, 2)
        name = f"v52c_n40exit_w{w_n:.2f}v{w_e:.2f}"
        expr = f"rank({w_n}*{core_n40} + {w_e}*{orth_exit})"
        c.append((name, expr))
    
    # N30+Exit at fine weights for HS300
    for w_n in [0.75, 0.78, 0.82, 0.85]:
        w_e = round(1.0 - w_n, 2)
        name = f"v52c_n30exit_w{w_n:.2f}v{w_e:.2f}"
        expr = f"rank({w_n}*{core_n30} + {w_e}*{orth_exit})"
        c.append((name, expr))
    
    v['c_long_exit_hs300'] = c

    # -----------------------------------------------------------------
    # Family D: N10+Exit fine grid for CSI500
    #   v5.1 showed IC peak around 0.6/0.4
    #   Test finer resolution around 0.55-0.75
    # -----------------------------------------------------------------
    d = []
    for w_n in [0.55, 0.58, 0.62, 0.68, 0.72]:
        w_e = round(1.0 - w_n, 2)
        name = f"v52d_n10exit_w{w_n:.2f}v{w_e:.2f}"
        expr = f"rank({w_n}*{core_n10} + {w_e}*{orth_exit})"
        d.append((name, expr))
    
    v['d_n10_exit_csi500'] = d

    # -----------------------------------------------------------------
    # Family E: Best v5.1 variants at cross-pool (verification set)
    #   Take the top 3 variants from v5.1 that worked across pools
    # -----------------------------------------------------------------
    e = []
    # Cross-pool proven variants (from v5.1 results)
    best_exprs = [
        ("v52e_triple_equal", f"rank({0.33}*{core_n5} + {0.33}*{orth_exit} + {0.34}*{orth_boll})"),
        ("v52e_triple_low_n", f"rank({0.40}*{core_n5} + {0.30}*{orth_exit} + {0.30}*{orth_boll})"),
        ("v52e_n5exit_w0.35v0.65", f"rank({0.35}*{core_n5} + {0.65}*{orth_exit})"),
        ("v52e_n5exit_w0.40v0.60", f"rank({0.40}*{core_n5} + {0.60}*{orth_exit})"),
        ("v52e_n5exit_w0.50v0.50", f"rank({0.50}*{core_n5} + {0.50}*{orth_exit})"),
        ("v52e_n10exit_w0.60v0.40", f"rank({0.60}*{core_n10} + {0.40}*{orth_exit})"),
        ("v52e_n30exit_w0.50v0.50", f"rank({0.50}*{core_n30} + {0.50}*{orth_exit})"),
        ("v52e_n30exit_w0.80v0.20", f"rank({0.80}*{core_n30} + {0.20}*{orth_exit})"),
    ]
    v['e_cross_pool_best'] = best_exprs

    return v


def compute_v5_benchmark(pool, horizon):
    """Return v5.1 best IC for this pool/horizon."""
    v51_path = f"output/zhihu_v5_1/zhihu_v51_{pool}_h{horizon}.json"
    if os.path.exists(v51_path):
        data = json.load(open(v51_path))
        full = [r for r in data['results'] if r['metric_path'] == 'full']
        if full:
            return sorted(full, key=lambda x: -x['rank_ic'])[0]['rank_ic']
    return 0.0


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="all", help="Pool or 'all'")
    parser.add_argument("--horizon", default="5,10,20", help="Comma-separated horizons")
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2025-06-01")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    pools = ['csi500', 'csi1000', 'csi2000', 'hs300'] if args.pool == 'all' else [args.pool]
    horizons = [int(h) for h in args.horizon.split(',')]

    for pool in pools:
        for horizon in horizons:
            print("=" * 90)
            print(f"  Zhihu v5.2 — pool={pool} h={horizon}")
            print(f"  Period: {args.start} ~ {args.end}")
            print("=" * 90)

            print("\nGenerating variants...")
            families = generate_all_variants()

            all_variants = []
            for fname, fexprs in families.items():
                for name, expr in fexprs:
                    all_variants.append((fname, name, expr))

            print(f"\nPer-family:")
            for fname, count in sorted([(f, len(families[f])) for f in families], key=lambda x: -x[1]):
                print(f"  {fname}: {count}")
            print(f"Total: {len(all_variants)}")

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
                           horizon=horizon, use_mock_fallback=True)
            print(f"  Evaluator: {time.time()-t0:.1f}s")

            print(f"\nEvaluating {len(formulas)} variants h={horizon}...")
            t0 = time.time()
            results = ev.batch_evaluate(formulas, stock_pool=pool, horizon=horizon, max_workers=args.workers)
            elapsed = time.time() - t0
            print(f"  Done: {elapsed:.1f}s")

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

            out_path = os.path.join(OUTPUT_DIR, f"zhihu_v52_{pool}_h{horizon}.json")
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

            v51_best = compute_v5_benchmark(pool, horizon)

            print(f"\n{'='*90}")
            print(f"  RESULTS: pool={pool} h={horizon}")
            print(f"  Full: {len(full_results)}/{len(output_results)}  Mock: {len(mock_results)}")
            print(f"  v5.1 baseline: {v51_best:.4f}")
            print(f"{'='*90}")

            if full_results:
                print(f"\n  Top 15 by |IC|:")
                for d in full_results[:15]:
                    print(f"  {d['name'][:35]:<35s} {d['family'][:14]:<14s} IC={d['rank_ic']:7.4f} IR={d['ic_ir']:7.4f} Sharpe={d['sharpe']:7.4f} TO={d['turnover']:.3f}")

                best_ic = full_results[0]['rank_ic']
                best_name = full_results[0]['name']

                l2 = sum(1 for r in full_results if abs(r['rank_ic']) >= 0.08)
                print(f"  L2(≥0.08): {l2}/{len(full_results)}")
                print(f"  Best IC: {best_ic:.4f} ({best_name})")
                print(f"  vs v5.1: {best_ic - v51_best:+.4f}")
                print(f"  Beat v5.1? {'✓' if best_ic > v51_best else '✗'}")

            print(f"\n  Saved: {out_path}")

    # Cross-pool summary
    if len(pools) > 1 and len(horizons) > 1:
        print("\n" + "=" * 90)
        print("  V5.2 CROSS-POOL x CROSS-HORIZON SUMMARY")
        print("=" * 90)
        header = f"  {'Pool':<12s}"
        for h2 in horizons:
            header += f" {'h='+str(h2):>10s} {'v5.1':>8s} {'Δ':>8s}"
        print(header)
        for pool2 in pools:
            row = f"  {pool2:<12s}"
            for h2 in horizons:
                v51 = compute_v5_benchmark(pool2, h2)
                v52_path = os.path.join(OUTPUT_DIR, f"zhihu_v52_{pool2}_h{h2}.json")
                if os.path.exists(v52_path):
                    d2 = json.load(open(v52_path))
                    full2 = [r for r in d2['results'] if r['metric_path'] == 'full']
                    if full2:
                        best2 = sorted(full2, key=lambda x: -x['rank_ic'])[0]['rank_ic']
                        row += f" {best2:>10.4f} {v51:>8.4f} {best2-v51:>+8.4f}"
                    else:
                        row += f" {'N/A':>10s} {v51:>8.4f} {'N/A':>8s}"
                else:
                    row += f" {'N/A':>10s} {v51:>8.4f} {'N/A':>8s}"
            print(row)


if __name__ == "__main__":
    main()
