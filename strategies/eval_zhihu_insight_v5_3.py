#!/usr/bin/env python3
"""Zhihu article factor mining — v5.3 final gaps.

Fills remaining gaps identified in v5.2 analysis:
  1. Exit signal parameter optimization (vol_window, prc_window)
  2. Reversal + fine weight grid (Narrow + Reversal + Exit)
  3. EMA narrow (ewma) vs SMA narrow comparison
  4. Multiplicative signal interactions (product)
  5. Decay_linear narrow (WMA) alternative
  6. Best v5.2 + optimized exit

Usage:
  python strategies/eval_zhihu_insight_v5_3.py --pool csi2000 --horizon 20 --workers 8
  python strategies/eval_zhihu_insight_v5_3.py --pool all --horizon 20 --workers 8
  python strategies/eval_zhihu_insight_v5_3.py --pool all --horizon 5,10,20 --workers 8
"""
import sys, os, json, time, warnings
from datetime import datetime

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "zhihu_v5_3")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def make_exit(vol_win=None, prc_win=None):
    """Generate exit signal expression with parameterized windows."""
    v = vol_win if vol_win is not None else 10
    p = prc_win if prc_win is not None else 40
    return f"zscore(negate(div(volume, ts_mean(volume, {v}))) * zscore(div(close, ts_mean(close, {p}))))"


def make_narrow(win=5, use_ema=False):
    """Generate narrow signal expression."""
    if use_ema:
        return f"zscore(negate(div(ema(high-low, {win}), ema(close, {win}))))"
    else:
        return f"zscore(negate(div(ts_mean(high-low,{win}), ts_mean(close,{win}))))"


def make_reversal():
    """Generate industry-neutralized reversal signal."""
    return "zscore(negate(indneutralize(zscore(ts_mean(returns, 20)), industry)))"


def make_boll_lower():
    return "zscore(negate(div(close - boll_lower(20, 2), ts_mean(close, 20))))"


def generate_all_variants():
    """Generate all v5.3 variants."""
    v = {}

    # Pool-specific narrow defaults (from v5.2 best)
    pool_config = {
        'csi2000': {'n_win': 5, 'n_weight': 0.20},
        'csi1000': {'n_win': 5, 'n_weight': 0.30},
        'hs300':   {'n_win': 40, 'n_weight': 0.75},
        'csi500':  {'n_win': 30, 'n_weight': 0.50},
    }

    # =====================================================================
    # Family A: Exit parameter sweep
    #   Sweep vol_window × prc_window with pool-specific narrow settings
    # =====================================================================
    a = []
    for pool_name, pcfg in pool_config.items():
        n = pcfg['n_win']
        w = pcfg['n_weight']
        core_n = make_narrow(n)
        for vol_w in [5, 10, 20, 30]:
            for prc_w in [20, 40, 60]:
                exit_sig = make_exit(vol_w, prc_w)
                name = f"v53a_{pool_name}_n{n}w{w:.2f}_v{vol_w}p{prc_w}"
                expr = f"rank({w}*{core_n} + {round(1-w,2)}*{exit_sig})"
                a.append((name, expr, pool_name))
    v['a_exit_sweep'] = a

    # =====================================================================
    # Family B: Narrow + Reversal + Exit fine grid
    #   For CSI2000 and CSI1000 (where reversal showed v5.1 value)
    # =====================================================================
    b = []
    for pool_name in ['csi2000', 'csi1000']:
        n = pool_config[pool_name]['n_win']
        core_n = make_narrow(n)
        rev_sig = make_reversal()
        weight_combos = [
            (0.20, 0.40, 0.40, "exit_heavy"),
            (0.25, 0.35, 0.40, "balanced"),
            (0.30, 0.30, 0.40, "v51_best"),
            (0.30, 0.35, 0.35, "high_rev"),
            (0.35, 0.30, 0.35, "high_nar"),
            (0.20, 0.30, 0.50, "exit_extreme"),
        ]
        for w_n, w_r, w_e, label in weight_combos:
            exit_sig = make_exit()  # default parameters
            name = f"v53b_{pool_name}_nar{w_n:.0f}rev{w_r:.0f}exit{w_e:.0f}_{label}"
            expr = f"rank({w_n}*{core_n} + {w_r}*{rev_sig} + {round(1-w_n-w_r,2)}*{exit_sig})"
            b.append((name, expr, pool_name))
    v['b_reversal_fine'] = b

    # =====================================================================
    # Family C: EMA narrow + exit
    #   For HS300 (where narrow is strongest signal)
    # =====================================================================
    c = []
    for ema_win in [5, 10, 20, 40]:
        ema_n = make_narrow(ema_win, use_ema=True)
        sma_n = make_narrow(ema_win, use_ema=False)
        exit_sig = make_exit()
        for w_n in [0.70, 0.85]:
            w_e = round(1 - w_n, 2)
            # EMA version
            name_ema = f"v53c_ema_n{ema_win}_w{w_n:.0f}"
            expr_ema = f"rank({w_n}*{ema_n} + {w_e}*{exit_sig})"
            c.append((name_ema, expr_ema, 'hs300'))
            # SMA version for comparison (same params)
            name_sma = f"v53c_sma_n{ema_win}_w{w_n:.0f}"
            expr_sma = f"rank({w_n}*{sma_n} + {w_e}*{exit_sig})"
            c.append((name_sma, expr_sma, 'hs300'))
    v['c_ema_narrow'] = c

    # =====================================================================
    # Family D: Multiplicative (non-linear) combos
    #   For all pools
    # =====================================================================
    d = []
    for pool_name in ['csi2000', 'csi1000', 'hs300', 'csi500']:
        n = pool_config[pool_name]['n_win']
        w = pool_config[pool_name]['n_weight']
        core_n = make_narrow(n)
        exit_sig = make_exit()
        boll_sig = make_boll_lower()

        d.append((f"v53d_{pool_name}_n_mul_exit",
                  f"rank({core_n} * {exit_sig})", pool_name))
        d.append((f"v53d_{pool_name}_n_add_n_mul_exit",
                  f"rank(zscore({w}*{core_n} + {round(1-w,2)}*({core_n} * {exit_sig})))", pool_name))
        d.append((f"v53d_{pool_name}_n_mul_exit_mul_boll",
                  f"rank({core_n} * {exit_sig} * {boll_sig})", pool_name))
        d.append((f"v53d_{pool_name}_n_add_exit_mul_boll",
                  f"rank(zscore({w}*{core_n} + {round(1-w,2)}*{exit_sig}) * {boll_sig})", pool_name))
    v['d_multiplicative'] = d

    # =====================================================================
    # Family E: Decay linear (WMA) narrow + exit
    #   For HS300 (alternative weighting to SMA/EMA)
    # =====================================================================
    e = []
    for dl_win in [5, 10, 20]:
        dl_n = f"zscore(negate(div(decay_linear(high-low, {dl_win}), decay_linear(close, {dl_win}))))"
        exit_sig = make_exit()
        for w_n in [0.70, 0.85]:
            w_e = round(1 - w_n, 2)
            name = f"v53e_dl_n{dl_win}_w{w_n:.0f}"
            expr = f"rank({w_n}*{dl_n} + {w_e}*{exit_sig})"
            e.append((name, expr, 'hs300'))
    v['e_decay_linear'] = e

    # =====================================================================
    # Family F: v5.2 best with optimized exit (use best exit params from A)
    #   These placeholders will use default exit; the sweep will reveal best
    # =====================================================================
    f = []
    f.append(("v53f_hs300_n40exit_opt",
              f"rank(0.75*{make_narrow(40)} + 0.25*{make_exit(10, 40)})", 'hs300'))
    f.append(("v53f_csi2000_n5exit_opt",
              f"rank(0.20*{make_narrow(5)} + 0.80*{make_exit(10, 40)})", 'csi2000'))
    f.append(("v53f_csi1000_triple_opt",
              f"rank(0.30*{make_narrow(5)} + 0.50*{make_exit(10, 40)} + 0.20*{make_boll_lower()})", 'csi1000'))
    f.append(("v53f_csi500_n30exit_opt",
              f"rank(0.50*{make_narrow(30)} + 0.50*{make_exit(10, 40)})", 'csi500'))
    v['f_v52_optimized'] = f

    # =====================================================================
    # Family G: Best v5.2 factors re-verified + h=20 pure narrow for HS300
    #   Cross-validation of known best factors
    # =====================================================================
    g = []
    # HS300 pure narrow (v5.1 best was 45d)
    for n_win in [40, 45, 50]:
        g.append((f"v53g_hs300_narrow_{n_win}d",
                  f"rank({make_narrow(n_win)})", 'hs300'))
    # CSI2000 pure exit (extreme)
    exit_sig = make_exit()
    g.append(("v53g_csi2000_pure_exit",
              f"rank({exit_sig})", 'csi2000'))
    # CSI1000 pure exit
    g.append(("v53g_csi1000_pure_exit",
              f"rank({exit_sig})", 'csi1000'))
    v['g_cross_val'] = g

    return v


def get_pool_variants(families, pool_name):
    """Extract variants for a specific pool from all families."""
    result = []
    for fname, fexprs in families.items():
        for item in fexprs:
            name, expr, pool = item
            if pool == pool_name:
                result.append((fname, name, expr))
    return result


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="all", help="Pool or 'all'")
    parser.add_argument("--horizon", default="20", help="Comma-separated horizons")
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2025-06-01")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    pools = ['csi500', 'csi1000', 'csi2000', 'hs300'] if args.pool == 'all' else [args.pool]
    horizons = [int(h) for h in args.horizon.split(',')]

    all_families = generate_all_variants()

    # Pool mapping for display
    pool_labels = {
        'csi500': 'CSI500', 'csi1000': 'CSI1000',
        'csi2000': 'CSI2000', 'hs300': 'HS300',
    }

    for pool in pools:
        for horizon in horizons:
            print("=" * 90)
            print(f"  Zhihu v5.3 — pool={pool} h={horizon}")
            print(f"  Period: {args.start} ~ {args.end}")
            print("=" * 90)

            print("\nGenerating pool-specific variants...")
            pool_variants = get_pool_variants(all_families, pool)

            print(f"\nPer-family:")
            fcounts = {}
            for fname, _, _ in pool_variants:
                fcounts[fname] = fcounts.get(fname, 0) + 1
            for fname, count in sorted(fcounts.items(), key=lambda x: -x[1]):
                print(f"  {fname}: {count}")
            print(f"Total variants: {len(pool_variants)}")

            names = [n for _, n, _ in pool_variants]
            formulas = [e for _, _, e in pool_variants]
            families_ref = [f for f, _, _ in pool_variants]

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

            out_path = os.path.join(OUTPUT_DIR, f"zhihu_v53_{pool}_h{horizon}.json")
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

            # Load v5.2 baseline
            v52_path = f"output/zhihu_v5_2/zhihu_v52_{pool}_h{horizon}.json"
            v52_best = 0.0
            if os.path.exists(v52_path):
                d52 = json.load(open(v52_path))
                full52 = [r for r in d52['results'] if r['metric_path'] == 'full']
                if full52:
                    v52_best = sorted(full52, key=lambda x: -x['rank_ic'])[0]['rank_ic']

            print(f"\n{'='*90}")
            print(f"  RESULTS: pool={pool} h={horizon}")
            print(f"  Full: {len(full_results)}/{len(output_results)}  Mock: {len(mock_results)}")
            print(f"  v5.2 baseline: {v52_best:.4f}")
            print(f"{'='*90}")

            if full_results:
                print(f"\n  Top 20 by |IC|:")
                for d in full_results[:20]:
                    print(f"  {d['name'][:38]:<38s} {d['family'][:16]:<16s} IC={d['rank_ic']:7.4f} IR={d['ic_ir']:7.4f} Sharpe={d['sharpe']:7.4f} TO={d['turnover']:.3f}")

                best_ic = full_results[0]['rank_ic']
                best_name = full_results[0]['name']

                l2 = sum(1 for r in full_results if abs(r['rank_ic']) >= 0.08)
                print(f"  L2(≥0.08): {l2}/{len(full_results)}")
                print(f"  Best IC: {best_ic:.4f} ({best_name})")
                print(f"  vs v5.2: {best_ic - v52_best:+.4f}")
                print(f"  Beat v5.2? {'✓' if best_ic > v52_best else '✗'}")

            print(f"\n  Saved: {out_path}")

    # Cross-pool summary
    if len(pools) > 1 and len(horizons) > 1:
        print("\n" + "=" * 90)
        print("  V5.3 CROSS-POOL × CROSS-HORIZON SUMMARY")
        print("=" * 90)
        header = f"  {'Pool':<12s}"
        for h2 in horizons:
            header += f" {'h='+str(h2):>10s} {'v5.2':>8s} {'Δ':>8s}"
        print(header)
        for pool2 in pools:
            row = f"  {pool2:<12s}"
            for h2 in horizons:
                v52_path = os.path.join(f"output/zhihu_v5_2/zhihu_v52_{pool2}_h{h2}.json")
                v53_path = os.path.join(OUTPUT_DIR, f"zhihu_v53_{pool2}_h{h2}.json")
                v52_best = 0.0
                if os.path.exists(v52_path):
                    d = json.load(open(v52_path))
                    full = [r for r in d['results'] if r['metric_path'] == 'full']
                    if full:
                        v52_best = sorted(full, key=lambda x: -x['rank_ic'])[0]['rank_ic']
                if os.path.exists(v53_path):
                    d = json.load(open(v53_path))
                    full = [r for r in d['results'] if r['metric_path'] == 'full']
                    if full:
                        v53_best = sorted(full, key=lambda x: -x['rank_ic'])[0]['rank_ic']
                        row += f" {v53_best:>10.4f} {v52_best:>8.4f} {v53_best-v52_best:>+8.4f}"
                    else:
                        row += f" {'N/A':>10s} {v52_best:>8.4f} {'N/A':>8s}"
                else:
                    row += f" {'N/A':>10s} {v52_best:>8.4f} {'N/A':>8s}"
            print(row)

    # If only one pool/horizon, still show the best with context
    if len(pools) == 1 and len(horizons) == 1:
        pool = pools[0]
        horizon = horizons[0]
        v53_path = os.path.join(OUTPUT_DIR, f"zhihu_v53_{pool}_h{horizon}.json")
        if os.path.exists(v53_path):
            d = json.load(open(v53_path))
            full = [r for r in d['results'] if r['metric_path'] == 'full']
            if full:
                best = sorted(full, key=lambda x: -x['rank_ic'])[0]
                v52_path = f"output/zhihu_v5_2/zhihu_v52_{pool}_h{horizon}.json"
                v52_best = 0.0
                if os.path.exists(v52_path):
                    d52 = json.load(open(v52_path))
                    full52 = [r for r in d52['results'] if r['metric_path'] == 'full']
                    if full52:
                        v52_best = sorted(full52, key=lambda x: -x['rank_ic'])[0]['rank_ic']
                print(f"\n{'='*60}")
                print(f"  BEST: {best['name']}")
                print(f"  IC={best['rank_ic']:.4f} (vs v5.2: {best['rank_ic']-v52_best:+.4f})")
                print(f"  IR={best['ic_ir']:.4f} Sharpe={best['sharpe']:.4f} TO={best['turnover']:.3f}")
                print(f"  Expression: {best['expression'][:150]}")


if __name__ == "__main__":
    main()
