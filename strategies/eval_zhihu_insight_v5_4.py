#!/usr/bin/env python3
"""Zhihu article factor mining — v5.4 final validation & bollinger sweep.

Tests:
  1. Best v5.3 CSI2000 (vol=5, prc=60) at h=5, h=10
  2. Best v5.3 HS300 (vol=10, prc=20) at h=5, h=10
  3. Bollinger parameter sweep for CSI1000 triple at h=20
  4. Best CSI2000 + boll triple at h=20
"""
import sys, os, json, time, warnings
from datetime import datetime

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "zhihu_v5_4")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def make_exit(vol_win=10, prc_win=40):
    return f"zscore(negate(div(volume, ts_mean(volume, {vol_win}))) * zscore(div(close, ts_mean(close, {prc_win}))))"


def make_narrow(win=5, use_ema=False):
    if use_ema:
        return f"zscore(negate(div(ema(high-low, {win}), ema(close, {win}))))"
    else:
        return f"zscore(negate(div(ts_mean(high-low,{win}), ts_mean(close,{win}))))"


def make_reversal():
    return "zscore(negate(indneutralize(zscore(ts_mean(returns, 20)), industry)))"


def make_boll_lower(N=20, K=2):
    return f"zscore(negate(div(close - boll_lower({N}, {K}), ts_mean(close, {N}))))"


def generate_all_variants():
    v = {}

    # =================================================================
    # Family A: Target h=5, h=10 validation — CSI2000 best factors
    # =================================================================
    a = []
    for pool_name, n_win, w_n, v_w, p_w in [
        ('csi2000', 5, 0.20, 5, 60),     # v5.3 best
        ('csi2000', 5, 0.20, 10, 60),    # v5.3 second best
        ('csi2000', 5, 0.20, 10, 40),    # v5.2 default
    ]:
        core_n = make_narrow(n_win)
        exit_sig = make_exit(v_w, p_w)
        name = f"v54a_{pool_name}_n{n_win}w{w_n:.0f}_v{v_w}p{p_w}"
        expr = f"rank({w_n}*{core_n} + {round(1-w_n,2)}*{exit_sig})"
        a.append((name, expr, pool_name, None))
    v['a_csi2000_val'] = a

    # =================================================================
    # Family B: Target h=5, h=10 validation — HS300 best factors
    # =================================================================
    b = []
    for pool_name, n_win, w_n, v_w, p_w in [
        ('hs300', 40, 0.75, 10, 20),     # v5.3 best
        ('hs300', 40, 0.75, 10, 40),     # v5.2 best
        ('hs300', 40, 0.75, 5, 20),
    ]:
        core_n = make_narrow(n_win)
        exit_sig = make_exit(v_w, p_w)
        name = f"v54b_{pool_name}_n{n_win}w{w_n:.0f}_v{v_w}p{p_w}"
        expr = f"rank({w_n}*{core_n} + {round(1-w_n,2)}*{exit_sig})"
        b.append((name, expr, pool_name, None))
    v['b_hs300_val'] = b

    # =================================================================
    # Family C: Bollinger parameter sweep for CSI1000 triple
    #   narrow(5) + exit(10,40) + boll_lower(N,K) at 30/50/20
    # =================================================================
    c = []
    core_n = make_narrow(5)
    exit_sig = make_exit()
    for (N_boll, K_boll) in [(10, 2), (20, 2), (30, 2), (20, 1), (20, 3), (40, 2)]:
        boll_sig = make_boll_lower(N_boll, K_boll)
        name = f"v54c_boll_n{N_boll}k{K_boll}"
        expr = f"rank(0.30*{core_n} + 0.50*{exit_sig} + 0.20*{boll_sig})"
        c.append((name, expr, 'csi1000', [N_boll, K_boll]))
    v['c_bollinger_sweep'] = c

    # =================================================================
    # Family D: CSI2000 optimized exit + boll triple
    #   narrow(5) + exit(vol=5, prc=60) + boll at 20/60/20
    # =================================================================
    d = []
    core_n = make_narrow(5)
    exit_sig = make_exit(5, 60)
    boll_sig = make_boll_lower()
    # Triple
    d.append(("v54d_csi2000_n5exit5p60_boll",
              f"rank(0.20*{core_n} + 0.60*{exit_sig} + 0.20*{boll_sig})", 'csi2000', None))
    d.append(("v54d_csi2000_pure_exit5p60",
              f"rank({exit_sig})", 'csi2000', None))
    v['d_csi2000_boll'] = d

    # =================================================================
    # Family E: CSI1000 narrow_window + exit(5,60) triple 
    #   Check if CSI2000's optimal exit params help CSI1000 triple
    # =================================================================
    e = []
    for n_win in [5, 10]:
        core_n = make_narrow(n_win)
        exit_sig_opt = make_exit(5, 60)
        boll_sig = make_boll_lower()
        name = f"v54e_csi1000_n{n_win}exit5p60_triple"
        expr = f"rank(0.30*{core_n} + 0.50*{exit_sig_opt} + 0.20*{boll_sig})"
        e.append((name, expr, 'csi1000', None))
    # Also try narrow(5) + exit(5,60) dual for CSI1000
    core_n = make_narrow(5)
    exit_sig_opt = make_exit(5, 60)
    e.append(("v54e_csi1000_n5exit5p60",
              f"rank(0.30*{core_n} + 0.70*{exit_sig_opt})", 'csi1000', None))
    v['e_csi1000_opt'] = e

    return v


def run_one(pool, horizon):
    print("=" * 90)
    print(f"  Zhihu v5.4 — pool={pool} h={horizon}")
    print("=" * 90)

    all_families = generate_all_variants()

    # Get variants for this pool
    pool_variants = []
    for fname, fexprs in all_families.items():
        for item in fexprs:
            name, expr, p, _ = item
            if p == pool:
                pool_variants.append((fname, name, expr))

    if not pool_variants:
        print(f"  No variants for {pool} h={horizon}")
        return None

    print(f"  Variants: {len(pool_variants)}")

    names = [n for _, n, _ in pool_variants]
    formulas = [e for _, _, e in pool_variants]
    families_ref = [f for f, _, _ in pool_variants]

    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider

    t0 = time.time()
    dp = DataProvider()
    print(f"  DP init: {time.time()-t0:.1f}s")

    t0 = time.time()
    ev = Evaluator(data_provider=dp, universe=pool,
                   start_date="2024-01-01", end_date="2025-06-01",
                   horizon=horizon, use_mock_fallback=True)
    print(f"  Eval init: {time.time()-t0:.1f}s")

    t0 = time.time()
    results = ev.batch_evaluate(formulas, stock_pool=pool, horizon=horizon, max_workers=8)
    print(f"  Evaluate: {time.time()-t0:.1f}s")

    output = []
    for i, r in enumerate(results):
        m = r.metrics if hasattr(r, 'metrics') else {}
        output.append({
            "name": names[i], "family": families_ref[i], "expression": formulas[i],
            "rank_ic": m.get("rank_ic", 0) or 0,
            "ic_ir": m.get("ic_ir", 0) or 0,
            "sharpe": m.get("sharpe", 0) or 0,
            "turnover": m.get("turnover", 1.0) or 1.0,
            "metric_path": m.get("metric_path", "mock"),
        })

    out_path = os.path.join(OUTPUT_DIR, f"zhihu_v54_{pool}_h{horizon}.json")
    with open(out_path, "w") as f:
        json.dump({"generated_at": datetime.now().isoformat(),
                    "n_variants": len(output), "results": output}, f, indent=2)

    full = [r for r in output if r['metric_path'] == 'full']
    full.sort(key=lambda x: -x['rank_ic'])

    # Baseline
    v53_path = f"output/zhihu_v5_3/zhihu_v53_{pool}_h{horizon}.json"
    v53_best = 0.0
    if os.path.exists(v53_path):
        d53 = json.load(open(v53_path))
        f53 = [r for r in d53['results'] if r['metric_path'] == 'full']
        if f53:
            v53_best = sorted(f53, key=lambda x: -x['rank_ic'])[0]['rank_ic']
    v52_path = f"output/zhihu_v5_2/zhihu_v52_{pool}_h{horizon}.json"
    v52_best = 0.0
    if os.path.exists(v52_path):
        d52 = json.load(open(v52_path))
        f52 = [r for r in d52['results'] if r['metric_path'] == 'full']
        if f52:
            v52_best = sorted(f52, key=lambda x: -x['rank_ic'])[0]['rank_ic']

    print(f"\n  v5.2 baseline: {v52_best:.4f}  v5.3 baseline: {v53_best:.4f}")
    if full:
        print(f"  Top results:")
        for r in full[:8]:
            print(f"  {r['name'][:42]:<42s} IC={r['rank_ic']:7.4f} IR={r['ic_ir']:7.4f} SH={r['sharpe']:6.3f}")
        best = full[0]
        print(f"\n  BEST: {best['name']} IC={best['rank_ic']:.4f} (Δv5.2={best['rank_ic']-v52_best:+.4f}, Δv5.3={best['rank_ic']-v53_best:+.4f})")
        return best
    return None


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Skip h=5/h=10 validation, only h=20")
    args = parser.parse_args()

    all_best = {}
    
    # Run CSI1000 h=20 (bollinger sweep + opt exit)
    b = run_one('csi1000', 20)
    if b: all_best[('csi1000', 20)] = b

    # Run CSI2000 h=20 (boll triple)
    b = run_one('csi2000', 20)
    if b: all_best[('csi2000', 20)] = b
    
    if not args.quick:
        # Validate CSI2000 best at h=5, h=10
        b = run_one('csi2000', 10)
        if b: all_best[('csi2000', 10)] = b
        b = run_one('csi2000', 5)
        if b: all_best[('csi2000', 5)] = b

        # Validate HS300 best at h=5, h=10
        b = run_one('hs300', 10)
        if b: all_best[('hs300', 10)] = b
        b = run_one('hs300', 5)
        if b: all_best[('hs300', 5)] = b

    print("\n\n" + "="*80)
    print("  V5.4 VALIDATION SUMMARY")
    print("="*80)
    for (pool, h), best in sorted(all_best.items(), key=lambda x: (x[0][1], x[0][0])):
        v52_path = f"output/zhihu_v5_2/zhihu_v52_{pool}_h{h}.json"
        v52_best = 0.0
        if os.path.exists(v52_path):
            d52 = json.load(open(v52_path))
            f52 = [r for r in d52['results'] if r['metric_path'] == 'full']
            if f52: v52_best = sorted(f52, key=lambda x: -x['rank_ic'])[0]['rank_ic']
        print(f"  {pool.upper():>7s} h={h:<2d}: IC={best['rank_ic']:.4f} (vs v5.2: {best['rank_ic']-v52_best:+.4f}) | {best['name']}")


if __name__ == "__main__":
    main()
