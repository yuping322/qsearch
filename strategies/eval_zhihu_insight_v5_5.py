#!/usr/bin/env python3
"""
Zhihu article factor mining — v5.5 exhaustive convergence sweep.

Directions:
  1. CSI2000  weight grid:  Narrow(5) + Exit(5,60) + Boll(20,2)  30+ weight combos
  2. CSI2000  Exit(N) × Boll(K) parameter interaction grid
  3. CSI1000  weight grid:  Narrow(5) + Exit(10,40) + Boll(10,2)  24 weight combos
  4. HS300    triple:       Narrow(40) + Exit(10,20) + Bollinger   6 weight combos
  5. CSI500   oversold:     MaxDrawdown + ConsecDecline + Boll     8 variants

Usage:
  python strategies/eval_zhihu_insight_v5_5.py [--quick]
"""
import sys, os, json, time, warnings
from datetime import datetime

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "zhihu_v5_5")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ── Signal generators ──────────────────────────────────────────────────

def make_narrow(win=5):
    return f"zscore(negate(div(ts_mean(high-low,{win}), ts_mean(close,{win}))))"

def make_exit(vol_win=10, prc_win=40):
    return f"zscore(negate(div(volume, ts_mean(volume, {vol_win}))) * zscore(div(close, ts_mean(close, {prc_win}))))"

def make_boll(N=20, K=2):
    return f"zscore(negate(div(close - boll_lower({N}, {K}), ts_mean(close, {N}))))"

def make_reversal():
    return "zscore(negate(indneutralize(zscore(ts_mean(returns, 20)), industry)))"

def make_oversold(dd_win=60, consec_win=5):
    """超跌反弹: max_drawdown × consecutive_decline"""
    return (
        f"zscore(negate(ts_min(close, {dd_win}) / ts_max(close, {dd_win}) - 1))"
        f" * ts_count(close < shift(close, 1), {consec_win}) / {consec_win}"
    )


# ── Variant generators ─────────────────────────────────────────────────

def gen_csi2000_weight_sweep():
    """30+ weight combos for Narrow(5)+Exit(5,60)+Boll(20,2)"""
    core_n = make_narrow(5)
    exit_sig = make_exit(5, 60)
    boll_sig = make_boll(20, 2)
    variants = []
    weights = [
        # (w_n, w_e, w_b)
        (0.15, 0.55, 0.30),
        (0.15, 0.60, 0.25),
        (0.15, 0.65, 0.20),
        (0.15, 0.50, 0.35),
        (0.20, 0.50, 0.30),
        (0.20, 0.55, 0.25),
        (0.20, 0.60, 0.20),  # v5.4 default
        (0.20, 0.65, 0.15),
        (0.20, 0.70, 0.10),
        (0.20, 0.45, 0.35),
        (0.20, 0.40, 0.40),
        (0.25, 0.50, 0.25),
        (0.25, 0.55, 0.20),
        (0.25, 0.60, 0.15),
        (0.25, 0.45, 0.30),
        (0.25, 0.40, 0.35),
        (0.30, 0.50, 0.20),
        (0.30, 0.45, 0.25),
        (0.30, 0.40, 0.30),
        (0.30, 0.55, 0.15),
        (0.35, 0.45, 0.20),
        (0.35, 0.40, 0.25),
        (0.40, 0.40, 0.20),
        (0.40, 0.35, 0.25),
        (0.10, 0.60, 0.30),
        (0.10, 0.70, 0.20),
        (0.10, 0.80, 0.10),
        (0.10, 0.50, 0.40),
        (0.50, 0.30, 0.20),
        (0.50, 0.35, 0.15),
        # Exit-heavy extremes
        (0.15, 0.75, 0.10),
        (0.10, 0.75, 0.15),
        # Bollinger-heavy
        (0.15, 0.40, 0.45),
        (0.20, 0.30, 0.50),
        (0.10, 0.40, 0.50),
    ]
    for i, (wn, we, wb) in enumerate(weights):
        name = f"v55a_csi2000_w{wn:.0f}e{we:.0f}b{wb:.0f}_{i}"
        expr = f"rank({wn}*{core_n} + {we}*{exit_sig} + {wb}*{boll_sig})"
        variants.append((name, expr, 'csi2000', (wn, we, wb)))
    return variants


def gen_csi2000_param_interaction():
    """Exit(vol,prc) × Boll(N,K) interaction — hold weights at best found"""
    core_n = make_narrow(5)
    variants = []
    param_grid = [
        # (vol, prc, N_boll, K_boll)
        (5, 60, 10, 2), (5, 60, 20, 2), (5, 60, 30, 2), (5, 60, 40, 2),
        (5, 60, 20, 1), (5, 60, 20, 3),
        (10, 40, 20, 2), (10, 60, 20, 2), (5, 40, 20, 2), (5, 20, 20, 2),
        (10, 40, 10, 2), (5, 60, 15, 2), (5, 60, 25, 2),
        (3, 60, 20, 2), (5, 80, 20, 2),
        # Triple-check the winning combo with different weight
        (5, 60, 20, 2),  # duplicate with same weight, should match
    ]
    for vol, prc, nb, kb in param_grid:
        exit_sig = make_exit(vol, prc)
        boll_sig = make_boll(nb, kb)
        name = f"v55b_csi2000_v{vol}p{prc}_b{nb}k{kb}"
        expr = f"rank(0.20*{core_n} + 0.60*{exit_sig} + 0.20*{boll_sig})"
        variants.append((name, expr, 'csi2000', (vol, prc, nb, kb)))
    return variants


def gen_csi1000_weight_sweep():
    """Weight grid for Narrow(5)+Exit(10,40)+Boll(10,2)"""
    core_n = make_narrow(5)
    exit_sig = make_exit(10, 40)
    boll_sig = make_boll(10, 2)
    variants = []
    weights = [
        # (w_n, w_e, w_b)
        (0.25, 0.55, 0.20), (0.30, 0.50, 0.20),  # baseline
        (0.30, 0.45, 0.25), (0.35, 0.45, 0.20),
        (0.25, 0.50, 0.25), (0.20, 0.60, 0.20),
        (0.20, 0.50, 0.30), (0.25, 0.45, 0.30),
        (0.30, 0.40, 0.30), (0.35, 0.40, 0.25),
        (0.30, 0.55, 0.15), (0.25, 0.60, 0.15),
        (0.20, 0.55, 0.25), (0.15, 0.65, 0.20),
        (0.40, 0.40, 0.20), (0.15, 0.50, 0.35),
        (0.20, 0.40, 0.40), (0.30, 0.35, 0.35),
        (0.10, 0.60, 0.30), (0.35, 0.35, 0.30),
        (0.10, 0.50, 0.40), (0.25, 0.35, 0.40),
        (0.10, 0.70, 0.20), (0.40, 0.30, 0.30),
    ]
    for i, (wn, we, wb) in enumerate(weights):
        name = f"v55c_csi1000_w{wn:.0f}e{we:.0f}b{wb:.0f}_{i}"
        expr = f"rank({wn}*{core_n} + {we}*{exit_sig} + {wb}*{boll_sig})"
        variants.append((name, expr, 'csi1000', (wn, we, wb)))
    return variants


def gen_hs300_triple():
    """HS300: Narrow(40) + Exit(10,20) + Bollinger — weight + param sweep"""
    core_n = make_narrow(40)
    exit_sig = make_exit(10, 20)
    boll_default = make_boll(20, 2)
    variants = []
    # Weight sweep with default boll
    weights = [
        (0.65, 0.25, 0.10), (0.70, 0.20, 0.10), (0.75, 0.15, 0.10),
        (0.65, 0.20, 0.15), (0.70, 0.15, 0.15), (0.60, 0.25, 0.15),
        (0.55, 0.30, 0.15), (0.75, 0.10, 0.15), (0.60, 0.20, 0.20),
        (0.50, 0.30, 0.20), (0.50, 0.25, 0.25), (0.40, 0.40, 0.20),
    ]
    for i, (wn, we, wb) in enumerate(weights):
        name = f"v55d_hs300_w{wn:.0f}e{we:.0f}b{wb:.0f}_{i}"
        expr = f"rank({wn}*{core_n} + {we}*{exit_sig} + {wb}*{boll_default})"
        variants.append((name, expr, 'hs300', (wn, we, wb)))
    # Bollinger param sweep with best weight (70/20/10)
    for nb, kb in [(10,2), (20,2), (30,2), (40,2), (20,1), (20,3), (10,1), (30,3)]:
        boll_sig = make_boll(nb, kb)
        name = f"v55d_hs300_boll{nb}k{kb}"
        expr = f"rank(0.70*{core_n} + 0.20*{exit_sig} + 0.10*{boll_sig})"
        variants.append((name, expr, 'hs300', (nb, kb)))
    # Also try pure narrow(40) + bollinger dual
    for w_n, w_b in [(0.85, 0.15), (0.80, 0.20), (0.75, 0.25), (0.70, 0.30)]:
        boll_sig = make_boll(20, 2)
        name = f"v55d_hs300_n{w_n:.0f}b{w_b:.0f}"
        expr = f"rank({w_n}*{core_n} + {w_b}*{boll_sig})"
        variants.append((name, expr, 'hs300', (w_n, w_b)))
    return variants


def gen_csi500_oversold():
    """CSI500: oversold bounce + bollinger + reversal"""
    variants = []
    # Oversold pure
    for dd_win in [30, 45, 60]:
        for cc_win in [3, 5, 8]:
            os_sig = make_oversold(dd_win, cc_win)
            name = f"v55e_csi500_dd{dd_win}cc{cc_win}"
            expr = f"rank({os_sig})"
            variants.append((name, expr, 'csi500', (dd_win, cc_win)))
    # Oversold + bollinger
    boll_sig = make_boll(20, 2)
    for dd_win in [45, 60]:
        os_sig = make_oversold(dd_win, 5)
        for w_os, w_b in [(0.70, 0.30), (0.60, 0.40), (0.50, 0.50), (0.80, 0.20)]:
            name = f"v55e_csi500_dd{dd_win}b{w_os:.0f}w{w_b:.0f}"
            expr = f"rank({w_os}*{os_sig} + {w_b}*{boll_sig})"
            variants.append((name, expr, 'csi500', (dd_win, w_os, w_b)))
    # Oversold + reversal
    rev_sig = make_reversal()
    for dd_win in [45, 60]:
        os_sig = make_oversold(dd_win, 5)
        for w_os, w_r in [(0.60, 0.40), (0.50, 0.50), (0.40, 0.60), (0.70, 0.30)]:
            name = f"v55e_csi500_dd{dd_win}r{w_os:.0f}w{w_r:.0f}"
            expr = f"rank({w_os}*{os_sig} + {w_r}*{rev_sig})"
            variants.append((name, expr, 'csi500', (dd_win, w_os, w_r)))
    # Triple: oversold + exit + bollinger
    exit_sig = make_exit(10, 40)
    for dd_win in [45, 60]:
        os_sig = make_oversold(dd_win, 5)
        name = f"v55e_csi500_triple_dd{dd_win}"
        expr = f"rank(0.40*{os_sig} + 0.35*{exit_sig} + 0.25*{boll_sig})"
        variants.append((name, expr, 'csi500', (dd_win,)))
    # Also bring back v5 exit optimal for comparison
    n30 = make_narrow(30)
    e10p40 = make_exit(10, 40)
    variants.append(("v55e_csi500_n30e10p40_baseline", f"rank(0.50*{n30} + 0.50*{e10p40})", 'csi500', None))
    return variants


def generate_all():
    variants = []
    variants.extend(gen_csi2000_weight_sweep())
    variants.extend(gen_csi2000_param_interaction())
    variants.extend(gen_csi1000_weight_sweep())
    variants.extend(gen_hs300_triple())
    variants.extend(gen_csi500_oversold())
    return variants


# ── Runner ─────────────────────────────────────────────────────────────

def run_pool(pool, horizon, variants, desc=""):
    print("=" * 95)
    print(f"  {desc or pool}")
    print(f"  Pool={pool}  h={horizon}  n_variants={len(variants)}")
    print("=" * 95)

    if not variants:
        print("  No variants to evaluate.")
        return []

    names = [n for n, e, p, meta in variants]
    formulas = [e for n, e, p, meta in variants]
    metas = [meta for n, e, p, meta in variants]

    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider

    dp = DataProvider()
    ev = Evaluator(data_provider=dp, universe=pool,
                   start_date="2024-01-01", end_date="2025-06-01",
                   horizon=horizon, use_mock_fallback=True)

    t0 = time.time()
    results = ev.batch_evaluate(formulas, stock_pool=pool, horizon=horizon, max_workers=8)
    elapsed = time.time() - t0
    print(f"  Evaluate: {elapsed:.1f}s")

    output = []
    for i, r in enumerate(results):
        m = r.metrics if hasattr(r, 'metrics') else {}
        output.append({
            "name": names[i],
            "expression": formulas[i],
            "meta": str(metas[i]) if metas[i] else "",
            "rank_ic": m.get("rank_ic", 0) or 0,
            "ic_ir": m.get("ic_ir", 0) or 0,
            "sharpe": m.get("sharpe", 0) or 0,
            "turnover": m.get("turnover", 1.0) or 1.0,
            "metric_path": m.get("metric_path", "mock"),
        })

    out_path = os.path.join(OUTPUT_DIR, f"zhihu_v55_{pool}_h{horizon}.json")
    with open(out_path, "w") as f:
        json.dump({"generated_at": datetime.now().isoformat(),
                    "config": {"pool": pool, "horizon": horizon, "n": len(variants)},
                    "results": output}, f, indent=2, ensure_ascii=False)

    full = [r for r in output if r['metric_path'] == 'full']
    full.sort(key=lambda x: -x['rank_ic'])

    print(f"  Full: {len(full)}/{len(output)}")
    if full:
        for r in full[:5]:
            print(f"  {r['name'][:45]:<45s} IC={r['rank_ic']:7.4f} IR={r['ic_ir']:7.4f} SH={r['sharpe']:6.3f} TO={r['turnover']:.3f}")
        print(f"  BEST: {full[0]['name']} IC={full[0]['rank_ic']:.4f}")

    return full


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Skip CSI500/H300, only run CSI2000+CSI1000")
    parser.add_argument("--pool", default=None, help="Single pool override")
    args = parser.parse_args()

    all_variants = generate_all()

    # Group by pool/horizon
    from collections import defaultdict
    groups = defaultdict(list)
    for v in all_variants:
        name, expr, pool, meta = v
        groups[(pool, 20)].append(v)  # all at h=20

    run_order = ['csi2000', 'csi1000', 'hs300', 'csi500']
    all_best = {}

    for pool in run_order:
        if args.pool and pool != args.pool:
            continue
        if args.quick and pool in ('hs300', 'csi500'):
            print(f"\n  Skipping {pool} (--quick)")
            continue
        key = (pool, 20)
        if key in groups:
            full = run_pool(pool, 20, groups[key], desc=f"V5.5 {pool.upper()} h=20")
            if full:
                all_best[(pool, 20)] = full[0]
                # Cross-validate top 5 at h=5, h=10
                if not args.quick:
                    for h in [10, 5]:
                        top5 = [v for v in groups[key]
                                if any(f['name'] == v[0] for f in full[:5])]
                        v55_full = run_pool(pool, h, top5, desc=f"V5.5 {pool.upper()} h={h} X-val")
                        if v55_full:
                            all_best[(pool, h)] = v55_full[0]

    # Summary
    print("\n\n" + "=" * 95)
    print("  V5.5 FINAL SUMMARY — BEST FACTORS PER POOL (h=20)")
    print("=" * 95)

    for pool in run_order:
        key = (pool, 20)
        if key in all_best:
            b = all_best[key]
            print(f"\n  {pool.upper():>8s}: IC={b['rank_ic']:.4f}  {b['name']}")
            print(f"           IR={b['ic_ir']:.4f}  Sharpe={b['sharpe']:.4f}  TO={b['turnover']:.3f}")

    # Compare with previous bests
    print("\n\n" + "=" * 95)
    print("  vs V5.4 / V5.3 / V5.2 BEST (h=20)")
    print("=" * 95)

    prev_versions = [
        ('v5.2', 'zhihu_v52', 'output/zhihu_v5_2'),
        ('v5.3', 'zhihu_v53', 'output/zhihu_v5_3'),
        ('v5.4', 'zhihu_v54', 'output/zhihu_v5_4'),
    ]
    for pool in run_order:
        row = f"  {pool.upper():>8s}"
        v55_ic = all_best.get((pool, 20), {}).get('rank_ic', 0)
        for label, prefix, dirpath in prev_versions:
            fp = os.path.join(dirpath, f"{prefix}_{pool}_h20.json")
            ic = 0.0
            if os.path.exists(fp):
                try:
                    d = json.load(open(fp))
                    results = d.get('results', [])
                    if results:
                        if isinstance(results[0], dict):
                            full = [r for r in results if r.get('metric_path','')=='full']
                            if not full: full = results
                        if full:
                            ic = sorted(full, key=lambda x:-x['rank_ic'])[0]['rank_ic']
                except: pass
            row += f"  {label}={ic:.4f}"
        row += f"  v5.5={v55_ic:.4f}"
        if v55_ic > 0:
            prev_max = 0
            for label, prefix, dirpath in prev_versions:
                fp = os.path.join(dirpath, f"{prefix}_{pool}_h20.json")
                if os.path.exists(fp):
                    try:
                        d = json.load(open(fp))
                        results = d.get('results', [])
                        if results:
                            if isinstance(results[0], dict):
                                full = [r for r in results if r.get('metric_path','')=='full']
                                if not full: full = results
                            if full:
                                ic = sorted(full, key=lambda x:-x['rank_ic'])[0]['rank_ic']
                                prev_max = max(prev_max, ic)
                    except: pass
            row += f"  Δprev={v55_ic - prev_max:+.4f}"
        print(row)

    print("\n\n")


if __name__ == "__main__":
    main()
