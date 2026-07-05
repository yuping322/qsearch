#!/usr/bin/env python3
"""
Zhihu factor mining - Gap Filling Sweep.
Systematically fills all identified gaps from prior analysis.

Gaps filled:
  1. C2 (vol_shrink) param sweep: vol_win x close_win
  2. C3 (low_turnover) param sweep: turnover window
  3. C4 (oversold) param sweep: min_ret_window x decay_window
  4. Cross-pool validation: gen4 best composite on all pools x horizons
  5. Non-linear combinations: C1*C2, C1*C3, C2*C3, C1*C4, C2*C4, C3*C4
  6. New B (量价关系) constructions
  7. New H (天量逃顶) constructions
"""
import sys, os, json, time, warnings
from datetime import datetime

warnings.filterwarnings("ignore")
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output", "zhihu_gap_fill")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ------------------------------------------------------------
# Core expression building blocks
# ------------------------------------------------------------

def C1_mom_lowvol(mw=20, lw=15):
    return "zscore(ts_mean(returns,%d) * negate(ts_std(returns,%d)))" % (mw, lw)

def C2_vol_shrink(vol_win=5, prc_win=60):
    return "zscore(negate(div(volume,ts_mean(volume,%d))) * zscore(div(close,ts_mean(close,%d))))" % (vol_win, prc_win)

def C3_low_turnover(win=5):
    return "zscore(negate(ts_mean(turnover_rate_f,%d)))" % win

def C4_oversold(min_win=3, decay_win=20):
    return "zscore(negate(ts_min(returns,%d)) + negate(ts_delta(close,%d) / ts_mean(close,%d)))" % (min_win, decay_win, decay_win)


# ------------------------------------------------------------
# Parameter sweeps
# ------------------------------------------------------------

def sweep_C2():
    variants = []
    for vol_win in [5, 10, 20, 30]:
        for prc_win in [20, 30, 60, 120]:
            e = C2_vol_shrink(vol_win, prc_win)
            name = "C2_v%d_p%d" % (vol_win, prc_win)
            variants.append((name, "rank(%s)" % e))
    return variants

def sweep_C3():
    variants = []
    for win in [5, 10, 20, 30, 60]:
        e = C3_low_turnover(win)
        name = "C3_to%d" % win
        variants.append((name, "rank(%s)" % e))
    return variants

def sweep_C4():
    variants = []
    for min_win in [3, 5, 8, 10, 15]:
        for decay_win in [10, 20, 30, 60]:
            e = C4_oversold(min_win, decay_win)
            name = "C4_m%d_d%d" % (min_win, decay_win)
            variants.append((name, "rank(%s)" % e))
    return variants


# ------------------------------------------------------------
# Cross-pool gen4 composite
# ------------------------------------------------------------

def gen_crosspool_composite():
    # Original C2 (v5_p60)
    c1 = C1_mom_lowvol(20, 15)
    c2 = C2_vol_shrink(5, 60)
    c3 = C3_low_turnover(5)
    c4 = C4_oversold(3, 20)
    composite = "0.35*%s + 0.30*%s + 0.25*%s + 0.10*%s" % (c1, c2, c3, c4)
    variants = [("c1234_original", "rank(%s)" % composite)]
    c1c3 = "0.6*%s + 0.4*%s" % (c1, c3)
    variants.append(("c1_c3_original", "rank(%s)" % c1c3))
    
    # Upgraded C2 (v5_p120 → IC=0.1486 vs 0.1460)
    c2_up = C2_vol_shrink(5, 120)
    composite_up = "0.35*%s + 0.30*%s + 0.25*%s + 0.10*%s" % (c1, c2_up, c3, c4)
    variants.append(("c1234_upgraded", "rank(%s)" % composite_up))
    c1c3_up = "0.6*%s + 0.4*%s" % (c1, c3)
    variants.append(("c1_c3_upgraded", "rank(%s)" % c1c3_up))
    
    # mul_C2_C3 (from nonlinear discovery) + C1
    c2_c3_mul = "zscore(%s * %s)" % (c2_up, c3)
    c1_mul_c2c3 = "0.5*%s + 0.5*%s" % (c1, c2_c3_mul)
    variants.append(("c1_mul_c2c3", "rank(%s)" % c1_mul_c2c3))
    
    # Pure mul_C2_C3
    variants.append(("mul_C2_C3", "rank(%s)" % c2_c3_mul))
    
    # C1*C3 + C2*C3 combo
    c1_c3_mul = "zscore(%s * %s)" % (c1, c3)
    c2c3_c1c3 = "0.5*%s + 0.5*%s" % (c2_c3_mul, c1_c3_mul)
    variants.append(("mul_C2C3_mul_C1C3", "rank(%s)" % c2c3_c1c3))
    
    return variants


# ------------------------------------------------------------
# Non-linear combinations
# ------------------------------------------------------------

def gen_nonlinear():
    c1 = C1_mom_lowvol(20, 15)
    c2 = C2_vol_shrink(5, 60)
    c3 = C3_low_turnover(5)
    c4 = C4_oversold(3, 20)

    themes = [("C1", c1), ("C2", c2), ("C3", c3), ("C4", c4)]
    variants = []

    # All pairwise multiplications
    for i in range(len(themes)):
        for j in range(i+1, len(themes)):
            na, ea = themes[i]
            nb, eb = themes[j]
            name = "mul_%s_%s" % (na, nb)
            expr = "zscore(%s * %s)" % (ea, eb)
            variants.append((name, "rank(%s)" % expr))

    # Divisions
    expr = "zscore(div(%s, abs(%s) + 0.001))" % (c1, c3)
    variants.append(("div_C1_C3", "rank(%s)" % expr))

    expr = "zscore(div(%s, abs(%s) + 0.001))" % (c1, c2)
    variants.append(("div_C1_C2", "rank(%s)" % expr))

    # Triple product
    expr = "zscore(%s * %s * %s)" % (c1, c2, c3)
    variants.append(("mul_C1_C2_C3", "rank(%s)" % expr))

    return variants


# ------------------------------------------------------------
# Direction B (量价关系) new constructions
# ------------------------------------------------------------

def gen_sweep_B():
    variants = []

    # B1: Volume x price trend
    for vol_win in [5, 10, 20]:
        for prc_win in [5, 10, 20]:
            e = "zscore(div(volume, ts_mean(volume,%d)) * zscore(ts_delta(close,%d)))" % (vol_win, prc_win)
            variants.append(("B_voltrend_v%d_p%d" % (vol_win, prc_win), "rank(%s)" % e))

    # B2: Volume surge (absolute shrink = quality)
    for vol_ma in [5, 10, 20, 30]:
        e = "zscore(negate(div(volume, ts_mean(volume,%d))))" % vol_ma
        variants.append(("B_volsurge_v%d" % vol_ma, "rank(%s)" % e))

    # B3: Volume-price correlation reversal
    for vol_win in [5, 10, 20]:
        cp = min(vol_win, 10)
        e = "zscore(negate(ts_corr(volume/ts_mean(volume,%d), close/ts_mean(close,%d), %d)))" % (vol_win, vol_win, cp)
        variants.append(("B_vpcorr_v%d" % vol_win, "rank(%s)" % e))

    # B4: Volume x bollinger position
    for vol_win in [5, 10]:
        e = "zscore(div(volume, ts_mean(volume,%d)) * (close - boll_lower(20,2)) / ts_mean(close,20))" % vol_win
        variants.append(("B_vp_boll_v%d" % vol_win, "rank(%s)" % e))

    return variants


# ------------------------------------------------------------
# Direction H (天量逃顶) new constructions
# ------------------------------------------------------------

def gen_sweep_H():
    variants = []

    # H1: Volume spike ratio (inverted)
    for vol_win in [5, 10, 20]:
        e = "zscore(negate(div(volume, ts_mean(volume,%d))))" % vol_win
        variants.append(("H_spike_v%d" % vol_win, "rank(%s)" % e))

    # H2: Volume x price near high = distribution
    for vol_win in [5, 10]:
        e = "zscore(negate(div(volume, ts_mean(volume,%d)) * div(close, ts_max(high,20))))" % vol_win
        variants.append(("H_distrib_v%d" % vol_win, "rank(%s)" % e))

    # H3: Volume x return divergence
    for vol_win in [5, 10]:
        e = "zscore(negate(div(volume, ts_mean(volume,%d)) * abs(zscore(ts_delta(close,5)))))" % vol_win
        variants.append(("H_diverg_v%d" % vol_win, "rank(%s)" % e))

    # H4: Amount-based topping
    for amt_win in [5, 10, 20]:
        e = "zscore(negate(div(amount, ts_mean(amount,%d))))" % amt_win
        variants.append(("H_amount_v%d" % amt_win, "rank(%s)" % e))

    return variants


# ------------------------------------------------------------
# Runner
# ------------------------------------------------------------

def run_pool(pool, horizon, variants, desc=""):
    if not variants:
        return []
    names = [n for n, e in variants]
    formulas = [e for n, e in variants]

    print("  [%s] Pool=%s h=%d n=%d" % (desc, pool, horizon, len(variants)))

    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider

    try:
        dp = DataProvider()
        ev = Evaluator(data_provider=dp, universe=pool,
                       start_date="2024-01-01", end_date="2025-06-01",
                       horizon=horizon, use_mock_fallback=True)
    except Exception as e:
        print("  DataProvider failed: %s, using mock" % e)
        ev = Evaluator(use_mock_fallback=True)

    t0 = time.time()
    results = ev.batch_evaluate(formulas, stock_pool=pool, horizon=horizon, max_workers=8)
    elapsed = time.time() - t0

    output = []
    for i, r in enumerate(results):
        m = r.metrics if hasattr(r, 'metrics') else {}
        output.append({
            "name": names[i],
            "expression": formulas[i],
            "rank_ic": m.get("rank_ic", 0) or 0,
            "ic_ir": m.get("ic_ir", 0) or 0,
            "sharpe": m.get("sharpe", 0) or 0,
            "turnover": m.get("turnover", 1.0) or 1.0,
            "metric_path": m.get("metric_path", "mock")
        })

    out_file = os.path.join(OUTPUT_DIR, "gap_fill_%s_h%d_%s.json" % (pool, horizon, desc.replace(" ", "_")))
    with open(out_file, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "config": {"pool": pool, "horizon": horizon, "n": len(variants)},
            "results": output
        }, f, indent=2)

    full = [r for r in output if r['metric_path'] == 'full']
    full.sort(key=lambda x: -x['rank_ic'])
    print("  Full: %d/%d  Time: %ds" % (len(full), len(output), elapsed))
    if full:
        for r in full[:5]:
            print("    %-50s IC=%7.4f IR=%7.4f Sharpe=%7.4f" % (r['name'][:48], r['rank_ic'], r['ic_ir'], r['sharpe']))
        print("    >>> BEST: %s  IC=%.4f" % (full[0]['name'], full[0]['rank_ic']))
    return full


def run_pool_with_mode(pool, horizon, variants, mode_name):
    if not variants:
        return []
    names = [n for n, e in variants]
    formulas = [e for n, e in variants]

    print("  [%s] Pool=%s h=%d n=%d" % (mode_name, pool, horizon, len(variants)))

    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider

    try:
        dp = DataProvider()
        ev = Evaluator(data_provider=dp, universe=pool,
                       start_date="2024-01-01", end_date="2025-06-01",
                       horizon=horizon, use_mock_fallback=True)
    except Exception as e:
        print("  DataProvider failed: %s, using mock" % e)
        ev = Evaluator(use_mock_fallback=True)

    t0 = time.time()
    results = ev.batch_evaluate(formulas, stock_pool=pool, horizon=horizon, max_workers=8)
    elapsed = time.time() - t0

    output = []
    for i, r in enumerate(results):
        m = r.metrics if hasattr(r, 'metrics') else {}
        output.append({
            "name": names[i],
            "expression": formulas[i],
            "rank_ic": m.get("rank_ic", 0) or 0,
            "ic_ir": m.get("ic_ir", 0) or 0,
            "sharpe": m.get("sharpe", 0) or 0,
            "turnover": m.get("turnover", 1.0) or 1.0,
            "metric_path": m.get("metric_path", "mock")
        })

    out_file = os.path.join(OUTPUT_DIR, "gap_fill_%s_h%d_%s.json" % (pool, horizon, mode_name))
    with open(out_file, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "config": {"pool": pool, "horizon": horizon, "mode": mode_name, "n": len(variants)},
            "results": output
        }, f, indent=2)

    full = [r for r in output if r['metric_path'] == 'full']
    full.sort(key=lambda x: -x['rank_ic'])
    print("  Full: %d/%d  Time: %ds" % (len(full), len(output), elapsed))
    if full:
        for r in full[:5]:
            print("    %-50s IC=%7.4f IR=%7.4f Sharpe=%7.4f" % (r['name'][:48], r['rank_ic'], r['ic_ir'], r['sharpe']))
        print("    >>> BEST: %s  IC=%.4f" % (full[0]['name'], full[0]['rank_ic']))
    return full


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Zhihu Gap Fill")
    parser.add_argument("--pool", default="csi2000", help="Pool to run")
    parser.add_argument("--horizon", type=int, default=20, help="Horizon")
    parser.add_argument("--mode", default="all",
                        choices=["all", "sweep", "crosspool", "nonlinear", "bh"],
                        help="What to run")
    args = parser.parse_args()

    pool = args.pool
    h = args.horizon

    all_variants = []

    if args.mode in ("all", "sweep"):
        print("--- C2 vol_shrink sweep ---")
        all_variants.extend(sweep_C2())

        print("--- C3 low_turnover sweep ---")
        all_variants.extend(sweep_C3())

        print("--- C4 oversold sweep ---")
        all_variants.extend(sweep_C4())

    if args.mode in ("all", "nonlinear"):
        print("--- Non-linear combinations ---")
        all_variants.extend(gen_nonlinear())

    if args.mode in ("all", "bh"):
        print("--- Direction B (量价关系) ---")
        all_variants.extend(gen_sweep_B())
        print("--- Direction H (天量逃顶) ---")
        all_variants.extend(gen_sweep_H())

    if args.mode in ("all", "crosspool"):
        print("--- Cross-pool gen4 composite ---")
        all_variants.extend(gen_crosspool_composite())

    if pool == "all":
        pools = ["csi500", "csi1000", "csi2000", "hs300"]
    else:
        pools = [p.strip() for p in pool.split(",")]

    for p in pools:
        print("\n" + "=" * 60)
        print("Pool: %s  h=%d" % (p, h))
        run_pool_with_mode(p, h, all_variants, args.mode)

    print("\nDone! Output in:", OUTPUT_DIR)


if __name__ == '__main__':
    main()
