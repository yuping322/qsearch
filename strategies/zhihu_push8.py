#!/usr/bin/env python3
"""
Zhihu Factor Mining — Push 8: C1 window expansion, B4 optimization, novel expressions
"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, "/Users/yuping/Downloads/git/qsearch")

OUTPUT_DIR = "/Users/yuping/Downloads/git/qsearch/output/zhihu_push8"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def C1_zscore(MW, LW):
    """Standard C1: momentum * negate(lowvol)"""
    return "zscore(ts_mean(returns,%d) * negate(ts_std(returns,%d)))" % (MW, LW)

def C1_rank_mult(MW, LW):
    """C1 with rank-based components"""
    return "zscore(rank(ts_mean(returns,%d)) * rank(negate(ts_std(returns,%d))))" % (MW, LW)

def C1_add(MW, LW):
    """C1 additive: momentum + lowvol"""
    return "zscore(ts_mean(returns,%d)) + zscore(negate(ts_std(returns,%d)))" % (MW, LW)


# ---- Block 6: C1_X — C1 window expansion ----
def block_C1_sweep():
    variants = []
    # Zscore-based C1 with broader windows
    for MW in [20, 25, 30, 40, 50, 60]:
        for LW in [10, 15, 20, 25, 30]:
            e = C1_zscore(MW, LW)
            variants.append(("C1z_MW%d_LW%d" % (MW, LW), "rank(%s)" % e))

    # Rank-based C1 (focus on best-known MW range)
    for MW in [20, 25, 30, 40]:
        for LW in [10, 15, 20, 25]:
            e = C1_rank_mult(MW, LW)
            variants.append(("C1rm_MW%d_LW%d" % (MW, LW), "rank(%s)" % e))

    # Additive C1 (momentum + lowvol separately)
    for MW in [20, 30, 40, 60]:
        for LW in [10, 15, 20, 30]:
            e = C1_add(MW, LW)
            variants.append(("C1ad_MW%d_LW%d" % (MW, LW), "rank(%s)" % e))

    return variants


# ---- Block 7: B4_X — weight × decay grid ----
def block_B4_opt():
    variants = []
    c1_20_15 = C1_zscore(20, 15)

    # Decay windows D=180~480 × weights w=[0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
    for D in [180, 240, 300, 360, 480]:
        ed = "negate(ts_delta(close,%d)/ts_mean(close,%d))" % (D, D)
        for w in [0.55, 0.60, 0.65, 0.70, 0.75, 0.80]:
            wd = 1 - w
            e = "%.2f*zscore(%s) + %.2f*zscore(%s)" % (w, c1_20_15, wd, ed)
            variants.append(("B4_D%d_w%.0f" % (D, w*100), "rank(%s)" % e))

    # B4 with best C1 from sweep (we'll compute C1_latest optimally)
    # Add decay + crash (qvix) variants
    for D in [240, 360]:
        ed = "negate(ts_delta(close,%d)/ts_mean(close,%d))" % (D, D)
        ec = "negate(ts_corr(returns, qvix_300, 20))"
        for w1 in [0.50, 0.55, 0.60]:
            w2 = 0.25; w3 = (1 - w1 - w2)
            e = "%.2f*zscore(%s) + %.2f*zscore(%s) + %.2f*zscore(%s)" % (w1, c1_20_15, w2, ed, w3, ec)
            variants.append(("B4_ens_D%d_w%.0f" % (D, w1*100), "rank(%s)" % e))

    return variants


# ---- Block 8: BH escape deeper + novel expressions ----
def block_BH_novel():
    variants = []
    # BH escape: P > 180
    for V in [3, 5, 8]:
        for P in [180, 200, 250, 300]:
            e = "negate(div(volume,ts_mean(volume,%d))) * zscore(div(close,ts_mean(close,%d)))" % (V, P)
            variants.append(("BH_escape_v%d_p%d" % (V, P), "rank(%s)" % e))

    # Pure price decay (no volume) with very long windows
    for D in [250, 360, 480, 600]:
        e = "negate(ts_delta(close,%d)/ts_mean(close,%d))" % (D, D)
        variants.append(("BH_decay_D%d" % D, "rank(zscore(%s))" % e))

    # Rule 6: 量价 additive (not multiplicative)
    for V in [5, 10]:
        for P in [120, 180, 250]:
            e = "zscore(negate(div(volume,ts_mean(volume,%d)))) + zscore(div(close,ts_mean(close,%d)))" % (V, P)
            variants.append(("BH_add_v%d_p%d" % (V, P), "rank(%s)" % e))

    # Rule 10: risk-adjusted momentum (Sharpe ratio style)
    for N in [20, 40, 60]:
        e = "div(ts_mean(returns,%d), ts_std(returns,%d))" % (N, N)
        variants.append(("BH_sharpe_N%d" % N, "rank(%s)" % e))

    # Rule 10: risk-adjusted momentum × vol shrink
    for N in [20, 40]:
        e_sharpe = "div(ts_mean(returns,%d), ts_std(returns,%d))" % (N, N)
        for V in [5, 10, 20]:
            e_vol = "negate(div(volume, ts_mean(volume,%d)))" % V
            e = "zscore(%s) * zscore(%s)" % (e_sharpe, e_vol)
            variants.append(("BH_sharpe_vol_n%d_v%d" % (N, V), "rank(%s)" % e))

    # Rule 8: 52-week low + vol shrink
    for P in [250, 350]:
        for V in [5, 10]:
            e = "negate(div(close, ts_max(close,%d))-1) * zscore(negate(div(volume, ts_mean(volume,%d))))" % (P, V)
            variants.append(("BH_52wlow_p%d_v%d" % (P, V), "rank(%s)" % e))

    # Composite: best C1(20,15) + sharpe 40 + vol shrink 5
    c1 = C1_zscore(20, 15)
    for w1 in [0.50, 0.55]:
        w2 = 1 - w1
        e = "%.2f*zscore(%s) + %.2f*zscore(div(ts_mean(returns,40), ts_std(returns,40)))" % (w1, c1, w2)
        variants.append(("BH_c1sharpe_w%.0f" % (w1*100), "rank(%s)" % e))

    return variants


def run_batch(variants, pool, h, mode_name):
    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider
    if not variants:
        return []
    print(f"  [{mode_name}] {pool} h={h}  n={len(variants)}")
    t0 = time.time()
    try:
        dp = DataProvider()
        ev = Evaluator(data_provider=dp, universe=pool,
                       start_date="2024-01-01", end_date="2025-06-01",
                       horizon=h, use_mock_fallback=True)
    except Exception as e:
        print(f"  DataProvider failed: {e}")
        ev = Evaluator(use_mock_fallback=True)

    names = [n for n, e in variants]
    formulas = [e for n, e in variants]
    results = ev.batch_evaluate(formulas, stock_pool=pool, horizon=h, max_workers=8)
    elapsed = time.time() - t0

    output = []
    for i, r in enumerate(results):
        m = r.metrics if hasattr(r, 'metrics') else {}
        output.append({
            "name": names[i],
            "expression": formulas[i],
            "rank_ic": float(m.get("rank_ic", 0) or 0),
            "ic_ir": float(m.get("ic_ir", 0) or 0),
            "sharpe": float(m.get("sharpe", 0) or 0),
            "turnover": float(m.get("turnover", 1.0) or 1.0),
            "metric_path": m.get("metric_path", "mock")
        })
    full = [r for r in output if r.get('metric_path') == 'full']
    full.sort(key=lambda x: -x['rank_ic'])
    out_file = os.path.join(OUTPUT_DIR, "%s_%s_h%d.json" % (mode_name, pool, h))
    with open(out_file, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "config": {"pool": pool, "horizon": h, "mode": mode_name, "n": len(variants)},
            "results": sorted(output, key=lambda x: -x['rank_ic'])
        }, f, indent=2)
    print(f"    {len(full)}/{len(output)} full | {elapsed:.0f}s")
    for r in full[:5]:
        print(f"      {r['name']:<35s} IC={r['rank_ic']:.5f}  IR={r['ic_ir']:.4f}  to={r['turnover']:.4f}")
    return full


def main():
    print("=" * 70)
    print("  Zhihu Push 8 — C1 expansion, B4 opt, novel expressions")
    print("=" * 70)

    # Block 6: C1 sweep (zscore + rank + additive variants)
    print("\n--- Block 6: C1_X (C1 window expansion) ---")
    c1 = block_C1_sweep()
    # Only csi1000 and csi2000 — find the new optimal C1 first
    run_batch(c1, "csi1000", 20, "C1X")

    # Based on best C1 window, we then optimize B4. But let's just run both.
    # Block 7: B4 optimization
    print("\n--- Block 7: B4_X (weight+decay optimization) ---")
    b4 = block_B4_opt()
    run_batch(b4, "csi1000", 20, "B4X")
    run_batch(b4, "csi2000", 20, "B4X")

    # Block 8: BH novel
    print("\n--- Block 8: BH_N (escape deeper + novel expressions) ---")
    bh = block_BH_novel()
    run_batch(bh, "csi1000", 20, "BHN")
    run_batch(bh, "csi2000", 20, "BHN")

    # Cross-pool validation of the overall champion
    # First, identify the best B4 expression from this run
    b4_best_csi1000 = None
    b4_file = os.path.join(OUTPUT_DIR, "B4X_csi1000_h20.json")
    if os.path.exists(b4_file):
        with open(b4_file) as f:
            d = json.load(f)
        b4_results = [r for r in d['results'] if r.get('metric_path') == 'full']
        if b4_results:
            b4_best = max(b4_results, key=lambda x: x['rank_ic'])
            b4_best_csi1000 = b4_best
            print(f"\n  B4X best (csi1000): {b4_best['name']} IC={b4_best['rank_ic']:.5f}")
            print(f"  Expression: {b4_best['expression'][:150]}")

    # Cross-pool with the best B4 expression + best C1
    print("\n--- Cross-pool champion validation ---")
    for pool in ["csi500", "hs300"]:
        # Run B4X best expression across other pools
        if b4_best_csi1000:
            expr = b4_best_csi1000['expression']
            name = b4_best_csi1000['name']
            run_batch([(name + "_x" + pool, expr)], pool, 20, "CHAMP")
        # Also run C1(20,15) baseline for reference
        c1_ref = C1_zscore(20, 15)
        run_batch([("C1_ref_csi2000", "rank(%s)" % c1_ref)], pool, 20, "CHAMP")

    print("\nDone! Output in:", OUTPUT_DIR)

if __name__ == "__main__":
    main()
