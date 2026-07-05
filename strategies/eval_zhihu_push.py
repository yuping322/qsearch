#!/usr/bin/env python3
"""
Zhihu factor mining — PUSH ROUND: go beyond c1234_upgraded (IC=0.1871).

Tests systematically:
  Group A — Extended C2 windows (prc_win=180, 250)
  Group B — New individual signals not in C1-C4 (multi-window mom, 
            volume acceleration, bollinger position, volume-price corr)
  Group C — Enhanced C4 with volume/turnover confirmation
  Group D — 5-factor composites adding orthogonal signals
  Group E — Systematic weight grid for best 4/5-factor composite
"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "zhihu_push")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def C1(mw=20, lw=15):
    return "zscore(ts_mean(returns,%d) * negate(ts_std(returns,%d)))" % (mw, lw)

def C2(vol_win=5, prc_win=120):
    return "zscore(negate(div(volume,ts_mean(volume,%d))) * zscore(div(close,ts_mean(close,%d))))" % (vol_win, prc_win)

def C3(win=5):
    return "zscore(negate(ts_mean(turnover_rate_f,%d)))" % win

def C4(min_win=3, decay_win=20):
    return "zscore(negate(ts_min(returns,%d)) + negate(ts_delta(close,%d) / ts_mean(close,%d)))" % (min_win, decay_win, decay_win)


# Group A: Extended C2
def gen_A_extended_C2():
    variants = []
    for prc_win in [180, 250]:
        e = C2(5, prc_win)
        variants.append(("A_C2_v5_p%d" % prc_win, "rank(%s)" % e))
    for prc_win in [60, 120]:
        e = C2(1, prc_win)
        variants.append(("A_C2_v1_p%d" % prc_win, "rank(%s)" % e))
    for vw in [5, 10, 20]:
        e = C2(vw, vw)
        variants.append(("A_C2_v%d_p%d" % (vw, vw), "rank(%s)" % e))
    return variants


# Group B: New individual signals
def gen_B_new_signals():
    variants = []
    e = "zscore(ts_mean(returns,5)) + zscore(ts_mean(returns,10)) + zscore(ts_mean(returns,20)) + zscore(ts_mean(returns,60))"
    variants.append(("B_mom_consensus4", "rank(%s)" % e))
    e = "sign(add(add(add(ts_mean(returns,5), ts_mean(returns,10)), ts_mean(returns,20)), ts_mean(returns,60))) * negate(ts_std(returns,10))"
    variants.append(("B_mom_consensus_lowvol", "rank(%s)" % e))
    e = "negate(ts_mean(turnover_rate_f,5)) + negate(ts_mean(turnover_rate_f,10)) + negate(ts_mean(turnover_rate_f,20))"
    variants.append(("B_to_consensus3", "rank(%s)" % e))
    e = "negate(abs(div(close, vwap) - 1)) * negate(div(volume, ts_mean(volume,5)))"
    variants.append(("B_vwap_prox_vol", "rank(%s)" % e))
    e = "div(sub(close, boll_lower(20,2)), sub(boll_upper(20,2), boll_lower(20,2)))"
    variants.append(("B_boll_pos", "rank(%s)" % e))
    e = "div(sub(close, boll_lower(20,2)), sub(boll_upper(20,2), boll_lower(20,2))) * negate(ts_std(returns,10))"
    variants.append(("B_boll_pos_lowvol", "rank(%s)" % e))
    bw = "div(sub(boll_upper(15,2), boll_lower(15,2)), ts_mean(close,15))"
    variants.append(("B_bw_15", "rank(negate(%s))" % bw))
    e = "negate(ts_delta(div(volume, ts_mean(volume,5)), 5))"
    variants.append(("B_vol_accel", "rank(%s)" % e))
    e = "ts_corr(volume, close, 20) * negate(ts_std(returns, 15))"
    variants.append(("B_vp_corr_lowvol", "rank(%s)" % e))
    bw_e = "negate(div(sub(boll_upper(15,2), boll_lower(15,2)), ts_mean(close,15)))"
    e = "0.2*zscore(%s) + 0.5*zscore(%s) + 0.3*zscore(%s)" % (
        bw_e,
        "negate(div(volume, ts_mean(volume, 5))) * zscore(div(close, ts_mean(close, 60)))",
        "negate(ts_mean(turnover_rate_f, 5))")
    variants.append(("B_bw_triple", "rank(%s)" % e))
    e = "negate(ts_min(returns,10)) * negate(ts_std(returns,10)) * negate(ts_mean(turnover_rate_f,5))"
    variants.append(("B_crash_triple", "rank(%s)" % e))
    e = "sub(ema(close, 5), ema(close, 20)) / ts_mean(close, 20)"
    variants.append(("B_ema_cross", "rank(%s)" % e))
    e = "negate(rsi(close, 14) - 50) * negate(div(volume, ts_mean(volume, 5)))"
    variants.append(("B_rsi_vol", "rank(%s)" % e))
    e = "ts_delta(ts_delta(close, 5), 5) / ts_mean(close, 10)"
    variants.append(("B_price_accel", "rank(%s)" % e))
    e = "negate(ts_corr(returns, ts_shift(returns, 1), 10)) * negate(ts_mean(turnover_rate_f, 5))"
    variants.append(("B_autocorr_rev", "rank(%s)" % e))
    return variants


# Group C: Enhanced C4
def gen_C_enhanced_C4():
    variants = []
    c4 = "zscore(negate(ts_min(returns,3)) + negate(ts_delta(close,20)/ts_mean(close,20)))"
    vol = "zscore(negate(div(volume, ts_mean(volume, 5))))"
    e = "%s + %s" % (c4, vol)
    variants.append(("C_C4_vol", "rank(%s)" % e))
    e = "%s + %s" % (c4, "zscore(negate(ts_mean(turnover_rate_f,5)))")
    variants.append(("C_C4_to", "rank(%s)" % e))
    e = "%s + %s + %s" % (c4, vol, "zscore(negate(ts_mean(turnover_rate_f,5)))")
    variants.append(("C_C4_vol_to", "rank(%s)" % e))
    for dd_win in [10, 30, 60]:
        c4_v2 = "zscore(negate(ts_min(returns,5)) + negate(ts_delta(close,%d)/ts_mean(close,%d)))" % (dd_win, dd_win)
        variants.append(("C_C4_dd%d" % dd_win, "rank(%s)" % c4_v2))
    e = "zscore(negate(ts_min(returns,3)) * negate(div(volume, ts_mean(volume, 5))))"
    variants.append(("C_C4_mul_vol", "rank(%s)" % e))
    e = "%s + %s" % (c4, "zscore(negate(ts_min(returns,10)) * negate(ts_mean(turnover_rate_f,5)))")
    variants.append(("C_C4_crash", "rank(%s)" % e))
    return variants


# Group D: 5-factor composites
def gen_D_5factor():
    c = [C1(), C2(), C3(), C4()]
    variants = []
    bw = "zscore(negate(div(sub(boll_upper(15,2), boll_lower(15,2)), ts_mean(close,15))))"
    e = "0.30*%s + 0.25*%s + 0.20*%s + 0.15*%s + 0.10*%s" % (c[0], c[1], c[2], c[3], bw)
    variants.append(("D_c1234_bw", "rank(%s)" % e))
    e = "0.30*%s + 0.25*%s + 0.15*%s + 0.15*%s + 0.15*%s" % (c[0], c[1], c[2], c[3], bw)
    variants.append(("D_c1234_bw2", "rank(%s)" % e))
    vp = "zscore(ts_corr(volume, close, 20) * negate(ts_std(returns, 15)))"
    e = "0.30*%s + 0.25*%s + 0.20*%s + 0.15*%s + 0.10*%s" % (c[0], c[1], c[2], c[3], vp)
    variants.append(("D_c1234_vpcorr", "rank(%s)" % e))
    mc = "zscore(ts_mean(returns,5)) + zscore(ts_mean(returns,10)) + zscore(ts_mean(returns,20))"
    e = "0.30*%s + 0.25*%s + 0.20*%s + 0.15*%s + 0.10*zscore(%s)" % (c[0], c[1], c[2], c[3], mc)
    variants.append(("D_c1234_momcon", "rank(%s)" % e))
    e = "0.25*%s + 0.20*%s + 0.20*%s + 0.20*%s + 0.15*%s" % (c[0], c[1], c[2], c[3], bw)
    variants.append(("D_c1234_bw_eq", "rank(%s)" % e))
    c3e = "zscore(negate(ts_mean(turnover_rate_f,5)) + zscore(negate(ts_mean(turnover_rate_f,10))))"
    c4e = "zscore(negate(ts_min(returns,3)) + negate(ts_delta(close,20)/ts_mean(close,20)) + negate(div(volume, ts_mean(volume,5))))"
    e = "0.30*%s + 0.25*%s + 0.20*zscore(%s) + 0.15*zscore(%s) + 0.10*%s" % (c[0], c[1], c3e, c4e, bw)
    variants.append(("D_c12_c3e_c4e_bw", "rank(%s)" % e))
    he = "zscore(negate(div(volume, ts_mean(volume, 10))) * zscore(div(close, ts_mean(close, 40))))"
    e = "0.30*%s + 0.25*%s + 0.20*%s + 0.15*%s + 0.10*%s" % (c[0], c[1], c[2], c[3], he)
    variants.append(("D_c1234_hexit", "rank(%s)" % e))
    e = "0.35*%s + 0.30*%s + 0.25*%s + 0.10*%s" % (c[0], c[1], c[2], c[3])
    variants.append(("REF_c1234", "rank(%s)" % e))
    return variants


# Group E: Weight grid
def gen_E_weight_grid():
    c = [C1(), C2(), C3(), C4()]
    variants = []
    w1_options = [round(x, 2) for x in [0.30, 0.35, 0.40, 0.45]]
    w2_options = [round(x, 2) for x in [0.20, 0.25, 0.30, 0.35]]
    for w1 in w1_options:
        for w2 in w2_options:
            remaining = 1.0 - w1 - w2
            if remaining < 0.20:
                continue
            for w3 in [round(x, 2) for x in [0.15, 0.20, 0.25]]:
                w4 = round(remaining - w3, 2)
                if w4 < 0.05 or w4 > 0.30:
                    continue
                name = "E_w%.2f_w%.2f_w%.2f_w%.2f" % (w1, w2, w3, w4)
                e = "%s*%s + %s*%s + %s*%s + %s*%s" % (w1, c[0], w2, c[1], w3, c[2], w4, c[3])
                variants.append((name, "rank(%s)" % e))
                if len(variants) >= 40:
                    return variants
    return variants


def run_pool(pool, horizon, variants, mode_name):
    if not variants:
        return []
    names = [n for n, e in variants]
    formulas = [e for n, e in variants]
    print("  [%s] Pool=%s h=%d n=%d" % (mode_name, pool, horizon, len(variants)))
    sys.stdout.flush()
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
    out_file = os.path.join(OUTPUT_DIR, "zhihu_push_%s_h%d_%s.json" % (pool, horizon, mode_name))
    with open(out_file, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "config": {"pool": pool, "horizon": horizon, "mode": mode_name, "n": len(variants)},
            "results": output
        }, f, indent=2)
    full = [r for r in output if r.get('metric_path') == 'full']
    full.sort(key=lambda x: -x['rank_ic'])
    print("  Full: %d/%d  Time: %ds" % (len(full), len(output), elapsed))
    if full:
        for r in full[:5]:
            print("    %-50s IC=%7.4f IR=%7.4f TO=%7.4f" % (r['name'][:48], r['rank_ic'], r['ic_ir'], r['turnover']))
        print("    >>> BEST: %s  IC=%.4f" % (full[0]['name'], full[0]['rank_ic']))
    return full


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi2000")
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--mode", default="all",
                        choices=["all", "A", "B", "C", "D", "E"])
    args = parser.parse_args()
    print("\n%s" % ("=" * 70))
    print("  Zhihu Push Round: pool=%s h=%d mode=%s" % (args.pool, args.horizon, args.mode))
    print("%s" % ("=" * 70))
    pools = [p.strip() for p in args.pool.split(",")]
    for pool in pools:
        if args.mode in ("all", "A"):
            print("\n--- Group A: Extended C2 Windows ---")
            run_pool(pool, args.horizon, gen_A_extended_C2(), "extC2")
        if args.mode in ("all", "B"):
            print("\n--- Group B: New Individual Signals ---")
            run_pool(pool, args.horizon, gen_B_new_signals(), "newSigs")
        if args.mode in ("all", "C"):
            print("\n--- Group C: Enhanced C4 ---")
            run_pool(pool, args.horizon, gen_C_enhanced_C4(), "enhC4")
        if args.mode in ("all", "D"):
            print("\n--- Group D: 5-Factor Composites ---")
            run_pool(pool, args.horizon, gen_D_5factor(), "5factor")
        if args.mode in ("all", "E"):
            print("\n--- Group E: Weight Grid for 4-Factor ---")
            run_pool(pool, args.horizon, gen_E_weight_grid(), "weightGrid")
    print("\nDone! Output in:", OUTPUT_DIR)


if __name__ == '__main__':
    main()
