#!/usr/bin/env python3
"""Zhihu Push Round 2: combine best discoveries into better composite."""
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

def C3e():
    """enhanced C3: multi-window low turnover"""
    return "zscore(negate(ts_mean(turnover_rate_f,5)) + zscore(negate(ts_mean(turnover_rate_f,10))))"

def C4e():
    """enhanced C4: oversold + drawdown + volume confirmation"""
    return "zscore(negate(ts_min(returns,3)) + negate(ts_delta(close,20)/ts_mean(close,20)) + negate(div(volume, ts_mean(volume,5))))"

def C4e2():
    """enhanced C4 v2: oversold + turnover confirmation (C_C4_to from Round 1)"""
    return "zscore(negate(ts_min(returns,3)) + negate(ts_delta(close,20)/ts_mean(close,20)) + negate(ts_mean(turnover_rate_f,5)))"

def BW():
    """Bollinger width compression"""
    return "zscore(negate(div(sub(boll_upper(15,2), boll_lower(15,2)), ts_mean(close,15))))"


# Group F: Test individual improved components
def gen_F_individual():
    variants = []
    # C2 with prc_win=180
    variants.append(("F_C2_p180", "rank(%s)" % C2(5, 180)))
    # C3 enhanced (multi-window)
    variants.append(("F_C3e", "rank(%s)" % C3e()))
    # C4 enhanced v2 (oversold + turnover)
    variants.append(("F_C4e2", "rank(%s)" % C4e2()))
    # C4 enhanced v1 (oversold + volume)
    variants.append(("F_C4e", "rank(%s)" % C4e()))
    # BW reference
    variants.append(("F_BW", "rank(%s)" % BW()))
    return variants


# Group G: 5-factor composites with C2_p180
def gen_G_5factor_C2p180():
    c1 = C1()
    c2 = C2(5, 180)  # upgraded C2
    c3 = C3()
    c4 = C4()
    bw = BW()
    c3e = C3e()
    c4e = C4e2()
    
    variants = []
    
    # Baseline with C2_p180 and original C3/C4
    e = "0.35*%s + 0.30*%s + 0.25*%s + 0.10*%s" % (c1, c2, c3, c4)
    variants.append(("G_c1234_p180", "rank(%s)" % e))
    
    # c1234_p180 + BW
    e = "0.30*%s + 0.25*%s + 0.20*%s + 0.15*%s + 0.10*%s" % (c1, c2, c3, c4, bw)
    variants.append(("G_c1234_bw_p180", "rank(%s)" % e))
    
    # c12 + C3e + C4e2 + BW (best from Round 1 but with C2_p180)
    e = "0.30*%s + 0.25*%s + 0.20*%s + 0.15*%s + 0.10*%s" % (c1, c2, c3e, c4e, bw)
    variants.append(("G_c12_c3e_c4e_bw_p180", "rank(%s)" % e))
    
    # Same but weights optimized for C2_p180
    e = "0.30*%s + 0.20*%s + 0.20*%s + 0.15*%s + 0.15*%s" % (c1, c2, c3e, c4e, bw)
    variants.append(("G_c12_c3e_c4e_bw_v2", "rank(%s)" % e))
    
    # No BW, but with C3e + C4e2 + C2_p180
    e = "0.35*%s + 0.30*%s + 0.20*%s + 0.15*%s" % (c1, c2, c3e, c4e)
    variants.append(("G_c12_c3e_c4e_nobw", "rank(%s)" % e))
    
    # 6-factor: c1 + c2_p180 + c3 + c4 + c4e + bw
    e = "0.25*%s + 0.20*%s + 0.15*%s + 0.15*%s + 0.15*%s + 0.10*%s" % (c1, c2, c3, c4e, c3e, bw)
    variants.append(("G_c1_c2_c3_c4e_c3e_bw", "rank(%s)" % e))
    
    # Focus on c1 + c2_p180 + bw + c4e2
    e = "0.35*%s + 0.30*%s + 0.20*%s + 0.15*%s" % (c1, c2, c4e, bw)
    variants.append(("G_c1_c2_c4e_bw", "rank(%s)" % e))
    
    # Try with C1 replaced by enhanced momentum
    cm = "zscore(ts_mean(returns,5)) + zscore(ts_mean(returns,10)) + zscore(ts_mean(returns,20))"
    e = "0.25*zscore(%s) + 0.25*%s + 0.20*%s + 0.15*%s + 0.15*%s" % (cm, c2, c3e, c4e, bw)
    variants.append(("G_momcon_c2p180_c3e_c4e_bw", "rank(%s)" % e))
    
    return variants


# Group H: Weight grid for 5-factor best combo
def gen_H_weight_grid_5f():
    c1 = C1()
    c2 = C2(5, 180)
    c3e = C3e()
    c4e = C4e2()
    bw = BW()
    
    components = [c1, c2, c3e, c4e, bw]
    names = ["c1", "c2p180", "c3e", "c4e", "bw"]
    
    variants = []
    # Focus on region near 0.30/0.25/0.20/0.15/0.10
    for w1 in [0.25, 0.30, 0.35]:
        for w2 in [0.20, 0.25]:
            remaining = 1.0 - w1 - w2
            if remaining < 0.25:
                continue
            for w3 in [0.15, 0.20]:
                rem2 = remaining - w3
                if rem2 < 0.10:
                    continue
                for w4 in [0.10, 0.15]:
                    w5 = round(rem2 - w4, 2)
                    if w5 < 0.05 or w5 > 0.20:
                        continue
                    name = "H_w%.2f_w%.2f_w%.2f_w%.2f_w%.2f" % (w1, w2, w3, w4, w5)
                    e = "%s*%s + %s*%s + %s*%s + %s*%s + %s*%s" % (w1, c1, w2, c2, w3, c3e, w4, c4e, w5, bw)
                    variants.append((name, "rank(%s)" % e))
    
    # Also test some 4-factor without BW with C2p180 + C3e + C4e2
    for w1 in [0.30, 0.35, 0.40]:
        for w2 in [0.25, 0.30]:
            rem = 1.0 - w1 - w2
            if rem < 0.20:
                continue
            for w3 in [0.15, 0.20, 0.25]:
                w4 = round(rem - w3, 2)
                if w4 < 0.05 or w4 > 0.25:
                    continue
                name = "H4_w%.2f_w%.2f_w%.2f_w%.2f" % (w1, w2, w3, w4)
                e = "%s*%s + %s*%s + %s*%s + %s*%s" % (w1, c1, w2, c2, w3, c3e, w4, c4e)
                variants.append((name, "rank(%s)" % e))
    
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
    out_file = os.path.join(OUTPUT_DIR, "zhihu_push2_%s_h%d_%s.json" % (pool, horizon, mode_name))
    with open(out_file, "w") as f:
        json.dump({"generated_at": datetime.now().isoformat(),
            "config": {"pool": pool, "horizon": horizon, "mode": mode_name, "n": len(variants)},
            "results": output}, f, indent=2)
    full = [r for r in output if r.get('metric_path') == 'full']
    full.sort(key=lambda x: -x['rank_ic'])
    print("  Full: %d/%d  Time: %ds" % (len(full), len(output), elapsed))
    if full:
        for r in full[:5]:
            print("    %-55s IC=%7.4f IR=%7.4f TO=%7.4f" % (r['name'][:53], r['rank_ic'], r['ic_ir'], r['turnover']))
        print("    >>> BEST: %s  IC=%.4f" % (full[0]['name'], full[0]['rank_ic']))
    return full


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi2000")
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--mode", default="all", choices=["all", "F", "G", "H"])
    args = parser.parse_args()
    print("\n%s" % ("=" * 70))
    print("  Zhihu Push Round 2: pool=%s h=%d mode=%s" % (args.pool, args.horizon, args.mode))
    print("%s" % ("=" * 70))
    pools = [p.strip() for p in args.pool.split(",")]
    for pool in pools:
        if args.mode in ("all", "F"):
            print("\n--- Group F: Individual Improved Components ---")
            run_pool(pool, args.horizon, gen_F_individual(), "individual")
        if args.mode in ("all", "G"):
            print("\n--- Group G: 5-factor with C2_p180 ---")
            run_pool(pool, args.horizon, gen_G_5factor_C2p180(), "5factor_p180")
        if args.mode in ("all", "H"):
            print("\n--- Group H: Weight Grid for 5-factor ---")
            run_pool(pool, args.horizon, gen_H_weight_grid_5f(), "weightGrid5f")
    print("\nDone! Output in:", OUTPUT_DIR)


if __name__ == '__main__':
    main()
