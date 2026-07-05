#!/usr/bin/env python3
"""Zhihu Push Round 3: Cross-pool validation of best composites."""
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

def C4e2():
    """oversold + drawdown + turnover confirmation"""
    return "zscore(negate(ts_min(returns,3)) + negate(ts_delta(close,20)/ts_mean(close,20)) + negate(ts_mean(turnover_rate_f,5)))"

def BW():
    return "zscore(negate(div(sub(boll_upper(15,2), boll_lower(15,2)), ts_mean(close,15))))"


def gen_best_composites():
    """The best composites found so far, for cross-pool validation."""
    c1 = C1()
    c2p180 = C2(5, 180)
    c2p120 = C2(5, 120)
    c3 = C3()
    c4 = C4()
    c4e = C4e2()
    bw = BW()
    
    variants = [
        # v1: Current record holder (c1 + c2_p180 + c4e2 + bw)
        ("P_c1_c2p180_c4e_bw", "rank(0.35*%s + 0.30*%s + 0.20*%s + 0.15*%s)" % (c1, c2p180, c4e, bw)),
        
        # v2: Simpler 4-factor with just C2_p180 upgrade (c1 + c2_p180 + c3 + c4)
        ("P_c1234_p180", "rank(0.35*%s + 0.30*%s + 0.25*%s + 0.10*%s)" % (c1, c2p180, c3, c4)),
        
        # v3: Original c1234_upgraded (baseline)
        ("P_c1234_p120", "rank(0.35*%s + 0.30*%s + 0.25*%s + 0.10*%s)" % (c1, c2p120, c3, c4)),
        
        # v4: c1 + c2_p180 + c4e2 only (no BW, no separate C3)
        ("P_c1_c2p180_c4e", "rank(0.40*%s + 0.35*%s + 0.25*%s)" % (c1, c2p180, c4e)),
        
        # v5: c1 + c2_p180 + c3 + bw (C4 replaced by BW)
        ("P_c1_c2p180_c3_bw", "rank(0.35*%s + 0.30*%s + 0.20*%s + 0.15*%s)" % (c1, c2p180, c3, bw)),
        
        # v6: From weight grid best
        ("P_w035_w025_w015_w010_w015", "rank(0.35*%s + 0.25*%s + 0.15*%s + 0.10*%s + 0.15*%s)" % (c1, c2p180, C3e_multi(), c4e, bw)),
    ]
    return variants

def C3e_multi():
    """multi-window turnover"""
    return "zscore(negate(ts_mean(turnover_rate_f,5)) + zscore(negate(ts_mean(turnover_rate_f,10))))"


def run_pools(pools, horizons, variants, mode_name):
    all_results = {}
    for pool in pools:
        for h in horizons:
            names = [n for n, e in variants]
            formulas = [e for n, e in variants]
            print("  [%s] Pool=%s h=%d n=%d" % (mode_name, pool, h, len(variants)))
            sys.stdout.flush()
            from qsearch.engine.evaluator import Evaluator
            from qsearch.data.provider import DataProvider
            try:
                dp = DataProvider()
                ev = Evaluator(data_provider=dp, universe=pool,
                               start_date="2024-01-01", end_date="2025-06-01",
                               horizon=h, use_mock_fallback=True)
            except Exception as e:
                print("  DataProvider failed: %s, using mock" % e)
                ev = Evaluator(use_mock_fallback=True)
            t0 = time.time()
            results = ev.batch_evaluate(formulas, stock_pool=pool, horizon=h, max_workers=8)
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
            full = [r for r in output if r.get('metric_path') == 'full']
            full.sort(key=lambda x: -x['rank_ic'])
            print("  Full: %d/%d  Time: %ds" % (len(full), len(output), elapsed))
            if full:
                for r in full[:6]:
                    print("    %-55s IC=%7.4f IR=%7.4f TO=%7.4f" % (r['name'][:53], r['rank_ic'], r['ic_ir'], r['turnover']))
                print("    >>> BEST: %s  IC=%.4f" % (full[0]['name'], full[0]['rank_ic']))
            key = "%s_h%d" % (pool, h)
            all_results[key] = output
    
    out_file = os.path.join(OUTPUT_DIR, "zhihu_push3_xpool_%s.json" % mode_name)
    with open(out_file, "w") as f:
        json.dump({"generated_at": datetime.now().isoformat(), "results": all_results}, f, indent=2)
    print("  Saved:", out_file)
    return all_results


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="all", choices=["all", "xpool"])
    args = parser.parse_args()
    
    print("\n%s" % ("=" * 70))
    print("  Zhihu Push Round 3: Cross-pool Validation")
    print("%s" % ("=" * 70))
    
    # Cross-pool: all 4 pools at h=20
    print("\n--- Cross-Pool Validation (h=20) ---")
    run_pools(["hs300", "csi500", "csi1000", "csi2000"], [20], gen_best_composites(), "xpool_h20")
    
    # Cross-horizon: csi2000 at h=5,10,20
    print("\n--- Cross-Horizon Validation (csi2000) ---")
    run_pools(["csi2000"], [5, 10, 20], gen_best_composites(), "xhorizon")
    
    print("\nDone!")


if __name__ == '__main__':
    main()
