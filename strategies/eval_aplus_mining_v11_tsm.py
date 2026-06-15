#!/usr/bin/env python3
"""A+ Factor Mining v11_tsm — Long-Horizon Time-Series Momentum (120/180/252d windows)

Evaluates 16 TSM factor templates on csi500 h=20 with windows >= 120d.
Key families:
  - Classical 12-1/9-1/6-1 momentum (ts_shift)
  - Long-horizon mean / extreme deviation (ts_mean, ts_max, ts_min)
  - Smoothed long-window returns (ts_mean, decay_linear)
  - Long-horizon anti-beta (ts_corr)
  - Long-horizon Sharpe (ts_mean/ts_std)
  - Long x cross-section composites

All factors use plain rank() wrapping (no G/H gdhs/trade_count shells)
since the fundamental/alt-cache data needed by those fields is not
available in the current mock-fallback environment.

Run: python strategies/eval_aplus_mining_v11_tsm.py
Output: output/theme_eval/aplus_mining_v11_tsm_csi500_h20.json
"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 16 long-horizon TSM factor templates. All use rank() and windows >= 120.
# Operator substitutions (per task brief):
#   ts_delay(close, K)  ->  ts_shift(close, K)
#   ts_decay_linear(x, K)  ->  decay_linear(x, K)
EXPRESSIONS = [
    ("mom_12_1_252",     "rank(div(close, ts_shift(close, 252)) - 1)"),
    ("mom_9_1_180",      "rank(div(close, ts_shift(close, 180)) - 1)"),
    ("mom_6_1_126",      "rank(div(close, ts_shift(close, 126)) - 1)"),
    ("mom_12_1_120",     "rank(div(close, ts_shift(close, 120)) - 1)"),
    ("mom_mean_dev_252", "rank(div(close, ts_mean(close, 252)) - 1)"),
    ("dist_52w_high",    "rank(div(close, ts_max(close, 252)) - 1)"),
    ("reb_52w_low",      "rank(div(close, ts_min(close, 252)) - 1)"),
    ("dist_36w_high",    "rank(div(close, ts_max(close, 180)) - 1)"),
    ("tsm_smooth_252",   "rank(sign_power(ts_mean(returns, 252), 0.5))"),
    ("decay_mom_252",    "rank(decay_linear(returns, 252))"),
    ("decay_mom_180",    "rank(decay_linear(returns, 180))"),
    ("anti_beta_252",    "rank(negate(ts_corr(close, ts_mean(close, 252), 60)))"),
    ("anti_beta_ret",    "rank(negate(ts_corr(returns, ts_mean(returns, 252), 60)))"),
    ("sharpe_252",       "rank(div(ts_mean(returns, 252), add(ts_std(returns, 252), 0.01)))"),
    ("sharpe_180",       "rank(div(ts_mean(returns, 180), add(ts_std(returns, 180), 0.01)))"),
    ("long_mom_lowvol",  "rank(mul(rank(div(close, ts_shift(close, 252)) - 1), rank(negate(ts_std(returns, 60)))))"),
]


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi500")
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument("--end", default="2025-06-01")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    print(f"Evaluating {len(EXPRESSIONS)} A+ v11_tsm TSM factors on {args.pool} h={args.horizon}")

    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider

    t0 = time.time()
    dp = DataProvider()
    ev = Evaluator(data_provider=dp, universe=args.pool,
                   start_date=args.start, end_date=args.end,
                   horizon=args.horizon, use_mock_fallback=True)
    ev._ensure_data_loaded(args.horizon)
    print(f"Data load: {time.time()-t0:.1f}s")

    # Inject returns column from pct_change (the parquet has pct_change but no returns)
    if "returns" not in ev._price_df.columns and "pct_change" in ev._price_df.columns:
        ev._price_df["returns"] = ev._price_df["pct_change"] / 100.0

    parser = ev._make_parse_wrapper()
    results = []
    t0 = time.time()

    for name, expr in EXPRESSIONS:
        t1 = time.time()
        try:
            fv = parser(expr, ev._price_df)
            m = ev._compute_real_metrics(fv, args.horizon)
            d = {"name": name, "expression": expr,
                 "rank_ic": m.get("rank_ic", 0) or 0,
                 "ic_ir": m.get("ic_ir", 0) or 0,
                 "sharpe": m.get("sharpe", 0) or 0,
                 "turnover": m.get("turnover", 1.0) or 1.0,
                 "metric_path": m.get("metric_path", "mock")}
            if m.get("error"):
                d["error"] = m["error"]
            results.append(d)
            print(f"  [{name:<22s}] IC={d['rank_ic']:>+.4f} IR={d['ic_ir']:>+.4f} TO={d['turnover']:.4f} path={d['metric_path']} {time.time()-t1:5.1f}s")
        except Exception as e:
            results.append({"name": name, "expression": expr, "rank_ic": 0.0, "ic_ir": 0.0,
                            "sharpe": 0.0, "turnover": 1.0, "metric_path": "mock", "error": str(e)[:100]})
            print(f"  [{name:<22s}] FAIL: {str(e)[:60]}")

    total = time.time() - t0
    print(f"
Total: {total:.0f}s for {len(results)} factors")

    out_path = os.path.join(OUTPUT_DIR, f"aplus_mining_v11_tsm_{args.pool}_h{args.horizon}.json")
    with open(out_path, "w") as ff:
        json.dump({"generated_at": datetime.now().isoformat(),
                    "config": vars(args),
                    "n_factors": len(results),
                    "results": results}, ff, indent=2, ensure_ascii=False)
    print(f"Saved: {out_path}")

    results.sort(key=lambda r: -abs(r["rank_ic"]))
    print()
    print("=" * 90)
    print(f"  A+ Mining v11_tsm Results: pool={args.pool} h={args.horizon} ({len(results)} factors)")
    print("=" * 90)
    print(f"  {'Factor':<24s} {'IC':<9s} {'ICIR':<9s} {'Sharpe':<9s} {'TO':<9s} {'Path':<8s}")
    print(f"  {'-'*68}")
    for d in results[:10]:
        pm = "OK" if d["metric_path"] == "full" else ("~" if d["metric_path"] == "ic_approx" else "X")
        print(f"  {d['name'][:23]:<24s} {d['rank_ic']:>+8.4f} {d['ic_ir']:>+8.4f} {d['sharpe']:>+8.4f} {d['turnover']:>8.4f} {pm:<1s} {d['metric_path']:<7s}")

    valid = [d for d in results if d["metric_path"] in ("full", "ic_approx") and not d.get("error")]
    full_pass = sum(1 for d in valid if abs(d["rank_ic"]) >= 0.020)
    tier2 = sum(1 for d in valid if abs(d["rank_ic"]) >= 0.050)
    tier1 = sum(1 for d in valid if abs(d["rank_ic"]) >= 0.080)
    icir_pass = sum(1 for d in valid if abs(d["ic_ir"]) >= 0.40)
    to_pass = sum(1 for d in valid if d["turnover"] < 0.40)

    print()
    print(f"  |IC|>=0.020: {full_pass}/{len(results)} (target >=5)")
    print(f"  |IC|>=0.050: {tier2}/{len(results)} (target >=2)")
    print(f"  |IC|>=0.080: {tier1}/{len(results)} (Tier 1)")
    print(f"  |ICIR|>=0.40: {icir_pass}/{len(results)} (target >=3)")
    print(f"  TO<0.40: {to_pass}/{len(results)} (target >=5, long-horizon naturally low)")
    print()
    print(f"DONE v11_tsm: {len(results)} formulas, {tier2} tier2")


if __name__ == "__main__":
    main()
