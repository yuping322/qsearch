#!/usr/bin/env python3
"""A+ Factor Mining v25 — K-line shape + trend consistency + acceleration + vol-price dynamics + low-vol adjustment."""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

EXPRESSIONS = [
    ("s7a_align_5_10",              "rank(ts_corr(ts_mean(close, 5), ts_mean(close, 10), 10))"),
    ("s7a_align_10_20",             "rank(ts_corr(ts_mean(close, 10), ts_mean(close, 20), 20))"),
    ("s7a_align_5_20",              "rank(ts_corr(ts_mean(close, 5), ts_mean(close, 20), 20))"),
    ("s7a_consensus_z",             "rank(zscore(ts_corr(ts_mean(close, 5), ts_mean(close, 10), 10)) + zscore(ts_corr(ts_mean(close, 10), ts_mean(close, 20), 20)) + zscore(ts_corr(ts_mean(close, 5), ts_mean(close, 20), 20)))"),
    ("s7a_consensus_mul",           "rank(mul(ts_corr(ts_mean(close, 5), ts_mean(close, 10), 10), mul(ts_corr(ts_mean(close, 10), ts_mean(close, 20), 20), ts_corr(ts_mean(close, 5), ts_mean(close, 20), 20))))"),
    ("s7a_align_mul_ret",           "rank(mul(ts_corr(ts_mean(close, 10), ts_mean(close, 20), 20), ts_mean(returns, 10)))"),
    ("s7a_trend_consistency_20",    "rank(ts_corr(close, ts_mean(close, 20), 20))"),
    ("s7a_trend_consistency_10",    "rank(ts_corr(close, ts_mean(close, 10), 10))"),
    ("s7a_ret_consensus",           "rank(zscore(ts_mean(returns, 5)) + zscore(ts_mean(returns, 10)) + zscore(ts_mean(returns, 20)))"),
    ("s7a_trend_ret_composite",     "rank(mul(ts_corr(close, ts_mean(close, 10), 10), ts_mean(returns, 10)))"),
    ("s7a_ret_sign_consensus",      "rank(sign(ts_mean(returns, 5)) + sign(ts_mean(returns, 10)) + sign(ts_mean(returns, 20)))"),
    ("s7a_trend_consistency_decay", "rank(decay_linear(ts_corr(close, ts_mean(close, 20), 20), 10))"),
    ("s7b_accel_5d",                "rank(ts_delta(ts_corr(close, ts_mean(close, 5), 5), 5))"),
    ("s7b_accel_10d",               "rank(ts_delta(ts_corr(close, ts_mean(close, 10), 10), 5))"),
    ("s7b_accel_20d",               "rank(ts_delta(ts_corr(close, ts_mean(close, 20), 20), 5))"),
    ("s7b_ret_accel_5d",            "rank(ts_delta(ts_mean(returns, 5), 5))"),
    ("s7b_ret_accel_10d",           "rank(ts_delta(ts_mean(returns, 10), 5))"),
    ("s7b_trend_level_accel",       "rank(zscore(ts_corr(close, ts_mean(close, 10), 10)) + zscore(ts_delta(ts_corr(close, ts_mean(close, 10), 10), 5)))"),
    ("s7b_ret_level_accel",         "rank(zscore(ts_mean(returns, 10)) + zscore(ts_delta(ts_mean(returns, 10), 5)))"),
    ("s7b_accel_mul_ret",           "rank(mul(ts_delta(ts_corr(close, ts_mean(close, 10), 10), 5), ts_mean(returns, 10)))"),
    ("s7b_ret_slope_10",            "rank(div(ts_delta(close, 10), ts_std(returns, 10)))"),
    ("s7b_ret_slope_accel",         "rank(ts_delta(div(ts_delta(close, 10), ts_std(returns, 10)), 5))"),
    ("s7b_ret_mom_10",              "rank(ts_mean(returns, 10))"),
    ("s7b_accel_decay",             "rank(decay_linear(ts_delta(ts_corr(close, ts_mean(close, 10), 10), 5), 5))"),
    ("s7c_vol_trend_mul",           "rank(mul(ts_corr(volume, close, 10), ts_corr(close, ts_mean(close, 10), 10)))"),
    ("s7c_vol_ret_mul",             "rank(mul(ts_corr(volume, close, 10), ts_mean(returns, 10)))"),
    ("s7c_vol_price_corr_10",       "rank(ts_corr(volume, close, 10))"),
    ("s7c_vol_trend_ret",           "rank(mul(mul(ts_corr(volume, close, 10), ts_corr(close, ts_mean(close, 10), 10)), ts_mean(returns, 10)))"),
    ("s7c_vol_cov_10",              "rank(ts_cov(volume, close, 10))"),
    ("s7c_vol_ratio_trend",         "rank(mul(div(volume, adv20), ts_corr(close, ts_mean(close, 10), 10)))"),
    ("s7c_vol_ratio_ret",           "rank(mul(div(volume, adv20), ts_mean(returns, 10)))"),
    ("s7c_vol_price_z",             "rank(zscore(ts_corr(volume, close, 10)) + zscore(ts_corr(close, ts_mean(close, 10), 10)) + zscore(ts_mean(returns, 10)))"),
    ("s7c_vwap_trend_10",           "rank(ts_corr(vwap, ts_mean(vwap, 10), 10))"),
    ("s7c_vwap_ret_mul",            "rank(mul(ts_delta(vwap, 10), ts_mean(returns, 10)))"),
    ("s7c_vol_trend_decay",         "rank(decay_linear(mul(ts_corr(volume, close, 10), ts_corr(close, ts_mean(close, 10), 10)), 5))"),
    ("s7c_vol_ret_decay",           "rank(decay_linear(mul(ts_corr(volume, close, 10), ts_mean(returns, 10)), 5))"),
    ("s7d_ret_lowvol_mul",          "rank(mul(ts_mean(returns, 10), negate(ts_std(returns, 10))))"),
    ("s7d_trend_lowvol_mul",        "rank(mul(ts_corr(close, ts_mean(close, 10), 10), negate(ts_std(returns, 10))))"),
    ("s7d_sharpe_lowvol_mul",       "rank(mul(div(ts_mean(returns, 10), ts_std(returns, 10)), negate(ts_std(returns, 10))))"),
    ("s7d_sharpe_10",               "rank(div(ts_mean(returns, 10), ts_std(returns, 10)))"),
    ("s7d_trend_vol_ratio",         "rank(div(ts_corr(close, ts_mean(close, 10), 10), ts_std(returns, 10)))"),
    ("s7d_ret_lowvol_short",        "rank(mul(ts_mean(returns, 10), negate(ts_std(returns, 5))))"),
    ("s7d_trend_lowvol_volratio",   "rank(mul(mul(ts_corr(close, ts_mean(close, 10), 10), negate(ts_std(returns, 10))), div(volume, adv20)))"),
    ("s7d_accel_lowvol_mul",        "rank(mul(ts_delta(ts_mean(returns, 10), 5), negate(ts_std(returns, 5))))"),
    ("s7d_consensus_lowvol_mul",    "rank(mul(rank(zscore(ts_mean(returns, 5)) + zscore(ts_mean(returns, 10)) + zscore(ts_mean(returns, 20))), negate(ts_std(returns, 10))))"),
    ("s7d_sharpe_decay",            "rank(decay_linear(div(ts_mean(returns, 10), ts_std(returns, 10)), 5))"),
    ("s7d_trend_sharpe_quality",    "rank(mul(ts_corr(close, ts_mean(close, 20), 20), div(ts_mean(returns, 10), ts_std(returns, 10))))"),
    ("s7e_upper_shadow_5",          "rank(ts_mean(negate(sub(high, max(open, close))), 5))"),
    ("s7e_lower_shadow_5",          "rank(ts_mean(negate(sub(min(open, close), low)), 5))"),
    ("s7e_body_range_ratio_5",      "rank(ts_mean(div(abs(sub(close, open)), sub(high, low)), 5))"),
    ("s7e_upper_lower_ratio_5",     "rank(ts_mean(div(sub(high, max(open, close)), sub(min(open, close), low)), 5))"),
    ("s7e_hammer_5",                "rank(ts_mean(negate(div(sub(high, max(open, close)), sub(high, low))), 5))"),
    ("s7e_shooting_star_5",         "rank(ts_mean(negate(div(sub(min(open, close), low), sub(high, low))), 5))"),
    ("s7e_gap_1d",                  "rank(negate(ts_delta(open, 1)))"),
    ("s7e_gap_5d_mean",             "rank(negate(ts_mean(ts_delta(open, 1), 5)))"),
    ("s7e_intraday_range_5",        "rank(ts_mean(div(sub(high, low), close), 5))"),
    ("s7e_intraday_range_std_5",    "rank(ts_std(div(sub(high, low), close), 5))"),
    ("s7e_close_loc_5",             "rank(ts_mean(div(sub(close, low), sub(high, low)), 5))"),
    ("s7e_close_loc_10",            "rank(ts_mean(div(sub(close, low), sub(high, low)), 10))"),
    ("s7e_close_loc_std_5",         "rank(ts_std(div(sub(close, low), sub(high, low)), 5))"),
]

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi500")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2025-06-01")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    print(f"Evaluating {len(EXPRESSIONS)} A+ v25 k-shape expressions on {args.pool} h={args.horizon}")

    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider

    t0 = time.time()
    dp = DataProvider()
    ev = Evaluator(data_provider=dp, universe=args.pool,
                   start_date=args.start, end_date=args.end,
                   horizon=args.horizon, use_mock_fallback=True)
    print(f"Evaluator init: {time.time()-t0:.1f}s")

    formulas = [e[1] for e in EXPRESSIONS]
    names = [e[0] for e in EXPRESSIONS]

    t0 = time.time()
    results = ev.batch_evaluate(formulas, stock_pool=args.pool, horizon=args.horizon, max_workers=args.workers)
    elapsed = time.time() - t0
    print(f"Batch evaluate {len(results)} formulas: {elapsed:.1f}s ({elapsed/len(results):.1f}s each)")

    output_results = []
    for i, entry in enumerate(results):
        m = entry.metrics if hasattr(entry, 'metrics') else {}
        d = {
            "name": names[i],
            "expression": formulas[i],
            "rank_ic": m.get("rank_ic", 0) or 0,
            "ic_ir": m.get("ic_ir", 0) or 0,
            "sharpe": m.get("sharpe", 0) or 0,
            "turnover": m.get("turnover", 1.0) or 1.0,
            "metric_path": m.get("metric_path", "mock"),
        }
        output_results.append(d)

    out_path = os.path.join(OUTPUT_DIR, f"aplus_mining_v25_s7_k_shape_{args.pool}_h{args.horizon}.json")
    with open(out_path, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "config": vars(args),
            "n_factors": len(output_results),
            "results": output_results
        }, f, indent=2, ensure_ascii=False)

    output_results.sort(key=lambda r: -abs(r['rank_ic']))
    print(f"\n{'='*80}")
    print(f"  A+ Mining v25 Results: pool={args.pool} h={args.horizon}")
    print(f"{'='*80}")
    print(f"\n  {'Factor':<36s} {'IC':<8s} {'IC_IR':<8s} {'Sharpe':<8s} {'TO':<8s} {'Path':<8s}")
    print(f"  {'─'*80}")
    for d in output_results:
        print(f"  {d['name'][:35]:<36s} {d['rank_ic']:>+7.4f} {d['ic_ir']:>+7.4f} {d['sharpe']:>+7.4f} {d['turnover']:>7.4f} {d['metric_path']:<8s}")

    l0_pass = sum(1 for d in output_results if d['metric_path'] == 'full' and abs(d['rank_ic']) >= 0.02)
    print(f"\n  L0 passed: {l0_pass}/{len(output_results)}")
    print(f"  Saved: {out_path}")

if __name__ == "__main__":
    main()
