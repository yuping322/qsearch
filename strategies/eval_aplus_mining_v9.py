#!/usr/bin/env python3
"""A+ Factor Mining v9 — Zero-Use Operators: weighted_ts_corr, sign_power, group_zscore,
   Bollinger Bands, ATR, quantile, ts_argmin, ema, and cross-operator ensembles.

Design:
- All operators in V9 have 0 usage across V5-V8 winning expressions
- 13 families, 41 expressions — covering ALL zero-use operators in the registry
"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def G(sig):
    return "rank(zscore(" + sig + ") + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"

def H(sig_a, sig_b, extra=None):
    if extra:
        return "rank(zscore(" + sig_a + ") + zscore(" + sig_b + ") + zscore(" + extra + ") + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"
    return "rank(zscore(" + sig_a + ") + zscore(" + sig_b + ") + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"

EXPRESSIONS = [
    # Family 1: weighted_corr
    ("wcorr_vr_5_gdhs", G("negate(weighted_ts_corr(volume, returns, 5))")),
    ("wcorr_vr_10_gdhs", G("negate(weighted_ts_corr(volume, returns, 10))")),
    ("wcorr_vr_5_vwap_gdhs", H("negate(weighted_ts_corr(volume, returns, 5))", "div(vwap, close)")),
    ("wcorr_rv_5_gdhs", G("negate(weighted_ts_corr(returns, volume, 5))")),
    ("wcorr_rv_5_vwap_gdhs", H("negate(weighted_ts_corr(returns, volume, 5))", "div(vwap, close)")),
    # Family 2: sign_power
    ("sp_netmf_05_gdhs", G("sign_power(net_mf_vol, 0.5)")),
    ("sp_netmf_05_vwap_gdhs", H("sign_power(net_mf_vol, 0.5)", "div(vwap, close)")),
    ("sp_ret_2_gdhs", G("negate(sign_power(returns, 2))")),
    ("sp_netmf_2_gdhs", G("sign_power(net_mf_vol, 2)")),
    # Family 3: group_zscore
    ("gz_vwap_gdhs", G("negate(group_zscore(div(vwap, close), industry))")),
    ("gz_netmf_gdhs", G("group_zscore(net_mf_vol, industry)")),
    ("gz_covvr5_gdhs", G("group_zscore(negate(ts_cov(volume, returns, 5)), industry)")),
    ("gz_turn_gdhs", G("negate(group_zscore(turnover_rate_f, industry))")),
    # Family 4: boll
    ("boll_low_gdhs", G("div(close, boll_lower(close, 20))")),
    ("boll_up_neg_gdhs", G("negate(div(close, boll_upper(close, 20)))")),
    ("boll_mid_neg_gdhs", G("negate(div(close, boll_mid(close, 20)))")),
    ("boll_low_vwap_gdhs", H("div(close, boll_lower(close, 20))", "div(vwap, close)")),
    # Family 5: atr
    ("atr_14_gdhs", G("negate(atr(14))")),
    ("atr_5_gdhs", G("negate(atr(5))")),
    ("atr_ratio_gdhs", G("negate(div(atr(14), ts_mean(atr(14), 60)))")),
    ("atr_close_gdhs", G("negate(div(atr(14), close))")),
    # Family 6: quantile
    ("q_vol_95_gdhs", G("negate(log(quantile(volume, 20, 0.95)))")),
    ("q_amt_95_gdhs", G("negate(log(quantile(amount, 20, 0.95)))")),
    ("q_ret_95_gdhs", G("negate(quantile(returns, 20, 0.95))")),
    ("q_ret_05_gdhs", G("negate(quantile(returns, 20, 0.05))")),
    # Family 7: argmax
    ("argmax_amt_10_gdhs", G("negate(ts_argmax(amount, 10))")),
    ("argmax_turn_10_gdhs", G("negate(ts_argmax(turnover_rate_f, 10))")),
    ("argmax_amt_10_vwap_gdhs", H("negate(ts_argmax(amount, 10))", "div(vwap, close)")),
    # Family 8: ema
    ("ema_close_20_gdhs", G("negate(div(close, ema(close, 20)))")),
    ("ema_5_20_gdhs", G("negate(div(ema(close, 5), ema(close, 20)))")),
    ("ema_vwap_gdhs", H("negate(div(close, ema(close, 20)))", "div(vwap, close)")),
    # Family 9: argmin
    ("argmin_vol_10_gdhs", G("ts_argmin(volume, 10)")),
    ("argmin_amt_10_gdhs", G("ts_argmin(amount, 10)")),
    # Family 10: ensemble
    ("ensemble_wcorr_cov_gdhs",
     "rank(zscore(negate(weighted_ts_corr(volume, returns, 5))) + zscore(negate(ts_cov(volume, returns, 5))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("ensemble_sp_gz_gdhs",
     "rank(zscore(sign_power(net_mf_vol, 0.5)) + zscore(group_zscore(negate(ts_cov(volume, returns, 5)), industry)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    # Family 11: sp_ext
    ("sp_logturn_05_gdhs", G("negate(sign_power(log(turnover_rate_f), 0.5))")),
    ("sp_amt_05_gdhs", G("negate(sign_power(sqrt(amount), 0.5))")),
    # Family 12: boll_atr
    ("boll_atr_gdhs", H("div(close, boll_lower(close, 20))", "negate(atr(14))")),
    # Family 13: gz_ext
    ("gz_vwap_netmf_gdhs", H("negate(group_zscore(div(vwap, close), industry))", "group_zscore(net_mf_vol, industry)")),
]


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi1000")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2025-06-01")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    print(f"Evaluating {len(EXPRESSIONS)} A+ v9 expressions on {args.pool} h={args.horizon}")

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
        m = entry.metrics if hasattr(entry, "metrics") else {}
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

    out_path = os.path.join(OUTPUT_DIR, f"aplus_mining_v9_{args.pool}_h{args.horizon}.json")
    with open(out_path, "w") as ff:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "config": vars(args),
            "n_factors": len(output_results),
            "results": output_results
        }, ff, indent=2, ensure_ascii=False)

    output_results.sort(key=lambda r: -abs(r["rank_ic"]))
    print()
    print("=" * 80)
    print(f"  A+ Mining v9 Results: pool={args.pool} h={args.horizon}")
    print("=" * 80)
    print()
    print(f"  {'Factor':<38s} {'IC':<8s} {'IC_IR':<8s} {'Sharpe':<8s} {'TO':<8s} {'Path':<8s}")
    print(f"  {'─' * 80}")
    for d in output_results:
        path_mark = "\u2713" if d["metric_path"] == "full" else "~"
        print(f"  {path_mark} {d['name'][:36]:<37s} {d['rank_ic']:>+7.4f} {d['ic_ir']:>+7.4f} {d['sharpe']:>+7.4f} {d['turnover']:>7.4f} {d['metric_path']:<8s}")

    full_pass = sum(1 for d in output_results if d["metric_path"] in ("full",) and abs(d["rank_ic"]) >= 0.02)
    ic_pass = sum(1 for d in output_results if d["metric_path"] == "ic_approx" and abs(d["rank_ic"]) >= 0.02)
    tier1 = sum(1 for d in output_results if d["metric_path"] == "full" and abs(d["rank_ic"]) >= 0.15)
    tier2 = sum(1 for d in output_results if d["metric_path"] == "full" and abs(d["rank_ic"]) >= 0.10)
    print()
    print(f"  Full path passed (|IC|>=0.02): {full_pass}/{len(output_results)}")
    print(f"  ic_approx passed (|IC|>=0.02): {ic_pass}/{len(output_results)}")
    print(f"  Tier 1 full (IC>=0.15): {tier1}")
    print(f"  Tier 2 full (IC>=0.10): {tier2}")
    print(f"  Saved: {out_path}")

if __name__ == "__main__":
    main()
