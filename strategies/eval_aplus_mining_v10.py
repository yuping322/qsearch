#!/usr/bin/env python3
"""A+ Factor Mining v10 — Genuinely Untouched Operators & Fresh Field Combinations.

Targets 10 operators that have NEVER appeared in any winning expression across
V5-V9, plus cross-operator ensembles.

Zero-use operators targeted:
  rsi, macd, Med (median), normalize, min, max, exp, tanh, sigmoid

Design:
- 7 families, ~33 expressions
- All use the proven rank(zscore(core) + zscore(negate(gdhs_change_pct)) + 
  zscore(negate(trade_count)) + zscore(negate(market_cap))) framework
"""
import sys, os, json, time, warnings
from datetime import datetime

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def G(sig):
    return (
        "rank(zscore(" + sig + ") + zscore(negate(gdhs_change_pct)) "
        "+ zscore(negate(trade_count)) + zscore(negate(market_cap)))"
    )

def H(sig_a, sig_b):
    return (
        "rank(zscore(" + sig_a + ") + zscore(" + sig_b + ") "
        "+ zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) "
        "+ zscore(negate(market_cap)))"
    )

EXPRESSIONS = [
    # Family 1: RSI-based (rsi — never used in V5-V9 winners)
    ("rsi_14_gdhs",           G("negate(rsi(close, 14))")),
    ("rsi_14_vwap_gdhs",      H("negate(rsi(close, 14))", "div(vwap, close)")),
    ("rsi_14_boll_gdhs",      H("negate(rsi(close, 14))", "negate(div(close, boll_mid(close, 20)))")),
    ("rsi_14_atr_gdhs",       H("negate(rsi(close, 14))", "negate(atr(14))")),
    ("rsi_14_ema_gdhs",       H("negate(rsi(close, 14))", "negate(div(close, ema(close, 20)))")),
    ("rsi_14_covvr_gdhs",     H("negate(rsi(close, 14))", "negate(ts_cov(volume, returns, 5))")),

    # Family 2: Median-based (Med — never used)
    ("med_20_gdhs",           G("negate(div(close, Med(close, 20)))")),
    ("med_10_gdhs",           G("negate(div(close, Med(close, 10)))")),
    ("med_40_gdhs",           G("negate(div(close, Med(close, 40)))")),
    ("med_20_vwap_gdhs",      H("negate(div(close, Med(close, 20)))", "div(vwap, close)")),

    # Family 3: min/max extremum (min, max — never used)
    ("min_20_gdhs",           G("negate(div(close, ts_min(close, 20)))")),
    ("max_20_gdhs",           G("div(close, ts_max(close, 20))")),
    ("range_20_gdhs",         G("div(sub(close, ts_min(close, 20)), sub(ts_max(close, 20), ts_min(close, 20)))")),
    ("min_10_gdhs",           G("negate(div(close, ts_min(close, 10)))")),
    ("max_10_gdhs",           G("div(close, ts_max(close, 10))")),

    # Family 4: normalize bounded (normalize — never used)
    ("norm_covvr_5_gdhs",     G("negate(normalize(ts_cov(volume, returns, 5)))")),
    ("norm_atr_gdhs",         G("negate(normalize(atr(14)))")),
    ("norm_boll_gdhs",        G("negate(normalize(div(close, boll_mid(close, 20))))")),
    ("norm_vol_gdhs",         G("negate(normalize(sqrt(volume)))")),

    # Family 5: tanh / sigmoid / exp bounded (tanh, sigmoid, exp — never used)
    ("tanh_covvr_5_gdhs",     G("tanh(negate(ts_cov(volume, returns, 5)))")),
    ("sigmoid_covvr_5_gdhs",  G("sigmoid(negate(ts_cov(volume, returns, 5)))")),
    ("tanh_ema_gdhs",         G("tanh(negate(div(close, ema(close, 20))))")),
    ("exp_neg_ema_gdhs",      G("exp(negate(div(close, ema(close, 20))))")),
    ("sigmoid_atr_gdhs",      G("negate(sigmoid(atr(14)))")),

    # Family 6: MACD trend acceleration (macd — never used)
    ("macd10_neg_gdhs",         G("negate(macd(close, 10))")),
    ("macd10_vwap_gdhs",        H("negate(macd(close, 10))", "div(vwap, close)")),
    ("macd10_boll_gdhs",        H("negate(macd(close, 10))", "negate(div(close, boll_mid(close, 20)))")),
    ("macd20_neg_gdhs",       G("negate(macd(close, 20))")),
    ("macd20_vwap_gdhs",      H("negate(macd(close, 20))", "div(vwap, close)")),
    ("macd20_boll_gdhs",      H("negate(macd(close, 20))", "negate(div(close, boll_mid(close, 20)))")),

    # Family 7: Cross-operator ensembles (operator families combined for 1st time)
    ("rsi_med_gdhs",          H("negate(rsi(close, 14))", "negate(div(close, Med(close, 20)))")),
    ("med_signp_gdhs",        H("negate(div(close, Med(close, 20)))", "negate(sign_power(returns, 2))")),
    ("norm_vr_signp_gdhs",    H("negate(normalize(ts_cov(volume, returns, 5)))", "negate(sign_power(returns, 2))")),
    ("tanh_ema_macd10_gdhs",    H("tanh(negate(div(close, ema(close, 20))))", "negate(macd(close, 10))")),
    ("med_min_gdhs",          H("negate(div(close, Med(close, 20)))", "negate(div(close, ts_min(close, 20)))")),
    ("tanh_cov_boll_gdhs",    H("tanh(negate(ts_cov(volume, returns, 5)))", "negate(div(close, boll_mid(close, 20)))")),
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

    print(f"Evaluating {len(EXPRESSIONS)} A+ v10 expressions on {args.pool} h={args.horizon}")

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

    out_path = os.path.join(OUTPUT_DIR, f"aplus_mining_v10_{args.pool}_h{args.horizon}.json")
    with open(out_path, "w") as ff:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "config": vars(args),
            "n_factors": len(output_results),
            "results": output_results
        }, ff, indent=2, ensure_ascii=False)

    output_results.sort(key=lambda r: -abs(r["rank_ic"]))
    print()
    print("=" * 100)
    print(f"  A+ Mining v10 Results: pool={args.pool} h={args.horizon}")
    print("=" * 100)
    print()
    print(f"  {'Factor':<38s} {'IC':<8s} {'IC_IR':<8s} {'Sharpe':<8s} {'TO':<8s} {'Path':<8s}")
    print(f"  {'─' * 80}")
    for d in output_results:
        path_mark = "\u2713" if d["metric_path"] == "full" else "~"
        print(f"  {path_mark} {d['name'][:36]:<37s} {d['rank_ic']:>+7.4f} {d['ic_ir']:>+7.4f} {d['sharpe']:>+7.4f} {d['turnover']:>7.4f} {d['metric_path']:<8s}")

    total = len(output_results)
    full_pass = sum(1 for d in output_results if d["metric_path"] in ("full",) and abs(d["rank_ic"]) >= 0.02)
    ic_only = sum(1 for d in output_results if d["metric_path"] == "ic_approx" and abs(d["rank_ic"]) >= 0.02)
    tier1 = sum(1 for d in output_results if d["metric_path"] == "full" and abs(d["rank_ic"]) >= 0.15)
    tier2 = sum(1 for d in output_results if d["metric_path"] == "full" and abs(d["rank_ic"]) >= 0.10)
    fail = sum(1 for d in output_results if d["metric_path"] not in ("full", "ic_approx"))
    print()
    print(f"  Full path evaluated: {full_pass}/{total}")
    print(f"  ic_approx passed (|IC|>=0.02): {ic_only}/{total}")
    print(f"  Full evaluation failures: {fail}/{total}")
    print(f"  Tier 1 full (IC>=0.15): {tier1}")
    print(f"  Tier 2 full (IC>=0.10): {tier2}")
    print(f"  Saved: {out_path}")

    # Per-family summary
    print()
    print(f"  {'─' * 80}")
    print(f"  Per-family summary:")
    family_map = {
        "RSI":    [1, 2, 3, 4, 5, 6],
        "MED":    [7, 8, 9, 10],
        "MINMAX": [11, 12, 13, 14, 15],
        "NORM":   [16, 17, 18, 19],
        "TANH":   [20, 21, 22, 23, 24],
        "MACD":   [25, 26, 27],
        "ENSEMBLE": [28, 29, 30, 31, 32, 33],
    }
    for fam, indices in family_map.items():
        fam_results = [output_results[i-1] for i in indices if i <= len(output_results)]
        t1 = sum(1 for r in fam_results if r['metric_path'] == 'full' and abs(r['rank_ic']) >= 0.15)
        t2 = sum(1 for r in fam_results if r['metric_path'] == 'full' and abs(r['rank_ic']) >= 0.10)
        fail_ct = sum(1 for r in fam_results if r['metric_path'] not in ('full', 'ic_approx'))
        print(f"  {fam:<12s} {len(fam_results):>2d} exp | Tier1={t1} Tier2={t2} Fail={fail_ct}")


if __name__ == "__main__":
    main()
