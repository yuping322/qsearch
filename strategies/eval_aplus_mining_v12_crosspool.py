#!/usr/bin/env python3
"""V12 Cross-Pool — Test V12 winners on hs300, csi1000

Selects only factors with REAL data (not mock) from V12.
"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def H(sig_a, sig_b, extra=None):
    if extra:
        return f"rank(zscore({sig_a}) + zscore({sig_b}) + zscore({extra}) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"
    return f"rank(zscore({sig_a}) + zscore({sig_b}) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"

def triple(sig_a, sig_b, sig_c):
    return f"rank(zscore({sig_a}) + zscore({sig_b}) + zscore({sig_c}) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"

EXPRESSIONS = [
    # Family 2: MSCI sub-dimension cross (all full path, best for hs300)
    ("msci_env_gov_gdhs", H("esg_msci_environment", "esg_msci_governance")),
    ("msci_social_gov_gdhs", H("esg_msci_social", "esg_msci_governance")),
    ("msci_all_three_gdhs", triple("esg_msci_environment", "esg_msci_social", "esg_msci_governance")),
    ("msci_env_social_gdhs", H("esg_msci_environment", "esg_msci_social")),
    ("msci_env_hz_gdhs", H("esg_msci_environment", "esg_hz_score")),
    ("msci_social_hz_gdhs", H("esg_msci_social", "esg_hz_score")),

    # Repurchase + ESG (L3 field, may be real)
    ("repurchase_msci_gdhs", H("repurchase_amount", "esg_msci_governance")),
    ("repurchase_esg_gdhs", H("repurchase_amount", "esg_hz_score")),

    # Forecast + MSCI (extend V11 — may partially work on hs300)
    ("fc_msci_env_gdhs", H("forecast_positive_ratio", "esg_msci_environment")),
    ("fc_msci_social_gdhs", H("forecast_positive_ratio", "esg_msci_social")),
    ("fc_msci_all_gdhs", triple("forecast_positive_ratio", "esg_msci_score", "yjbb_roe")),

    # Volume triples (may not work on hs300 but worth testing)
    ("cov_msci_fc_gdhs", triple("negate(ts_cov(volume, returns, 5))", "esg_msci_governance",
                                 "forecast_positive_ratio")),
    ("vol_msci_fc_gdhs", triple("negate(volume_ratio)", "esg_msci_governance",
                                 "forecast_positive_ratio")),

    # Fundamental triplets
    ("profit_rev_cfps_gdhs", triple("yjbb_profit_yoy", "yjbb_revenue_yoy", "yjbb_cfps")),
    ("roe_cfps_eps_gdhs", triple("yjbb_roe", "yjbb_cfps", "yjbb_eps")),

    # V10 top factors for reference
    ("hsgt_esg_gdhs", H("hsgt_hold_pct", "esg_hz_score")),
    ("esg_msci_gdhs", H("esg_hz_score", "esg_msci_score")),
    ("msci_cfps_gdhs", H("esg_msci_governance", "yjbb_cfps")),
    ("msci_env_cfps_gdhs", H("esg_msci_environment", "yjbb_cfps")),
]


def run_pool(pool="hs300", horizon=5, workers=4):
    print(f"\n{'='*70}")
    print(f"  V12 Cross-pool: {len(EXPRESSIONS)} factors on {pool} h={horizon}")
    print(f"{'='*70}")

    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider

    t0 = time.time()
    dp = DataProvider()
    ev = Evaluator(data_provider=dp, universe=pool,
                   start_date="2024-01-01", end_date="2025-06-01",
                   horizon=horizon, use_mock_fallback=True)
    print(f"  Init: {time.time()-t0:.1f}s")

    formulas = [e[1] for e in EXPRESSIONS]
    names = [e[0] for e in EXPRESSIONS]

    t0 = time.time()
    results = ev.batch_evaluate(formulas, stock_pool=pool, horizon=horizon, max_workers=workers)
    elapsed = time.time() - t0
    print(f"  Eval {len(results)} formulas: {elapsed:.1f}s")

    output_results = []
    for i, entry in enumerate(results):
        m = entry.metrics if hasattr(entry, 'metrics') else {}
        d = {
            "name": names[i],
            "rank_ic": m.get("rank_ic", 0) or 0,
            "ic_ir": m.get("ic_ir", 0) or 0,
            "sharpe": m.get("sharpe", 0) or 0,
            "turnover": m.get("turnover", 1.0) or 1.0,
            "metric_path": m.get("metric_path", "mock"),
        }
        output_results.append(d)

    out_path = os.path.join(OUTPUT_DIR, f"v12_crosspool_{pool}_h{horizon}.json")
    with open(out_path, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "pool": pool,
            "horizon": horizon,
            "n_factors": len(output_results),
            "results": output_results
        }, f, indent=2, ensure_ascii=False)

    output_results.sort(key=lambda r: -abs(r['rank_ic']))
    print(f"\n  {'Factor':<35s} {'IC':<9s} {'IC_IR':<9s} {'Sharpe':<9s} {'TO':<8s} {'Path':<8s}")
    print(f"  {'─'*75}")
    for d in output_results:
        print(f"  {d['name'][:34]:<35s} {d['rank_ic']:>+8.4f} {d['ic_ir']:>+8.4f} {d['sharpe']:>+8.4f} {d['turnover']:>7.4f} {d['metric_path']:<8s}")

    full_pass = sum(1 for d in output_results if d['metric_path'] in ('full','ic_approx') and abs(d['rank_ic']) >= 0.02)
    strong = sum(1 for d in output_results if d['metric_path'] in ('full','ic_approx') and abs(d['rank_ic']) >= 0.10)
    tier1 = sum(1 for d in output_results if d['metric_path'] in ('full','ic_approx') and abs(d['rank_ic']) >= 0.15)
    print(f"\n  Full/ic_approx pass (|IC|>=0.02): {full_pass}/{len(output_results)}")
    print(f"  Strong (|IC|>=0.10): {strong}/{len(output_results)}")
    print(f"  Tier 1 (|IC|>=0.15): {tier1}/{len(output_results)}")
    print(f"  Saved: {out_path}")
    return output_results


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pools", nargs="+", default=["hs300", "csi1000"])
    parser.add_argument("--horizon", type=int, default=5)
    args = parser.parse_args()
    for pool in args.pools:
        run_pool(pool, args.horizon, workers=4)


if __name__ == "__main__":
    main()
