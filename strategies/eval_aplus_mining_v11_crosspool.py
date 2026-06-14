#!/usr/bin/env python3
"""V11 Cross-Pool Validation — Test best new V11 factors on hs300, csi1000

Selects only genuinely NEW factors (not tested in V10) with |IC|>=0.10 on csi500.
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
    # Family 3: Forecast + ESG cross (NEW — strongest V11 family!)
    ("fc_msci_score_gdhs", H("forecast_positive_ratio", "esg_msci_score")),
    ("fc_msci_gov_gdhs", H("forecast_positive_ratio", "esg_msci_governance")),
    ("fc_roe_gdhs", H("forecast_positive_ratio", "yjbb_roe")),
    ("fc_gap_gdhs", H("forecast_positive_ratio", "negate(forecast_rating_neutral)")),

    # Family 1: Deep MSCI ESG sub-dimensions (environment/social) + fundamentals
    ("msci_env_profit_gdhs", H("esg_msci_environment", "yjbb_profit_yoy")),
    ("msci_env_rev_gdhs", H("esg_msci_environment", "yjbb_revenue_yoy")),
    ("msci_env_cfps_gdhs", H("esg_msci_environment", "yjbb_cfps")),
    ("msci_social_profit_gdhs", H("esg_msci_social", "yjbb_profit_yoy")),
    ("msci_social_rev_gdhs", H("esg_msci_social", "yjbb_revenue_yoy")),
    ("msci_social_cfps_gdhs", H("esg_msci_social", "yjbb_cfps")),
    ("msci_gov_eps_gdhs", H("esg_msci_governance", "yjbb_eps")),

    # Family 2: HSGT multi-timeframe + ESG
    ("hsgt_mean5_msci_gdhs", H("ts_mean(hsgt_daily_add_amount, 5)", "esg_msci_governance")),
    ("hsgt_mean5_gdhs", H("ts_mean(hsgt_daily_add_amount, 5)", "negate(gdhs_change_pct)")),
    ("hsgt_mean5_roe_gdhs", H("ts_mean(hsgt_daily_add_amount, 5)", "yjbb_roe")),

    # Family 4: Volume quality + ESG cross
    ("cov_vr_msci_gdhs", H("negate(ts_cov(volume, returns, 5))", "esg_msci_governance")),
    ("vol_neg_msci_gdhs", H("negate(volume_ratio)", "esg_msci_governance")),
    ("cov_vr_esg_gdhs", H("negate(ts_cov(volume, returns, 5))", "esg_hz_score")),

    # Family 5: Cross-domain triples
    ("triple_msci_hsgt_fc_gdhs", triple("esg_msci_governance", "hsgt_daily_add_amount", "forecast_positive_ratio")),
    ("triple_msci_hsgt_roe_gdhs", triple("esg_msci_governance", "hsgt_daily_add_amount", "yjbb_roe")),

    # Family 7: Pure fundamental cross
    ("roe_cfps_gdhs", H("yjbb_roe", "yjbb_cfps")),
    ("profit_rev_gdhs", H("yjbb_profit_yoy", "yjbb_revenue_yoy")),

    # V10 top factors included for comparison (re-validate on hs300)
    ("hsgt_esg_gdhs", H("hsgt_hold_pct", "esg_hz_score")),
    ("esg_msci_gdhs", H("esg_hz_score", "esg_msci_score")),
    ("msci_cfps_gdhs", H("esg_msci_governance", "yjbb_cfps")),
]


def load_previous_results(pool, path_prefix="v10_crosspool"):
    """Load previously saved cross-pool results for comparison."""
    fpath = os.path.join(OUTPUT_DIR, f"{path_prefix}_{pool}_h5.json")
    try:
        with open(fpath) as f:
            d = json.load(f)
        return {r["name"]: r for r in d.get("results", [])}
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def run_pool(pool="hs300", horizon=5, workers=4):
    print(f"\n{'='*70}")
    print(f"  V11 Cross-pool: Validating on {pool} h={horizon}")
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
            "expression": formulas[i],
            "rank_ic": m.get("rank_ic", 0) or 0,
            "ic_ir": m.get("ic_ir", 0) or 0,
            "sharpe": m.get("sharpe", 0) or 0,
            "turnover": m.get("turnover", 1.0) or 1.0,
            "metric_path": m.get("metric_path", "mock"),
        }
        output_results.append(d)

    out_path = os.path.join(OUTPUT_DIR, f"v11_crosspool_{pool}_h{horizon}.json")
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


def comparison_table(all_results):
    print(f"\n{'='*70}")
    print(f"  V11 Cross-Pool Comparison (|IC|>=0.05 on >=1 pool)")
    print(f"{'='*70}")

    # Build factor × pool matrix
    factors = set()
    for pool_name, results in all_results.items():
        for r in results:
            factors.add(r["name"])
    factors = sorted(factors)

    rows = []
    for name in factors:
        row = {"name": name}
        for pool_name in all_results:
            vals = [r for r in all_results[pool_name] if r["name"] == name]
            row[pool_name] = vals[0]["rank_ic"] if vals else 0.0
        pools_hit = sum(1 for p in all_results if abs(row.get(p, 0)) >= 0.05)
        row["robust"] = "★★★" if pools_hit >= 3 else ("★★" if pools_hit >= 2 else "★")
        rows.append(row)

    rows.sort(key=lambda r: -max(abs(r.get(p, 0)) for p in all_results))

    print(f"\n  {'Rank':<5s} {'Factor':<35s}", end="")
    for p in all_results:
        print(f" {p:<9s}", end="")
    print(f" {'Robust':<8s}")
    print(f"  {'─'*70}")
    for i, r in enumerate(rows, 1):
        print(f"  {i:<5d} {r['name'][:34]:<35s}", end="")
        for p in all_results:
            print(f" {r.get(p, 0):>+8.4f}", end="")
        print(f" {r['robust']:<8s}")

    strong_on_primary = sum(1 for r in rows if abs(r.get("hs300", 0)) >= 0.10)
    print(f"\n  Summary:")
    print(f"    |IC|>=0.05 on all pools: {sum(1 for r in rows if all(abs(r.get(p,0))>=0.05 for p in all_results))}/{len(rows)}")
    print(f"    |IC|>=0.05 on 2+/pools: {sum(1 for r in rows if sum(1 for p in all_results if abs(r.get(p,0))>=0.05)>=2)}/{len(rows)}")
    print(f"    hs300 |IC|>=0.10: {strong_on_primary}/{len(rows)}")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pools", nargs="+", default=["hs300", "csi1000"])
    parser.add_argument("--horizon", type=int, default=5)
    args = parser.parse_args()

    all_results = {}
    for pool in args.pools:
        all_results[pool] = run_pool(pool, args.horizon, workers=4)

    comparison_table(all_results)


if __name__ == "__main__":
    main()
