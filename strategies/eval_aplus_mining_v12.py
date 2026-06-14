#!/usr/bin/env python3
"""A+ Factor Mining v12 — Extend proven patterns into untapped combination space

New directions (all offline-minable from alpha_zoo.db):
  1. Forecast + MSCI Environment/Social (extension of V11's fc_msci_score)
  2. MSCI sub-dimension cross (environment × social × governance)
  3. BTS (block trade) + ESG cross
  4. Event/Repurchase + ESG cross
  5. HSGT derived signals (accumulated flow, double-smooth)
  6. Cross triple with volume × ESG × forecast
  7. Fundamental triplet expansion
  8. Forecast delta (momentum of positive ratio)
"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def G(sig):
    return f"rank(zscore({sig}) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"

def H(sig_a, sig_b, extra=None):
    if extra:
        return f"rank(zscore({sig_a}) + zscore({sig_b}) + zscore({extra}) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"
    return f"rank(zscore({sig_a}) + zscore({sig_b}) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"

def triple(sig_a, sig_b, sig_c):
    return f"rank(zscore({sig_a}) + zscore({sig_b}) + zscore({sig_c}) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"

EXPRESSIONS = [
    # === Family 1: Forecast + MSCI Environment/Social (extends V11 Family 3) ===
    # V11 did: fc_msci_score_gdhs (IC=0.2206), fc_msci_gov_gdhs (IC=0.2180)
    # New: forecast × environment, forecast × social, forecast × combined
    ("fc_msci_env_gdhs", H("forecast_positive_ratio", "esg_msci_environment")),
    ("fc_msci_social_gdhs", H("forecast_positive_ratio", "esg_msci_social")),
    ("fc_msci_env_gov_gdhs", H("forecast_positive_ratio", "esg_msci_environment",
                               extra="esg_msci_governance")),
    ("fc_msci_all_gdhs", triple("forecast_positive_ratio", "esg_msci_score", "yjbb_roe")),
    ("fc_msci_env_roe_gdhs", triple("forecast_positive_ratio", "esg_msci_environment", "yjbb_roe")),

    # === Family 2: MSCI sub-dimension cross (NEW — never tested before) ===
    # Combine MSCI environment, social, governance with each other
    ("msci_env_social_gdhs", H("esg_msci_environment", "esg_msci_social")),
    ("msci_env_gov_gdhs", H("esg_msci_environment", "esg_msci_governance")),
    ("msci_social_gov_gdhs", H("esg_msci_social", "esg_msci_governance")),
    ("msci_all_three_gdhs", triple("esg_msci_environment", "esg_msci_social", "esg_msci_governance")),
    # MSCI sub-dimension + Chinese ESG cross
    ("msci_env_hz_gdhs", H("esg_msci_environment", "esg_hz_score")),
    ("msci_social_hz_gdhs", H("esg_msci_social", "esg_hz_score")),

    # === Family 3: BTS (Block Trade) + ESG cross (uncharted territory) ===
    # bts_* fields are ic_approx (partial real data)
    ("bts_esg_gdhs", H("bts_amount", "esg_hz_score")),
    ("bts_msci_gdhs", H("bts_amount", "esg_msci_governance")),
    ("bts_discount_esg_gdhs", H("negate(bts_discount)", "esg_hz_score")),
    ("bts_mcap_esg_gdhs", H("negate(bts_mcap_ratio)", "esg_hz_score")),
    ("bts_mcap_msci_gdhs", H("negate(bts_mcap_ratio)", "esg_msci_governance")),

    # === Family 4: Event/Repurchase/Holder + ESG cross ===
    # L3 fields that haven't been combined with ESG
    ("repurchase_esg_gdhs", H("repurchase_amount", "esg_hz_score")),
    ("repurchase_msci_gdhs", H("repurchase_amount", "esg_msci_governance")),
    ("event_esg_gdhs", H("event_count", "esg_hz_score")),
    ("event_msci_gdhs", H("event_count", "esg_msci_governance")),
    ("holder_esg_gdhs", H("negate(holder_number_1q)", "esg_hz_score")),
    ("holder_msci_gdhs", H("negate(holder_number_1q)", "esg_msci_governance")),

    # === Family 5: HSGT derived signals ===
    # Double-smoothing and accumulated flow
    ("hsgt_ds_gdhs", H("ts_mean(ts_mean(hsgt_daily_add_amount, 5), 5)", "negate(gdhs_change_pct)")),
    ("hsgt_flo_gdhs", G("ts_mean(cummax(hsgt_daily_add_amount), 20)")),
    ("hsgt_smooth5_esg_gdhs", H("ts_mean(hsgt_daily_add_amount, 5)", "esg_hz_score")),
    ("hsgt_smooth5_esg_roe_gdhs",
     triple("ts_mean(hsgt_daily_add_amount, 5)", "esg_hz_score", "yjbb_roe")),

    # === Family 6: Cross triple with volume × ESG × forecast ===
    # Volume covariance + ESG + forecast — three independent signal spaces
    ("cov_esg_fc_gdhs", triple("negate(ts_cov(volume, returns, 5))", "esg_hz_score",
                                "forecast_positive_ratio")),
    ("cov_msci_fc_gdhs", triple("negate(ts_cov(volume, returns, 5))", "esg_msci_governance",
                                 "forecast_positive_ratio")),
    # Volume ratio + ESG + forecast
    ("vol_esg_fc_gdhs", triple("negate(volume_ratio)", "esg_hz_score", "forecast_positive_ratio")),
    ("vol_msci_fc_gdhs", triple("negate(volume_ratio)", "esg_msci_governance",
                                 "forecast_positive_ratio")),

    # === Family 7: Fundamental triplet expansion ===
    # Three-fundamental combination
    ("roe_cfps_eps_gdhs", triple("yjbb_roe", "yjbb_cfps", "yjbb_eps")),
    ("profit_rev_cfps_gdhs", triple("yjbb_profit_yoy", "yjbb_revenue_yoy", "yjbb_cfps")),
    # Fundamental + forecast
    ("roe_fc_gdhs", H("yjbb_roe", "forecast_positive_ratio")),
    ("cfps_fc_gdhs", H("yjbb_cfps", "forecast_positive_ratio")),

    # === Family 8: Forecast delta (momentum of positive ratio) ===
    ("fc_delta5_gdhs", G("ts_delta(forecast_positive_ratio, 5)")),
    ("fc_delta10_gdhs", G("ts_delta(forecast_positive_ratio, 10)")),
    ("fc_delta5_esg_gdhs", H("ts_delta(forecast_positive_ratio, 5)", "esg_hz_score")),
    ("fc_delta5_msci_gdhs", H("ts_delta(forecast_positive_ratio, 5)", "esg_msci_governance")),

    # === Family 9: HSGT × Fundamental (value cross) ===
    ("hsgt_roe_gdhs", H("hsgt_daily_add_amount", "yjbb_roe")),
    ("hsgt_cfps_gdhs", H("hsgt_daily_add_amount", "yjbb_cfps")),
    ("hsgt_eps_gdhs", H("hsgt_daily_add_amount", "yjbb_eps")),
    ("hsgt_hold_roe_gdhs", H("hsgt_hold_pct", "yjbb_roe")),
]


def run_pool(pool="csi500", horizon=5, workers=4):
    print(f"\n{'='*70}")
    print(f"  V12: Evaluating {len(EXPRESSIONS)} expressions on {pool} h={horizon}")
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

    out_path = os.path.join(OUTPUT_DIR, f"aplus_mining_v12_{pool}_h{horizon}.json")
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
        ic = d['rank_ic']
        ic_str = f"{ic:>+8.4f}"
        if abs(ic) >= 0.15:
            ic_str = f"**{ic:>+6.4f}**"
        elif abs(ic) >= 0.10:
            ic_str = f"*{ic:>+7.4f}*"
        print(f"  {d['name'][:34]:<35s} {ic_str:>8s} {d['ic_ir']:>+8.4f} {d['sharpe']:>+8.4f} {d['turnover']:>7.4f} {d['metric_path']:<8s}")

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
    parser.add_argument("--pool", default="csi500")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run_pool(args.pool, args.horizon, args.workers)


if __name__ == "__main__":
    main()
