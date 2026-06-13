#!/usr/bin/env python3
"""A+ Factor Mining v10 — Offline-Minable Directions: Keyword Heat, MSCI ESG, HSGT, Block Trading

Design Philosophy:
- V1-V9 proved the G(sig) and H(sig_a, sig_b) pattern works across ALL pools
- V10 targets the ONLY remaining untapped data fields with real data paths
- Tier 1: Keyword Heat (proven composite IC=0.13 on csi500), MSCI ESG (IC=0.07 composite)
- Tier 2: HSGT North-Bound (full data), Block Trading (ic_approx), ESG Ensemble
- Tier 3: Cross-domain composites (keyword + ESG + HSGT)
- All expressions use the proven G()/H() pattern with gdhs + smallcap core

Why these directions:
- Keyword Heat: proven IC=+0.1283 on csi500 with kw_neg_gdhs. negate(keyword_total_heat) 
  means LOW attention = positive signal (contrarian). Completely orthogonal to V8/V9.
- MSCI ESG: IC=+0.0692 on csi500 with msci_governance+roe. Untapped MSCI fields.
  ESG+fundamental is the ONLY proved hs300-effective signal path.
- HSGT North-Bound: IC=+0.0367 on csi500 with hsgt_add_gdhs. Full real data path.
  Direct foreign institutional flow capture.
- Block Trading: bts_mcap_ratio standalone IC=-0.0773 on csi500. 
  High block trade concentration = potential distribution signal.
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

EXPRESSIONS = [
    # ===== Family 1: Keyword Heat (关键词热度反转) =====
    # Proven on csi500: kw_neg_gdhs IC=+0.1283. Core logic: LOW heat = contrarian buy signal.
    ("kw_neg_gdhs", G("negate(keyword_total_heat)")),
    ("kw_max_neg_gdhs", G("negate(keyword_max_heat)")),
    ("kw_cnt_neg_gdhs", G("negate(keyword_count)")),
    ("kw_tot_vwap_gdhs", H("negate(keyword_total_heat)", "div(vwap, close)")),
    ("kw_neg_delta5_gdhs", G("negate(ts_delta(keyword_total_heat, 5))")),
    ("kw_max_delta5_gdhs", G("negate(ts_delta(keyword_max_heat, 5))")),
    ("kw_esg_gdhs", H("negate(keyword_total_heat)", "esg_hz_score")),
    ("kw_corr_ret_10_gdhs", G("negate(ts_corr(keyword_total_heat, returns, 10))")),

    # ===== Family 2: MSCI ESG + Fundamental (MSCI ESG+基本面质量) =====
    # Proven on csi500: msci_roe_gdhs IC=+0.0692. MSCI governance + ROE.
    # Key insight: ESG+fundamental is the ONLY hs300-effective path.
    ("msci_roe_gdhs", H("esg_msci_governance", "yjbb_roe")),
    ("msci_roeps_gdhs", H("esg_msci_governance", "yjbb_roe", "yjbb_eps")),
    ("msci_cfps_gdhs", H("esg_msci_governance", "yjbb_cfps")),
    ("msci_env_roe_gdhs", H("esg_msci_environment", "yjbb_roe")),
    ("msci_social_roe_gdhs", H("esg_msci_social", "yjbb_roe")),
    ("msci_score_profit_gdhs", H("esg_msci_score", "yjbb_profit_yoy")),
    ("msci_governance_rev_gdhs", H("esg_msci_governance", "yjbb_revenue_yoy")),
    ("msci_all_profit_gdhs",
     "rank(zscore(esg_msci_governance) + zscore(esg_msci_environment) + zscore(esg_msci_social) + "
     "zscore(yjbb_roe) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # ===== Family 3: Dual-Source ESG Ensemble (ESG双源集成) =====
    # Combine Chinese ESG (esg_hz_score) with MSCI ESG. IC=+0.0587 on csi500.
    ("esg_msci_gdhs", H("esg_hz_score", "esg_msci_score")),
    ("esg_msci_gov_gdhs", H("esg_hz_score", "esg_msci_governance")),
    ("esg_msci_env_gdhs", H("esg_hz_score", "esg_msci_environment")),
    ("esg_msci_roe_gdhs", H("esg_hz_score", "esg_msci_governance", "yjbb_roe")),
    ("esg_msci_gdhs_delta_gdhs", H("esg_hz_score", "esg_msci_score", "negate(ts_delta(gdhs_count_current, 5))")),

    # ===== Family 4: HSGT North-Bound Flow (北向资金流) =====
    # Full real data. hsgt_add_gdhs IC=+0.0367. Foreign institutional flow signal.
    ("hsgt_gdhs", G("hsgt_hold_pct")),
    ("hsgt_add_gdhs", G("hsgt_daily_add_amount")),
    ("hsgt_val_gdhs", G("hsgt_daily_value_change")),
    ("hsgt_shares_gdhs", G("hsgt_daily_add_shares")),
    ("hsgt_esg_gdhs", H("hsgt_hold_pct", "esg_hz_score")),
    ("hsgt_val_vwap_gdhs", H("hsgt_daily_value_change", "div(vwap, close)")),
    ("hsgt_add_roe_gdhs", H("hsgt_daily_add_amount", "yjbb_roe")),
    ("hsgt_delta_hold_5_gdhs", G("ts_delta(hsgt_hold_pct, 5)")),

    # ===== Family 5: Cross-Domain Ensemble (跨领域集成) =====
    # Combine signals from different families for orthogonal signal capture.
    ("kw_msci_gdhs", H("negate(keyword_total_heat)", "esg_msci_governance")),
    ("kw_hsgt_gdhs", H("negate(keyword_total_heat)", "hsgt_daily_value_change")),
    ("kw_msci_roe_gdhs", H("negate(keyword_total_heat)", "esg_msci_governance", "yjbb_roe")),
    ("kw_bts_gdhs", H("negate(keyword_total_heat)", "negate(bts_mcap_ratio)")),
    ("hsgt_msci_gdhs", H("hsgt_daily_add_amount", "esg_msci_governance")),
    ("esg_msci_kw_gdhs", H("esg_hz_score", "negate(keyword_total_heat)", "esg_msci_governance")),
    ("triple_ensemble_gdhs",
     "rank(zscore(negate(keyword_total_heat)) + zscore(esg_msci_governance) + zscore(hsgt_daily_value_change) + "
     "zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # ===== Family 6: Volume Ratio + Keyword (量比+关键词联动) =====
    # volume_ratio standalone IC=-0.0141 (full data). Composite with keywords.
    ("vr_kw_gdhs", H("negate(volume_ratio)", "negate(keyword_total_heat)")),
    ("vr_kw_max_gdhs", H("negate(volume_ratio)", "negate(keyword_max_heat)")),
    ("vr_bts_gdhs", H("negate(volume_ratio)", "negate(bts_mcap_ratio)")),

    # ===== Family 7: Forecast Rating Spread (预测评级分布) =====
    # forecast_rating_neutral full path IC=-0.0055. Distribution signal.
    ("neural_forecast_gdhs", H("forecast_positive_ratio", "negate(forecast_rating_neutral)")),
    ("fc_spread_gdhs", G("div(forecast_positive_ratio, add(forecast_rating_neutral, 0.01))")),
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
    print("=" * 80)
    print(f"  A+ Mining v10 Results: pool={args.pool} h={args.horizon}")
    print("=" * 80)
    print()
    print(f"  {'Factor':<38s} {'IC':<8s} {'IC_IR':<8s} {'Sharpe':<8s} {'TO':<8s} {'Path':<8s}")
    print(f"  {'─' * 80}")
    for d in output_results:
        path_mark = "\u2713" if d["metric_path"] == "full" else "~"
        print(f"  {path_mark} {d['name'][:36]:<37s} {d['rank_ic']:>+7.4f} {d['ic_ir']:>+7.4f} {d['sharpe']:>+7.4f} {d['turnover']:>7.4f} {d['metric_path']:<8s}")

    full_pass = sum(1 for d in output_results if d["metric_path"] in ("full","ic_approx") and abs(d["rank_ic"]) >= 0.02)
    ic_pass = sum(1 for d in output_results if "ic_approx" == d["metric_path"] and abs(d["rank_ic"]) >= 0.02)
    tier1 = sum(1 for d in output_results if d["metric_path"] in ("full","ic_approx") and abs(d["rank_ic"]) >= 0.15)
    tier2 = sum(1 for d in output_results if d["metric_path"] in ("full","ic_approx") and abs(d["rank_ic"]) >= 0.10)
    print()
    print(f"  Full/ic_approx passed (|IC|>=0.02): {full_pass}/{len(output_results)}")
    print(f"  ic_approx only (|IC|>=0.02): {ic_pass}/{len(output_results)}")
    print(f"  Tier 1 (IC>=0.15): {tier1}")
    print(f"  Tier 2 (IC>=0.10): {tier2}")
    print(f"  Saved: {out_path}")

if __name__ == "__main__":
    main()
