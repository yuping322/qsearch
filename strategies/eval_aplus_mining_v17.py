#!/usr/bin/env python3
"""A+ Factor Mining v17 — 现金流质量因子 (Cash Flow Quality Route)."""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

SC = "zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap))"
SC_NO_MC = "zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count))"

EXPRESSIONS = [
    # F1: Pure cash flow quality
    ("ocf_to_profit_pure", "rank(zscore(ocf_to_profit))"),
    ("ocfps_pure", "rank(zscore(ocfps))"),
    ("netprofit_margin_pure", "rank(zscore(netprofit_margin))"),
    ("grossprofit_margin_pure", "rank(zscore(grossprofit_margin))"),
    # F2: Cash flow + small-cap concentration
    ("ocf_to_profit_gdhs", f"rank(zscore(ocf_to_profit) + {SC})"),
    ("ocfps_gdhs", f"rank(zscore(ocfps) + {SC})"),
    ("netprofit_margin_gdhs", f"rank(zscore(netprofit_margin) + {SC})"),
    ("grossprofit_margin_gdhs", f"rank(zscore(grossprofit_margin) + {SC})"),
    # F3: Earnings quality composites
    ("ocf_profit_margin_gdhs", f"rank(zscore(ocf_to_profit) + zscore(netprofit_margin) + {SC})"),
    ("ocfps_grossmargin_gdhs", f"rank(zscore(ocfps) + zscore(grossprofit_margin) + {SC})"),
    ("ocf_profit_ep_gdhs", f"rank(zscore(ocf_to_profit) + zscore(eps) + {SC})"),
    ("ocfps_roe_gdhs", f"rank(zscore(ocfps) + zscore(roe) + {SC})"),
    # F4: Cash flow + valuation
    ("ocf_to_profit_pe_gdhs", f"rank(zscore(ocf_to_profit) + zscore(negate(pe)) + {SC})"),
    ("ocfps_pb_gdhs", f"rank(zscore(ocfps) + zscore(negate(pb)) + {SC})"),
    # F5: Cash flow + ESG
    ("ocf_to_profit_esg_gdhs", f"rank(zscore(ocf_to_profit) + zscore(esg_hz_score) + {SC})"),
    ("ocfps_esg_gdhs", f"rank(zscore(ocfps) + zscore(esg_hz_score) + {SC})"),
    # F6: Cash flow + repurchase
    ("ocf_to_profit_repurchase_gdhs", f"rank(zscore(ocf_to_profit) + zscore(repurchase_amount) + {SC})"),
    ("ocfps_repurchase_gdhs", f"rank(zscore(ocfps) + zscore(repurchase_amount) + {SC})"),
    # F7: Earnings quality × profit growth
    ("ocf_to_profit_np_yoy_gdhs", f"rank(zscore(ocf_to_profit) + zscore(netprofit_yoy) + {SC})"),
    ("ocfps_np_yoy_gdhs", f"rank(zscore(ocfps) + zscore(netprofit_yoy) + {SC})"),
    # F8: Cash flow + money flow interaction
    ("ocf_to_profit_netmf_gdhs", f"rank(zscore(ocf_to_profit) + zscore(net_mf_vol) + {SC})"),
    ("ocfps_netmf_gdhs", f"rank(zscore(ocfps) + zscore(net_mf_vol) + {SC})"),
    # F9: Accrual quality (OCF/profit ratio × PE — high OCF + low PE)
    ("accrual_quality_gdhs", f"rank(zscore(ocf_to_profit) + zscore(negate(pe)) + zscore(negate(turnover_rate_f)) + {SC})"),
    # F10: Cash flow volatility signal
    ("ocfps_delta_20_gdhs", f"rank(zscore(negate(ts_delta(ocfps, 20))) + {SC})"),
    ("ocf_profit_delta_gdhs", f"rank(zscore(negate(ts_delta(ocf_to_profit, 20))) + {SC})"),
    # F11: Cash flow + HSGT (foreign buying quality stocks)
    ("ocf_to_profit_hsgt_gdhs", f"rank(zscore(ocf_to_profit) + zscore(hsgt_hold_pct) + {SC})"),
    ("ocfps_hsgt_gdhs", f"rank(zscore(ocfps) + zscore(hsgt_hold_pct) + {SC})"),
    # F12: Cash flow + forecast (growth + quality)
    ("ocf_to_profit_forecast_gdhs", f"rank(zscore(ocf_to_profit) + zscore(forecast_positive_ratio) + {SC})"),
    ("ocfps_forecast_gdhs", f"rank(zscore(ocfps) + zscore(forecast_positive_ratio) + {SC})"),
    # F13: Industry cash flow quality
    ("ind_ocf_profit_gdhs", f"rank(indneutralize(ocf_to_profit, industry) + {SC_NO_MC})"),
    ("ind_ocfps_gdhs", f"rank(indneutralize(ocfps, industry) + {SC_NO_MC})"),
]

def run_pool(pool="hs300", horizon=5, workers=4):
    print(f"\n{'='*65}")
    print(f"  V17 Cash Flow Quality Mining — {pool} h={horizon}")
    print(f"{'='*65}")
    formulas = [e[1] for e in EXPRESSIONS]
    names = [e[0] for e in EXPRESSIONS]
    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider
    dp = DataProvider()
    ev = Evaluator(data_provider=dp, universe=pool,
                   start_date="2024-01-01", end_date="2025-06-01",
                   horizon=horizon, use_mock_fallback=True)
    results = ev.batch_evaluate(formulas, stock_pool=pool, horizon=horizon, max_workers=workers)
    output_results = []
    for i, entry in enumerate(results):
        m = entry.metrics if hasattr(entry, "metrics") else {}
        output_results.append({
            "name": names[i], "expression": formulas[i],
            "rank_ic": m.get("rank_ic", 0) or 0,
            "ic_ir": m.get("ic_ir", 0) or 0,
            "sharpe": m.get("sharpe", 0) or 0,
            "turnover": m.get("turnover", 1.0) or 1.0,
            "metric_path": m.get("metric_path", "mock"),
        })
    out_path = os.path.join(OUTPUT_DIR, f"aplus_mining_v17_{pool}_h{horizon}.json")
    with open(out_path, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "pool": pool, "horizon": horizon,
            "n_factors": len(output_results), "results": output_results
        }, f, indent=2, ensure_ascii=False)
    output_results.sort(key=lambda r: -abs(r["rank_ic"]))
    full_pass = sum(1 for d in output_results if d["metric_path"] in ("full","ic_approx") and abs(d["rank_ic"]) >= 0.02)
    strong = sum(1 for d in output_results if d["metric_path"] in ("full","ic_approx") and abs(d["rank_ic"]) >= 0.10)
    tier1 = sum(1 for d in output_results if d["metric_path"] in ("full","ic_approx") and abs(d["rank_ic"]) >= 0.15)
    print(f"  |IC|>=0.02: {full_pass}  |IC|>=0.10: {strong}  |IC|>=0.15: {tier1}")
    for i, d in enumerate(output_results[:10]):
        print(f"  {d['name'][:30]:<30s} IC={d['rank_ic']:+.4f} S={d['sharpe']:+.3f} {d['metric_path']}")
    print(f"  Saved: {out_path}")
    return output_results

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi500")
    parser.add_argument("--pool2", default=None)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run_pool(args.pool, args.horizon, args.workers)
    if args.pool2:
        run_pool(args.pool2, args.horizon, args.workers)

if __name__ == "__main__":
    main()
