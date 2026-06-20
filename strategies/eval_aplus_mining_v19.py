#!/usr/bin/env python3
"""A+ Factor Mining v19 — 分红+股本回报因子 (Dividend + Shareholder Return Route)."""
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
    # F1: Pure dividend/return signals
    ("dividend_yield_pure", "rank(zscore(dividend_yield))"),
    ("dividend_yield_proposal_pure", "rank(zscore(dividend_yield_proposal))"),
    ("cash_div_pure", "rank(zscore(cash_div))"),
    ("stk_div_pure", "rank(zscore(stk_div))"),
    # F2: Dividend + small-cap concentration
    ("dividend_yield_gdhs", f"rank(zscore(dividend_yield) + {SC})"),
    ("dividend_yield_proposal_gdhs", f"rank(zscore(dividend_yield_proposal) + {SC})"),
    ("cash_div_gdhs", f"rank(zscore(cash_div) + {SC})"),
    ("stk_div_gdhs", f"rank(zscore(stk_div) + {SC})"),
    # F3: Dividend + valuation (high dividend + low PE = value trap filter)
    ("dividend_yield_pe_gdhs", f"rank(zscore(dividend_yield) + zscore(negate(pe)) + {SC})"),
    ("dividend_yield_pb_gdhs", f"rank(zscore(dividend_yield) + zscore(negate(pb)) + {SC})"),
    ("cash_div_pe_gdhs", f"rank(zscore(cash_div) + zscore(negate(pe)) + {SC})"),
    # F4: Dividend + profitability
    ("dividend_yield_roe_gdhs", f"rank(zscore(dividend_yield) + zscore(roe) + {SC})"),
    ("dividend_yield_ocfps_gdhs", f"rank(zscore(dividend_yield) + zscore(ocfps) + {SC})"),
    ("cash_div_netprofit_margin_gdhs", f"rank(zscore(cash_div) + zscore(netprofit_margin) + {SC})"),
    # F5: Dividend + ESG
    ("dividend_yield_esg_gdhs", f"rank(zscore(dividend_yield) + zscore(esg_hz_score) + {SC})"),
    ("cash_div_esg_gdhs", f"rank(zscore(cash_div) + zscore(esg_hz_score) + {SC})"),
    # F6: Dividend + repurchase (total shareholder yield)
    ("shareholder_yield_gdhs", f"rank(zscore(dividend_yield) + zscore(repurchase_amount) + {SC})"),
    ("total_return_gdhs", f"rank(zscore(dividend_yield) + zscore(repurchase_amount) + zscore(esg_hz_score) + {SC})"),
    # F7: Dividend + HSGT (foreign buying high dividend)
    ("dividend_yield_hsgt_gdhs", f"rank(zscore(dividend_yield) + zscore(hsgt_hold_pct) + {SC})"),
    ("cash_div_hsgt_gdhs", f"rank(zscore(cash_div) + zscore(hsgt_hold_pct) + {SC})"),
    # F8: Continuous dividend history
    ("continuous_dividend_pure", "rank(zscore(continuous_dividend))"),
    ("continuous_dividend_gdhs", f"rank(zscore(continuous_dividend) + {SC})"),
    # F9: Stk dividend + growth
    ("stk_div_assets_yoy_gdhs", f"rank(zscore(stk_div) + zscore(assets_yoy) + {SC})"),
    ("stk_div_equity_yoy_gdhs", f"rank(zscore(stk_div) + zscore(equity_yoy) + {SC})"),
    # F10: Dividend + efficiency
    ("dividend_yield_assets_turn_gdhs", f"rank(zscore(dividend_yield) + zscore(assets_turn) + {SC})"),
    ("cash_div_current_ratio_gdhs", f"rank(zscore(cash_div) + zscore(current_ratio) + {SC})"),
    # F11: Industry-neutral dividend
    ("ind_dividend_yield_gdhs", f"rank(indneutralize(dividend_yield, industry) + {SC_NO_MC})"),
    ("ind_cash_div_gdhs", f"rank(indneutralize(cash_div, industry) + {SC_NO_MC})"),
    # F12: Dividend + forecast growth
    ("dividend_yield_forecast_gdhs", f"rank(zscore(dividend_yield) + zscore(forecast_positive_ratio) + {SC})"),
    ("cash_div_forecast_gdhs", f"rank(zscore(cash_div) + zscore(forecast_positive_ratio) + {SC})"),
    # F13: Dividend + money flow
    ("dividend_yield_netmf_gdhs", f"rank(zscore(dividend_yield) + zscore(net_mf_vol) + {SC})"),
    ("cash_div_netmf_gdhs", f"rank(zscore(cash_div) + zscore(net_mf_vol) + {SC})"),
    # F14: EPS growth + dividend
    ("eps_dividend_gdhs", f"rank(zscore(dt_eps) + zscore(dividend_yield) + {SC})"),
    ("roe_dividend_gdhs", f"rank(zscore(roe) + zscore(dividend_yield) + {SC})"),
    # F15: Multi-signal dividend composite
    ("dividend_composite_gdhs", f"rank(zscore(dividend_yield) + zscore(negate(turnover_rate_f)) + zscore(negate(debt_to_assets)) + zscore(roe) + {SC})"),
]

def run_pool(pool="hs300", horizon=5, workers=4):
    print(f"\n{'='*65}")
    print(f"  V19 Dividend & Shareholder Return Mining — {pool} h={horizon}")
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
    out_path = os.path.join(OUTPUT_DIR, f"aplus_mining_v19_{pool}_h{horizon}.json")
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
