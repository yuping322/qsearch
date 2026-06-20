#!/usr/bin/env python3
"""A+ Factor Mining v18 — 运营效率+杠杆因子 (Efficiency & Leverage Route)."""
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
    # F1: Pure efficiency
    ("assets_turn_pure", "rank(zscore(assets_turn))"),
    ("inv_turn_pure", "rank(zscore(inv_turn))"),
    ("current_ratio_pure", "rank(negate(zscore(current_ratio)))"),
    ("debt_to_assets_pure", "rank(negate(zscore(debt_to_assets)))"),
    # F2: Efficiency + small-cap concentration
    ("assets_turn_gdhs", f"rank(zscore(assets_turn) + {SC})"),
    ("inv_turn_gdhs", f"rank(zscore(inv_turn) + {SC})"),
    # F3: Leverage + shareholder concentration (low debt = less risk + small cap)
    ("debt_to_assets_gdhs", f"rank(zscore(negate(debt_to_assets)) + {SC})"),
    ("current_ratio_gdhs", f"rank(zscore(current_ratio) + {SC})"),
    # F4: Efficiency composite (high turnover everywhere)
    ("efficiency_composite_gdhs", f"rank(zscore(assets_turn) + zscore(inv_turn) + {SC})"),
    # F5: Conservative leverage composite
    ("conservative_gdhs", f"rank(zscore(current_ratio) + zscore(negate(debt_to_assets)) + {SC})"),
    # F6: Efficiency × Profitability
    ("assets_turn_roe_gdhs", f"rank(zscore(assets_turn) + zscore(roe) + {SC})"),
    ("assets_turn_netprofit_margin_gdhs", f"rank(zscore(assets_turn) + zscore(netprofit_margin) + {SC})"),
    ("inv_turn_grossmargin_gdhs", f"rank(zscore(inv_turn) + zscore(grossprofit_margin) + {SC})"),
    # F7: Efficiency × Valuation
    ("assets_turn_pe_gdhs", f"rank(zscore(assets_turn) + zscore(negate(pe)) + {SC})"),
    ("assets_turn_pb_gdhs", f"rank(zscore(assets_turn) + zscore(negate(pb)) + {SC})"),
    # F8: DuPont decomposition (ROE = profit_margin × asset_turn × leverage)
    ("dupont_roe_gdhs", f"rank(zscore(netprofit_margin) + zscore(assets_turn) + zscore(debt_to_assets) + {SC})"),
    # F9: Efficiency + money flow
    ("assets_turn_netmf_gdhs", f"rank(zscore(assets_turn) + zscore(net_mf_vol) + {SC})"),
    ("inv_turn_netmf_gdhs", f"rank(zscore(inv_turn) + zscore(net_mf_vol) + {SC})"),
    # F10: Efficiency + ESG
    ("assets_turn_esg_gdhs", f"rank(zscore(assets_turn) + zscore(esg_hz_score) + {SC})"),
    ("inv_turn_esg_gdhs", f"rank(zscore(inv_turn) + zscore(esg_hz_score) + {SC})"),
    # F11: Industry-neutral efficiency
    ("ind_assets_turn_gdhs", f"rank(indneutralize(assets_turn, industry) + {SC_NO_MC})"),
    ("ind_current_ratio_gdhs", f"rank(indneutralize(current_ratio, industry) + {SC_NO_MC})"),
    ("ind_debt_to_assets_gdhs", f"rank(indneutralize(negate(debt_to_assets), industry) + {SC_NO_MC})"),
    # F12: Efficiency × Cash flow
    ("assets_turn_ocfps_gdhs", f"rank(zscore(assets_turn) + zscore(ocfps) + {SC})"),
    ("inv_turn_ocfps_gdhs", f"rank(zscore(inv_turn) + zscore(ocfps) + {SC})"),
    # F13: Growth × leverage
    ("assets_yoy_debt_gdhs", f"rank(zscore(assets_yoy) + zscore(negate(debt_to_assets)) + {SC})"),
    # F14: Efficiency × HSGT (foreign buying efficient firms)
    ("assets_turn_hsgt_gdhs", f"rank(zscore(assets_turn) + zscore(hsgt_hold_pct) + {SC})"),
    ("inv_turn_hsgt_gdhs", f"rank(zscore(inv_turn) + zscore(hsgt_hold_pct) + {SC})"),
    # F15: Equity growth quality
    ("equity_yoy_roe_gdhs", f"rank(zscore(equity_yoy) + zscore(roe) + {SC})"),
    ("equity_yoy_ocfps_gdhs", f"rank(zscore(equity_yoy) + zscore(ocfps) + {SC})"),
]

def run_pool(pool="hs300", horizon=5, workers=4):
    print(f"\n{'='*65}")
    print(f"  V18 Efficiency & Leverage Mining — {pool} h={horizon}")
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
    out_path = os.path.join(OUTPUT_DIR, f"aplus_mining_v18_{pool}_h{horizon}.json")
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
