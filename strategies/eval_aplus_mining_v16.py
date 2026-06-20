#!/usr/bin/env python3
"""A+ Factor Mining v16 — 日度估值因子 (Daily Valuation PE/PB Route)."""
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
    ("pe_pure", "rank(negate(zscore(pe)))"),
    ("pe_ttm_pure", "rank(negate(zscore(pe_ttm)))"),
    ("pb_pure", "rank(negate(zscore(pb)))"),
    ("ps_pure", "rank(negate(zscore(ps)))"),
    ("pe_gdhs", f"rank(zscore(negate(pe)) + {SC})"),
    ("pe_ttm_gdhs", f"rank(zscore(negate(pe_ttm)) + {SC})"),
    ("pb_gdhs", f"rank(zscore(negate(pb)) + {SC})"),
    ("ps_gdhs", f"rank(zscore(negate(ps)) + {SC})"),
    ("ps_ttm_gdhs", f"rank(zscore(negate(ps_ttm)) + {SC})"),
    ("pe_pb_gdhs", f"rank(zscore(negate(pe)) + zscore(negate(pb)) + {SC})"),
    ("pe_ps_gdhs", f"rank(zscore(negate(pe)) + zscore(negate(ps)) + {SC})"),
    ("pe_pb_ratio", f"rank(zscore(negate(div(pe, pb))) + {SC})"),
    ("pe_ps_ratio", f"rank(zscore(negate(div(pe, ps))) + {SC})"),
    ("log_pe_gdhs", f"rank(zscore(negate(log(pe))) + {SC})"),
    ("log_pb_gdhs", f"rank(zscore(negate(log(pb))) + {SC})"),
    ("sign_power_pe_gdhs", f"rank(zscore(negate(sign_power(pe, 0.3))) + {SC})"),
    ("pe_turnover_gdhs", f"rank(zscore(negate(pe)) + zscore(negate(turnover_rate_f)) + {SC})"),
    ("pb_volume_ratio_gdhs", f"rank(zscore(negate(pb)) + zscore(volume_ratio) + {SC})"),
    ("pe_esg_gdhs", f"rank(zscore(negate(pe)) + zscore(esg_hz_score) + {SC})"),
    ("pb_esg_gdhs", f"rank(zscore(negate(pb)) + zscore(esg_hz_score) + {SC})"),
    ("pe_delta_20_gdhs", f"rank(zscore(negate(ts_delta(pe, 20))) + {SC})"),
    ("pe_tsmean_20_gdhs", f"rank(zscore(negate(ts_mean(pe, 20))) + {SC})"),
    ("pe_std_20_gdhs", "rank(zscore(pe_std_20d) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("corr_pe_close_20_gdhs", f"rank(zscore(negate(ts_corr(pe, close, 20))) + {SC})"),
    ("corr_pb_close_20_gdhs", f"rank(zscore(negate(ts_corr(pb, close, 20))) + {SC})"),
    ("ind_neutral_pe_gdhs", f"rank(indneutralize(negate(pe), industry) + {SC_NO_MC})"),
    ("ind_neutral_pb_gdhs", f"rank(indneutralize(negate(pb), industry) + {SC_NO_MC})"),
    ("pe_roe_gdhs", f"rank(zscore(negate(pe)) + zscore(roe) + {SC})"),
    ("pb_roe_gdhs", f"rank(zscore(negate(pb)) + zscore(roe) + {SC})"),
    ("pe_gross_margin_gdhs", f"rank(zscore(negate(pe)) + zscore(grossprofit_margin) + {SC})"),
    ("pb_netprofit_margin_gdhs", f"rank(zscore(negate(pb)) + zscore(netprofit_margin) + {SC})"),
    ("pe_repurchase_gdhs", f"rank(zscore(negate(pe)) + zscore(repurchase_amount) + {SC})"),
    ("pb_repurchase_gdhs", f"rank(zscore(negate(pb)) + zscore(repurchase_amount) + {SC})"),
    ("pe_freeshare_gdhs", f"rank(zscore(negate(pe)) + zscore(free_share) + {SC})"),
    ("pe_circ_mv_gdhs", f"rank(zscore(negate(pe)) + zscore(circ_mv) + {SC})"),
]

def run_pool(pool="hs300", horizon=5, workers=4):
    print(f"\n{'='*65}")
    print(f"  V16 Daily Valuation Mining — {pool} h={horizon}")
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
    out_path = os.path.join(OUTPUT_DIR, f"aplus_mining_v16_{pool}_h{horizon}.json")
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
