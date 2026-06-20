#!/usr/bin/env python3
"""A+ Factor Mining v20 — 涨跌停+融券+业绩预告 (Regime + Short + Forecast Route)."""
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
    # F1: Limit-up regime signals
    ("close_to_uptop_gdhs", f"rank(zscore(div(close, up_limit)) + {SC})"),
    ("close_to_dntop_gdhs", f"rank(zscore(negate(div(close, down_limit))) + {SC})"),
    ("close_updown_range_gdhs", f"rank(zscore(div(close, up_limit) - div(close, down_limit)) + {SC})"),
    # F2: ZT flag signals
    ("zt_flag_gdhs", f"rank(zscore(zt_flag) + {SC})"),
    ("zt_consecutive_gdhs", f"rank(zscore(negate(zt_consecutive)) + {SC})"),
    ("zt_sealing_gdhs", f"rank(zscore(zt_sealing_funds) + {SC})"),
    # F3: ZT + limit regime
    ("zt_updown_gdhs", f"rank(zscore(div(close, up_limit)) + zscore(zt_sealing_funds) + {SC})"),
    ("zt_prev_gdhs", f"rank(zscore(zt_previous_flag) + zscore(zt_sealing_funds) + {SC})"),
    # F4: Short/margin signals
    ("short_balance_gdhs", f"rank(zscore(short_balance_vol) + {SC})"),
    ("short_sell_gdhs", f"rank(zscore(negate(short_sell_vol)) + {SC})"),
    ("margin_repay_gdhs", f"rank(zscore(margin_repay_amount) + {SC})"),
    ("short_margin_gdhs", f"rank(zscore(margin_repay_amount) + zscore(short_balance_vol) + {SC})"),
    # F5: Short + money flow
    ("short_netmf_gdhs", f"rank(zscore(short_balance_vol) + zscore(net_mf_vol) + {SC})"),
    ("margin_repay_netmf_gdhs", f"rank(zscore(margin_repay_amount) + zscore(net_mf_vol) + {SC})"),
    # F6: Forecast signals
    ("forecast_type_gdhs", f"rank(zscore(forecast_type) + {SC})"),
    ("p_change_min_gdhs", f"rank(zscore(negate(p_change_min)) + {SC})"),
    ("p_change_max_gdhs", f"rank(zscore(p_change_max) + {SC})"),
    ("forecast_range_gdhs", f"rank(zscore(p_change_max - p_change_min) + {SC})"),
    # F7: Forecast + valuation
    ("forecast_pe_gdhs", f"rank(zscore(p_change_max) + zscore(negate(pe)) + {SC})"),
    ("forecast_pb_gdhs", f"rank(zscore(p_change_max) + zscore(negate(pb)) + {SC})"),
    # F8: Forecast + cash flow
    ("forecast_ocf_gdhs", f"rank(zscore(p_change_max) + zscore(ocf_to_profit) + {SC})"),
    ("forecast_ocfps_gdhs", f"rank(zscore(p_change_max) + zscore(ocfps) + {SC})"),
    # F9: Forecast + repurchase
    ("forecast_repurchase_gdhs", f"rank(zscore(p_change_max) + zscore(repurchase_amount) + {SC})"),
    # F10: Strong signals (new high + strength)
    ("strong_flag_gdhs", f"rank(zscore(strong_flag) + {SC})"),
    ("strong_new_high_gdhs", f"rank(zscore(strong_new_high_flag) + {SC})"),
    # F11: DT (跌停) signals
    ("dt_flag_gdhs", f"rank(negate(zscore(dt_flag)) + {SC})"),
    ("dt_consecutive_gdhs", f"rank(negate(zscore(dt_consecutive)) + {SC})"),
    # F12: Strong + limit regime combo
    ("strong_updown_gdhs", f"rank(zscore(div(close, up_limit)) + zscore(strong_flag) + {SC})"),
    # F13: Short balance + money flow (sentiment combo)
    ("short_sentiment_gdhs", f"rank(zscore(short_balance_vol) + zscore(net_mf_vol) + zscore(short_sell_vol) + {SC})"),
    # F14: All recent limit-up regime
    ("zt_regime_combo_gdhs", f"rank(zscore(zt_consecutive) + zscore(zt_sealing_funds) + zscore(div(close, up_limit)) + {SC})"),
    # F15: Forecast earnings momentum
    ("forecast_momentum_gdhs", f"rank(zscore(p_change_max) + zscore(netprofit_yoy) + zscore(negate(pe)) + {SC})"),
]

def run_pool(pool="hs300", horizon=5, workers=4):
    print(f"\n{'='*65}")
    print(f"  V20 Regime+Short+Forecast Mining — {pool} h={horizon}")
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
    out_path = os.path.join(OUTPUT_DIR, f"aplus_mining_v20_{pool}_h{horizon}.json")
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
