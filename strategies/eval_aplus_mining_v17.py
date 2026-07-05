#!/usr/bin/env python3
"""A+ Factor Mining v17 — 资金流+融资融券深化 (MoneyFlow + Margin Deep Route)."""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

EXPRESSIONS = [
    # F1: Money flow — large order signals
    ("buy_lg_amount_pure", "rank(zscore(buy_lg_amount))"),
    ("sell_lg_amount_pure", "rank(negate(zscore(sell_lg_amount)))"),
    ("net_mf_amount_pure", "rank(zscore(net_mf_amount))"),
    ("buy_lg_vol_pure", "rank(zscore(buy_lg_vol))"),
    ("sell_lg_vol_pure", "rank(negate(zscore(sell_lg_vol)))"),
    ("net_mf_vol_pure", "rank(zscore(net_mf_vol))"),

    # F2: Money flow composites
    ("buy_sell_ratio_gdhs", "rank(zscore(buy_lg_amount) + zscore(negate(sell_lg_amount)))"),
    ("net_mf_both", "rank(zscore(net_mf_amount) + zscore(net_mf_vol))"),

    # F3: Margin/financing
    ("rzye_pure", "rank(negate(zscore(rzye)))"),
    ("rzmre_pure", "rank(zscore(rzmre))"),
    ("rzye_rzmre", "rank(zscore(rzye) + zscore(rzmre))"),

    # F4: Margin + money flow (net buying with margin)
    ("rzye_netmf", "rank(zscore(negate(rzye)) + zscore(net_mf_amount))"),
    ("rzmre_netmf", "rank(zscore(rzmre) + zscore(net_mf_amount))"),

    # F5: Large order asymmetry
    ("big_order_net", "rank(zscore(buy_lg_amount) + zscore(negate(sell_lg_amount)) + zscore(net_mf_amount))"),

    # F6: Money flow + turnover
    ("netmf_turnover", "rank(zscore(net_mf_vol) + zscore(negate(turnover_rate_f)))"),
    ("buy_lg_turnover", "rank(zscore(buy_lg_amount) + zscore(negate(turnover_rate_f)))"),

    # F7: Money flow + valuation
    ("netmf_pe", "rank(zscore(net_mf_amount) + zscore(negate(pe)))"),
    ("buy_lg_pe", "rank(zscore(buy_lg_amount) + zscore(negate(pe)))"),
    ("netmf_pb", "rank(zscore(net_mf_amount) + zscore(negate(pb)))"),

    # F8: Time-series money flow
    ("netmf_delta_5", "rank(zscore(ts_delta(net_mf_amount, 5)))"),
    ("netmf_tsmean_5", "rank(zscore(ts_mean(net_mf_amount, 5)))"),
    ("buy_lg_delta_5", "rank(zscore(ts_delta(buy_lg_amount, 5)))"),

    # F9: Margin time-series
    ("rzye_delta_5", "rank(zscore(negate(ts_delta(rzye, 5))))"),
    ("rzye_tsmean_5", "rank(zscore(negate(ts_mean(rzye, 5))))"),

    # F10: Large order × elite order
    ("lg_elg_ratio", "rank(zscore(buy_lg_vol) + zscore(buy_elg_vol) + zscore(negate(sell_lg_vol)) + zscore(negate(sell_elg_vol)))"),

    # F11: Money flow + free share
    ("netmf_freeshare", "rank(zscore(net_mf_vol) + zscore(free_share))"),

    # F12: Money flow + total MV
    ("netmf_circmv", "rank(zscore(net_mf_vol) + zscore(negate(circ_mv)))"),
    ("buy_lg_smallcap", "rank(zscore(buy_lg_amount) + zscore(negate(circ_mv)))"),

    # F13: Volume ratio + money flow
    ("volratio_netmf", "rank(zscore(volume_ratio) + zscore(net_mf_vol))"),

    # F14: Corr between money flow and price
    ("corr_netmf_close_10", "rank(negate(zscore(ts_corr(net_mf_amount, close, 10))))"),
    ("corr_buy_lg_close_10", "rank(negate(zscore(ts_corr(buy_lg_amount, close, 10))))"),
]

def run_pool(pool="hs300", horizon=5, workers=4):
    print(f"\n{"="*65}")
    print(f"  V17 MoneyFlow+Margin Deep — {pool} h={horizon}")
    print(f"{"="*65}")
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
    for i, d in enumerate(output_results[:12]):
        print(f"  {d["name"][:30]:<30s} IC={d["rank_ic"]:+.4f} S={d["sharpe"]:+.3f} {d["metric_path"]}")
    print(f"  Saved: {out_path}")
    return output_results

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi500")
    parser.add_argument("--pool2", default=None)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run_pool(args.pool, args.horizon, args.workers)
    if args.pool2:
        run_pool(args.pool2, args.horizon, args.workers)

if __name__ == "__main__":
    main()
