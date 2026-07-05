#!/usr/bin/env python3
"""A+ Factor Mining v19 — 多信号复合 (Multi-Signal Deep Composite Route)."""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

EXPRESSIONS = [
    # F1: PE + money flow (value + institutional buying)
    ("pe_buy_lg", "rank(zscore(negate(pe)) + zscore(buy_lg_amount))"),
    ("pe_netmf", "rank(zscore(negate(pe)) + zscore(net_mf_amount))"),
    ("pb_buy_lg", "rank(zscore(negate(pb)) + zscore(buy_lg_amount))"),

    # F2: PE + margin (value + margin contraction = bullish)
    ("pe_neg_rzye", "rank(zscore(negate(pe)) + zscore(negate(rzye)))"),
    ("pe_rzmre", "rank(zscore(negate(pe)) + zscore(rzmre))"),

    # F3: Limit regime + money flow
    ("up_netmf", "rank(zscore(div(close, up_limit)) + zscore(net_mf_amount))"),
    ("up_buy_lg", "rank(zscore(div(close, up_limit)) + zscore(buy_lg_amount))"),
    ("up_pe", "rank(zscore(div(close, up_limit)) + zscore(negate(pe)))"),

    # F4: Gap + money flow
    ("gap_netmf", "rank(zscore(div(close, pre_close)) + zscore(net_mf_amount))"),
    ("gap_buy_lg", "rank(zscore(div(close, pre_close)) + zscore(buy_lg_amount))"),

    # F5: Volume ratio + money flow
    ("vol_ratio_netmf", "rank(zscore(volume_ratio) + zscore(net_mf_amount))"),
    ("vol_ratio_buy_lg", "rank(zscore(volume_ratio) + zscore(buy_lg_amount))"),

    # F6: Low turnover + value
    ("low_turn_pe", "rank(zscore(negate(turnover_rate_f)) + zscore(negate(pe)))"),
    ("low_turn_pb", "rank(zscore(negate(turnover_rate_f)) + zscore(negate(pb)))"),

    # F7: Triple ensemble (value + buying + low turnover)
    ("value_buy_lowturn", "rank(zscore(negate(pe)) + zscore(buy_lg_amount) + zscore(negate(turnover_rate_f)))"),
    ("value_netmf_lowturn", "rank(zscore(negate(pe)) + zscore(net_mf_amount) + zscore(negate(turnover_rate_f)))"),

    # F8: Up regime + small cap
    ("up_small", "rank(zscore(div(close, up_limit)) + zscore(negate(circ_mv)))"),
    ("up_free_share", "rank(zscore(div(close, up_limit)) + zscore(free_share))"),

    # F9: Gap + valuation combo
    ("gap_value", "rank(zscore(div(close, pre_close)) + zscore(negate(pe)) + zscore(negate(pb)))"),

    # F10: Money flow momentum
    ("netmf_momentum", "rank(zscore(net_mf_amount) + zscore(ts_delta(net_mf_amount, 5)))"),
    ("buy_lg_momentum", "rank(zscore(buy_lg_amount) + zscore(ts_delta(buy_lg_amount, 5)))"),

    # F11: Margin regime
    ("rzye_momentum", "rank(zscore(negate(rzye)) + zscore(negate(ts_delta(rzye, 5))))"),
    ("rzye_rzmre_div", "rank(zscore(div(rzye, rzmre)))"),

    # F12: Free share × turnover × value
    ("free_turn_pe", "rank(zscore(free_share) + zscore(negate(turnover_rate_f)) + zscore(negate(pe)))"),

    # F13: Corr fields cross-signal
    ("corr_pe_close_5", "rank(zscore(negate(ts_corr(pe, close, 5))))"),
    ("corr_pb_volume_10", "rank(zscore(negate(ts_corr(pb, volume, 10))))"),
    ("corr_up_netmf_5", "rank(zscore(ts_corr(div(close, up_limit), net_mf_amount, 5)))"),

    # F14: Multi-signal regime
    ("bull_regime", "rank(zscore(buy_lg_amount) + zscore(net_mf_amount) + zscore(volume_ratio) + zscore(div(close, up_limit)) + zscore(negate(rzye)))"),

    # F15: Bear avoidance
    ("bear_avoid", "rank(zscore(negate(sell_lg_amount)) + zscore(negate(div(close, down_limit))) + zscore(negate(volume_ratio)) + zscore(pe))"),
]

def run_pool(pool="hs300", horizon=5, workers=4):
    print(f"\n{"="*65}")
    print(f"  V19 Multi-Signal Deep Composite — {pool} h={horizon}")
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
    for i, d in enumerate(output_results[:15]):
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
