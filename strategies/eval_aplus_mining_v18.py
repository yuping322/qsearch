#!/usr/bin/env python3
"""A+ Factor Mining v18 — 涨跌停+资金流复合 (Limit Up/Down + MoneyFlow Route)."""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

EXPRESSIONS = [
    # F1: Distance to limit prices
    ("dist_up_pure", "rank(zscore(div(close, up_limit)))"),
    ("dist_down_pure", "rank(zscore(negate(div(close, down_limit))))"),
    ("updown_range", "rank(zscore(div(close, up_limit) - div(close, down_limit)))"),

    # F2: Limit distance + valuation
    ("dist_up_pe", "rank(zscore(div(close, up_limit)) + zscore(negate(pe)))"),
    ("dist_down_pe", "rank(zscore(negate(div(close, down_limit))) + zscore(negate(pe)))"),

    # F3: Limit distance + money flow
    ("dist_up_netmf", "rank(zscore(div(close, up_limit)) + zscore(net_mf_amount))"),
    ("dist_down_netmf", "rank(zscore(negate(div(close, down_limit))) + zscore(net_mf_amount))"),

    # F4: Pre-close momentum
    ("pre_close_gap", "rank(zscore(div(close, pre_close)))"),
    ("pre_close_gap_netmf", "rank(zscore(div(close, pre_close)) + zscore(net_mf_amount))"),

    # F5: Limit status interaction
    ("limit_status_pure", "rank(zscore(negate(limit_status)))"),

    # F6: Vol ratio + limit regime
    ("vol_ratio_up", "rank(zscore(volume_ratio) + zscore(div(close, up_limit)))"),
    ("vol_ratio_down", "rank(zscore(volume_ratio) + zscore(negate(div(close, down_limit))))"),

    # F7: Free share + limit regime
    ("free_share_up", "rank(zscore(free_share) + zscore(div(close, up_limit)))"),

    # F8: Multi-signal limit regime
    ("up_regime_combo", "rank(zscore(div(close, up_limit)) + zscore(negate(turnover_rate_f)) + zscore(net_mf_amount))"),

    # F9: Gap + limit combo (gap up near limit = strong momentum)
    ("gap_up_close_up", "rank(zscore(div(close, pre_close)) + zscore(div(close, up_limit)))"),

    # F10: Down_limit avoidance (strong hands near limit down)
    ("down_resilience", "rank(zscore(negate(div(close, down_limit))) + zscore(net_mf_amount))"),

    # F11: Limit regime + small float
    ("up_free_share", "rank(zscore(div(close, up_limit)) + zscore(negate(circ_mv)))"),

    # F12: Turnover rate constrained (low turnover near limit = locked)
    ("up_low_turn", "rank(zscore(div(close, up_limit)) + zscore(negate(turnover_rate_f)))"),
    ("down_low_turn", "rank(zscore(negate(div(close, down_limit))) + zscore(negate(turnover_rate_f)))"),

    # F13: Gap + valuation
    ("gap_pe", "rank(zscore(div(close, pre_close)) + zscore(negate(pe)))"),
    ("gap_pb", "rank(zscore(div(close, pre_close)) + zscore(negate(pb)))"),

    # F14: Volume_ratio + price gap
    ("gap_volume_momentum", "rank(zscore(div(close, pre_close)) + zscore(volume_ratio) + zscore(negate(turnover_rate_f)))"),

    # F15: Limit up + large buy volume
    ("up_buy_lg", "rank(zscore(div(close, up_limit)) + zscore(buy_lg_amount))"),
]

def run_pool(pool="hs300", horizon=5, workers=4):
    print(f"\n{"="*65}")
    print(f"  V18 Limit Regime Mining — {pool} h={horizon}")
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
