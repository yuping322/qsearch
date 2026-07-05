#!/usr/bin/env python3
"""A+ Factor Mining v20 — 时序+量价+极限价格因子 (Time-Series + Price Extreme Route)."""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

EXPRESSIONS = [
    # F1: Extreme price range signals
    ("high_low_range", "rank(zscore(div(sub(high, low), close)))"),
    ("high_close_ratio", "rank(zscore(negate(div(high, close))))"),
    ("low_close_ratio", "rank(zscore(div(low, close)))"),

    # F2: Price extreme + valuation
    ("high_close_pe", "rank(zscore(negate(div(high, close))) + zscore(negate(pe)))"),
    ("low_close_pb", "rank(zscore(div(low, close)) + zscore(negate(pb)))"),

    # F3: VWAP deviation
    ("vwap_deviation", "rank(zscore(div(close, vwap)))"),
    ("vwap_deviation_pe", "rank(zscore(div(close, vwap)) + zscore(negate(pe)))"),

    # F4: Volume-price correlation
    ("corr_vr_5", "rank(zscore(negate(ts_corr(volume, returns, 5))))"),
    ("corr_vr_10", "rank(zscore(negate(ts_corr(volume, returns, 10))))"),
    ("corr_vr_20", "rank(zscore(negate(ts_corr(volume, returns, 20))))"),

    # F5: Returns × money flow
    ("corr_ret_netmf_5", "rank(zscore(ts_corr(returns, net_mf_amount, 5)))"),
    ("corr_ret_buy_lg_5", "rank(zscore(ts_corr(returns, buy_lg_amount, 5)))"),

    # F6: Volume-money flow correlation
    ("corr_vol_netmf_10", "rank(zscore(ts_corr(volume, net_mf_amount, 10)))"),

    # F7: Return momentum (pure price)
    ("ret_mom_5", "rank(zscore(ts_mean(returns, 5)))"),
    ("ret_mom_10", "rank(zscore(ts_mean(returns, 10)))"),
    ("ret_mom_20", "rank(zscore(ts_mean(returns, 20)))"),
    ("ret_rev_5", "rank(zscore(negate(ts_mean(returns, 5))))"),

    # F8: Return momentum + value
    ("ret_mom_5_pe", "rank(zscore(ts_mean(returns, 5)) + zscore(negate(pe)))"),
    ("ret_rev_5_pe", "rank(zscore(negate(ts_mean(returns, 5))) + zscore(negate(pe)))"),

    # F9: Turnover trend
    ("turn_mom_5", "rank(zscore(negate(ts_delta(turnover_rate_f, 5))))"),
    ("turn_mom_10", "rank(zscore(negate(ts_delta(turnover_rate_f, 10))))"),

    # F10: Volume acceleration
    ("vol_mom_5", "rank(zscore(negate(ts_delta(volume_ratio, 5))))"),
    ("vol_mom_10", "rank(zscore(negate(ts_delta(volume_ratio, 10))))"),

    # F11: VWAP trend
    ("vwap_trend_5", "rank(zscore(ts_delta(vwap, 5)))"),
    ("vwap_trend_10", "rank(zscore(ts_delta(vwap, 10)))"),

    # F12: ATR-style volatility
    ("hl_std_10", "rank(zscore(negate(ts_std(sub(high, low), 10))))"),
    ("hl_std_20", "rank(zscore(negate(ts_std(sub(high, low), 20))))"),

    # F13: Multi-signal return composite
    ("ret_vol_mom", "rank(zscore(ts_mean(returns, 5)) + zscore(negate(ts_std(returns, 10))) + zscore(negate(pe)))"),

    # F14: Price mean reversion
    ("close_mean_rev_20", "rank(zscore(negate(div(close, ts_mean(close, 20)))))"),
    ("close_mean_rev_60", "rank(zscore(negate(div(close, ts_mean(close, 60)))))"),

    # F15: Volume breakout
    ("vol_breakout_5", "rank(zscore(div(volume, ts_mean(volume, 20))))"),
    ("vol_breakout_pe", "rank(zscore(div(volume, ts_mean(volume, 20))) + zscore(negate(pe)))"),
]

def run_pool(pool="hs300", horizon=5, workers=4):
    print(f"\n{"="*65}")
    print(f"  V20 Time-Series + Price Extreme — {pool} h={horizon}")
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
