#!/usr/bin/env python3
"""A+ Factor Mining v26 — Limit-up/down strength"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

EXPRESSIONS = [('s10a_up_dist', 'rank(negate(div(sub(up_limit, close), sub(close, pre_close))))'), ('s10a_down_dist', 'rank(negate(div(sub(close, down_limit), sub(close, pre_close))))'), ('s10a_up_dist_raw', 'rank(negate(sub(up_limit, close)))'), ('s10a_down_dist_raw', 'rank(negate(sub(close, down_limit)))'), ('s10a_up_near_1pct', 'rank(negate(div(sub(up_limit, close), pre_close)))'), ('s10a_down_near_1pct', 'rank(negate(div(sub(close, down_limit), pre_close)))'), ('s10a_limit_zone', 'rank(zscore(negate(div(sub(up_limit, close), pre_close))) + zscore(negate(div(sub(close, down_limit), pre_close))))'), ('s10a_limit_zone_delta_5', 'rank(zscore(negate(ts_delta(div(sub(up_limit, close), pre_close), 5))) + zscore(negate(ts_delta(div(sub(close, down_limit), pre_close), 5))))'), ('s10b_limit_up_flag', 'rank(ts_mean(limit_status, 5))'), ('s10b_limit_up_recent', 'rank(ts_delta(limit_status, 5))'), ('s10b_limit_up_10d', 'rank(ts_mean(limit_status, 10))'), ('s10b_limit_up_decay', 'rank(decay_linear(limit_status, 5))'), ('s10b_limit_up_tscore', 'rank(zscore(ts_mean(limit_status, 5)) + zscore(ts_mean(limit_status, 10)) + zscore(ts_mean(limit_status, 20)))'), ('s10c_vol_limit_5', 'rank(negate(ts_mean(mul(volume, limit_status), 5)))'), ('s10c_vol_limit_decay5', 'rank(negate(decay_linear(mul(volume, limit_status), 5)))'), ('s10c_turn_limit_5', 'rank(negate(ts_mean(mul(turnover_rate_f, limit_status), 5)))'), ('s10c_vol_ratio_limit_5', 'rank(negate(ts_mean(mul(div(volume, adv20), limit_status), 5)))'), ('s10c_amt_limit_5', 'rank(negate(ts_mean(mul(amount, limit_status), 5)))'), ('s10d_limit_low_turn', 'rank(mul(ts_mean(limit_status, 5), negate(ts_mean(turnover_rate_f, 5))))'), ('s10d_limit_low_vol', 'rank(mul(ts_mean(limit_status, 5), negate(ts_mean(div(volume, adv20), 5))))'), ('s10d_limit_smallcap', 'rank(mul(ts_mean(limit_status, 5), negate(circ_mv)))'), ('s10d_limit_rev_5', 'rank(mul(ts_mean(limit_status, 5), negate(ts_mean(returns, 5))))'), ('s10d_limit_rev_10', 'rank(mul(ts_mean(limit_status, 10), negate(ts_mean(returns, 5))))'), ('s10d_limit_turn_rev', 'rank(mul(mul(ts_mean(limit_status, 5), negate(ts_mean(turnover_rate_f, 5))), negate(ts_mean(returns, 5))))'), ('s10e_limit_quality', 'rank(zscore(ts_mean(limit_status, 5)) + zscore(negate(ts_mean(turnover_rate_f, 5))) + zscore(negate(circ_mv)) + zscore(negate(ts_mean(returns, 5))))'), ('s10e_limit_pe', 'rank(mul(ts_mean(limit_status, 5), negate(pe)))'), ('s10e_limit_pb', 'rank(mul(ts_mean(limit_status, 5), negate(pb)))'), ('s10e_limit_pe_lowvol', 'rank(mul(mul(ts_mean(limit_status, 5), negate(pe)), negate(ts_std(returns, 20))))'), ('s10e_limit_mf', 'rank(mul(ts_mean(limit_status, 5), net_mf_vol))'), ('s10e_limit_buy_lg', 'rank(mul(ts_mean(limit_status, 5), zscore(buy_lg_amount)))'), ('s10e_limit_netmf', 'rank(mul(ts_mean(limit_status, 5), zscore(net_mf_amount)))')]

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi500")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2025-06-01")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    print(f"Evaluating {len(EXPRESSIONS)} v26 on {args.pool} h={args.horizon}")
    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider
    dp = DataProvider()
    ev = Evaluator(data_provider=dp, universe=args.pool, start_date=args.start, end_date=args.end, horizon=args.horizon, use_mock_fallback=True)
    formulas = [e[1] for e in EXPRESSIONS]
    names = [e[0] for e in EXPRESSIONS]
    results = ev.batch_evaluate(formulas, stock_pool=args.pool, horizon=args.horizon, max_workers=args.workers)
    output_results = []
    for i, entry in enumerate(results):
        m = entry.metrics if hasattr(entry, "metrics") else {}
        output_results.append({"name": names[i], "expression": formulas[i], "rank_ic": m.get("rank_ic",0) or 0, "ic_ir": m.get("ic_ir",0) or 0, "sharpe": m.get("sharpe",0) or 0, "turnover": m.get("turnover",1.0) or 1.0, "metric_path": m.get("metric_path","mock")})
    out_path = os.path.join(OUTPUT_DIR, f"aplus_mining_v26_s10_limit_strength_{args.pool}_h{args.horizon}.json")
    with open(out_path, "w") as f:
        json.dump({"generated_at": datetime.now().isoformat(), "config": vars(args), "n_factors": len(output_results), "results": output_results}, f, indent=2, ensure_ascii=False)
    output_results.sort(key=lambda r: -abs(r["rank_ic"]))
    print(f"\n  Results: pool={args.pool} h={args.horizon}")
    for d in output_results:
        print(f"  {d['name'][:35]:<36s} IC={d['rank_ic']:>+7.4f} IR={d['ic_ir']:>+7.4f} S={d['sharpe']:>+7.4f} {d['metric_path']:<8s}")
    l0_pass = sum(1 for d in output_results if d['metric_path']=="full" and abs(d["rank_ic"])>=0.02)
    print(f"  L0 passed: {l0_pass}/{len(output_results)}  Saved: {out_path}")
if __name__ == "__main__":
    main()
