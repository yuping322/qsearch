#!/usr/bin/env python3
"""A+ Factor Mining v29 — Industry momentum + crowding"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

EXPRESSIONS = [('v29_ind_neut_ret_5', 'indneutralize(rank(ts_mean(returns, 5)), industry)'), ('v29_ind_neut_ret_10', 'indneutralize(rank(ts_mean(returns, 10)), industry)'), ('v29_ind_neut_ret_20', 'indneutralize(rank(ts_mean(returns, 20)), industry)'), ('v29_ind_rank_ret_5', 'rank(group_rank(ts_mean(returns, 5), industry))'), ('v29_ind_rank_ret_10', 'rank(group_rank(ts_mean(returns, 10), industry))'), ('v29_ind_neut_decay_ret_5', 'rank(decay_linear(indneutralize(returns, industry), 5))'), ('v29_ind_neut_decay_ret_10', 'rank(decay_linear(indneutralize(returns, industry), 10))'), ('v29_ind_neut_turn_decay', 'rank(decay_linear(indneutralize(negate(turnover_rate_f), industry), 5))'), ('v29_ind_neut_pe', 'indneutralize(rank(negate(pe)), industry)'), ('v29_ind_neut_pb', 'indneutralize(rank(negate(pb)), industry)'), ('v29_ind_crowding_5', 'rank(group_zscore(ts_mean(returns, 5), industry))'), ('v29_ind_crowding_10', 'rank(group_zscore(ts_mean(returns, 10), industry))'), ('v29_ind_crowding_rev_5', 'rank(negate(group_zscore(ts_mean(returns, 5), industry)))'), ('v29_ind_dispersion_5', 'rank(ts_std(group_rank(returns, industry), 5))'), ('v29_ind_dispersion_10', 'rank(ts_std(group_rank(returns, industry), 10))'), ('v29_ind_rotation_5', 'rank(ts_delta(group_rank(ts_mean(returns, 5), industry), 5))'), ('v29_ind_rotation_10', 'rank(ts_delta(group_rank(ts_mean(returns, 10), industry), 10))'), ('v29_ind_neut_reversal_5', 'rank(indneutralize(negate(ts_mean(returns, 5)), industry))'), ('v29_ind_neut_reversal_10', 'rank(indneutralize(negate(ts_mean(returns, 10)), industry))'), ('v29_ind_neut_vol_10', 'rank(indneutralize(negate(ts_std(returns, 10)), industry))'), ('v29_ind_neut_sharpe_10', 'indneutralize(rank(div(ts_mean(returns, 10), ts_std(returns, 10))), industry)'), ('v29_ind_cs_ret_vol', 'rank(zscore(ts_mean(returns, 5)) + zscore(negate(ts_std(returns, 10))) + zscore(indneutralize(negate(turnover_rate_f), industry)))'), ('v29_ind_cs_value', 'rank(zscore(indneutralize(negate(pe), industry)) + zscore(indneutralize(negate(pb), industry)) + zscore(negate(ts_std(returns, 10))))'), ('v29_ind_cs_momentum', 'rank(zscore(indneutralize(ts_mean(returns, 10), industry)) + zscore(indneutralize(negate(turnover_rate_f), industry)) + zscore(negate(ts_std(returns, 10))))')]

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi500")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2025-06-01")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    print(f"Evaluating {len(EXPRESSIONS)} v29 on {args.pool} h={args.horizon}")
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
    out_path = os.path.join(OUTPUT_DIR, f"aplus_mining_v29_s13_industry_momentum_{args.pool}_h{args.horizon}.json")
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
