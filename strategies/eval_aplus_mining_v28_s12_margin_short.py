#!/usr/bin/env python3
"""A+ Factor Mining v28 — Margin + short-selling pure"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

EXPRESSIONS = [('v28_rzye_pure', 'rank(negate(rzye))'), ('v28_rzmre_pure', 'rank(rzmre)'), ('v28_short_vol_pure', 'rank(negate(short_sell_vol))'), ('v28_short_value_pure', 'rank(negate(short_value))'), ('v28_margin_balance_pure', 'rank(negate(margin_total_balance))'), ('v28_rzye_rzmre', 'rank(zscore(negate(rzye)) + zscore(rzmre))'), ('v28_rzye_short', 'rank(zscore(negate(rzye)) + zscore(negate(short_sell_vol)))'), ('v28_rzmre_short', 'rank(zscore(rzmre) + zscore(negate(short_sell_vol)))'), ('v28_margin_short', 'rank(zscore(negate(margin_total_balance)) + zscore(negate(short_sell_vol)))'), ('v28_rzye_delta_5', 'rank(negate(ts_delta(rzye, 5)))'), ('v28_rzye_delta_10', 'rank(negate(ts_delta(rzye, 10)))'), ('v28_rzmre_delta_5', 'rank(ts_delta(rzmre, 5))'), ('v28_short_delta_5', 'rank(negate(ts_delta(short_sell_vol, 5)))'), ('v28_margin_delta_5', 'rank(negate(ts_delta(margin_total_balance, 5)))'), ('v28_rzye_ma5', 'rank(negate(ts_mean(rzye, 5)))'), ('v28_rzmre_ma5', 'rank(ts_mean(rzmre, 5))'), ('v28_short_ma5', 'rank(negate(ts_mean(short_sell_vol, 5)))'), ('v28_rzye_smallcap', 'rank(zscore(negate(rzye)) + zscore(negate(circ_mv)))'), ('v28_rzmre_smallcap', 'rank(zscore(rzmre) + zscore(negate(circ_mv)))'), ('v28_short_smallcap', 'rank(zscore(negate(short_sell_vol)) + zscore(negate(circ_mv)))'), ('v28_rzye_lowvol', 'rank(mul(negate(rzye), negate(ts_std(returns, 20))))'), ('v28_rzmre_lowvol', 'rank(mul(rzmre, negate(ts_std(returns, 20))))'), ('v28_rzye_ret_corr', 'rank(ts_corr(rzye, returns, 10))'), ('v28_rzmre_ret_corr', 'rank(ts_corr(rzmre, returns, 10))'), ('v28_short_ret_corr', 'rank(ts_corr(short_sell_vol, returns, 10))'), ('v28_rzye_ret_mul', 'rank(mul(negate(rzye), ts_mean(returns, 10)))'), ('v28_margin_net', 'rank(zscore(negate(rzye)) + zscore(rzmre) + zscore(negate(short_sell_vol)) + zscore(negate(margin_total_balance)))'), ('v28_margin_turnover', 'rank(zscore(negate(rzye)) + zscore(rzmre) + zscore(negate(margin_total_balance)) + zscore(negate(turnover_rate_f)))'), ('v28_margin_pe', 'rank(zscore(negate(rzye)) + zscore(rzmre) + zscore(negate(pe)))'), ('v28_margin_pb', 'rank(zscore(negate(rzye)) + zscore(rzmre) + zscore(negate(pb)))'), ('v28_margin_ret', 'rank(zscore(negate(rzye)) + zscore(rzmre) + zscore(negate(ts_mean(returns, 5))))')]

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi500")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2025-06-01")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    print(f"Evaluating {len(EXPRESSIONS)} v28 on {args.pool} h={args.horizon}")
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
    out_path = os.path.join(OUTPUT_DIR, f"aplus_mining_v28_s12_margin_short_{args.pool}_h{args.horizon}.json")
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
