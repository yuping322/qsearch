#!/usr/bin/env python3
"""A+ Factor Mining v30 — Multi-factor composite"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

EXPRESSIONS = [('v30_buy_lg_rev', 'rank(negate(zscore(buy_lg_amount)))'), ('v30_hl_std_10', 'rank(ts_std(div(sub(high, low), close), 10))'), ('v30_down_low_turn', 'rank(mul(negate(div(sub(close, down_limit), sub(close, pre_close))), negate(turnover_rate_f)))'), ('v30_low_turn_pb', 'rank(zscore(negate(turnover_rate_f)) + zscore(negate(pb)))'), ('v30_low_turn_pe', 'rank(zscore(negate(turnover_rate_f)) + zscore(negate(pe)))'), ('v30_vol_corr_neg_10', 'rank(negate(ts_corr(volume, close, 10)))'), ('v30_ret_lowvol', 'rank(mul(ts_mean(returns, 10), negate(ts_std(returns, 10))))'), ('v30_limit_up_lowvol', 'rank(mul(ts_mean(limit_status, 5), negate(ts_std(returns, 10))))'), ('v30_netmf_ret_corr', 'rank(negate(ts_corr(net_mf_vol, returns, 10)))'), ('v30_qua_composite', 'rank(zscore(negate(buy_lg_amount)) + zscore(ts_std(div(sub(high, low), close), 10)) + zscore(negate(pb)) + zscore(negate(turnover_rate_f)) + zscore(negate(ts_corr(volume, close, 10))))'), ('v30_val_mom', 'rank(zscore(negate(pb)) + zscore(negate(pe)) + zscore(ts_mean(returns, 10)))'), ('v30_val_rev', 'rank(zscore(negate(pb)) + zscore(negate(pe)) + zscore(negate(ts_mean(returns, 5))))'), ('v30_val_lowvol', 'rank(zscore(negate(pb)) + zscore(negate(pe)) + zscore(negate(ts_std(returns, 10))))'), ('v30_mf_mom', 'rank(zscore(net_mf_vol) + zscore(ts_mean(returns, 5)) + zscore(negate(ts_std(returns, 10))))'), ('v30_mf_rev', 'rank(zscore(negate(net_mf_vol)) + zscore(negate(ts_mean(returns, 10))))'), ('v30_mf_limit', 'rank(zscore(ts_mean(limit_status, 5)) + zscore(net_mf_vol) + zscore(negate(circ_mv)))'), ('v30_limit_val', 'rank(zscore(ts_mean(limit_status, 5)) + zscore(negate(pe)) + zscore(negate(circ_mv)))'), ('v30_quant_factors', 'rank(zscore(negate(buy_lg_amount)) + zscore(negate(pb)) + zscore(negate(turnover_rate_f)) + zscore(negate(ts_corr(volume, close, 10))) + zscore(ts_mean(returns, 10)))'), ('v30_triple_zscore', 'rank(zscore(negate(buy_lg_amount)) + zscore(negate(pb)) + zscore(negate(ts_corr(volume, close, 10))))'), ('v30_alpha_factor', 'rank(zscore(negate(turnover_rate_f)) + zscore(negate(circ_mv)) + zscore(negate(ts_corr(volume, close, 10))) + zscore(ts_mean(returns, 5)) + zscore(negate(ts_std(returns, 10))))'), ('v30_lowvol_value', 'rank(mul(negate(ts_std(returns, 10)), negate(pb)))'), ('v30_lowvol_mf', 'rank(mul(negate(ts_std(returns, 10)), net_mf_vol))'), ('v30_lowvol_limit', 'rank(mul(mul(negate(ts_std(returns, 10)), ts_mean(limit_status, 5)), negate(circ_mv)))'), ('v30_sharpe_value', 'rank(mul(div(ts_mean(returns, 10), ts_std(returns, 10)), negate(pb)))')]

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi500")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2025-06-01")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    print(f"Evaluating {len(EXPRESSIONS)} v30 on {args.pool} h={args.horizon}")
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
    out_path = os.path.join(OUTPUT_DIR, f"aplus_mining_v30_s14_multifactor_{args.pool}_h{args.horizon}.json")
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
