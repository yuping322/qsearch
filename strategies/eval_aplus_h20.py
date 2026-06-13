#!/usr/bin/env python3
"""A+ Factor h=20 decay check — evaluates top v2 candidates at h=20 horizon."""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ['QUANTGPT_EVAL_CACHE'] = '0'
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'output', 'theme_eval')
os.makedirs(OUTPUT_DIR, exist_ok=True)

EXPRESSIONS = [
    ("gdhs_delta_mf", "rank(zscore(negate(ts_delta(gdhs_change_pct, 5))) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("gdhs_mf_tsmean3", "rank(ts_mean(zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)), 3))"),
    ("gdhs_sell_lg", "rank(zscore(negate(gdhs_change_pct)) + zscore(negate(sell_lg_vol)) + zscore(negate(market_cap)))"),
    ("gdhs_mf_tsmean10", "rank(ts_mean(zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)), 10))"),
    ("gdhs_turnover", "rank(zscore(negate(gdhs_change_pct)) + zscore(negate(turnover_rate_f)) + zscore(negate(market_cap)))"),
    ("gdhs_net_mf", "rank(zscore(negate(gdhs_change_pct)) + zscore(net_mf_vol) + zscore(negate(market_cap)))"),
    ("gdhs_vol_ratio", "rank(zscore(negate(gdhs_change_pct)) + zscore(negate(volume_ratio)) + zscore(negate(market_cap)))"),
    ("gdhs_mf_lowvol_mul", "rank(mul(rank(zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count))), rank(negate(ts_std(returns, 20)))))"),
    ("revenue_mf", "rank(zscore(revenue_yoy) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("roe_gdhs_mf", "rank(zscore(yjbb_roe) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("roe_revenue_mf", "rank(zscore(yjbb_roe) + zscore(revenue_yoy) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("roe_margin_mf", "rank(zscore(yjbb_roe) + zscore(negate(margin_balance)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_appear_mf", "rank(zscore(lhb_stat_appear_times) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_inst_mf", "rank(zscore(lhb_stat_inst_net) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_inst_mf_corr", "rank(ts_corr(rank(lhb_stat_inst_net), rank(negate(trade_count)), 10))"),
    ("lhb_net_gdhs", "rank(zscore(lhb_stat_net_buy) + zscore(negate(gdhs_change_pct)) + zscore(negate(market_cap)))"),
    ("lhb_3m_gdhs", "rank(zscore(lhb_stat_3m_pct) + zscore(negate(gdhs_change_pct)) + zscore(negate(market_cap)))"),
    ("margin_delta_smallcap", "rank(mul(rank(negate(ts_delta(margin_balance, 5))), rank(negate(market_cap))))"),
    ("rzye_rzmre_tsmean", "rank(ts_mean(zscore(negate(rzye)) + zscore(negate(rzmre)) + zscore(negate(market_cap)), 5))"),
    ("gross_margin_gdhs", "rank(zscore(grossprofit_margin) + zscore(negate(gdhs_change_pct)) + zscore(negate(market_cap)))"),
]


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi500")
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2025-06-01")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    print(f"Evaluating {len(EXPRESSIONS)} h=20 decay check on {args.pool}")

    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider

    t0 = time.time()
    dp = DataProvider()
    ev = Evaluator(data_provider=dp, universe=args.pool,
                   start_date=args.start, end_date=args.end,
                   horizon=args.horizon, use_mock_fallback=True)
    print(f"Evaluator init: {time.time()-t0:.1f}s")

    formulas = [e[1] for e in EXPRESSIONS]
    names = [e[0] for e in EXPRESSIONS]

    t0 = time.time()
    results = ev.batch_evaluate(formulas, stock_pool=args.pool, horizon=args.horizon, max_workers=args.workers)
    elapsed = time.time() - t0
    print(f"Batch evaluate: {elapsed:.1f}s ({elapsed/len(results):.1f}s each)")

    output_results = []
    for i, entry in enumerate(results):
        m = entry.metrics if hasattr(entry, 'metrics') else {}
        d = {
            "name": names[i],
            "expression": formulas[i],
            "rank_ic": m.get("rank_ic", 0) or 0,
            "ic_ir": m.get("ic_ir", 0) or 0,
            "sharpe": m.get("sharpe", 0) or 0,
            "turnover": m.get("turnover", 1.0) or 1.0,
            "metric_path": m.get("metric_path", "mock"),
        }
        output_results.append(d)

    out_path = os.path.join(OUTPUT_DIR, f"aplus_h20_check_{args.pool}_h{args.horizon}.json")
    with open(out_path, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "config": vars(args),
            "n_factors": len(output_results),
            "results": output_results
        }, f, indent=2, ensure_ascii=False)

    output_results.sort(key=lambda r: -abs(r['rank_ic']))
    print(f"\n{'='*80}")
    print(f"  H=20 Decay Check: pool={args.pool}")
    print(f"{'='*80}")
    print(f"\n  {'Factor':<36s} {'IC':<8s} {'IC_IR':<8s} {'Sharpe':<8s} {'TO':<8s} {'h5_IC':<8s}")
    print(f"  {'─'*80}")
    
    # Load h=5 results for comparison
    try:
        with open(f'output/theme_eval/aplus_mining_v2_{args.pool}_h5.json') as f:
            h5_data = json.load(f)
        h5_map = {r['name']: r['rank_ic'] for r in h5_data['results']}
    except:
        h5_map = {}
    
    for d in output_results:
        h5_ic = h5_map.get(d['name'], float('nan'))
        print(f"  {d['name'][:35]:<36s} {d['rank_ic']:>+7.4f} {d['ic_ir']:>+7.4f} {d['sharpe']:>+7.4f} {d['turnover']:>7.4f} {h5_ic:>+8.4f}")

    print(f"  Saved: {out_path}")

if __name__ == "__main__":
    main()
