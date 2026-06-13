#!/usr/bin/env python3
"""A+ Factor Mining — comprehensive evaluation of new expression patterns."""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ['QUANTGPT_EVAL_CACHE'] = '0'
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'output', 'theme_eval')
os.makedirs(OUTPUT_DIR, exist_ok=True)

EXPRESSIONS = [
    ("gdhs_2x_weighted", "rank(zscore(negate(gdhs_change_pct))*2 + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("gdhs_2x_rzmre", "rank(zscore(negate(gdhs_change_pct))*2 + zscore(negate(rzmre)) + zscore(negate(market_cap)))"),
    ("gdhs_2x_tsstd", "rank(zscore(negate(gdhs_change_pct))*2 + zscore(negate(ts_std(returns, 20))) + zscore(negate(market_cap)))"),
    ("gdhs_2x_margin", "rank(zscore(negate(gdhs_change_pct))*2 + zscore(negate(margin_balance)) + zscore(negate(market_cap)))"),
    ("corr_gdhs_tradecount", "rank(negate(ts_corr(gdhs_change_pct, trade_count, 20)))"),
    ("corr_gdhs_rzmre", "rank(negate(ts_corr(gdhs_change_pct, rzmre, 20)))"),
    ("corr_gdhs_margin", "rank(negate(ts_corr(gdhs_change_pct, margin_balance, 20)))"),
    ("corr_gdhs_volume", "rank(negate(ts_corr(gdhs_change_pct, volume, 20)))"),
    ("corr_tradecount_margin", "rank(ts_corr(trade_count, margin_balance, 20))"),
    ("corr_rzmre_margin", "rank(ts_corr(rzmre, margin_balance, 20))"),
    ("gdhs_zscore_indneutral", "indneutralize(rank(zscore(negate(gdhs_change_pct)) + zscore(negate(ts_std(returns, 20))) + zscore(negate(market_cap))), industry)"),
    ("gdhs_tradecount_indneutral", "indneutralize(rank(zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap))), industry)"),
    ("gdhs_margin_indneutral", "indneutralize(rank(zscore(negate(gdhs_change_pct)) + zscore(negate(margin_balance)) + zscore(negate(market_cap))), industry)"),
    ("tradecount_lowvol_indneutral", "indneutralize(rank(mul(rank(negate(trade_count)), mul(rank(negate(ts_std(returns, 20))), rank(negate(market_cap))))), industry)"),
    ("quiet_accumulation_indneutral", "indneutralize(rank(zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(rzmre)) + zscore(negate(volume_ratio)) + zscore(negate(market_cap))), industry)"),
    ("short_sell_pressure_smallcap", "rank(mul(rank(negate(short_sell_vol)), rank(negate(market_cap))))"),
    ("short_sell_gdhs", "rank(mul(rank(negate(short_sell_vol)), rank(negate(gdhs_change_pct))))"),
    ("short_sell_lowvol", "rank(mul(rank(negate(short_sell_vol)), rank(negate(ts_std(returns, 20)))))"),
    ("event_pledge_smallcap", "rank(mul(rank(negate(event_pledge)), rank(negate(market_cap))))"),
    ("event_pledge_gdhs", "rank(mul(rank(negate(event_pledge)), rank(negate(gdhs_change_pct))))"),
    ("event_pledge_lowvol", "rank(mul(rank(negate(event_pledge)), rank(negate(ts_std(returns, 20)))))"),
    ("strong_turnover_smallcap", "rank(mul(rank(negate(strong_turnover)), rank(negate(market_cap))))"),
    ("strong_turnover_gdhs", "rank(mul(rank(negate(strong_turnover)), rank(negate(gdhs_change_pct))))"),
    ("lhb_stat_3m_smallcap", "rank(mul(rank(lhb_stat_3m_pct), rank(negate(market_cap))))"),
    ("lhb_stat_3m_gdhs", "rank(mul(rank(lhb_stat_3m_pct), rank(negate(gdhs_change_pct))))"),
    ("lhb_stat_3m_lowvol", "rank(mul(rank(lhb_stat_3m_pct), rank(negate(ts_std(returns, 20)))))"),
    ("gdhs_5signal_v1", "rank(zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(rzmre)) + zscore(negate(ts_std(returns, 20))) + zscore(negate(market_cap)))"),
    ("gdhs_5signal_v2", "rank(zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(margin_balance)) + zscore(negate(ts_std(returns, 20))) + zscore(negate(market_cap)))"),
    ("gdhs_5signal_v3", "rank(zscore(negate(gdhs_change_pct)) + zscore(negate(rzmre)) + zscore(negate(margin_balance)) + zscore(negate(ts_std(returns, 20))) + zscore(negate(market_cap)))"),
    ("gdhs_zscore_smoothed", "rank(ts_mean(zscore(negate(gdhs_change_pct)) + zscore(negate(ts_std(returns, 20))) + zscore(negate(market_cap)), 5))"),
    ("gdhs_tradecount_smoothed", "rank(ts_mean(zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)), 5))"),
    ("gdhs_margin_smoothed", "rank(ts_mean(zscore(negate(gdhs_change_pct)) + zscore(negate(margin_balance)) + zscore(negate(market_cap)), 5))"),
    ("gdhs_margin_tradecount", "rank(zscore(negate(gdhs_change_pct)) + zscore(negate(margin_balance)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("gdhs_margin_rzmre", "rank(zscore(negate(gdhs_change_pct)) + zscore(negate(margin_balance)) + zscore(negate(rzmre)) + zscore(negate(market_cap)))"),
    ("tsrank_gdhs_20", "rank(negate(ts_rank(gdhs_change_pct, 20)))"),
    ("tsrank_tradecount_20", "rank(negate(ts_rank(trade_count, 20)))"),
    ("tsrank_rzmre_20", "rank(negate(ts_rank(rzmre, 20)))"),
    ("tsrank_margin_20", "rank(negate(ts_rank(margin_balance, 20)))"),
    ("gdhs_count_zscore", "rank(zscore(gdhs_count_current) + zscore(negate(ts_std(returns, 20))) + zscore(negate(market_cap)))"),
    ("gdhs_count_rzmre", "rank(zscore(gdhs_count_current) + zscore(negate(rzmre)) + zscore(negate(market_cap)))"),
    ("gdhs_count_margin", "rank(zscore(gdhs_count_current) + zscore(negate(margin_balance)) + zscore(negate(market_cap)))"),
    ("margin_zscore_composite", "rank(zscore(negate(margin_balance)) + zscore(negate(ts_std(returns, 20))) + zscore(negate(market_cap)))"),
    ("margin_tradecount", "rank(zscore(negate(margin_balance)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("margin_rzmre", "rank(zscore(negate(margin_balance)) + zscore(negate(rzmre)) + zscore(negate(market_cap)))"),
    ("triple_anchor", "rank(zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(margin_balance)) + zscore(negate(market_cap)))"),
    ("triple_anchor_lowvol", "rank(zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(margin_balance)) + zscore(negate(ts_std(returns, 20))) + zscore(negate(market_cap)))"),
    ("gdhs_strong_turnover", "rank(zscore(negate(gdhs_change_pct)) + zscore(negate(strong_turnover)) + zscore(negate(market_cap)))"),
    ("gdhs_strong_volratio", "rank(zscore(negate(gdhs_change_pct)) + zscore(negate(strong_vol_ratio)) + zscore(negate(market_cap)))"),
    ("lhb_inst_net_smallcap", "rank(mul(rank(lhb_stat_inst_net), rank(negate(market_cap))))"),
    ("lhb_inst_net_gdhs", "rank(mul(rank(lhb_stat_inst_net), rank(negate(gdhs_change_pct))))"),
    ("lhb_inst_net_lowvol", "rank(mul(rank(lhb_stat_inst_net), rank(negate(ts_std(returns, 20)))))"),
    ("repurchase_gdhs_smallcap", "rank(mul(rank(repurchase_amount), mul(rank(negate(gdhs_change_pct)), rank(negate(market_cap)))))"),
    ("repurchase_gdhs_lowvol", "rank(mul(rank(repurchase_amount), mul(rank(negate(gdhs_change_pct)), rank(negate(ts_std(returns, 20))))))"),
    ("rzye_rzmre_margin", "rank(zscore(negate(rzye)) + zscore(negate(rzmre)) + zscore(negate(margin_balance)) + zscore(negate(market_cap)))"),
    ("rzye_gdhs", "rank(zscore(negate(rzye)) + zscore(negate(gdhs_change_pct)) + zscore(negate(market_cap)))"),
    ("gdhs_delta_5", "rank(negate(ts_delta(gdhs_change_pct, 5)))"),
    ("gdhs_delta_10", "rank(negate(ts_delta(gdhs_change_pct, 10)))"),
    ("gdhs_delta_smallcap", "rank(mul(rank(negate(ts_delta(gdhs_change_pct, 5))), rank(negate(market_cap))))"),
    ("gdhs_delta_lowvol", "rank(mul(rank(negate(ts_delta(gdhs_change_pct, 5))), rank(negate(ts_std(returns, 20)))))"),
    ("gdhs_turnover_smallcap", "rank(mul(rank(negate(gdhs_change_pct)), mul(rank(negate(turnover_rate_f)), rank(negate(market_cap)))))"),
    ("gdhs_turnover_zscore", "rank(zscore(negate(gdhs_change_pct)) + zscore(negate(turnover_rate_f)) + zscore(negate(market_cap)))"),
    ("event_count_smallcap", "rank(mul(rank(event_count), rank(negate(market_cap))))"),
    ("event_count_gdhs", "rank(mul(rank(event_count), rank(negate(gdhs_change_pct))))"),
    ("event_restructuring_smallcap", "rank(mul(rank(negate(event_restructuring)), rank(negate(market_cap))))"),
    ("event_acquisition_smallcap", "rank(mul(rank(event_acquisition), rank(negate(market_cap))))"),
    ("zt_bomb_gdhs", "rank(mul(rank(negate(zt_bomb_times)), rank(negate(gdhs_change_pct))))"),
    ("zt_bomb_smallcap", "rank(mul(rank(negate(zt_bomb_times)), rank(negate(market_cap))))"),
    ("zt_sealing_gdhs", "rank(mul(rank(zt_sealing_funds), rank(negate(gdhs_change_pct))))"),
    ("gdhs_north_smallcap", "rank(mul(rank(negate(gdhs_change_pct)), mul(rank(north_net_inflow), rank(negate(market_cap)))))"),
    ("gdhs_north_zscore", "rank(zscore(negate(gdhs_change_pct)) + zscore(north_net_inflow) + zscore(negate(market_cap)))"),
]



def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi500")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2025-06-01")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    print(f"Evaluating {len(EXPRESSIONS)} A+ mining expressions on {args.pool} h={args.horizon}")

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
    print(f"Batch evaluate {len(results)} formulas: {elapsed:.1f}s ({elapsed/len(results):.1f}s each)")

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

    out_path = os.path.join(OUTPUT_DIR, f"aplus_mining_{args.pool}_h{args.horizon}.json")
    with open(out_path, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "config": vars(args),
            "n_factors": len(output_results),
            "results": output_results
        }, f, indent=2, ensure_ascii=False)

    # Print summary
    output_results.sort(key=lambda r: -abs(r['rank_ic']))
    print(f"\n{'='*80}")
    print(f"  A+ Mining Results: pool={args.pool} h={args.horizon}")
    print(f"{'='*80}")
    print(f"\n  {'Factor':<36s} {'IC':<8s} {'IC_IR':<8s} {'Sharpe':<8s} {'TO':<8s} {'Path':<8s}")
    print(f"  {'─'*80}")
    for d in output_results:
        print(f"  {d['name'][:35]:<36s} {d['rank_ic']:>+7.4f} {d['ic_ir']:>+7.4f} {d['sharpe']:>+7.4f} {d['turnover']:>7.4f} {d['metric_path']:<8s}")

    l0_pass = sum(1 for d in output_results if d['metric_path'] == 'full' and abs(d['rank_ic']) >= 0.02)
    print(f"\n  L0 passed: {l0_pass}/{len(output_results)}")
    print(f"  Saved: {out_path}")

if __name__ == "__main__":
    main()
