#!/usr/bin/env python3
"""A+ Factor Mining v2 — comprehensive offline sweep across proven full-data fields.

Design:
- Targets fields confirmed to have FULL data coverage (not mock)
- Explores 5 orthogonal signal families:
  1. GDHS (筹码集中) + money flow microstructure
  2. Margin + short selling dynamics
  3. LHB (龙虎榜) institutional depth
  4. Event-driven + restricted shares
  5. Cross-domain composites (roe + money flow + gdhs + margin)
- Uses ts_corr, decay_linear, ts_mean smoothing on top signals
- Validates across csi500 + csi1000 at h=5 (best signal-to-noise)
"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ['QUANTGPT_EVAL_CACHE'] = '0'
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'output', 'theme_eval')
os.makedirs(OUTPUT_DIR, exist_ok=True)

EXPRESSIONS = [

    # Family 1: GDHS + Money Flow microstructure (proven best)
    ("gdhs_mf_corr_5", "rank(ts_corr(rank(negate(gdhs_change_pct)), rank(negate(trade_count)), 5))"),
    ("gdhs_mf_corr_10", "rank(ts_corr(rank(negate(gdhs_change_pct)), rank(negate(trade_count)), 10))"),
    ("gdhs_mf_corr_20", "rank(ts_corr(rank(negate(gdhs_change_pct)), rank(negate(trade_count)), 20))"),
    ("gdhs_mf_decay5", "rank(decay_linear(zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)), 5))"),
    ("gdhs_mf_decay10", "rank(decay_linear(zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)), 10))"),
    ("gdhs_mf_tsmean3", "rank(ts_mean(zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)), 3))"),
    ("gdhs_mf_tsmean10", "rank(ts_mean(zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)), 10))"),
    ("gdhs_mf_lowvol_mul", "rank(mul(rank(zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count))), rank(negate(ts_std(returns, 20)))))"),
    ("gdhs_buy_lg", "rank(zscore(negate(gdhs_change_pct)) + zscore(buy_lg_vol) + zscore(negate(market_cap)))"),
    ("gdhs_buy_lg_corr", "rank(ts_corr(rank(negate(gdhs_change_pct)), rank(buy_lg_vol), 10))"),
    ("gdhs_net_mf", "rank(zscore(negate(gdhs_change_pct)) + zscore(net_mf_vol) + zscore(negate(market_cap)))"),
    ("gdhs_net_mf_corr", "rank(ts_corr(rank(negate(gdhs_change_pct)), rank(net_mf_vol), 10))"),
    ("gdhs_count_mf_corr", "rank(ts_corr(rank(gdhs_count_current), rank(negate(trade_count)), 10))"),
    ("gdhs_count_mf_decay", "rank(decay_linear(zscore(gdhs_count_current) + zscore(negate(trade_count)) + zscore(negate(market_cap)), 5))"),
    ("gdhs_buy_elg", "rank(zscore(negate(gdhs_change_pct)) + zscore(buy_elg_vol) + zscore(negate(market_cap)))"),
    ("gdhs_sell_lg", "rank(zscore(negate(gdhs_change_pct)) + zscore(negate(sell_lg_vol)) + zscore(negate(market_cap)))"),
    ("gdhs_buy_md", "rank(zscore(negate(gdhs_change_pct)) + zscore(buy_md_vol) + zscore(negate(market_cap)))"),
    ("gdhs_delta_mf", "rank(zscore(negate(ts_delta(gdhs_change_pct, 5))) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("gdhs_vol_ratio", "rank(zscore(negate(gdhs_change_pct)) + zscore(negate(volume_ratio)) + zscore(negate(market_cap)))"),
    ("gdhs_turnover", "rank(zscore(negate(gdhs_change_pct)) + zscore(negate(turnover_rate_f)) + zscore(negate(market_cap)))"),

    # Family 2: Margin + Short Selling dynamics
    ("margin_short_composite", "rank(zscore(negate(margin_balance)) + zscore(negate(short_sell_vol)) + zscore(negate(market_cap)))"),
    ("margin_short_corr", "rank(ts_corr(rank(negate(margin_balance)), rank(negate(short_sell_vol)), 10))"),
    ("rzye_rzmre_short", "rank(zscore(negate(rzye)) + zscore(negate(rzmre)) + zscore(negate(short_sell_vol)) + zscore(negate(market_cap)))"),
    ("margin_mf_corr", "rank(ts_corr(rank(negate(margin_balance)), rank(negate(trade_count)), 10))"),
    ("margin_mf_decay", "rank(decay_linear(zscore(negate(margin_balance)) + zscore(negate(trade_count)) + zscore(negate(market_cap)), 5))"),
    ("margin_gdhs_corr", "rank(ts_corr(rank(negate(margin_balance)), rank(negate(gdhs_change_pct)), 10))"),
    ("margin_gdhs_decay", "rank(decay_linear(zscore(negate(margin_balance)) + zscore(negate(gdhs_change_pct)) + zscore(negate(market_cap)), 5))"),
    ("short_gdhs_corr", "rank(ts_corr(rank(negate(short_sell_vol)), rank(negate(gdhs_change_pct)), 10))"),
    ("short_gdhs_decay", "rank(decay_linear(zscore(negate(short_sell_vol)) + zscore(negate(gdhs_change_pct)) + zscore(negate(market_cap)), 5))"),
    ("margin_delta_5", "rank(negate(ts_delta(margin_balance, 5)))"),
    ("margin_delta_smallcap", "rank(mul(rank(negate(ts_delta(margin_balance, 5))), rank(negate(market_cap))))"),
    ("short_value_smallcap", "rank(mul(rank(negate(short_value)), rank(negate(market_cap))))"),
    ("short_value_gdhs", "rank(mul(rank(negate(short_value)), rank(negate(gdhs_change_pct))))"),
    ("margin_repay_smallcap", "rank(mul(rank(margin_repay_amount), rank(negate(market_cap))))"),
    ("margin_repay_gdhs", "rank(mul(rank(margin_repay_amount), rank(negate(gdhs_change_pct))))"),
    ("rzye_rzmre_corr", "rank(ts_corr(rank(negate(rzye)), rank(negate(rzmre)), 10))"),
    ("rzye_rzmre_tsmean", "rank(ts_mean(zscore(negate(rzye)) + zscore(negate(rzmre)) + zscore(negate(market_cap)), 5))"),

    # Family 3: LHB (龙虎榜) institutional depth
    ("lhb_inst_mf", "rank(zscore(lhb_stat_inst_net) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_inst_mf_corr", "rank(ts_corr(rank(lhb_stat_inst_net), rank(negate(trade_count)), 10))"),
    ("lhb_appear_mf", "rank(zscore(lhb_stat_appear_times) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_inst_ratio", "rank(div(lhb_stat_inst_buy, lhb_stat_inst_sell + 1))"),
    ("lhb_inst_ratio_smallcap", "rank(mul(rank(div(lhb_stat_inst_buy, lhb_stat_inst_sell + 1)), rank(negate(market_cap))))"),
    ("lhb_net_gdhs", "rank(zscore(lhb_stat_net_buy) + zscore(negate(gdhs_change_pct)) + zscore(negate(market_cap)))"),
    ("lhb_3m_gdhs", "rank(zscore(lhb_stat_3m_pct) + zscore(negate(gdhs_change_pct)) + zscore(negate(market_cap)))"),
    ("lhb_inst_decay", "rank(decay_linear(lhb_stat_inst_net, 5))"),
    ("lhb_inst_decay_smallcap", "rank(mul(rank(decay_linear(lhb_stat_inst_net, 5)), rank(negate(market_cap))))"),
    ("lhb_amount_gdhs", "rank(zscore(lhb_amount) + zscore(negate(gdhs_change_pct)) + zscore(negate(market_cap)))"),
    ("lhb_inst_buy_times_smallcap", "rank(mul(rank(lhb_stat_inst_buy_times), rank(negate(market_cap))))"),
    ("lhb_deviation_signal", "rank(negate(lhb_deviation))"),
    ("lhb_deviation_smallcap", "rank(mul(rank(negate(lhb_deviation)), rank(negate(market_cap))))"),

    # Family 4: Event-driven + Restricted shares
    ("event_mf", "rank(zscore(event_count) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("event_gdhs_corr", "rank(ts_corr(rank(event_count), rank(negate(gdhs_change_pct)), 10))"),
    ("event_margin_corr", "rank(ts_corr(rank(event_count), rank(negate(margin_balance)), 10))"),
    ("event_restructuring_mf", "rank(zscore(negate(event_restructuring)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("event_restructuring_gdhs", "rank(zscore(negate(event_restructuring)) + zscore(negate(gdhs_change_pct)) + zscore(negate(market_cap)))"),
    ("event_pledge_mf", "rank(zscore(negate(event_pledge)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("event_pledge_margin", "rank(zscore(negate(event_pledge)) + zscore(negate(margin_balance)) + zscore(negate(market_cap)))"),
    ("event_acquisition_mf", "rank(zscore(event_acquisition) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("restricted_mf", "rank(zscore(negate(restricted_circ_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("restricted_gdhs", "rank(zscore(negate(restricted_circ_pct)) + zscore(negate(gdhs_change_pct)) + zscore(negate(market_cap)))"),
    ("restricted_margin", "rank(zscore(negate(restricted_circ_pct)) + zscore(negate(margin_balance)) + zscore(negate(market_cap)))"),
    ("restricted_value_mf", "rank(zscore(negate(restricted_value)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("event_restricted", "rank(zscore(event_count) + zscore(negate(restricted_circ_pct)) + zscore(negate(market_cap)))"),
    ("repurchase_event", "rank(zscore(repurchase_amount) + zscore(event_count) + zscore(negate(market_cap)))"),
    ("repurchase_gdhs_corr", "rank(ts_corr(rank(repurchase_amount), rank(negate(gdhs_change_pct)), 10))"),
    ("repurchase_gdhs_decay", "rank(decay_linear(zscore(repurchase_amount) + zscore(negate(gdhs_change_pct)) + zscore(negate(market_cap)), 5))"),

    # Family 5: Cross-domain composites (ROE + MF + GDHS + Margin)
    ("roe_gdhs_mf", "rank(zscore(yjbb_roe) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("roe_gdhs_mf_corr", "rank(ts_corr(rank(yjbb_roe), rank(negate(gdhs_change_pct)) + rank(negate(trade_count)), 10))"),
    ("roe_margin_mf", "rank(zscore(yjbb_roe) + zscore(negate(margin_balance)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("eps_gdhs", "rank(zscore(dt_eps) + zscore(negate(gdhs_change_pct)) + zscore(negate(market_cap)))"),
    ("eps_gdhs_corr", "rank(ts_corr(rank(dt_eps), rank(negate(gdhs_change_pct)), 10))"),
    ("revenue_mf", "rank(zscore(revenue_yoy) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("netprofit_gdhs", "rank(zscore(netprofit_yoy) + zscore(negate(gdhs_change_pct)) + zscore(negate(market_cap)))"),
    ("roe_restricted", "rank(zscore(yjbb_roe) + zscore(negate(restricted_circ_pct)) + zscore(negate(market_cap)))"),
    ("roe_event", "rank(zscore(yjbb_roe) + zscore(event_count) + zscore(negate(market_cap)))"),
    ("asset_gdhs", "rank(zscore(negate(assets_yoy)) + zscore(negate(gdhs_change_pct)) + zscore(negate(market_cap)))"),
    ("asset_mf", "rank(zscore(negate(assets_yoy)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("debt_gdhs", "rank(zscore(debt_to_assets) + zscore(negate(gdhs_change_pct)) + zscore(negate(market_cap)))"),
    ("gross_margin_gdhs", "rank(zscore(grossprofit_margin) + zscore(negate(gdhs_change_pct)) + zscore(negate(market_cap)))"),
    ("roe_netprofit_gdhs", "rank(zscore(yjbb_roe) + zscore(netprofit_yoy) + zscore(negate(gdhs_change_pct)) + zscore(negate(market_cap)))"),
    ("roe_revenue_mf", "rank(zscore(yjbb_roe) + zscore(revenue_yoy) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("roe_eps_gdhs", "rank(zscore(yjbb_roe) + zscore(dt_eps) + zscore(negate(gdhs_change_pct)) + zscore(negate(market_cap)))"),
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

    print(f"Evaluating {len(EXPRESSIONS)} A+ v2 expressions on {args.pool} h={args.horizon}")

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

    out_path = os.path.join(OUTPUT_DIR, f"aplus_mining_v2_{args.pool}_h{args.horizon}.json")
    with open(out_path, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "config": vars(args),
            "n_factors": len(output_results),
            "results": output_results
        }, f, indent=2, ensure_ascii=False)

    output_results.sort(key=lambda r: -abs(r['rank_ic']))
    print(f"\n{'='*80}")
    print(f"  A+ Mining v2 Results: pool={args.pool} h={args.horizon}")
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
