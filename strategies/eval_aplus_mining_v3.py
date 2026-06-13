#!/usr/bin/env python3
"""A+ Factor Mining v3 — untapped alt-cache fields & industry-neutral variants.

Design:
- Targets alt-cache fields confirmed to have REAL data (not mock) but NOT yet
  tested in v1/v2 mining sweeps.
- Explores 4 families:
  1. lhb_cum (龙虎榜累计) × gdhs / moneyflow — 12 fields, 699 stocks, fully loaded
  2. Enhanced lhb_stat fields — total_buy/sell, 1m/6m/1y pct, inst_sell_times
  3. Cross-domain composites (lhb + yjbb + gdhs + mf)
  4. Industry-neutral variants of top v2 candidates (indneutralize)
- Uses proven signal architectures: zscore composites, ts_corr, decay_linear
"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ['QUANTGPT_EVAL_CACHE'] = '0'
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'output', 'theme_eval')
os.makedirs(OUTPUT_DIR, exist_ok=True)

EXPRESSIONS = [

    # Family 1: lhb_cum (龙虎榜累计) × gdhs / moneyflow
    ("lhb_total_net_gdhs",
     "rank(zscore(lhb_total_net) + zscore(negate(gdhs_change_pct)) + zscore(negate(market_cap)))"),
    ("lhb_total_net_mf",
     "rank(zscore(lhb_total_net) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_total_net_gdhs_corr",
     "rank(ts_corr(rank(lhb_total_net), rank(negate(gdhs_change_pct)), 10))"),
    ("lhb_inst_net_gdhs",
     "rank(zscore(lhb_inst_net) + zscore(negate(gdhs_change_pct)) + zscore(negate(market_cap)))"),
    ("lhb_inst_net_mf",
     "rank(zscore(lhb_inst_net) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_inst_net_gdhs_corr",
     "rank(ts_corr(rank(lhb_inst_net), rank(negate(gdhs_change_pct)), 10))"),
    ("lhb_inst_buy_gdhs",
     "rank(zscore(lhb_inst_buy) + zscore(negate(gdhs_change_pct)) + zscore(negate(market_cap)))"),
    ("lhb_inst_buy_mf",
     "rank(zscore(lhb_inst_buy) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_inst_buy_times_gdhs",
     "rank(zscore(lhb_inst_buy_times) + zscore(negate(gdhs_change_pct)) + zscore(negate(market_cap)))"),
    ("lhb_inst_buy_times_mf",
     "rank(zscore(lhb_inst_buy_times) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_inst_sell_gdhs",
     "rank(zscore(negate(lhb_inst_sell)) + zscore(negate(gdhs_change_pct)) + zscore(negate(market_cap)))"),
    ("lhb_jg_total_amount_gdhs",
     "rank(zscore(lhb_jg_total_amount) + zscore(negate(gdhs_change_pct)) + zscore(negate(market_cap)))"),
    ("lhb_buy_sell_ratio_gdhs",
     "rank(mul(rank(div(lhb_inst_buy, lhb_inst_sell + 1)), rank(negate(gdhs_change_pct))))"),
    ("lhb_total_appear_gdhs",
     "rank(zscore(lhb_total_appear) + zscore(negate(gdhs_change_pct)) + zscore(negate(market_cap)))"),
    ("lhb_total_appear_mf",
     "rank(zscore(lhb_total_appear) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # Family 2: Enhanced lhb_stat fields
    ("lhb_stat_total_buy_gdhs",
     "rank(zscore(lhb_stat_total_buy) + zscore(negate(gdhs_change_pct)) + zscore(negate(market_cap)))"),
    ("lhb_stat_total_sell_gdhs",
     "rank(zscore(negate(lhb_stat_total_sell)) + zscore(negate(gdhs_change_pct)) + zscore(negate(market_cap)))"),
    ("lhb_stat_total_amount_gdhs",
     "rank(zscore(lhb_stat_total_amount) + zscore(negate(gdhs_change_pct)) + zscore(negate(market_cap)))"),
    ("lhb_stat_total_amount_mf",
     "rank(zscore(lhb_stat_total_amount) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_stat_total_buy_sell_ratio",
     "rank(mul(rank(div(lhb_stat_total_buy, lhb_stat_total_sell + 1)), rank(negate(gdhs_change_pct))))"),
    ("lhb_stat_inst_sell_times_gdhs",
     "rank(zscore(negate(lhb_stat_inst_sell_times)) + zscore(negate(gdhs_change_pct)) + zscore(negate(market_cap)))"),
    ("lhb_stat_1m_pct_gdhs",
     "rank(zscore(lhb_stat_1m_pct) + zscore(negate(gdhs_change_pct)) + zscore(negate(market_cap)))"),
    ("lhb_stat_6m_pct_gdhs",
     "rank(zscore(lhb_stat_6m_pct) + zscore(negate(gdhs_change_pct)) + zscore(negate(market_cap)))"),
    ("lhb_stat_1y_pct_gdhs",
     "rank(zscore(lhb_stat_1y_pct) + zscore(negate(gdhs_change_pct)) + zscore(negate(market_cap)))"),

    # Family 3: Cross-domain composites
    ("lhb_inst_net_roe_gdhs",
     "rank(zscore(lhb_inst_net) + zscore(yjbb_roe) + zscore(negate(gdhs_change_pct)) + zscore(negate(market_cap)))"),
    ("lhb_inst_net_roe_mf",
     "rank(zscore(lhb_inst_net) + zscore(yjbb_roe) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_total_net_revenue_mf",
     "rank(zscore(lhb_total_net) + zscore(revenue_yoy) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_total_net_dt_eps_gdhs",
     "rank(zscore(lhb_total_net) + zscore(dt_eps) + zscore(negate(gdhs_change_pct)) + zscore(negate(market_cap)))"),
    ("lhb_inst_buy_restricted",
     "rank(zscore(lhb_inst_buy) + zscore(negate(restricted_circ_pct)) + zscore(negate(market_cap)))"),

    # Family 4: Industry-neutral variants of top v2 candidates
    ("ind_gdhs_delta_mf",
     "indneutralize(rank(zscore(negate(ts_delta(gdhs_change_pct, 5))) + zscore(negate(trade_count)) + zscore(negate(market_cap))), industry)"),
    ("ind_gdhs_mf_tsmean3",
     "indneutralize(rank(ts_mean(zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)), 3)), industry)"),
    ("ind_gdhs_sell_lg",
     "indneutralize(rank(zscore(negate(gdhs_change_pct)) + zscore(negate(sell_lg_vol)) + zscore(negate(market_cap))), industry)"),
    ("ind_revenue_mf",
     "indneutralize(rank(zscore(revenue_yoy) + zscore(negate(trade_count)) + zscore(negate(market_cap))), industry)"),
    ("ind_roe_gdhs_mf",
     "indneutralize(rank(zscore(yjbb_roe) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap))), industry)"),
    ("ind_gdhs_turnover",
     "indneutralize(rank(zscore(negate(gdhs_change_pct)) + zscore(negate(turnover_rate_f)) + zscore(negate(market_cap))), industry)"),
    ("ind_roe_revenue_mf",
     "indneutralize(rank(zscore(yjbb_roe) + zscore(revenue_yoy) + zscore(negate(trade_count)) + zscore(negate(market_cap))), industry)"),
    ("ind_lhb_appear_mf",
     "indneutralize(rank(zscore(lhb_stat_appear_times) + zscore(negate(trade_count)) + zscore(negate(market_cap))), industry)"),
    ("ind_gdhs_mf_lowvol_mul",
     "indneutralize(rank(mul(rank(zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count))), rank(negate(ts_std(returns, 20))))), industry)"),
    ("ind_gdhs_delta_mf_tsmean3",
     "indneutralize(rank(ts_mean(zscore(negate(ts_delta(gdhs_change_pct, 5))) + zscore(negate(trade_count)) + zscore(negate(market_cap)), 3)), industry)"),
    ("ind_gdhs_buy_elg",
     "indneutralize(rank(zscore(negate(gdhs_change_pct)) + zscore(buy_elg_vol) + zscore(negate(market_cap))), industry)"),

    # Family 5: repurchase + restricted + other untapped singletons
    ("repurchase_shares_gdhs",
     "rank(zscore(repurchase_shares) + zscore(negate(gdhs_change_pct)) + zscore(negate(market_cap)))"),
    ("restricted_pre_chg_gdhs",
     "rank(zscore(negate(restricted_pre_20d_chg)) + zscore(negate(gdhs_change_pct)) + zscore(negate(market_cap)))"),
    ("restricted_close_before_gdhs",
     "rank(zscore(negate(restricted_close_before)) + zscore(negate(gdhs_change_pct)) + zscore(negate(market_cap)))"),

    # Family 6: Cross-validation — yjbb × gdhs enhanced
    ("yjbb_bvps_gdhs",
     "rank(zscore(yjbb_bvps) + zscore(negate(gdhs_change_pct)) + zscore(negate(market_cap)))"),
    ("yjbb_cfps_gdhs",
     "rank(zscore(yjbb_cfps) + zscore(negate(gdhs_change_pct)) + zscore(negate(market_cap)))"),
    ("yjbb_gross_margin_gdhs",
     "rank(zscore(yjbb_gross_margin) + zscore(negate(gdhs_change_pct)) + zscore(negate(market_cap)))"),
]


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi500")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2025-06-01")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    print(f"Evaluating {len(EXPRESSIONS)} A+ v3 expressions on {args.pool} h={args.horizon}")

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

    out_path = os.path.join(OUTPUT_DIR, f"aplus_mining_v3_{args.pool}_h{args.horizon}.json")
    with open(out_path, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "config": vars(args),
            "n_factors": len(output_results),
            "results": output_results
        }, f, indent=2, ensure_ascii=False)

    output_results.sort(key=lambda r: -abs(r['rank_ic']))
    print(f"\n{'='*80}")
    print(f"  A+ Mining v3 Results: pool={args.pool} h={args.horizon}")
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
