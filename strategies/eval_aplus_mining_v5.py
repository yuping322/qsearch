#!/usr/bin/env python3
"""A+ Factor Mining v5 — LHB stat, operator, IPO & cross-domain composites.

Design:
- Tests LHB stat fields in the proven 4-signal zscore composite pattern
- LHB cross-domain mixing with proven alt signals (ESG, keyword, forecast, hsgt)
- Computed operator alchemy (Skew, Kurt, ts_argmax) in 4-signal pattern
- IPO+event composites
- Triple fundamental + MF + smallcap
- ts_cov(close, volume, N) + gdhs composites

Winning pattern (v4 proven):
  rank(zscore(A) + zscore(B) + zscore(negate(trade_count)) + zscore(negate(market_cap)))
"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ['QUANTGPT_EVAL_CACHE'] = '0'
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'output', 'theme_eval')
os.makedirs(OUTPUT_DIR, exist_ok=True)

EXPRESSIONS = [

    # =========================================================
    # Category 1: LHB stat composites (4-signal zscore)
    # lhb_stat fields have ic_approx path (sparse) but zscore composite
    # with use_mock_fallback=True handles NaN gracefully.
    # Confirmed full-path: lhb_stat_3m_pct, lhb_stat_6m_pct, lhb_stat_1y_pct,
    # lhb_stat_appear_times, lhb_stat_total_buy, lhb_stat_total_sell,
    # lhb_stat_inst_buy, lhb_stat_inst_sell, lhb_stat_net_buy, lhb_stat_inst_net
    # =========================================================

    # LHB single signal + MF + smallcap
    ("lhb_1m_mf",
     "rank(zscore(lhb_stat_1m_pct) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_3m_mf",
     "rank(zscore(lhb_stat_3m_pct) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_6m_mf",
     "rank(zscore(lhb_stat_6m_pct) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_appear_mf",
     "rank(zscore(lhb_stat_appear_times) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_total_buy_mf",
     "rank(zscore(lhb_stat_total_buy) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_total_sell_mf",
     "rank(zscore(negate(lhb_stat_total_sell)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_inst_buy_mf",
     "rank(zscore(lhb_stat_inst_buy) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_inst_sell_mf",
     "rank(zscore(negate(lhb_stat_inst_sell)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_inst_net_mf",
     "rank(zscore(lhb_stat_inst_net) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # LHB dual signal + MF + smallcap (4-signal composite)
    ("lhb_buy_sell_mf",
     "rank(zscore(lhb_stat_total_buy) + zscore(negate(lhb_stat_total_sell)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_1m_buy_mf",
     "rank(zscore(lhb_stat_1m_pct) + zscore(lhb_stat_total_buy) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_1m_appear_mf",
     "rank(zscore(lhb_stat_1m_pct) + zscore(lhb_stat_appear_times) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_inst_net_buy_mf",
     "rank(zscore(lhb_stat_inst_net) + zscore(lhb_stat_total_buy) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_appear_buy_mf",
     "rank(zscore(lhb_stat_appear_times) + zscore(lhb_stat_total_buy) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_3m_buy_mf",
     "rank(zscore(lhb_stat_3m_pct) + zscore(lhb_stat_total_buy) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_buy_sell_inst_mf",
     "rank(zscore(lhb_stat_inst_buy) + zscore(negate(lhb_stat_inst_sell)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_net_appear_mf",
     "rank(zscore(lhb_stat_net_buy) + zscore(lhb_stat_appear_times) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # =========================================================
    # Category 2: LHB + GDHS + MF + smallcap
    # LHB 1m/3m/appear with proven GDHS signal
    # =========================================================
    ("lhb_1m_gdhs_mf",
     "rank(zscore(lhb_stat_1m_pct) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_3m_gdhs_mf",
     "rank(zscore(lhb_stat_3m_pct) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_6m_gdhs_mf",
     "rank(zscore(lhb_stat_6m_pct) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_appear_gdhs_mf",
     "rank(zscore(lhb_stat_appear_times) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_total_buy_gdhs_mf",
     "rank(zscore(lhb_stat_total_buy) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_buy_sell_gdhs_mf",
     "rank(zscore(lhb_stat_total_buy) + zscore(negate(lhb_stat_total_sell)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # =========================================================
    # Category 3: LHB + proven alt signals (cross-domain mixing)
    # =========================================================
    ("lhb_esg_mf",
     "rank(zscore(lhb_stat_appear_times) + zscore(esg_hz_score) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_keyword_mf",
     "rank(zscore(lhb_stat_appear_times) + zscore(negate(keyword_total_heat)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_forecast_mf",
     "rank(zscore(lhb_stat_appear_times) + zscore(forecast_positive_ratio) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_hsgt_mf",
     "rank(zscore(lhb_stat_appear_times) + zscore(hsgt_hold_pct) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_esg_gdhs_mf",
     "rank(zscore(lhb_stat_appear_times) + zscore(esg_hz_score) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # =========================================================
    # Category 4: Operator alchemy (Skew, Kurt, ts_argmax)
    # =========================================================

    # ts_argmax(volume, N) + gdhs + MF + smallcap
    ("argmax_vol_5_gdhs_mf",
     "rank(zscore(negate(ts_argmax(volume, 5))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("argmax_vol_10_gdhs_mf",
     "rank(zscore(negate(ts_argmax(volume, 10))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("argmax_vol_20_gdhs_mf",
     "rank(zscore(negate(ts_argmax(volume, 20))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # ts_argmin(turnover_rate_f, N) + gdhs + MF + smallcap (opposite: low turnover troughs)
    ("argmin_turn_5_gdhs_mf",
     "rank(zscore(ts_argmin(turnover_rate_f, 5)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("argmin_turn_10_gdhs_mf",
     "rank(zscore(ts_argmin(turnover_rate_f, 10)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # Skew(returns, N) + gdhs + MF + smallcap
    ("skew5_gdhs_mf",
     "rank(zscore(negate(Skew(returns, 5))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("skew10_gdhs_mf",
     "rank(zscore(negate(Skew(returns, 10))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("skew20_gdhs_mf",
     "rank(zscore(negate(Skew(returns, 20))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # Kurt(returns, N) + gdhs + MF + smallcap
    ("kurt5_gdhs_mf",
     "rank(zscore(Kurt(returns, 5)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("kurt10_gdhs_mf",
     "rank(zscore(Kurt(returns, 10)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("kurt20_gdhs_mf",
     "rank(zscore(Kurt(returns, 20)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # ts_cov(close, volume, N) + gdhs + MF + smallcap
    ("cov_close_vol_5_gdhs_mf",
     "rank(zscore(negate(ts_cov(close, volume, 5))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("cov_close_vol_10_gdhs_mf",
     "rank(zscore(negate(ts_cov(close, volume, 10))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("cov_close_vol_20_gdhs_mf",
     "rank(zscore(negate(ts_cov(close, volume, 20))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # ts_cov(returns, volume) variants (extending v4 cov5/cov10/cov20)
    ("cov_ret_vol_5_gdhs_mf",
     "rank(zscore(negate(ts_cov(returns, volume, 5))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # Skew + Kurt combo
    ("skew10_kurt10_gdhs_mf",
     "rank(zscore(negate(Skew(returns, 10))) + zscore(Kurt(returns, 10)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # =========================================================
    # Category 5: IPO composites
    # ipo_lottery_rate and ipo_opening_premium have ic_approx path
    # (sparse — only active for newly listed stocks)
    # =========================================================
    ("ipo_lottery_mf",
     "rank(zscore(ipo_lottery_rate) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("ipo_premium_mf",
     "rank(zscore(ipo_opening_premium) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("ipo_lottery_premium_mf",
     "rank(zscore(ipo_lottery_rate) + zscore(ipo_opening_premium) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # =========================================================
    # Category 6: Triple fundamental + MF + smallcap
    # Confirmed full-path: yjbb_profit_yoy, yjbb_cfps, yjbb_eps, yjbb_roe,
    # yjbb_bvps, yjbb_revenue_yoy
    # =========================================================
    ("profit_cfps_mf",
     "rank(zscore(yjbb_profit_yoy) + zscore(yjbb_cfps) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("profit_eps_mf",
     "rank(zscore(yjbb_profit_yoy) + zscore(yjbb_eps) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("cfps_eps_mf",
     "rank(zscore(yjbb_cfps) + zscore(yjbb_eps) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("profit_cfps_eps_mf",
     "rank(zscore(yjbb_profit_yoy) + zscore(yjbb_cfps) + zscore(yjbb_eps) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("revenue_roe_cfps_mf",
     "rank(zscore(yjbb_revenue_yoy) + zscore(yjbb_roe) + zscore(yjbb_cfps) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("revenue_profit_mf",
     "rank(zscore(yjbb_revenue_yoy) + zscore(yjbb_profit_yoy) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # =========================================================
    # Category 7: TS derivatives (ts_delta of ts_mean)
    # =========================================================
    ("delta_mean_buy_gdhs_mf",
     "rank(zscore(ts_delta(ts_mean(lhb_stat_total_buy, 5), 5)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("delta_mean_mf_gdhs",
     "rank(zscore(negate(ts_delta(ts_mean(trade_count, 5), 5))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("delta_mean_sell_gdhs_mf",
     "rank(zscore(negate(ts_delta(ts_mean(lhb_stat_total_sell, 5), 5))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("delta_mean_appear_gdhs_mf",
     "rank(zscore(ts_delta(ts_mean(lhb_stat_appear_times, 5), 5)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # =========================================================
    # Category 8: LHB + RZYE (margin) composites
    # =========================================================
    ("lhb_buy_rzye_mf",
     "rank(zscore(lhb_stat_total_buy) + zscore(negate(rzye)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_appear_rzye_mf",
     "rank(zscore(lhb_stat_appear_times) + zscore(negate(rzye)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_1m_rzye_mf",
     "rank(zscore(lhb_stat_1m_pct) + zscore(negate(rzye)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # =========================================================
    # Category 9: Repurchase + LHB composites
    # =========================================================
    ("repurchase_lhb_mf",
     "rank(zscore(repurchase_amount) + zscore(lhb_stat_inst_buy) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("repurchase_lhb_appear_mf",
     "rank(zscore(repurchase_amount) + zscore(lhb_stat_appear_times) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # =========================================================
    # Category 10: OBV + LHB composites
    # OBV = On-Balance Volume (cumulative volume indicator)
    # =========================================================
    ("obv_lhb_mf",
     "rank(zscore(rank(obv(close, volume))) + zscore(lhb_stat_appear_times) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("obv_lhb_buy_mf",
     "rank(zscore(rank(obv(close, volume))) + zscore(lhb_stat_total_buy) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
]


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi1000")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2025-06-01")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    print(f"Evaluating {len(EXPRESSIONS)} A+ v5 expressions on {args.pool} h={args.horizon}")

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

    out_path = os.path.join(OUTPUT_DIR, f"aplus_mining_v5_{args.pool}_h{args.horizon}.json")
    with open(out_path, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "config": vars(args),
            "n_factors": len(output_results),
            "results": output_results
        }, f, indent=2, ensure_ascii=False)

    output_results.sort(key=lambda r: -abs(r['rank_ic']))
    print(f"\n{'='*80}")
    print(f"  A+ Mining v5 Results: pool={args.pool} h={args.horizon}")
    print(f"{'='*80}")
    print(f"\n  {'Factor':<38s} {'IC':<8s} {'IC_IR':<8s} {'Sharpe':<8s} {'TO':<8s} {'Path':<8s}")
    print(f"  {'─'*80}")
    for d in output_results:
        print(f"  {d['name'][:37]:<38s} {d['rank_ic']:>+7.4f} {d['ic_ir']:>+7.4f} {d['sharpe']:>+7.4f} {d['turnover']:>7.4f} {d['metric_path']:<8s}")

    l0_pass = sum(1 for d in output_results if d['metric_path'] in ('full', 'ic_approx') and abs(d['rank_ic']) >= 0.02)
    print(f"\n  L0 passed (|IC|>=0.02): {l0_pass}/{len(output_results)}")
    print(f"  Saved: {out_path}")

if __name__ == "__main__":
    main()
