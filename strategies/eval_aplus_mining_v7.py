#!/usr/bin/env python3
"""A+ Factor Mining v7 — Fundamental momentum, quality composites, LHB dynamics,
   return higher moments, industry-zscore fundamentals, goodwill/restricted risk,
   keyword dynamics, repurchase dynamics, cross-flow funding, ts_argmax/argmin.

Design:
- V7 deliberately targets TERRITORY NOT COVERED in V1-V6
- 12 new categories, ~40 expressions
- Uses proven 4/5-signal zscore-composite winning pattern
- Focuses on fundamental data, higher-order dynamics, and operator novelty
"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ['QUANTGPT_EVAL_CACHE'] = '0'
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'output', 'theme_eval')
os.makedirs(OUTPUT_DIR, exist_ok=True)

EXPRESSIONS = [

    # =============================================================
    # Category 1: Fundamental Momentum (fund_mom)
    # ts_delta of quarterly fundamental data — ROE, revenue, profit, margin acceleration
    # Completely NEW — no V1-V6 evaluates fundamental acceleration in winning pattern
    # =============================================================

    ("fund_mom_roe_5_gdhs",
     "rank(zscore(ts_delta(yjbb_roe, 5)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("fund_mom_rev_5_gdhs",
     "rank(zscore(ts_delta(yjbb_revenue_yoy, 5)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("fund_mom_profit_5_gdhs",
     "rank(zscore(ts_delta(yjbb_profit_yoy, 5)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("fund_mom_margin_5_gdhs",
     "rank(zscore(ts_delta(yjbb_gross_margin, 5)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("fund_mom_roe_10_gdhs",
     "rank(zscore(ts_delta(yjbb_roe, 10)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # =============================================================
    # Category 2: Multi-Fundamental Quality Score (quality_comp)
    # Composite of several fundamental metrics — pure quality scoring
    # no V1-V6 does 3+ fundamental stacking in zscore pattern
    # =============================================================

    ("qual_roe_profit_margin",
     "rank(zscore(yjbb_roe) + zscore(yjbb_profit_yoy) + zscore(yjbb_gross_margin) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("qual_roe_cfps_bvps",
     "rank(zscore(yjbb_roe) + zscore(yjbb_cfps) + zscore(yjbb_bvps) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("qual_rev_profit_margin",
     "rank(zscore(yjbb_revenue_yoy) + zscore(yjbb_profit_yoy) + zscore(yjbb_gross_margin) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("qual_roe_eps_cfps",
     "rank(zscore(yjbb_roe) + zscore(yjbb_eps) + zscore(yjbb_cfps) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # =============================================================
    # Category 3: Fundamental Momentum + VWAP discount (fund_price)
    # Combines fundamental acceleration with VWAP price signal
    # NEW hybrid pattern
    # =============================================================

    ("fund_roe_vwap_gdhs",
     "rank(zscore(ts_delta(yjbb_roe, 5)) + zscore(div(vwap, close)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("fund_profit_vwap_gdhs",
     "rank(zscore(ts_delta(yjbb_profit_yoy, 5)) + zscore(div(vwap, close)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("qual_roe_vwap_gdhs",
     "rank(zscore(yjbb_roe) + zscore(div(vwap, close)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # =============================================================
    # Category 4: LHB Higher-Order Dynamics (lhb_dynamics)
    # ts_delta/ts_av_diff of LHB values — change in institutional/famous-investor activity
    # V1-V6 only uses static LHB values, never ts_delta/ts_av_diff
    # =============================================================

    ("lhb_delta_inst_net_5_gdhs",
     "rank(zscore(negate(ts_delta(lhb_stat_inst_net, 5))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_delta_inst_net_10_gdhs",
     "rank(zscore(negate(ts_delta(lhb_stat_inst_net, 10))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_avdiff_appear_10_gdhs",
     "rank(zscore(negate(ts_av_diff(lhb_stat_appear_times, 10))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_delta_net_buy_5_gdhs",
     "rank(zscore(negate(ts_delta(lhb_stat_net_buy, 5))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # =============================================================
    # Category 5: LHB Medium-Term Persistence (lhb_term)
    # 1m/3m/6m return performance of LHB-labeled stocks
    # NEW — V6 only uses LHB stat values, never the 1m/3m/6m pct fields
    # =============================================================

    ("lhb_1m_pct_gdhs",
     "rank(zscore(lhb_stat_1m_pct) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_3m_pct_gdhs",
     "rank(zscore(lhb_stat_3m_pct) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_6m_pct_gdhs",
     "rank(zscore(lhb_stat_6m_pct) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # =============================================================
    # Category 6: Goodwill + Restricted Balance Sheet Risk (balance_risk)
    # goodwill_asset_ratio + restricted_circ_pct as combined balance-sheet risk
    # goodwill_net_profit_yoy + restricted_pre_20d_chg
    # NEW combination not in V1-V6
    # =============================================================

    ("goodwill_restricted_gdhs",
     "rank(zscore(goodwill_asset_ratio) + zscore(restricted_circ_pct) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("goodwill_profit_restricted_gdhs",
     "rank(zscore(goodwill_net_profit_yoy) + zscore(restricted_pre_20d_chg) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("goodwill_delta_5_gdhs",
     "rank(zscore(ts_delta(goodwill_asset_ratio, 5)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # =============================================================
    # Category 7: Return Higher Moments (return_moments)
    # Skew(returns), Kurt(returns), Autocorr(returns)
    # V5 had skew20_gdhs_mf (IC=0.17/0.12) but never tried Kurt or Autocorr in this pattern
    # V6 never tried higher moments at all
    # =============================================================

    ("skew_20_gdhs",
     "rank(zscore(negate(Skew(returns, 20))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("kurt_20_gdhs",
     "rank(zscore(Kurt(returns, 20)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("autocorr_5_gdhs",
     "rank(zscore(Autocorr(returns, 5)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("skew_20_vwap",
     "rank(zscore(negate(Skew(returns, 20))) + zscore(div(vwap, close)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # =============================================================
    # Category 8: Industry-zscore Fundamentals (ind_fund)
    # industry_zscore applied to fundamental values
    # Relative fundamental strength within industry
    # V6 only did industry_zscore of price/volume signals, not fundamentals
    # =============================================================

    ("ind_roe_gdhs",
     "rank(zscore(industry_zscore(yjbb_roe)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("ind_profit_gdhs",
     "rank(zscore(industry_zscore(yjbb_profit_yoy)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("ind_revenue_gdhs",
     "rank(zscore(industry_zscore(yjbb_revenue_yoy)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # =============================================================
    # Category 9: Keyword Sentiment Dynamics (keyword_dynamics)
    # ts_delta/ts_av_diff of keyword heat — change in retail attention
    # V1-V6 only uses keyword_total_heat statically; never its delta or av_diff
    # =============================================================

    ("keyword_delta_heat_5_gdhs",
     "rank(zscore(negate(ts_delta(keyword_total_heat, 5))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("keyword_avdiff_heat_10_gdhs",
     "rank(zscore(negate(ts_av_diff(keyword_total_heat, 10))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("keyword_max_heat_gdhs",
     "rank(zscore(negate(keyword_max_heat)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # =============================================================
    # Category 10: Repurchase Dynamics (repurchase_dynamics)
    # ts_delta of repurchase amounts — acceleration of buyback activity
    # V1-V6 only has static repurchase_amount in L3; never ts_delta pattern
    # =============================================================

    ("repurch_amt_delta_5_gdhs",
     "rank(zscore(ts_delta(repurchase_amount, 5)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("repurch_amt_delta_10_gdhs",
     "rank(zscore(ts_delta(repurchase_amount, 10)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("repurch_shares_delta_5_gdhs",
     "rank(zscore(ts_delta(repurchase_shares, 5)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # =============================================================
    # Category 11: Cross-Flow Funding (cross_flow)
    # rzye + hsgt + net_mf_vol tri-signal
    # V6 tested rzye_dynamics and hsgt_accel separately but never combined them
    # =============================================================

    ("crossflow_rzye_hsgt_gdhs",
     "rank(zscore(negate(rzye)) + zscore(hsgt_hold_pct) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("crossflow_rzye_hsgt_netmf_gdhs",
     "rank(zscore(negate(rzye)) + zscore(hsgt_hold_pct) + zscore(net_mf_vol) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("crossflow_rzye_delta_hsgt_accel",
     "rank(zscore(negate(ts_delta(rzye, 5))) + zscore(ts_delta(hsgt_daily_add_amount, 5)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # =============================================================
    # Category 12: ts_argmax/ts_argmin Novelty (args)
    # Time since max/min volume/amount — recency of extreme activity
    # Completely NEW — no V1-V6 uses ts_argmax or ts_argmin
    # =============================================================

    ("argmax_vol_20_gdhs",
     "rank(zscore(negate(ts_argmax(volume, 20))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("argmin_amt_20_gdhs",
     "rank(zscore(negate(ts_argmin(amount, 20))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("argmax_vol_20_vwap",
     "rank(zscore(negate(ts_argmax(volume, 20))) + zscore(div(vwap, close)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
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

    print(f"Evaluating {len(EXPRESSIONS)} A+ v7 expressions on {args.pool} h={args.horizon}")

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

    out_path = os.path.join(OUTPUT_DIR, f"aplus_mining_v7_{args.pool}_h{args.horizon}.json")
    with open(out_path, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "config": vars(args),
            "n_factors": len(output_results),
            "results": output_results
        }, f, indent=2, ensure_ascii=False)

    output_results.sort(key=lambda r: -abs(r['rank_ic']))
    print(f"\n{'='*80}")
    print(f"  A+ Mining v7 Results: pool={args.pool} h={args.horizon}")
    print(f"{'='*80}")
    print(f"\n  {'Factor':<38s} {'IC':<8s} {'IC_IR':<8s} {'Sharpe':<8s} {'TO':<8s} {'Path':<8s}")
    print(f"  {'─'*80}")
    for d in output_results:
        print(f"  {d['name'][:37]:<38s} {d['rank_ic']:>+7.4f} {d['ic_ir']:>+7.4f} {d['sharpe']:>+7.4f} {d['turnover']:>7.4f} {d['metric_path']:<8s}")

    full_pass = sum(1 for d in output_results if d['metric_path'] in ('full',) and abs(d['rank_ic']) >= 0.02)
    ic_pass = sum(1 for d in output_results if d['metric_path'] == 'ic_approx' and abs(d['rank_ic']) >= 0.02)
    print(f"\n  Full path passed (|IC|>=0.02): {full_pass}/{len(output_results)}")
    print(f"  ic_approx passed (|IC|>=0.02): {ic_pass}/{len(output_results)}")
    print(f"  Saved: {out_path}")

if __name__ == "__main__":
    main()
