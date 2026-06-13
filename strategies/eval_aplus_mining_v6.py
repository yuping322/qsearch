#!/usr/bin/env python3
"""A+ Factor Mining v6 — untested alt domains + deeper operator alchemy.

Design:
- Confirmed FULL/IC_APPROX fields from probe: yjkb_*, forecast_eps_*, 
  yjyg_*, margin_balance/repay, gdhs_count_current, lhb_inst_*
- Tests these in the proven 4-signal zscore composite pattern
- Tests deeper operator combos (Autocorr, ts_corr, ts_zscore)
- Tests multivariate (5-signal) extensions with ts_std(returns,20)
"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ['QUANTGPT_EVAL_CACHE'] = '0'
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'output', 'theme_eval')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Proven 4-signal base:
#   rank(zscore(A) + zscore(B) + zscore(negate(trade_count)) + zscore(negate(market_cap)))
# Sometimes 3-signal: rank(zscore(A) + zscore(B) + zscore(negate(trade_count)))
# Sometimes 5-signal: adding zscore(negate(ts_std(returns, 20))) for low-vol boost

EXPRESSIONS = [

    # =========================================================
    # Category 1: yjkb (一季快报) in 4-signal pattern
    # yjkb_eps raw IC=+0.098, yjkb_roe raw IC=+0.089 on csi500 
    # =========================================================
    ("yjkb_eps_mf",
     "rank(zscore(yjkb_eps) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("yjkb_roe_mf",
     "rank(zscore(yjkb_roe) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("yjkb_rev_mf",
     "rank(zscore(yjkb_revenue_yoy) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("yjkb_profit_mf",
     "rank(zscore(yjkb_profit_yoy) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("yjkb_eps_roe_mf",
     "rank(zscore(yjkb_eps) + zscore(yjkb_roe) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("yjkb_rev_profit_mf",
     "rank(zscore(yjkb_revenue_yoy) + zscore(yjkb_profit_yoy) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("yjkb_eps_profit_mf",
     "rank(zscore(yjkb_eps) + zscore(yjkb_profit_yoy) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # =========================================================
    # Category 2: yjkb + gdhs cross-domain
    # =========================================================
    ("yjkb_eps_gdhs_mf",
     "rank(zscore(yjkb_eps) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("yjkb_roe_gdhs_mf",
     "rank(zscore(yjkb_roe) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("yjkb_rev_gdhs_mf",
     "rank(zscore(yjkb_revenue_yoy) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # =========================================================
    # Category 3: yjkb + LHB cross-domain
    # =========================================================
    ("yjkb_eps_lhb_mf",
     "rank(zscore(yjkb_eps) + zscore(lhb_stat_appear_times) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("yjkb_roe_lhb_mf",
     "rank(zscore(yjkb_roe) + zscore(lhb_stat_appear_times) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("yjkb_rev_lhb_mf",
     "rank(zscore(yjkb_revenue_yoy) + zscore(lhb_stat_appear_times) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # =========================================================
    # Category 4: yjkb + alt signals (ESG, forecast, hsgt)
    # =========================================================
    ("yjkb_eps_esg_mf",
     "rank(zscore(yjkb_eps) + zscore(esg_hz_score) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("yjkb_eps_forecast_mf",
     "rank(zscore(yjkb_eps) + zscore(forecast_positive_ratio) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("yjkb_eps_hsgt_mf",
     "rank(zscore(yjkb_eps) + zscore(hsgt_hold_pct) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # =========================================================
    # Category 5: forecast_eps (远期EPS预测) in 4-signal pattern
    # Weak individually (IC=+0.02) but may work in composites
    # =========================================================
    ("feps_2025_mf",
     "rank(zscore(forecast_eps_2025) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("feps_2026_mf",
     "rank(zscore(forecast_eps_2026) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("feps_2025_gdhs_mf",
     "rank(zscore(forecast_eps_2025) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("feps_2025_lhb_mf",
     "rank(zscore(forecast_eps_2025) + zscore(lhb_stat_appear_times) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("feps_2025_yjkb_mf",
     "rank(zscore(forecast_eps_2025) + zscore(yjkb_eps) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # =========================================================
    # Category 6: gdhs_count_current in 4-signal zscore pattern
    # Previously tested in gen3 with mul() — testing zscore composite
    # =========================================================
    ("gdhs_count_mf",
     "rank(zscore(gdhs_count_current) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("gdhs_count_gdhs_mf",
     "rank(zscore(gdhs_count_current) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("gdhs_count_lhb_mf",
     "rank(zscore(gdhs_count_current) + zscore(lhb_stat_appear_times) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("gdhs_count_forecast_mf",
     "rank(zscore(gdhs_count_current) + zscore(forecast_positive_ratio) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("gdhs_count_esg_mf",
     "rank(zscore(gdhs_count_current) + zscore(esg_hz_score) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # =========================================================
    # Category 7: yjyg (业绩预告) in 4-signal pattern
    # Very weak raw IC but may work in composites
    # =========================================================
    ("yjyg_chg_mf",
     "rank(zscore(yjyg_change_pct) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("yjyg_pred_mf",
     "rank(zscore(yjyg_pred_value) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("yjyg_chg_gdhs_mf",
     "rank(zscore(yjyg_change_pct) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("yjyg_chg_lhb_mf",
     "rank(zscore(yjyg_change_pct) + zscore(lhb_stat_appear_times) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # =========================================================
    # Category 8: LHB + remaining untested alt pairs
    # lhb_stat_appear_times + {keyword, goodwill, gdhs_count, margin_balance}
    # =========================================================
    ("lhb_keyword_mf",
     "rank(zscore(lhb_stat_appear_times) + zscore(negate(keyword_total_heat)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_goodwill_mf",
     "rank(zscore(lhb_stat_appear_times) + zscore(negate(goodwill_asset_ratio)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_gdhs_count_mf",
     "rank(zscore(lhb_stat_appear_times) + zscore(gdhs_count_current) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_margin_bal_mf",
     "rank(zscore(lhb_stat_appear_times) + zscore(negate(margin_balance)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # =========================================================
    # Category 9: Multivariate 5-signal patterns
    # Adding zscore(negate(ts_std(returns, 20))) for low-vol boost
    # =========================================================
    ("lhb_forecast_vol_mf",
     "rank(zscore(lhb_stat_appear_times) + zscore(forecast_positive_ratio) + zscore(negate(ts_std(returns, 20))) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_esg_vol_mf",
     "rank(zscore(lhb_stat_appear_times) + zscore(esg_hz_score) + zscore(negate(ts_std(returns, 20))) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_buy_vol_mf",
     "rank(zscore(lhb_stat_total_buy) + zscore(negate(ts_std(returns, 20))) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("cov5_gdhs_vol_mf",
     "rank(zscore(negate(ts_cov(close, volume, 5))) + zscore(negate(gdhs_change_pct)) + zscore(negate(ts_std(returns, 20))) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("profit_cfps_vol_mf",
     "rank(zscore(yjbb_profit_yoy) + zscore(yjbb_cfps) + zscore(negate(ts_std(returns, 20))) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # =========================================================
    # Category 10: Operator alchemy — Autocorr, ts_corr, ts_zscore
    # =========================================================
    # Autocorr(volume, N) + gdhs + MF + smallcap
    ("ac_vol_5_gdhs_mf",
     "rank(zscore(negate(Autocorr(volume, 5))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("ac_vol_10_gdhs_mf",
     "rank(zscore(negate(Autocorr(volume, 10))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("ac_vol_20_gdhs_mf",
     "rank(zscore(negate(Autocorr(volume, 20))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # Autocorr(trade_count, N) + gdhs — change in MF persistence
    ("ac_mf_5_gdhs",
     "rank(zscore(Autocorr(trade_count, 5)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("ac_mf_10_gdhs",
     "rank(zscore(Autocorr(trade_count, 10)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # ts_corr(volume, trade_count, N) — volume-MF correlation
    ("corr_vol_mf_5_gdhs",
     "rank(zscore(negate(ts_corr(volume, trade_count, 5))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("corr_vol_mf_10_gdhs",
     "rank(zscore(negate(ts_corr(volume, trade_count, 10))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # ts_corr(close, turnover, N) — price-turnover correlation
    ("corr_close_turn_10_gdhs",
     "rank(zscore(negate(ts_corr(close, turnover_rate_f, 10))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # ts_zscore variants — momentum acceleration
    ("zscore_vol_10_gdhs_mf",
     "rank(zscore(negate(ts_zscore(volume, 10))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("zscore_turnover_10_gdhs_mf",
     "rank(zscore(ts_zscore(turnover_rate_f, 10)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # =========================================================
    # Category 11: 3-signal patterns (no market cap) — for large-cap universes
    # =========================================================
    ("lhb_forecast_3sig",
     "rank(zscore(lhb_stat_appear_times) + zscore(forecast_positive_ratio) + zscore(negate(trade_count)))"),
    ("lhb_esg_3sig",
     "rank(zscore(lhb_stat_appear_times) + zscore(esg_hz_score) + zscore(negate(trade_count)))"),
    ("profit_cfps_3sig",
     "rank(zscore(yjbb_profit_yoy) + zscore(yjbb_cfps) + zscore(negate(trade_count)))"),
    ("cov5_gdhs_3sig",
     "rank(zscore(negate(ts_cov(close, volume, 5))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)))"),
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

    print(f"Evaluating {len(EXPRESSIONS)} A+ v6 expressions on {args.pool} h={args.horizon}")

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

    out_path = os.path.join(OUTPUT_DIR, f"aplus_mining_v6_{args.pool}_h{args.horizon}.json")
    with open(out_path, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "config": vars(args),
            "n_factors": len(output_results),
            "results": output_results
        }, f, indent=2, ensure_ascii=False)

    output_results.sort(key=lambda r: -abs(r['rank_ic']))
    print(f"\n{'='*80}")
    print(f"  A+ Mining v6 Results: pool={args.pool} h={args.horizon}")
    print(f"{'='*80}")
    print(f"\n  {'Factor':<38s} {'IC':<8s} {'IC_IR':<8s} {'Sharpe':<8s} {'TO':<8s} {'Path':<8s}")
    print(f"  {'─'*80}")
    for d in output_results:
        print(f"  {d['name'][:37]:<38s} {d['rank_ic']:>+7.4f} {d['ic_ir']:>+7.4f} {d['sharpe']:>+7.4f} {d['turnover']:>7.4f} {d['metric_path']:<8s}")

    l0_pass = sum(1 for d in output_results if d['metric_path'] in ('full', 'ic_approx') and abs(d['rank_ic']) >= 0.02)
    strong = sum(1 for d in output_results if d['metric_path'] in ('full', 'ic_approx') and abs(d['rank_ic']) >= 0.10)
    print(f"\n  L0 passed (|IC|>=0.02): {l0_pass}/{len(output_results)}")
    print(f"  IC>=0.10: {strong}/{len(output_results)}")
    print(f"  Saved: {out_path}")

if __name__ == "__main__":
    main()
