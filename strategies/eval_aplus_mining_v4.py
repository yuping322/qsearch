#!/usr/bin/env python3
"""A+ Factor Mining v4 — quadruple-signal zscore composites & computed-operator alchemy.

Design:
- Only uses fields confirmed to have FULL data path (no mock) from V1-V3 runs
- Extends the winning esg_gdhs_mf 4-signal pattern to all pairwise alt combos
- Introduces computed operator derivatives that haven't been tried
- Tests industry-neutral variants of top V3 winners
- Tests factor stacking (combining top V3 signals)

Winning pattern discovered in V3:
  rank(zscore(esg_hz) + zscore(negate(gdhs)) + zscore(negate(trade_count)) + zscore(negate(mkt_cap)))
  → IC=+0.183, Sharpe=2.21

Proven architecture:
  rank(zscore(A) + zscore(B) + zscore(negate(trade_count)) + zscore(negate(market_cap)))
"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ['QUANTGPT_EVAL_CACHE'] = '0'
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'output', 'theme_eval')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# === Confirmed full-path alt signals (from V3 results) ===
# esg_hz_score, gdhs_change_pct, keyword_total_heat, keyword_max_heat, keyword_count
# forecast_positive_ratio, hsgt_hold_pct, hsgt_daily_add_amount, goodwill_asset_ratio
# yjbb_roe, yjbb_revenue_yoy, yjbb_gross_margin, yjbb_bvps, yjbb_cfps, yjbb_eps
# trade_count, market_cap, returns, volume, adv20, volume_ratio, turnover_rate_f
# rzye, rzmre, margin_balance
# obv(close, volume), Autocorr(returns, N), Skew(returns, N), Kurt(returns, N)

EXPRESSIONS = [

    # =========================================================
    # Category 1: Quadruple zscore composites (altA + altB + trade_count_neg + mcap_neg)
    # Extends the proven esg+gdhs+mf+smallcap pattern to all alt-signal pairs
    # =========================================================

    # esg_hz x {gdhs, keyword, forecast, hsgt, goodwill, yjbb_roe}
    ("q_esg_gdhs",
     "rank(zscore(esg_hz_score) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("q_esg_keyword",
     "rank(zscore(esg_hz_score) + zscore(negate(keyword_total_heat)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("q_esg_forecast",
     "rank(zscore(esg_hz_score) + zscore(forecast_positive_ratio) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("q_esg_hsgt",
     "rank(zscore(esg_hz_score) + zscore(hsgt_hold_pct) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("q_esg_goodwill",
     "rank(zscore(esg_hz_score) + zscore(negate(goodwill_asset_ratio)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("q_esg_roe",
     "rank(zscore(esg_hz_score) + zscore(yjbb_roe) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # keyword x {forecast, hsgt, goodwill, yjbb_roe}
    ("q_keyword_forecast",
     "rank(zscore(negate(keyword_total_heat)) + zscore(forecast_positive_ratio) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("q_keyword_hsgt",
     "rank(zscore(negate(keyword_total_heat)) + zscore(hsgt_hold_pct) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("q_keyword_goodwill",
     "rank(zscore(negate(keyword_total_heat)) + zscore(negate(goodwill_asset_ratio)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("q_keyword_roe",
     "rank(zscore(negate(keyword_total_heat)) + zscore(yjbb_roe) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # forecast x {hsgt, goodwill, yjbb_roe}
    ("q_forecast_hsgt",
     "rank(zscore(forecast_positive_ratio) + zscore(hsgt_hold_pct) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("q_forecast_goodwill",
     "rank(zscore(forecast_positive_ratio) + zscore(negate(goodwill_asset_ratio)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("q_forecast_roe",
     "rank(zscore(forecast_positive_ratio) + zscore(yjbb_roe) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # hsgt x {goodwill, yjbb_roe}
    ("q_hsgt_goodwill",
     "rank(zscore(hsgt_hold_pct) + zscore(negate(goodwill_asset_ratio)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("q_hsgt_roe",
     "rank(zscore(hsgt_hold_pct) + zscore(yjbb_roe) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # goodwill x yjbb_roe
    ("q_goodwill_roe",
     "rank(zscore(negate(goodwill_asset_ratio)) + zscore(yjbb_roe) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # =========================================================
    # Category 2: Computed operator alchemy
    # =========================================================

    # --- ts_cov(returns, volume, N) x gdhs + MF + smallcap ---
    ("cov5_gdhs_mf",
     "rank(zscore(negate(ts_cov(returns, volume, 5))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("cov10_gdhs_mf",
     "rank(zscore(negate(ts_cov(returns, volume, 10))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("cov20_gdhs_mf",
     "rank(zscore(negate(ts_cov(returns, volume, 20))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # --- OBV derivatives ---
    ("obv_delta_mf",
     "rank(zscore(rank(ts_delta(obv(close, volume), 5))) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("obv_corr_volume_gdhs",
     "rank(zscore(negate(ts_corr(rank(obv(close, volume)), rank(volume), 10))) + zscore(negate(gdhs_change_pct)) + zscore(negate(market_cap)))"),
    ("obv_corr_returns_gdhs",
     "rank(zscore(rank(ts_corr(rank(obv(close, volume)), rank(returns), 10))) + zscore(negate(gdhs_change_pct)) + zscore(negate(market_cap)))"),

    # --- Autocorr derivatives ---
    ("ac_gdhs_mf_smallcap",
     "rank(mul(rank(Autocorr(negate(gdhs_change_pct), 5)), mul(rank(negate(trade_count)), rank(negate(market_cap)))))"),
    ("ac_tradecount_gdhs",
     "rank(mul(rank(Autocorr(negate(trade_count), 5)), rank(negate(gdhs_change_pct))))"),
    ("ac_tradecount_mf_smallcap",
     "rank(mul(rank(Autocorr(negate(trade_count), 5)), mul(rank(negate(trade_count)), rank(negate(market_cap)))))"),
    ("ac_volume_gdhs_mf",
     "rank(mul(rank(Autocorr(volume, 5)), mul(rank(negate(gdhs_change_pct)), rank(negate(trade_count)))))"),

    # --- Log transforms ---
    ("log_close_vwap_gdhs",
     "rank(zscore(rank(log(close / vwap))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("log_vol_adv20_gdhs",
     "rank(zscore(rank(log(volume / ts_mean(volume, 20)))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # --- HL range ---
    ("hl_range_gdhs_mf",
     "rank(zscore(rank(high - low)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # --- ts_rank ---
    ("tsrank_volume_gdhs_mf",
     "rank(zscore(negate(ts_rank(volume, 10))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("tsrank_returns_gdhs_mf",
     "rank(zscore(negate(ts_rank(returns, 5))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # =========================================================
    # Category 3: Industry-neutral variants of V3 winners
    # =========================================================
    ("ind_esg_gdhs_mf",
     "indneutralize(rank(zscore(esg_hz_score) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap))), industry)"),
    ("ind_obv_mf",
     "indneutralize(rank(zscore(rank(obv(close, volume))) + zscore(negate(trade_count)) + zscore(negate(market_cap))), industry)"),
    ("ind_keyword_mf",
     "indneutralize(rank(zscore(negate(keyword_total_heat)) + zscore(negate(trade_count)) + zscore(negate(market_cap))), industry)"),
    ("ind_forecast_mf",
     "indneutralize(rank(zscore(forecast_positive_ratio) + zscore(negate(trade_count)) + zscore(negate(market_cap))), industry)"),
    ("ind_hsgt_mf",
     "indneutralize(rank(zscore(hsgt_hold_pct) + zscore(negate(trade_count)) + zscore(negate(market_cap))), industry)"),

    # =========================================================
    # Category 4: Factor stacking (ensemble of top V3 performers)
    # =========================================================
    ("stack_esg_gdhs_obv",
     "rank(zscore(rank(zscore(esg_hz_score) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))) + zscore(rank(zscore(rank(obv(close, volume))) + zscore(negate(trade_count)) + zscore(negate(market_cap)))))"),
    ("stack_esg_keyword",
     "rank(zscore(rank(zscore(esg_hz_score) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))) + zscore(rank(zscore(negate(keyword_total_heat)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))))"),
    ("stack_esg_forecast",
     "rank(zscore(rank(zscore(esg_hz_score) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))) + zscore(rank(zscore(forecast_positive_ratio) + zscore(negate(trade_count)) + zscore(negate(market_cap)))))"),
    ("stack_esg_hsgt",
     "rank(zscore(rank(zscore(esg_hz_score) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))) + zscore(rank(zscore(hsgt_hold_pct) + zscore(negate(trade_count)) + zscore(negate(market_cap)))))"),
    ("stack_trio_gdhs_obv_keyword",
     "rank(zscore(rank(zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap))) + zscore(rank(zscore(rank(obv(close, volume))) + zscore(negate(trade_count)) + zscore(negate(market_cap))) + zscore(rank(zscore(negate(keyword_total_heat)) + zscore(negate(trade_count)) + zscore(negate(market_cap))))))"),

    # =========================================================
    # Category 5: Margin (rzye) composites with alt signals
    # rzye was used in V2 but never combined with the new alt signals
    # =========================================================
    ("rzye_esg_mf",
     "rank(zscore(negate(rzye)) + zscore(esg_hz_score) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("rzye_keyword_mf",
     "rank(zscore(negate(rzye)) + zscore(negate(keyword_total_heat)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("rzye_forecast_mf",
     "rank(zscore(negate(rzye)) + zscore(forecast_positive_ratio) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("rzye_hsgt_mf",
     "rank(zscore(negate(rzye)) + zscore(hsgt_hold_pct) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("rzye_goodwill_mf",
     "rank(zscore(negate(rzye)) + zscore(negate(goodwill_asset_ratio)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("rzye_roe_mf",
     "rank(zscore(negate(rzye)) + zscore(yjbb_roe) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # =========================================================
    # Category 6: Revenue/Growth composites with alt signals
    # revenue_yoy works well (IC=+0.198 from V2) but never with new alt signals
    # =========================================================
    ("rev_esg_mf",
     "rank(zscore(revenue_yoy) + zscore(esg_hz_score) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("rev_keyword_mf",
     "rank(zscore(revenue_yoy) + zscore(negate(keyword_total_heat)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("rev_hsgt_mf",
     "rank(zscore(revenue_yoy) + zscore(hsgt_hold_pct) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("rev_goodwill_mf",
     "rank(zscore(revenue_yoy) + zscore(negate(goodwill_asset_ratio)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("rev_forecast_mf",
     "rank(zscore(revenue_yoy) + zscore(forecast_positive_ratio) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # =========================================================
    # Category 7: Revenue x ROE x alt combos (triple fundamental)
    # =========================================================
    ("rev_roe_esg",
     "rank(zscore(revenue_yoy) + zscore(yjbb_roe) + zscore(esg_hz_score) + zscore(negate(market_cap)))"),
    ("rev_roe_forecast",
     "rank(zscore(revenue_yoy) + zscore(yjbb_roe) + zscore(forecast_positive_ratio) + zscore(negate(market_cap)))"),
    ("rev_roe_hsgt",
     "rank(zscore(revenue_yoy) + zscore(yjbb_roe) + zscore(hsgt_hold_pct) + zscore(negate(market_cap)))"),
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

    print(f"Evaluating {len(EXPRESSIONS)} A+ v4 expressions on {args.pool} h={args.horizon}")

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

    out_path = os.path.join(OUTPUT_DIR, f"aplus_mining_v4_{args.pool}_h{args.horizon}.json")
    with open(out_path, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "config": vars(args),
            "n_factors": len(output_results),
            "results": output_results
        }, f, indent=2, ensure_ascii=False)

    output_results.sort(key=lambda r: -abs(r['rank_ic']))
    print(f"\n{'='*80}")
    print(f"  A+ Mining v4 Results: pool={args.pool} h={args.horizon}")
    print(f"{'='*80}")
    print(f"\n  {'Factor':<36s} {'IC':<8s} {'IC_IR':<8s} {'Sharpe':<8s} {'TO':<8s} {'Path':<8s}")
    print(f"  {'─'*80}")
    for d in output_results:
        print(f"  {d['name'][:35]:<36s} {d['rank_ic']:>+7.4f} {d['ic_ir']:>+7.4f} {d['sharpe']:>+7.4f} {d['turnover']:>7.4f} {d['metric_path']:<8s}")

    l0_pass = sum(1 for d in output_results if d['metric_path'] in ('full', 'ic_approx') and abs(d['rank_ic']) >= 0.02)
    print(f"\n  L0 passed: {l0_pass}/{len(output_results)}")
    print(f"  Saved: {out_path}")

if __name__ == "__main__":
    main()
