#!/usr/bin/env python3
"""A+ Factor Mining v11 — V10 Depth Extensions, Where-based Conditional, Multi-window Ensembles

V11 Design:
- V10 validated 9 new operator families (rsi, Med, ts_min, ts_max, normalize, 
  tanh, sigmoid, exp, macd) and 3 cross-domain families (MSCI ESG, HSGT, keyword)
- V11 extends in 5 new dimensions:

Family 1: Where-based Conditional Logic (where operator)
  - Regime-dependent signal selection: choose between two alpha signals 
    based on a condition. e.g., if overbought use mean-reversion, if oversold use min-bounce.
  - KEY INNOVATION: First use of 'where(condition, true_sig, false_sig)' in this factor universe.

Family 2: Multi-window Ensembles  
  - Same validated operator at different lookback windows → ensemble signal
  - Theory: short/medium/long term signals have different mean-reversion speeds
  - Cross-operator ensembles: combine 2 best V10 operators (RSI+Med, RSI+Min)

Family 3: Depth Extensions (ts_min/Med on high/low/volume)
  - Apply V10 operators to non-close fields: high, low, volume
  - ts_min(high, 20) = 20d low of daily highs (different support level)
  - Med(volume, 10) = price vs volume median (volume-based reversal)

Family 4: V10 Operator × Cross-domain Ensembles
  - Combine V10 technical operators (rsi, Med, min) with MSCI ESG and HSGT
  - Theory: orthogonal signal sources → higher IC stability
  - MSCI Governance + RSI oversold = quality + technical bounce

Family 5: Tri-signal V10 Ensembles
  - Three-way combos of the strongest V10 signals
  - RSI + Med + ts_min = three different reversal perspectives
  - MACD + Med + Cov_VR = trend + value + volume flow
"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def G(sig):
    """Core G-pattern: single signal + gdhs + trade_count + market_cap"""
    return (f"rank(zscore({sig}) + zscore(negate(gdhs_change_pct)) + "
            f"zscore(negate(trade_count)) + zscore(negate(market_cap)))")

def H(sig_a, sig_b, extra=None):
    """H-pattern: two signals + gdhs + trade_count + market_cap"""
    if extra:
        return (f"rank(zscore({sig_a}) + zscore({sig_b}) + zscore({extra}) + "
                f"zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + "
                f"zscore(negate(market_cap)))")
    return (f"rank(zscore({sig_a}) + zscore({sig_b}) + "
            f"zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + "
            f"zscore(negate(market_cap)))")

def TRI(*sigs):
    """Tri-signal ensemble: three signals + gdhs + trade_count + market_cap"""
    parts = " + ".join(f"zscore({s})" for s in sigs)
    return (f"rank({parts} + zscore(negate(gdhs_change_pct)) + "
            f"zscore(negate(trade_count)) + zscore(negate(market_cap)))")

EXPRESSIONS = [
    # ===================================================================
    # FAMILY 1: Where-based Conditional Logic (where operator)
    # Regime-dependent signal selection. Test if 'where' works
    # with comparison operators in the expression parser.
    # ===================================================================

    # 1. w_rsi_med: If RSI > 50 (overbought), use median reversion; 
    #    else use RSI oversold signal. Theory: overbought stocks revert to median,
    #    oversold stocks bounce via RSI.
    ("w_rsi_med",
     f"rank(zscore(where(div(rsi(close, 14), 100) > 0.5, "
     f"negate(div(close, Med(close, 20))), negate(rsi(close, 14)))) + "
     f"zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + "
     f"zscore(negate(market_cap)))"),

    # 2. w_med_min: If price above median (>1.0), use median mean-reversion;
    #    if below median (<1.0), use min bounce (price near 20d low).
    ("w_med_min",
     f"rank(zscore(where(div(close, Med(close, 20)) > 1, "
     f"negate(div(close, Med(close, 20))), negate(div(close, ts_min(close, 20))))) + "
     f"zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + "
     f"zscore(negate(market_cap)))"),

    # 3. w_macd_med: If MACD positive (uptrend), use MACD signal (trend exhaustion);
    #    if MACD negative, use median reversion (deep value).
    ("w_macd_med",
     f"rank(zscore(where(macd(close, 10) > 0, "
     f"negate(macd(close, 10)), negate(div(close, Med(close, 20))))) + "
     f"zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + "
     f"zscore(negate(market_cap)))"),

    # 4. w_covvr_rsi: If vol-ret covariance > 0 (distribution), use cov signal;
    #    if cov < 0 (accumulation), use RSI oversold.
    ("w_covvr_rsi",
     f"rank(zscore(where(ts_cov(volume, returns, 5) > 0, "
     f"negate(ts_cov(volume, returns, 5)), negate(rsi(close, 14)))) + "
     f"zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + "
     f"zscore(negate(market_cap)))"),

    # 5. w_vwap_med: If VWAP > close (discount), use VWAP discount signal;
    #    if premium, use median reversion.
    ("w_vwap_med",
     f"rank(zscore(where(div(vwap, close) > 1, "
     f"div(vwap, close), negate(div(close, Med(close, 20))))) + "
     f"zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + "
     f"zscore(negate(market_cap)))"),

    # 6. w_esg_rsi: If ESG > 0.5 (good governance), use ESG as signal;
    #    if poor, use RSI oversold (technical bounce).
    ("w_esg_rsi",
     f"rank(zscore(where(esg_hz_score > 0.5, "
     f"esg_hz_score, negate(rsi(close, 14)))) + "
     f"zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + "
     f"zscore(negate(market_cap)))"),

    # 7. w_vwap_covvr: Conditional on VWAP discount - use cov_vr if discount, 
    #    else use VWAP discount itself.
    ("w_vwap_covvr",
     f"rank(zscore(where(div(vwap, close) > 1, "
     f"negate(ts_cov(volume, returns, 5)), div(vwap, close))) + "
     f"zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + "
     f"zscore(negate(market_cap)))"),

    # ===================================================================
    # FAMILY 2: Multi-window Ensembles
    # Same operator at different lookback windows → aggregate signal.
    # Theory: short/medium/long each capture different mean-reversion speeds.
    # ===================================================================

    # 8. ensemble_rsi: RSI at 7/14/21 day windows.
    ("ensemble_rsi",
     f"rank(zscore(negate(rsi(close, 7))) + zscore(negate(rsi(close, 14))) + "
     f"zscore(negate(rsi(close, 21))) + zscore(negate(gdhs_change_pct)) + "
     f"zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # 9. ensemble_med: Median at 10/20/40 day windows.
    ("ensemble_med",
     f"rank(zscore(negate(div(close, Med(close, 10)))) + "
     f"zscore(negate(div(close, Med(close, 20)))) + "
     f"zscore(negate(div(close, Med(close, 40)))) + "
     f"zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + "
     f"zscore(negate(market_cap)))"),

    # 10. ensemble_min: ts_min at 10/20/40 day windows.
    ("ensemble_min",
     f"rank(zscore(negate(div(close, ts_min(close, 10)))) + "
     f"zscore(negate(div(close, ts_min(close, 20)))) + "
     f"zscore(negate(div(close, ts_min(close, 40)))) + "
     f"zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + "
     f"zscore(negate(market_cap)))"),

    # 11. ensemble_macd: MACD(10) + MACD(20) dual-window.
    ("ensemble_macd",
     f"rank(zscore(negate(macd(close, 10))) + zscore(negate(macd(close, 20))) + "
     f"zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + "
     f"zscore(negate(market_cap)))"),

    # 12. ensemble_rsi_med: Two strongest V10 operators combined.
    ("ensemble_rsi_med",
     f"rank(zscore(negate(rsi(close, 14))) + "
     f"zscore(negate(div(close, Med(close, 20)))) + "
     f"zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + "
     f"zscore(negate(market_cap)))"),

    # 13. ensemble_rsi_min: RSI + ts_min ensemble.
    ("ensemble_rsi_min",
     f"rank(zscore(negate(rsi(close, 14))) + "
     f"zscore(negate(div(close, ts_min(close, 20)))) + "
     f"zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + "
     f"zscore(negate(market_cap)))"),

    # 14. ensemble_med_min: Med + ts_min ensemble.
    ("ensemble_med_min",
     f"rank(zscore(negate(div(close, Med(close, 20)))) + "
     f"zscore(negate(div(close, ts_min(close, 20)))) + "
     f"zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + "
     f"zscore(negate(market_cap)))"),

    # ===================================================================
    # FAMILY 3: Depth Extensions — V10 operators on non-close fields
    # ts_min/Med applied to high, low, volume for different signals.
    # ===================================================================

    # 15. min_high_20: Price near high's 20-day minimum = price at resistance-turned-support.
    ("min_high_20", G("negate(div(close, ts_min(high, 20)))")),

    # 16. min_low_20: Price near low's 20-day minimum = stop-loss-driven bounce.
    ("min_low_20", G("negate(div(close, ts_min(low, 20)))")),

    # 17. med_low_20: Price vs low's 20-day median.
    ("med_low_20", G("negate(div(close, Med(low, 20)))")),

    # 18. med_vol_10: Price vs volume median — high volume = liquidity = less reversal.
    ("med_vol_10", G("negate(div(close, Med(volume, 10)))")),

    # ===================================================================
    # FAMILY 4: V10 Operator × Cross-domain Ensembles
    # Combine V10 operators with MSCI ESG, HSGT, Forecast.
    # These are orthogonal signal sources — should produce high IC 
    # and stable Sharpe when combined.
    # ===================================================================

    # 19. msci_rsi: MSCI Governance + RSI oversold.
    ("msci_rsi", H("esg_msci_governance", "negate(rsi(close, 14))")),

    # 20. msci_min20: MSCI Governance + ts_min bounce.
    ("msci_min20", H("esg_msci_governance", "negate(div(close, ts_min(close, 20)))")),

    # 21. msci_med20: MSCI Governance + median reversion.
    ("msci_med20", H("esg_msci_governance", "negate(div(close, Med(close, 20)))")),

    # 22. hsgt_rsi: HSGT daily value change + RSI oversold.
    ("hsgt_rsi", H("hsgt_daily_value_change", "negate(rsi(close, 14))")),

    # 23. hsgt_min20: HSGT + ts_min.
    ("hsgt_min20", H("hsgt_daily_value_change", "negate(div(close, ts_min(close, 20)))")),

    # 24. hsgt_med20: HSGT + Med.
    ("hsgt_med20", H("hsgt_daily_value_change", "negate(div(close, Med(close, 20)))")),

    # ===================================================================
    # FAMILY 5: Tri-signal V10 Ensembles
    # Three-way combos of strongest V10 operators.
    # Theory: each captures a different reversal mechanism →
    # RSI = momentum exhaustion, Med = mean reversion, ts_min = support bounce.
    # ===================================================================

    # 25. trisig_rsi_med_min: RSI + Med + ts_min (three best V10 reversal signals).
    ("trisig_rsi_med_min", TRI("negate(rsi(close, 14))",
                                "negate(div(close, Med(close, 20)))",
                                "negate(div(close, ts_min(close, 20)))")),

    # 26. trisig_macd_med_covvr: MACD + Med + Cov_VR (trend + value + flow).
    ("trisig_macd_med_covvr", TRI("negate(macd(close, 10))",
                                   "negate(div(close, Med(close, 20)))",
                                   "negate(ts_cov(volume, returns, 5))")),

    # 27. trisig_med_norm_tanh: Med + normalize + tanh (three V10 transform approaches).
    ("trisig_med_norm_tanh", TRI("negate(div(close, Med(close, 20)))",
                                  "negate(normalize(ts_cov(volume, returns, 5)))",
                                  "tanh(negate(div(close, ema(close, 20))))")),

    # 28. trisig_rsi_macd_min: RSI + MACD + ts_min (momentum + trend + support).
    ("trisig_rsi_macd_min", TRI("negate(rsi(close, 14))",
                                 "negate(macd(close, 10))",
                                 "negate(div(close, ts_min(close, 20)))")),

    # 29. trisig_msci_rsi_med: MSCI Governance + RSI + Med (quality + oversold + value).
    ("trisig_msci_rsi_med", TRI("esg_msci_governance",
                                 "negate(rsi(close, 14))",
                                 "negate(div(close, Med(close, 20)))")),

    # ===================================================================
    # FAMILY 6: Where-based Cross-domain Conditional Logic
    # Combines where operator with cross-domain data.
    # ===================================================================

    # 30. w_msci_rsi: If MSCI score > 0.5, use RSI oversold; else use MSCI score.
    ("w_msci_rsi",
     f"rank(zscore(where(div(esg_msci_score, 100) > 0.5, "
     f"negate(rsi(close, 14)), esg_msci_score)) + "
     f"zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + "
     f"zscore(negate(market_cap)))"),

    # 31. w_msci_med: If MSCI score > 0.5, use median reversion; else use MSCI score.
    ("w_msci_med",
     f"rank(zscore(where(div(esg_msci_score, 100) > 0.5, "
     f"negate(div(close, Med(close, 20))), esg_msci_score)) + "
     f"zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + "
     f"zscore(negate(market_cap)))"),

    # 32. w_hsgt_rsi: If HSGT > 0 (inflow), use RSI oversold; else use HSGT signal.
    ("w_hsgt_rsi",
     f"rank(zscore(where(hsgt_daily_value_change > 0, "
     f"negate(rsi(close, 14)), hsgt_daily_value_change)) + "
     f"zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + "
     f"zscore(negate(market_cap)))"),

    # 33. w_hsgt_med: If HSGT > 0, use median reversion; else use HSGT signal.
    ("w_hsgt_med",
     f"rank(zscore(where(hsgt_daily_value_change > 0, "
     f"negate(div(close, Med(close, 20))), hsgt_daily_value_change)) + "
     f"zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + "
     f"zscore(negate(market_cap)))"),

    # 34. w_fcst_med: If forecast positive ratio > 0.5, use median; else use forecast.
    ("w_fcst_med",
     f"rank(zscore(where(forecast_positive_ratio > 0.5, "
     f"negate(div(close, Med(close, 20))), forecast_positive_ratio)) + "
     f"zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + "
     f"zscore(negate(market_cap)))"),

    # ===================================================================
    # FAMILY 7 (Bonus): Pool_rank operators (cross-sectional ranking)
    # ===================================================================

    # 35. pr_rsi_14: Pool-ranked RSI (cross-sectional signal).
    # pool_rank takes (signal, group) — using industry as group.
    ("pr_rsi_14",
     f"rank(zscore(negate(pool_rank(rsi(close, 14), industry))) + "
     f"zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + "
     f"zscore(negate(market_cap)))"),

    # 36. pr_min_20: Pool-ranked ts_min.
    ("pr_min_20",
     f"rank(zscore(negate(pool_rank(div(close, ts_min(close, 20)), industry))) + "
     f"zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + "
     f"zscore(negate(market_cap)))"),

    # 37. pr_med_20: Pool-ranked median.
    ("pr_med_20",
     f"rank(zscore(negate(pool_rank(div(close, Med(close, 20)), industry))) + "
     f"zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + "
     f"zscore(negate(market_cap)))"),

    # 38. pr_macd10: Pool-ranked MACD.
    ("pr_macd10",
     f"rank(zscore(negate(pool_rank(macd(close, 10), industry))) + "
     f"zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + "
     f"zscore(negate(market_cap)))"),
]


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi500")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2025-06-01")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=str, default="")
    args = parser.parse_args()

    print(f"Evaluating {len(EXPRESSIONS)} A+ v11 expressions on {args.pool} h={args.horizon}")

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
        m = entry.metrics if hasattr(entry, "metrics") else {}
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

    output_name = args.output or f"aplus_mining_v11_{args.pool}_h{args.horizon}.json"
    out_path = os.path.join(OUTPUT_DIR, output_name)
    with open(out_path, "w") as ff:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "config": vars(args),
            "n_factors": len(output_results),
            "results": output_results
        }, ff, indent=2, ensure_ascii=False)

    output_results.sort(key=lambda r: -abs(r["rank_ic"]))
    print()
    print("=" * 90)
    print(f"  A+ Mining v11 Results: pool={args.pool} h={args.horizon}")
    print("=" * 90)
    print()
    print(f"  {'Factor':<38s} {'IC':<8s} {'IC_IR':<8s} {'Sharpe':<8s} {'TO':<8s} {'Path':<10s}")
    print(f"  {'─' * 90}")
    for d in output_results:
        path_mark = "✓" if d["metric_path"] == "full" else "~"
        print(f"  {path_mark} {d['name'][:36]:<37s} {d['rank_ic']:>+7.4f} "
              f"{d['ic_ir']:>+7.4f} {d['sharpe']:>+7.4f} {d['turnover']:>7.4f} "
              f"{d['metric_path']:<10s}")

    full_pass = sum(1 for d in output_results if d["metric_path"] in ("full","ic_approx") and abs(d["rank_ic"]) >= 0.02)
    ic_pass = sum(1 for d in output_results if "ic_approx" == d["metric_path"] and abs(d["rank_ic"]) >= 0.02)
    tier1 = sum(1 for d in output_results if d["metric_path"] in ("full","ic_approx") and abs(d["rank_ic"]) >= 0.15)
    tier2 = sum(1 for d in output_results if d["metric_path"] in ("full","ic_approx") and abs(d["rank_ic"]) >= 0.10)
    print()
    print(f"  Full/ic_approx passed (|IC|>=0.02): {full_pass}/{len(output_results)}")
    print(f"  ic_approx only (|IC|>=0.02): {ic_pass}/{len(output_results)}")
    print(f"  Tier 1 (IC>=0.15): {tier1}")
    print(f"  Tier 2 (IC>=0.10): {tier2}")
    print(f"  Saved: {out_path}")

    # Family breakdown
    print()
    print(f"  Family Breakdown:")
    families = [
        ("Where Conditional", 0, 7),
        ("Multi-window Ensemble", 7, 14),
        ("Depth Extensions", 14, 18),
        ("V10 × Cross-domain", 18, 24),
        ("Tri-signal", 24, 29),
        ("Where × Domain", 29, 34),
        ("Pool Rank", 34, 38),
    ]
    for fname, start, end in families:
        fam_exprs = EXPRESSIONS[start:end]
        fam_names = set(e[0] for e in fam_exprs)
        fam_list = [d for d in output_results if d["name"] in fam_names]
        n_t1 = sum(1 for d in fam_list if abs(d["rank_ic"]) >= 0.15)
        n_t2 = sum(1 for d in fam_list if abs(d["rank_ic"]) >= 0.10 and abs(d["rank_ic"]) < 0.15)
        mock = sum(1 for d in fam_list if d["metric_path"] == "mock")
        print(f"    {fname:<25s}: {len(fam_list):>2d} factors | T1={n_t1} T2={n_t2} mock={mock}")


if __name__ == "__main__":
    main()
