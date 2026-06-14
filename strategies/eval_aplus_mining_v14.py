#!/usr/bin/env python3
"""A+ Factor Mining v14 — Where×Depth, Depth Multi-window, Pool_Rank×Conditional, Nested Where, Ultimate Integrations

Bridges the explicit gaps identified in V11-V13:
  1. Where × Depth — where(macd/rsi/vol, depth_signal_A, depth_signal_B)
  2. Depth Multi-window — multi-window ensembles on high/low (not close)
  3. Pool_Rank × Conditional + Cross-domain — pool_rank on composite/where/depth signals
  4. Nested Where / Triple Regime — double-nested where for multi-condition logic
  5. Ultimate Integrations — cross-family blends (MSCI + depth + ensemble + repurchase)
  Bonus: V13 best cross-pool on CSI500
"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

SC = "zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap))"

EXPRESSIONS = [
    # ========================================================================
    # Family 1: Where × Depth (7 factors)
    # V11 proved where() works (12/12 full path) and depth extensions work (all cross-pool Tier 1)
    # But NO ONE combined them. Here we use where to choose between depth signals
    # based on market regime (MACD / RSI / volume).
    # ========================================================================

    # 1a. MACD regime: uptrend → near low = support bounce (buy dips)
    #     downtrend → near high = resistance from below (breakout anticipation)
    ("w_macd_minHL", 
     f"rank(zscore(where(macd(close,10) > 0, negate(div(close, ts_min(low, 20))), negate(div(close, ts_min(high, 20))))) + {SC})"),

    # 1b. RSI regime: overbought (RSI>50) → near high = resistance
    #     oversold (RSI<50) → near low = support bounce
    ("w_rsi_minHL",
     f"rank(zscore(where(div(rsi(close,14),100) > 0.5, negate(div(close, ts_min(low, 20))), negate(div(close, ts_min(high, 20))))) + {SC})"),

    # 1c. Volume regime: high vol → use min_low (panic selling = bounce)
    #     low vol → use med_low (gradual approach to support)
    ("w_vol_minMedL",
     f"rank(zscore(where(div(volume, ts_mean(volume,20)) > 1.2, negate(div(close, ts_min(low, 20))), negate(div(close, Med(low, 20))))) + {SC})"),

    # 1d. MACD regime: med_low vs med_high — trend-following on low/high medians
    ("w_macd_medHL",
     f"rank(zscore(where(macd(close,10) > 0, negate(div(close, Med(low, 20))), negate(div(close, Med(high, 20))))) + {SC})"),

    # 1e. cov(vol,ret) regime: positive cov → trend → use min_low (buy the pullback to low)
    #     negative cov → reversal → use Med(low) (less aggressive)
    ("w_covvr_minLow",
     f"rank(zscore(where(ts_cov(volume, returns, 5) > 0, negate(div(close, ts_min(low, 20))), negate(div(close, Med(low, 20))))) + {SC})"),

    # 1f. MACD regime: min_low vs med_low — aggressive vs conservative support measure
    ("w_macd_minL_medL",
     f"rank(zscore(where(macd(close,10) > 0, negate(div(close, ts_min(low, 20))), negate(div(close, Med(low, 20))))) + {SC})"),

    # 1g. RSI regime: near-high vs close-min — momentum vs pullback
    ("w_rsi_minH_clsMin",
     f"rank(zscore(where(div(rsi(close,14),100) > 0.5, negate(div(close, ts_min(high, 20))), negate(div(close, ts_min(close, 20))))) + {SC})"),


    # ========================================================================
    # Family 2: Depth Multi-window Ensembles (5 factors)
    # V11 ensemble/med/min multi-window on close. Never applied to high/low.
    # Multi-window on depth signals = more stable depth estimates.
    # ========================================================================

    # 2a. Multi-window min_low: 10 + 20 day lows
    ("ens_min_low_10_20",
     f"rank(zscore(negate(div(close, ts_min(low, 10)))) + zscore(negate(div(close, ts_min(low, 20)))) + {SC})"),

    # 2b. Multi-window min_high: 10 + 20 day highs
    ("ens_min_high_10_20",
     f"rank(zscore(negate(div(close, ts_min(high, 10)))) + zscore(negate(div(close, ts_min(high, 20)))) + {SC})"),

    # 2c. Multi-window med_low: Med(low,10) + Med(low,20)
    ("ens_med_low_10_20",
     f"rank(zscore(negate(div(close, Med(low, 10)))) + zscore(negate(div(close, Med(low, 20)))) + {SC})"),

    # 2d. Cross-depth pair: min_low_20 + med_low_20 (aggressive + conservative)
    ("ens_depth_pair",
     f"rank(zscore(negate(div(close, ts_min(low, 20)))) + zscore(negate(div(close, Med(low, 20)))) + {SC})"),

    # 2e. Triple depth: min_low_10 + min_high_20 + med_low_40 — diverse windows + sides
    ("ens_depth_triple",
     f"rank(zscore(negate(div(close, ts_min(low, 10)))) + zscore(negate(div(close, ts_min(high, 20)))) + zscore(negate(div(close, Med(low, 40)))) + {SC})"),


    # ========================================================================
    # Family 3: Pool_Rank × Conditional + Cross-domain (6 factors)
    # V11 proved pool_rank works (4/4 full path). Applied to simple signals.
    # Never applied to: depth signals, where conditionals, or MSCI composites.
    # ========================================================================

    # 3a. Pool_rank of med_low — depth signal with industry neutralization
    ("pr_med_low_20",
     f"rank(zscore(negate(pool_rank(div(close, Med(low, 20)), industry))) + {SC})"),

    # 3b. Pool_rank of min_high — industry-relative high breakout
    ("pr_min_high_20",
     f"rank(zscore(negate(pool_rank(div(close, ts_min(high, 20)), industry))) + {SC})"),

    # 3c. Pool_rank of where(MACD, min_low, min_high) — conditional depth with industry rank
    ("pr_w_minHL",
     f"rank(zscore(negate(pool_rank(where(macd(close,10) > 0, negate(div(close, ts_min(low, 20))), negate(div(close, ts_min(high, 20)))), industry))) + {SC})"),

    # 3d. Pool_rank of MSCI + med_low composite (cross-domain pool rank)
    ("pr_msci_medLow",
     f"rank(zscore(negate(pool_rank(zscore(esg_msci_governance) + zscore(negate(div(close, Med(low, 20)))), industry))) + {SC})"),

    # 3e. Pool_rank of MSCI + RSI (cross-domain within industry)
    ("pr_msci_rsi",
     f"rank(zscore(negate(pool_rank(zscore(esg_msci_governance) + zscore(negate(rsi(close, 14))), industry))) + {SC})"),

    # 3f. Pool_rank of MACD + min_low (momentum × depth cross within industry)
    ("pr_macd_minLow",
     f"rank(zscore(negate(pool_rank(zscore(macd(close,10)) + zscore(negate(div(close, ts_min(low, 20)))), industry))) + {SC})"),


    # ========================================================================
    # Family 4: Nested Where / Triple Regime (5 factors)
    # V11 used single-layer where. Nested where would unlock multi-condition logic.
    # Also combinations of where with cross-domain data no one has tried.
    # ========================================================================

    # 4a. Nested where: ESG score gates MACD regime, which gates depth signal
    ("w2_esg_macd_med20",
     f"rank(zscore(where(div(esg_msci_score,100) > 0.5, negate(div(close, Med(close, 20))), where(macd(close,10) > 0, negate(div(close, ts_min(close, 20))), negate(rsi(close, 14))))) + {SC})"),

    # 4b. Triple regime: volume × RSI × depth — 3 conditions
    ("w3_vol_rsi_depth",
     f"rank(zscore(where(div(volume, ts_mean(volume,20)) > 1.2, where(div(rsi(close,14),100) > 0.5, negate(div(close, ts_min(high, 20))), negate(div(close, ts_min(low, 20)))), negate(div(close, Med(low, 20))))) + {SC})"),

    # 4c. MACD + ESG + cov(vol,ret) — triple branching regime
    ("w3_macd_esg_covvr",
     f"rank(zscore(where(macd(close,10) > 0, where(div(esg_msci_score,100) > 0.5, esg_msci_governance, negate(rsi(close, 14))), where(ts_cov(volume, returns, 5) > 0, negate(div(close, ts_min(close, 20))), negate(div(close, Med(close, 20)))))) + {SC})"),

    # 4d. Where × ESG repurchase (ESG gates repurchase signal direction)
    ("w_esg_repurchase",
     f"rank(zscore(where(div(esg_msci_score,100) > 0.5, repurchase_amount, negate(repurchase_amount))) + zscore(esg_hz_score) + {SC})"),

    # 4e. Where × forecast (analyst sentiment gates between strong and weak momentum)
    ("w_fcst_rsi_med",
     f"rank(zscore(where(forecast_positive_ratio > 0.5, negate(rsi(close, 14)), negate(div(close, Med(close, 20))))) + {SC})"),


    # ========================================================================
    # Family 5: Ultimate Integrations (6 factors)
    # Combine proven families: MSCI × Depth × Ensemble × Repurchase
    # Never attempted cross-family meld at this scale.
    # ========================================================================

    # 5a. MSCI Governance + Depth min_low — V11's two best families combined
    ("v14_master_msci_depth",
     f"rank(zscore(esg_msci_governance) + zscore(negate(div(close, ts_min(low, 20)))) + {SC})"),

    # 5b. MSCI + ensemble med_min — MSCI cross-domain + multi-window blend
    ("v14_master_msci_ens",
     f"rank(zscore(esg_msci_governance) + zscore(negate(div(close, Med(close, 20)))) + zscore(negate(div(close, ts_min(close, 20)))) + {SC})"),

    # 5c. Where×depth + HSGT + GDHS — conditional depth with cross-border flow
    ("v14_master_wh_depth_hsgt",
     f"rank(zscore(where(macd(close,10) > 0, negate(div(close, ts_min(low, 20))), negate(div(close, ts_min(high, 20))))) + zscore(hsgt_daily_add_amount) + {SC})"),

    # 5d. Pool_rank of MSCI + min_low (industry-neutral MSCI depth) + GDHS
    ("v14_master_pr_msci_depth",
     f"rank(zscore(negate(pool_rank(zscore(esg_msci_governance) + zscore(negate(div(close, ts_min(low, 20)))), industry))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # 5e. Ultimate: MSCI + repurchase + depth pair + GDHS — four signal families
    ("v14_master_all",
     f"rank(zscore(esg_msci_governance) + zscore(repurchase_amount) + zscore(negate(div(close, ts_min(low, 20)))) + zscore(negate(div(close, Med(low, 20)))) + {SC})"),

    # 5f. Ultimate v2: Where×depth + MSCI + repurchase + HSGT — five-signal blend
    ("v14_master_five",
     f"rank(zscore(where(macd(close,10) > 0, negate(div(close, ts_min(low, 20))), negate(div(close, ts_min(high, 20))))) + zscore(esg_msci_governance) + zscore(repurchase_amount) + zscore(hsgt_daily_add_amount) + {SC})"),


    # ========================================================================
    # Bonus: V13 Best Cross-pool Validation (5 factors)
    # V13's top HS300 factors need CSI500 validation
    # ========================================================================
    ("x13_q4_esg_repurchase_env",
     f"rank(zscore(esg_hz_score) + zscore(repurchase_amount) + zscore(esg_msci_environment) + {SC})"),
    ("x13_w2_esg_repurchase",
     f"rank(2*zscore(esg_hz_score) + zscore(repurchase_amount) + {SC})"),
    ("x13_w2_cfps_esg",
     f"rank(2*zscore(yjbb_cfps) + zscore(esg_hz_score) + {SC})"),
    ("x13_q4_hsgt_esg_cfps",
     f"rank(zscore(hsgt_hold_pct) + zscore(esg_hz_score) + zscore(yjbb_cfps) + {SC})"),
    ("x13_w2_hsgt_esg",
     f"rank(2*zscore(hsgt_hold_pct) + zscore(esg_hz_score) + {SC})"),
]


def run_pool(pool="csi500", horizon=5, workers=4):
    print(f"\n{'='*70}")
    print(f"  V14: {len(EXPRESSIONS)} new patterns on {pool} h={horizon}")
    print(f"{'='*70}")

    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider

    t0 = time.time()
    dp = DataProvider()
    ev = Evaluator(data_provider=dp, universe=pool,
                   start_date="2024-01-01", end_date="2025-06-01",
                   horizon=horizon, use_mock_fallback=True)
    print(f"  Init: {time.time()-t0:.1f}s")

    formulas = [e[1] for e in EXPRESSIONS]
    names = [e[0] for e in EXPRESSIONS]

    t0 = time.time()
    results = ev.batch_evaluate(formulas, stock_pool=pool, horizon=horizon, max_workers=workers)
    elapsed = time.time() - t0
    print(f"  Eval {len(results)} formulas: {elapsed:.1f}s")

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

    out_path = os.path.join(OUTPUT_DIR, f"aplus_mining_v14_{pool}_h{horizon}.json")
    with open(out_path, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "pool": pool,
            "horizon": horizon,
            "n_factors": len(output_results),
            "results": output_results
        }, f, indent=2, ensure_ascii=False)

    output_results.sort(key=lambda r: -abs(r['rank_ic']))
    print(f"\n  {'Factor':<35s} {'IC':<9s} {'IC_IR':<9s} {'Sharpe':<9s} {'TO':<8s} {'Path':<8s}")
    print(f"  {'─'*85}")
    for d in output_results:
        ic = d['rank_ic']
        ic_str = f"{ic:>+8.4f}"
        if abs(ic) >= 0.15:
            ic_str = f"**{ic:>+6.4f}**"
        elif abs(ic) >= 0.10:
            ic_str = f"*{ic:>+7.4f}*"
        print(f"  {d['name'][:34]:<35s} {ic_str:>8s} {d['ic_ir']:>+8.4f} {d['sharpe']:>+8.4f} {d['turnover']:>7.4f} {d['metric_path']:<8s}")

    full_pass = sum(1 for d in output_results if d['metric_path'] in ('full','ic_approx') and abs(d['rank_ic']) >= 0.02)
    strong = sum(1 for d in output_results if d['metric_path'] in ('full','ic_approx') and abs(d['rank_ic']) >= 0.10)
    tier1 = sum(1 for d in output_results if d['metric_path'] in ('full','ic_approx') and abs(d['rank_ic']) >= 0.15)
    tier1_names = [d['name'] for d in output_results if d['metric_path'] in ('full','ic_approx') and abs(d['rank_ic']) >= 0.15]
    print(f"\n  Full/ic_approx pass (|IC|>=0.02): {full_pass}/{len(output_results)}")
    print(f"  Strong (|IC|>=0.10): {strong}/{len(output_results)}")
    print(f"  Tier 1 (|IC|>=0.15): {tier1}/{len(output_results)}")
    if tier1_names:
        print(f"  Tier 1 names: {', '.join(tier1_names)}")
    print(f"  Saved: {out_path}")
    return output_results


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi500")
    parser.add_argument("--pool2", default=None)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    run_pool(args.pool, args.horizon, args.workers)
    if args.pool2:
        run_pool(args.pool2, args.horizon, args.workers)


if __name__ == "__main__":
    main()
