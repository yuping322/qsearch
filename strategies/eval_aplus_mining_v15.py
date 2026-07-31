#!/usr/bin/env python3
"""A+ Factor Mining v15 — Ultimate push: q7/q8, keyword_heat, voladj blends, cross-pool, multi-horizon

Directions:
  A — q7/q8 multi-component (7-8 signals + SC)
  B — keyword_heat × proven signals (multi-signal blends)
  C — voladj applied to multi-signal
  D — Cross-pool validation on csi500
  E — Multi-horizon (h=10, h=20) of V14's Tier 1 factors
  F — Factor portfolio: ensemble of top factors
"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

SC = "zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap))"
SC_ONLY = "zscore(negate(gdhs_change_pct))"

# ── Phase A: q7/q8 — Ultimate component test ──
# Key proven signals: esg_hz_score, repurchase_amount, esg_msci_environment,
#                     yjbb_cfps, hsgt_hold_pct, esg_msci_governance, yjbb_roe
Q7 = "zscore(esg_hz_score) + zscore(repurchase_amount) + zscore(esg_msci_environment) + zscore(yjbb_cfps) + zscore(hsgt_hold_pct) + zscore(esg_msci_governance)"
Q8 = Q7 + " + zscore(yjbb_roe)"
Q9 = Q8 + " + zscore(keyword_total_heat)"

EXPRESSIONS = [
    # q7: 6 signals + SC
    ("q7_6sig", f"rank({Q7} + {SC})"),
    # q8: 7 signals + SC
    ("q8_7sig", f"rank({Q8} + {SC})"),
    # q9: 8 signals + SC (add keyword_heat)
    ("q9_8sig", f"rank({Q9} + {SC})"),

    # q7 alternatives — swap in different signals
    ("q7_esg_rep_env_cfps_roe_gov_hsgt", f"rank(zscore(esg_hz_score) + zscore(repurchase_amount) + zscore(esg_msci_environment) + zscore(yjbb_cfps) + zscore(yjbb_roe) + zscore(esg_msci_governance) + {SC})"),
    ("q7_hsgt2", f"rank(zscore(esg_hz_score) + zscore(repurchase_amount) + zscore(esg_msci_environment) + zscore(yjbb_cfps) + zscore(hsgt_hold_pct) + zscore(hsgt_daily_add_amount) + {SC})"),
    ("q7_3esg_2fund_hsgt", f"rank(zscore(esg_hz_score) + zscore(esg_msci_environment) + zscore(esg_msci_governance) + zscore(yjbb_cfps) + zscore(yjbb_roe) + zscore(hsgt_hold_pct) + {SC})"),

    # q8 with keyword_heat
    ("q8_kw", f"rank(zscore(esg_hz_score) + zscore(repurchase_amount) + zscore(esg_msci_environment) + zscore(yjbb_cfps) + zscore(hsgt_hold_pct) + zscore(esg_msci_governance) + zscore(keyword_total_heat) + {SC})"),

    # ── Phase B: keyword_heat advanced blends ──
    ("kw_repurchase_esg", f"rank(zscore(keyword_total_heat) + zscore(repurchase_amount) + zscore(esg_hz_score) + {SC})"),
    ("kw_repurchase_env", f"rank(zscore(keyword_total_heat) + zscore(repurchase_amount) + zscore(esg_msci_environment) + {SC})"),
    ("kw_cfps_esg", f"rank(zscore(keyword_total_heat) + zscore(yjbb_cfps) + zscore(esg_hz_score) + {SC})"),
    ("kw_repurchase_cfps", f"rank(zscore(keyword_total_heat) + zscore(repurchase_amount) + zscore(yjbb_cfps) + {SC})"),
    ("kw_hsgt_esg", f"rank(zscore(keyword_total_heat) + zscore(hsgt_hold_pct) + zscore(esg_hz_score) + {SC})"),

    # q4 + keyword_heat = q5 with keyword
    ("q4_kw_esg_rep_env", f"rank(zscore(esg_hz_score) + zscore(repurchase_amount) + zscore(esg_msci_environment) + zscore(keyword_total_heat) + {SC})"),
    ("q4_kw_hsgt_esg_cfps", f"rank(zscore(hsgt_hold_pct) + zscore(esg_hz_score) + zscore(yjbb_cfps) + zscore(keyword_total_heat) + {SC})"),
    ("q4_kw_esg_rep_cfps", f"rank(zscore(esg_hz_score) + zscore(repurchase_amount) + zscore(yjbb_cfps) + zscore(keyword_total_heat) + {SC})"),

    # keyword_heat time-series patterns
    ("ts20_kw_esg_rep", f"rank(ts_mean(zscore(keyword_total_heat) + zscore(repurchase_amount), 20) + {SC})"),
    ("ts20_kw_esg_rep_env", f"rank(ts_mean(zscore(keyword_total_heat) + zscore(repurchase_amount) + zscore(esg_msci_environment), 20) + {SC})"),

    # keyword_heat weighted
    ("w2_kw_repurchase", f"rank(2*zscore(keyword_total_heat) + zscore(repurchase_amount) + {SC})"),
    ("w2_kw_esg", f"rank(2*zscore(keyword_total_heat) + zscore(esg_hz_score) + {SC})"),

    # ── Phase C: voladj in multi-signal context ──
    ("voladj_esg_rep_env", f"rank(div(zscore(esg_hz_score) + zscore(repurchase_amount) + zscore(esg_msci_environment), ts_std(zscore(esg_hz_score) + zscore(repurchase_amount) + zscore(esg_msci_environment), 20)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("voladj_q4_hsgt_esg_cfps", f"rank(div(zscore(hsgt_hold_pct) + zscore(esg_hz_score) + zscore(yjbb_cfps), ts_std(zscore(hsgt_hold_pct) + zscore(esg_hz_score) + zscore(yjbb_cfps), 20)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # ── Phase D: V14's best new factors — cross-pool candidates ──
    # These are the best V14 discoveries that should be tested on csi500
    ("ref_q6_6sig", f"rank({Q7} + {SC})"),  # q7_6sig
    ("ref_kw_repurchase", f"rank(zscore(keyword_total_heat) + zscore(repurchase_amount) + {SC})"),
    ("ref_kw_rep_esg", f"rank(zscore(keyword_total_heat) + zscore(repurchase_amount) + zscore(esg_hz_score) + {SC})"),
    ("ref_margin_repay_esg", f"rank(zscore(margin_repay_amount) + zscore(esg_hz_score) + {SC})"),
    ("ref_goodwill_chg_esg", f"rank(zscore(goodwill_change_pct) + zscore(esg_hz_score) + {SC})"),
    ("ref_q5_esg_rep_env_cfps", f"rank(zscore(esg_hz_score) + zscore(repurchase_amount) + zscore(esg_msci_environment) + zscore(yjbb_cfps) + {SC})"),
    ("ref_voladj_esg_rep", f"rank(zscore(div(zscore(esg_hz_score) + zscore(repurchase_amount), ts_std(zscore(esg_hz_score) + zscore(repurchase_amount), 20))) + {SC})"),

    # ── Phase E: V14 Tier 1 at h=10 and h=20 ──
    # These will be tested via --horizon parameter

    # ── Phase F: Factor portfolio — equal-weighted ensemble of top factors ──
    # Top 5 proven hs300 signals, combined additively
    ("portfolio_top5", f"rank(zscore(esg_hz_score) + zscore(repurchase_amount) + zscore(esg_msci_environment) + zscore(yjbb_cfps) + zscore(hsgt_hold_pct) + {SC})"),
    ("portfolio_top5_w2", f"rank(2*zscore(esg_hz_score) + 2*zscore(repurchase_amount) + zscore(esg_msci_environment) + zscore(yjbb_cfps) + zscore(hsgt_hold_pct) + {SC})"),
]

# Additional V14 Tier 1 factors for cross-pool and multi-horizon
TIER1_NAMES = [
    "ts20_q4_esg_repurchase_env",
    "q6_esg_repurchase_env_cfps_gov",
    "keyword_heat_repurchase",
    "q5_esg_repurchase_env_gov",
    "q5_esg_repurchase_env_cfps",
    "q5_esg_repurchase_hsgt_cfps",
    "q5_esg_repurchase_env_roe",
    "ts20_q4_hsgt_esg_cfps",
    "q5_hsgt_esg_env_cfps",
    "q6_hsgt_esg_env_cfps_roe",
    "q5_hsgt_esg_cfps_roe",
]

def run_pool(pool="hs300", horizon=5, workers=4):
    formulas = [e[1] for e in EXPRESSIONS]
    names = [e[0] for e in EXPRESSIONS]

    print(f"\n{'='*70}")
    print(f"  V15: {len(EXPRESSIONS)} new patterns on {pool} h={horizon}")
    print(f"{'='*70}")

    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider

    t0 = time.time()
    dp = DataProvider()
    ev = Evaluator(data_provider=dp, universe=pool,
                   start_date="2024-01-01", end_date="2025-06-01",
                   horizon=horizon, use_mock_fallback=True)
    print(f"  Init: {time.time()-t0:.1f}s")

    t0 = time.time()
    results = ev.batch_evaluate(formulas, stock_pool=pool, horizon=horizon, max_workers=workers)
    elapsed = time.time() - t0
    print(f"  Eval {len(results)} formulas: {elapsed:.1f}s")

    output_results = []
    for i, entry in enumerate(results):
        m = entry.metrics if hasattr(entry, 'metrics') else {}
        output_results.append({
            "name": names[i],
            "expression": formulas[i],
            "rank_ic": m.get("rank_ic", 0) or 0,
            "ic_ir": m.get("ic_ir", 0) or 0,
            "sharpe": m.get("sharpe", 0) or 0,
            "turnover": m.get("turnover", 1.0) or 1.0,
            "metric_path": m.get("metric_path", "mock"),
        })

    out_path = os.path.join(OUTPUT_DIR, f"aplus_mining_v15_{pool}_h{horizon}.json")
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
    print(f"  {'─'*75}")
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
    print(f"\n  Full/ic_approx pass (|IC|>=0.02): {full_pass}/{len(output_results)}")
    print(f"  Strong (|IC|>=0.10): {strong}/{len(output_results)}")
    print(f"  Tier 1 (|IC|>=0.15): {tier1}/{len(output_results)}")
    print(f"  Saved: {out_path}")
    return output_results


def run_multi_horizon(pool="hs300", formulas=None, names=None, horizons=[5,10,20], workers=4):
    """Run the same formulas at multiple horizons."""
    if formulas is None or names is None:
        return

    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider

    for h in horizons:
        print(f"\n{'='*70}")
        print(f"  V15 Multi-horizon: {len(formulas)} factors on {pool} h={h}")
        print(f"{'='*70}")

        t0 = time.time()
        dp = DataProvider()
        ev = Evaluator(data_provider=dp, universe=pool,
                       start_date="2024-01-01", end_date="2025-06-01",
                       horizon=h, use_mock_fallback=True)
        print(f"  Init: {time.time()-t0:.1f}s")

        t0 = time.time()
        results = ev.batch_evaluate(formulas, stock_pool=pool, horizon=h, max_workers=workers)
        elapsed = time.time() - t0
        print(f"  Eval {len(results)} formulas: {elapsed:.1f}s")

        output_results = []
        for i, entry in enumerate(results):
            m = entry.metrics if hasattr(entry, 'metrics') else {}
            output_results.append({
                "name": names[i],
                "expression": formulas[i],
                "rank_ic": m.get("rank_ic", 0) or 0,
                "ic_ir": m.get("ic_ir", 0) or 0,
                "sharpe": m.get("sharpe", 0) or 0,
                "turnover": m.get("turnover", 1.0) or 1.0,
                "metric_path": m.get("metric_path", "mock"),
            })

        out_path = os.path.join(OUTPUT_DIR, f"aplus_mining_v15_{pool}_h{h}_tier1.json")
        with open(out_path, "w") as f:
            json.dump({
                "generated_at": datetime.now().isoformat(),
                "pool": pool,
                "horizon": h,
                "n_factors": len(output_results),
                "results": output_results
            }, f, indent=2, ensure_ascii=False)

        output_results.sort(key=lambda r: -abs(r['rank_ic']))
        print(f"\n  {'Factor':<35s} {'IC':<9s} {'IC_IR':<9s} {'TO':<8s} {'Path':<8s}")
        print(f"  {'─'*65}")
        for d in output_results:
            print(f"  {d['name'][:34]:<35s} {d['rank_ic']:>+8.4f} {d['ic_ir']:>+8.4f} {d['turnover']:>7.4f} {d['metric_path']:<8s}")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="hs300")
    parser.add_argument("--pool2", default=None)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--mode", choices=["eval", "multihorizon", "all"], default="eval")
    parser.add_argument("--multi", action="store_true", help="Also run multi-horizon")
    args = parser.parse_args()

    if args.mode in ("eval", "all"):
        run_pool(args.pool, args.horizon, args.workers)
        if args.pool2:
            run_pool(args.pool2, args.horizon, args.workers)

    if args.mode in ("multihorizon", "all") or args.multi:
        formulas = [e[1] for e in EXPRESSIONS]
        names = [e[0] for e in EXPRESSIONS]
        run_multi_horizon(args.pool, formulas, names, [10, 20], args.workers)


if __name__ == "__main__":
    main()
