#!/usr/bin/env python3
"""A+ Factor Mining v13 — New combination patterns: multiplicative, weighted, ratio

Break through hs300 IC=0.14 ceiling by trying:
  1. Multiplicative combination (mul) — stricter AND condition
  2. Weighted zscore — overweight strongest signal
  3. Ratio-based — zscore(div(A, B))
  4. No-smallcap variants — remove trade_count/market_cap
  5. Four+ signal components — combine more proven signals
  6. Cross-family multiplication — ESG x HSGT, ESG x forecast
"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Helper: standard gdhs+smallcap suffix
SC = "zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap))"
SC_ONLY = "zscore(negate(gdhs_change_pct))"
NO_SC = ""

EXPRESSIONS = [
    # === Pattern 1: Multiplicative (mul) instead of additive ===
    # mul(rank(A), rank(B)) requires A AND B to both be high — stricter
    ("mul_esg_repurchase", f"rank(mul(rank(esg_hz_score), rank(repurchase_amount)) + {SC})"),
    ("mul_msci_env_repurchase", f"rank(mul(rank(esg_msci_environment), rank(repurchase_amount)) + {SC})"),
    ("mul_msci_gov_repurchase", f"rank(mul(rank(esg_msci_governance), rank(repurchase_amount)) + {SC})"),
    ("mul_hsgt_esg", f"rank(mul(rank(hsgt_hold_pct), rank(esg_hz_score)) + {SC})"),
    ("mul_esg_msci", f"rank(mul(rank(esg_hz_score), rank(esg_msci_score)) + {SC})"),
    ("mul_env_gov", f"rank(mul(rank(esg_msci_environment), rank(esg_msci_governance)) + {SC})"),
    ("mul_esg_cfps", f"rank(mul(rank(esg_hz_score), rank(yjbb_cfps)) + {SC})"),
    ("mul_msci_cfps", f"rank(mul(rank(esg_msci_governance), rank(yjbb_cfps)) + {SC})"),
    ("mul_repurchase_cfps", f"rank(mul(rank(repurchase_amount), rank(yjbb_cfps)) + {SC})"),

    # === Pattern 2: Weighted zscore (double-weight the strongest signal) ===
    ("w2_esg_repurchase", f"rank(2*zscore(esg_hz_score) + zscore(repurchase_amount) + {SC})"),
    ("w2_msci_env_cfps", f"rank(2*zscore(esg_msci_environment) + zscore(yjbb_cfps) + {SC})"),
    ("w2_cfps_esg", f"rank(2*zscore(yjbb_cfps) + zscore(esg_hz_score) + {SC})"),
    ("w2_repurchase_esg", f"rank(2*zscore(repurchase_amount) + zscore(esg_hz_score) + {SC})"),
    ("w2_hsgt_esg", f"rank(2*zscore(hsgt_hold_pct) + zscore(esg_hz_score) + {SC})"),

    # === Pattern 3: Ratio-based (zscore of ratio) ===
    ("ratio_esg_repurchase", f"rank(zscore(div(esg_hz_score, negate(repurchase_amount))) + {SC})"),
    ("ratio_env_cfps", f"rank(zscore(div(esg_msci_environment, negate(yjbb_cfps))) + {SC})"),
    ("ratio_gov_cfps", f"rank(zscore(div(esg_msci_governance, negate(yjbb_cfps))) + {SC})"),
    ("ratio_hsgt_close", f"rank(zscore(div(hsgt_hold_pct, close)) + {SC})"),
    ("ratio_roe_volume", f"rank(zscore(div(yjbb_roe, sqrt(volume))) + {SC})"),

    # === Pattern 4: No-smallcap variants ===
    # Without trade_count and market_cap — pure signal
    ("esg_repurchase_nosc", f"rank(zscore(esg_hz_score) + zscore(repurchase_amount) + {SC_ONLY})"),
    ("msci_env_cfps_nosc", f"rank(zscore(esg_msci_environment) + zscore(yjbb_cfps) + {SC_ONLY})"),
    ("msci_gov_cfps_nosc", f"rank(zscore(esg_msci_governance) + zscore(yjbb_cfps) + {SC_ONLY})"),
    ("hsgt_esg_nosc", f"rank(zscore(hsgt_hold_pct) + zscore(esg_hz_score) + {SC_ONLY})"),
    ("esg_msci_nosc", f"rank(zscore(esg_hz_score) + zscore(esg_msci_score) + {SC_ONLY})"),
    ("repurchase_esg_nosc", f"rank(zscore(repurchase_amount) + zscore(esg_hz_score) + {SC_ONLY})"),

    # === Pattern 5: Four+ signal components ===
    # Combine 3-4 proven signals plus gdhs+smallcap
    ("q4_esg_repurchase_env", f"rank(zscore(esg_hz_score) + zscore(repurchase_amount) + zscore(esg_msci_environment) + {SC})"),
    ("q4_cfps_esg_repurchase", f"rank(zscore(yjbb_cfps) + zscore(esg_hz_score) + zscore(repurchase_amount) + {SC})"),
    ("q4_hsgt_esg_cfps", f"rank(zscore(hsgt_hold_pct) + zscore(esg_hz_score) + zscore(yjbb_cfps) + {SC})"),
    ("q4_msci_env_cfps_gov", f"rank(zscore(esg_msci_environment) + zscore(yjbb_cfps) + zscore(esg_msci_governance) + {SC})"),

    # === Pattern 6: Cross-family multiplication ===
    # Multiply ESG x fundamental, ESG x HSGT
    ("mul_esg_roe", f"rank(mul(rank(esg_hz_score), rank(yjbb_roe)) + {SC})"),
    ("mul_env_roe", f"rank(mul(rank(esg_msci_environment), rank(yjbb_roe)) + {SC})"),
    ("mul_gov_roe", f"rank(mul(rank(esg_msci_governance), rank(yjbb_roe)) + {SC})"),
    ("mul_hsgt_esg_msci", f"rank(mul(rank(hsgt_hold_pct), mul(rank(esg_hz_score), rank(esg_msci_governance))) + {SC})"),

    # === Benchmark references ===
    # V12's top hs300 factors for comparison
    ("ref_repurchase_esg", f"rank(zscore(repurchase_amount) + zscore(esg_hz_score) + {SC})"),
    ("ref_msci_env_cfps", f"rank(zscore(esg_msci_environment) + zscore(yjbb_cfps) + {SC})"),
    ("ref_hsgt_esg", f"rank(zscore(hsgt_hold_pct) + zscore(esg_hz_score) + {SC})"),
    ("ref_esg_msci", f"rank(zscore(esg_hz_score) + zscore(esg_msci_score) + {SC})"),
]


def run_pool(pool="hs300", horizon=5, workers=4):
    print(f"\n{'='*70}")
    print(f"  V13: {len(EXPRESSIONS)} new patterns on {pool} h={horizon}")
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

    out_path = os.path.join(OUTPUT_DIR, f"aplus_mining_v13_{pool}_h{horizon}.json")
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


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="hs300")
    parser.add_argument("--pool2", default=None)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run_pool(args.pool, args.horizon, args.workers)
    if args.pool2:
        run_pool(args.pool2, args.horizon, args.workers)


if __name__ == "__main__":
    main()
