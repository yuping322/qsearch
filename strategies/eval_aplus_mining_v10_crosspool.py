#!/usr/bin/env python3
"""V10 Cross-Pool Validation — Test top V10 factors on hs300 and csi1000

Design:
- 25 factors from V10 csi500 batch with |IC|>=0.08 AND full path
- Cross-pool validation: hs300 (largest challenge) + csi1000 + csi2000
- Primary question: Do MSCI ESG + fundamental factors break the hs300 barrier?
"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ['QUANTGPT_EVAL_CACHE'] = '0'
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'output', 'theme_eval')
os.makedirs(OUTPUT_DIR, exist_ok=True)

def H(sig_a, sig_b, extra=None):
    if extra:
        return f"rank(zscore({sig_a}) + zscore({sig_b}) + zscore({extra}) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"
    return f"rank(zscore({sig_a}) + zscore({sig_b}) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"

def triple(sig_a, sig_b, sig_c):
    return f"rank(zscore({sig_a}) + zscore({sig_b}) + zscore({sig_c}) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"

EXPRESSIONS = [
    # Top V10 factors (by |IC| from csi500 batch, all full path)
    # Family 1: HSGT + MSCI ESG (strongest single factor)
    ("hsgt_msci_gdhs", H("hsgt_daily_add_amount", "esg_msci_governance")),
    
    # Family 2: MSCI ESG + Fundamental (8 Tier 1 factors)
    ("msci_score_profit_gdhs", H("esg_msci_score", "yjbb_profit_yoy")),
    ("msci_governance_rev_gdhs", H("esg_msci_governance", "yjbb_revenue_yoy")),
    ("msci_roe_gdhs", H("esg_msci_governance", "yjbb_roe")),
    ("msci_cfps_gdhs", H("esg_msci_governance", "yjbb_cfps")),
    ("msci_roeps_gdhs", triple("esg_msci_governance", "yjbb_roe", "yjbb_eps")),
    ("msci_all_profit_gdhs",
     "rank(zscore(esg_msci_governance) + zscore(esg_msci_environment) + zscore(esg_msci_social) + "
     "zscore(yjbb_roe) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("msci_env_roe_gdhs", H("esg_msci_environment", "yjbb_roe")),
    ("msci_social_roe_gdhs", H("esg_msci_social", "yjbb_roe")),
    
    # Family 3: ESG Dual-Source (Chinese + MSCI)
    ("esg_msci_gov_gdhs", H("esg_hz_score", "esg_msci_governance")),
    ("esg_msci_roe_gdhs", triple("esg_hz_score", "esg_msci_governance", "yjbb_roe")),
    ("esg_msci_gdhs", H("esg_hz_score", "esg_msci_score")),
    
    # Family 4: Forecast Rating Spread
    ("fc_spread_gdhs", H("forecast_positive_ratio", "negate(forecast_rating_neutral)")),
    ("neural_forecast_gdhs", H("forecast_positive_ratio", "negate(forecast_rating_neutral)")),
    
    # Family 5: HSGT Composites
    ("hsgt_delta_hold_5_gdhs", H("ts_delta(hsgt_hold_pct, 5)", "negate(gdhs_change_pct)")),
    ("hsgt_add_gdhs", H("hsgt_daily_add_amount", "negate(gdhs_change_pct)")),
    ("hsgt_add_roe_gdhs", H("hsgt_daily_add_amount", "yjbb_roe")),
    ("hsgt_shares_gdhs", H("hsgt_daily_add_shares", "negate(gdhs_change_pct)")),
    ("hsgt_val_gdhs", H("hsgt_daily_value_change", "negate(gdhs_change_pct)")),
    
    # Family 6: HSGT + ESG Composites
    ("hsgt_esg_gdhs", H("hsgt_hold_pct", "esg_hz_score")),
    ("hsgt_val_vwap_gdhs", H("hsgt_daily_value_change", "div(vwap, close)")),
    
    # Family 7: Cross-domain ensemble
    ("triple_ensemble_gdhs",
     "rank(zscore(hsgt_daily_add_amount) + zscore(esg_msci_governance) + zscore(yjbb_roe) + "
     "zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    
    # Family 8: hs300-targeted composites
    ("esg_ensemble_hs300",
     "rank(zscore(esg_hz_score) + zscore(esg_msci_governance) + zscore(yjbb_roe) + zscore(yjbb_cfps) + "
     "zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("hsgt_msci_roe_hs300",
     "rank(zscore(hsgt_daily_add_amount) + zscore(esg_msci_governance) + zscore(yjbb_roe) + zscore(yjbb_cfps) + "
     "zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
]


def run_pool(pool, horizon=5):
    print(f"\n{'='*70}")
    print(f"  V10 Cross-pool: Validating on {pool} h={horizon}")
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
    results = ev.batch_evaluate(formulas, stock_pool=pool, horizon=horizon, max_workers=4)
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

    out_path = os.path.join(OUTPUT_DIR, f"v10_crosspool_{pool}_h{horizon}.json")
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
        print(f"  {d['name'][:34]:<35s} {d['rank_ic']:>+8.4f} {d['ic_ir']:>+8.4f} {d['sharpe']:>+8.4f} {d['turnover']:>7.4f} {d['metric_path']:<8s}")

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
    parser.add_argument("--pools", nargs="+", default=["hs300", "csi1000"])
    parser.add_argument("--horizon", type=int, default=5)
    args = parser.parse_args()

    all_results = {}
    for pool in args.pools:
        all_results[pool] = run_pool(pool, args.horizon)

    # Cross-pool comparison
    csi500_path = os.path.join(OUTPUT_DIR, 'aplus_mining_v10_csi500_h5.json')
    if os.path.exists(csi500_path):
        with open(csi500_path) as f:
            ref500 = {r['name']: r for r in json.load(f)['results']}
        
        print(f"\n{'='*100}")
        print(f"  V10 Cross-Pool Comparison (|IC|>=0.05 on >=1 pool)")
        print(f"{'='*100}")
        print(f"\n  {'Rank':<5s} {'Factor':<33s} {'csi500':<9s} {'hs300':<9s} {'csi1000':<9s} {'Robust':<8s}")
        print(f"  {'─'*75}")
        
        ranked = []
        for name, _ in EXPRESSIONS:
            ic500 = ref500.get(name, {}).get('rank_ic', 0)
            ic300 = next((r['rank_ic'] for r in all_results.get('hs300',[]) if r['name']==name), 0)
            ic1000 = next((r['rank_ic'] for r in all_results.get('csi1000',[]) if r['name']==name), 0)
            n_ok = sum(1 for ic in [ic500, ic300, ic1000] if abs(ic) >= 0.05)
            n_strong = sum(1 for ic in [ic500, ic300, ic1000] if abs(ic) >= 0.10)
            if n_ok >= 3: robust = "★★★"
            elif n_ok >= 2: robust = "★★"
            elif n_ok >= 1: robust = "★"
            else: robust = "✗"
            ranked.append((n_strong, n_ok, name, ic500, ic300, ic1000, robust))
        
        ranked.sort(key=lambda x: (-x[0], -x[1]))
        for i, (n_strong, n_ok, name, ic500, ic300, ic1000, robust) in enumerate(ranked):
            print(f"  {i+1:<4d} {name[:32]:<33s} {ic500:>+8.4f} {ic300:>+8.4f} {ic1000:>+8.4f} {robust:<8s}")
        
        n_all3 = sum(1 for r in ranked if r[1] >= 3)
        n_2plus = sum(1 for r in ranked if r[1] >= 2)
        n_hs300pass = sum(1 for r in ranked if abs(r[4]) >= 0.10)  # hs300 |IC|>=0.10
        print(f"\n  Summary:")
        print(f"    |IC|>=0.05 on all 3 pools: {n_all3}/{len(ranked)}")
        print(f"    |IC|>=0.05 on 2+/3 pools: {n_2plus}/{len(ranked)}")
        print(f"    hs300 |IC|>=0.10: {n_hs300pass}/{len(ranked)}  ← BREAKTHROUGH METRIC")


if __name__ == "__main__":
    main()
