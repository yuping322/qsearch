#!/usr/bin/env python3
"""Cross-pool validation of top v9 A+ factors — test on hs300 and csi2000.

Design:
- Top 35 factors from v9 mining round (min|IC|>=0.10 on both csi500 AND csi1000)
- Validates cross-pool robustness on hs300 (large cap) and csi2000 (micro cap)
- 54 factors total qualify, but we test the top 35 to limit runtime
"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ['QUANTGPT_EVAL_CACHE'] = '0'
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'output', 'theme_eval')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Top 35 V9 factors — ranked by min|IC| across csi500 AND csi1000
EXPRESSIONS = [
    ("argmin_vol_20_gdhs",
     "rank(zscore(ts_argmin(volume, 20)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("cov_vol_adv20_10_gdhs",
     "rank(zscore(negate(ts_cov(volume, adv20, 10))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("corr_rv_3_gdhs",
     "rank(zscore(negate(ts_corr(returns, volume, 3))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("cov_vr_5_lhb_gdhs",
     "rank(zscore(negate(ts_cov(volume, returns, 5))) + zscore(lhb_stat_appear_times) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("cov_vol_turn_10_gdhs",
     "rank(zscore(negate(ts_cov(volume, turnover_rate_f, 10))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("cov_vol_amt_10_gdhs",
     "rank(zscore(negate(ts_cov(volume, amount, 10))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("cov_vr_15_gdhs",
     "rank(zscore(negate(ts_cov(volume, returns, 15))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("cov_vol_turn_5_gdhs",
     "rank(zscore(negate(ts_cov(volume, turnover_rate_f, 5))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("cov_vr_3_gdhs",
     "rank(zscore(negate(ts_cov(volume, returns, 3))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("cov_gdhs_cnt_ret_5_gdhs",
     "rank(zscore(negate(ts_cov(gdhs_count_current, returns, 5))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("tri_cov_vr_gdhs_cnt_fund",
     "rank(zscore(negate(ts_cov(volume, returns, 5))) + zscore(negate(ts_delta(gdhs_count_current, 5))) + zscore(ts_delta(yjbb_roe, 5)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("cov_vol_amt_20_gdhs",
     "rank(zscore(negate(ts_cov(volume, amount, 20))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("cov_vol_amt_5_gdhs",
     "rank(zscore(negate(ts_cov(volume, amount, 5))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("tri_cov_vr_gdhs_cnt_rzye",
     "rank(zscore(negate(ts_cov(volume, returns, 5))) + zscore(negate(ts_delta(gdhs_count_current, 5))) + zscore(negate(ts_av_diff(rzye, 5))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("corr_rv_8_gdhs",
     "rank(zscore(negate(ts_corr(returns, volume, 8))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("cov_vr_25_gdhs",
     "rank(zscore(negate(ts_cov(volume, returns, 25))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("sqrt_vol_gdhs",
     "rank(zscore(negate(sqrt(volume))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("corr_rv_5_rzye_gdhs",
     "rank(zscore(negate(ts_corr(returns, volume, 5))) + zscore(negate(rzye)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("cov_vr_5_rzye_gdhs",
     "rank(zscore(negate(ts_cov(volume, returns, 5))) + zscore(negate(rzye)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("cov_gdhs_cnt_vol_10_gdhs",
     "rank(zscore(negate(ts_cov(gdhs_count_current, volume, 10))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("corr_rv_25_gdhs",
     "rank(zscore(negate(ts_corr(returns, volume, 25))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("cov_gdhs_cnt_vol_5_gdhs",
     "rank(zscore(negate(ts_cov(gdhs_count_current, volume, 5))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("cov_vr_30_gdhs",
     "rank(zscore(negate(ts_cov(volume, returns, 30))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("cov_vr_8_gdhs",
     "rank(zscore(negate(ts_cov(volume, returns, 8))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("log_amt_gdhs",
     "rank(zscore(negate(log(amount))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("cov_vr_10_rzye_gdhs",
     "rank(zscore(negate(ts_cov(volume, returns, 10))) + zscore(negate(rzye)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("corr_rv_15_gdhs",
     "rank(zscore(negate(ts_corr(returns, volume, 15))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("ind_cov_vr_5_gdhs",
     "rank(zscore(industry_zscore(negate(ts_cov(volume, returns, 5)))) + zscore(negate(gdhs_change_pct)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("tri_cov_vr_esg_rzye",
     "rank(zscore(negate(ts_cov(volume, returns, 5))) + zscore(esg_hz_score) + zscore(negate(ts_av_diff(rzye, 5))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("corr_rv_20_gdhs",
     "rank(zscore(negate(ts_corr(returns, volume, 20))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("cov_vol_adv20_5_gdhs",
     "rank(zscore(negate(ts_cov(volume, adv20, 5))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("argmax_vol_20_rzye_gdhs",
     "rank(zscore(negate(ts_argmax(volume, 20))) + zscore(negate(rzye)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("ind_cov_vr_10_gdhs",
     "rank(zscore(industry_zscore(negate(ts_cov(volume, returns, 10)))) + zscore(negate(gdhs_change_pct)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("sqrt_vol_turn_gdhs",
     "rank(zscore(negate(sqrt(div(volume, turnover_rate_f)))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("argmax_vol_20_netmf_gdhs",
     "rank(zscore(negate(ts_argmax(volume, 20))) + zscore(net_mf_vol) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
]


def run_pool(pool, horizon=5):
    print(f"\n{'='*70}")
    print(f"  Cross-pool v9: Validating {len(EXPRESSIONS)} factors on {pool} h={horizon}")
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

    out_path = os.path.join(OUTPUT_DIR, f"v9_crosspool_{pool}_h{horizon}.json")
    with open(out_path, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "pool": pool,
            "horizon": horizon,
            "n_factors": len(output_results),
            "results": output_results
        }, f, indent=2, ensure_ascii=False)

    output_results.sort(key=lambda r: -abs(r['rank_ic']))
    print(f"\n  {'Factor':<35s} {'IC':<8s} {'IC_IR':<8s} {'Sharpe':<8s} {'TO':<8s} {'Path':<8s}")
    print(f"  {'─'*75}")
    for d in output_results:
        print(f"  {d['name'][:34]:<35s} {d['rank_ic']:>+7.4f} {d['ic_ir']:>+7.4f} {d['sharpe']:>+7.4f} {d['turnover']:>7.4f} {d['metric_path']:<8s}")

    full_pass = sum(1 for d in output_results if d['metric_path'] in ('full','ic_approx') and abs(d['rank_ic']) >= 0.02)
    strong = sum(1 for d in output_results if d['metric_path'] in ('full','ic_approx') and abs(d['rank_ic']) >= 0.10)
    print(f"  Full/ic_approx pass (|IC|>=0.02): {full_pass}/{len(output_results)}")
    print(f"  Strong (|IC|>=0.10): {strong}/{len(output_results)}")
    print(f"  Saved: {out_path}")
    return output_results


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pools", nargs="+", default=["hs300", "csi2000"])
    parser.add_argument("--horizon", type=int, default=5)
    args = parser.parse_args()

    all_results = {}
    for pool in args.pools:
        all_results[pool] = run_pool(pool, args.horizon)

    # Cross-pool comparison with v9 csi500/csi1000 references
    print(f"\n{'='*100}")
    print(f"  V9 Cross-Pool Comparison (|IC|>=0.05 on >=1 pool)")
    print(f"{'='*100}")
    print(f"\n  {'Rank':<5s} {'Robust':<7s} {'Factor':<33s} {'csi500':<9s} {'csi1000':<9s} {'hs300':<9s} {'csi2000':<9s}")
    print(f"  {'─'*85}")

    with open(os.path.join(OUTPUT_DIR, 'aplus_mining_v9_csi500_h5.json')) as f:
        ref500 = {r['name']: r for r in json.load(f)['results']}
    with open(os.path.join(OUTPUT_DIR, 'aplus_mining_v9_csi1000_h5.json')) as f:
        ref1000 = {r['name']: r for r in json.load(f)['results']}

    ranked = []
    for name, _ in EXPRESSIONS:
        ic500 = ref500.get(name, {}).get('rank_ic', 0)
        ic1000 = ref1000.get(name, {}).get('rank_ic', 0)
        ic300 = next((r['rank_ic'] for r in all_results.get('hs300',[]) if r['name']==name), 0)
        ic2000 = next((r['rank_ic'] for r in all_results.get('csi2000',[]) if r['name']==name), 0)
        max_ic = max(abs(ic500), abs(ic1000), abs(ic300), abs(ic2000))
        n_pools_ok = sum(1 for ic in [ic500, ic1000, ic300, ic2000] if abs(ic) >= 0.05)
        n_pools_strong = sum(1 for ic in [ic500, ic1000, ic300, ic2000] if abs(ic) >= 0.10)
        if n_pools_ok >= 4:
            robust = "★★★★"  # all 4
        elif n_pools_ok >= 3:
            robust = "★★★"    # 3/4
        elif n_pools_ok >= 2:
            robust = "★★"      # 2/4
        elif n_pools_ok >= 1:
            robust = "★"       # 1/4
        else:
            robust = "✗"
        ranked.append((n_pools_strong, n_pools_ok, name, ic500, ic1000, ic300, ic2000, robust))

    ranked.sort(key=lambda x: (-x[0], -x[1]))
    for i, (n_strong, n_ok, name, ic500, ic1000, ic300, ic2000, robust) in enumerate(ranked):
        print(f"  {i+1:<4d} {robust:<7s} {name[:32]:<33s} {ic500:>+8.4f} {ic1000:>+8.4f} {ic300:>+8.4f} {ic2000:>+8.4f}")

    n_all4 = sum(1 for r in ranked if r[7] == "★★★★")
    n_3plus = sum(1 for r in ranked if "★★★" in r[7])
    n_2plus = sum(1 for r in ranked if "★★" in r[7])
    n_strong_pool = sum(1 for r in ranked if r[0] >= 3)  # strong (|IC|>=0.10) on 3/4 pools
    n_universal = sum(1 for r in ranked if r[0] >= 4)     # strong on ALL 4 pools
    print(f"\n  Summary:")
    print(f"    |IC|>=0.05 on all 4 pools: {n_all4}/{len(ranked)}")
    print(f"    |IC|>=0.05 on 3+/4 pools: {n_3plus}/{len(ranked)}")
    print(f"    |IC|>=0.05 on 2+/4 pools: {n_2plus}/{len(ranked)}")
    print(f"    |IC|>=0.10 on 3+/4 pools: {n_strong_pool}/{len(ranked)}")
    print(f"    |IC|>=0.10 on all 4 pools: {n_universal}/{len(ranked)}")


if __name__ == "__main__":
    main()
