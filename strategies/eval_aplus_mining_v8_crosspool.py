#!/usr/bin/env python3
"""Cross-pool validation of top v8 A+ factors — test on hs300 and csi2000.

Design:
- Top ~31 factors from v8 mining round
- Validates cross-pool robustness on hs300 (large cap) and csi2000 (micro cap)
"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ['QUANTGPT_EVAL_CACHE'] = '0'
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'output', 'theme_eval')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Top v8 factors — ordered by v8 IC on csi500/1000
EXPRESSIONS = [
    # ===== V8 FAMILY 1: cov_vr — Volume-Return Covariance =====
    ("cov_vr_5_vwap_gdhs",
     "rank(zscore(negate(ts_cov(volume, returns, 5))) + zscore(div(vwap, close)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("cov_vr_10_vwap_gdhs",
     "rank(zscore(negate(ts_cov(volume, returns, 10))) + zscore(div(vwap, close)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("cov_vr_5_gdhs",
     "rank(zscore(negate(ts_cov(volume, returns, 5))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("cov_vr_10_gdhs",
     "rank(zscore(negate(ts_cov(volume, returns, 10))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("cov_vr_20_gdhs",
     "rank(zscore(negate(ts_cov(volume, returns, 20))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("cov_vr_5_esg_gdhs",
     "rank(zscore(negate(ts_cov(volume, returns, 5))) + zscore(esg_hz_score) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # ===== V8 FAMILY 2: corr_rv — Return-Volume Correlation =====
    ("corr_rv_5_gdhs",
     "rank(zscore(negate(ts_corr(returns, volume, 5))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("corr_rv_10_gdhs",
     "rank(zscore(negate(ts_corr(returns, volume, 10))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("corr_rv_5_vwap_gdhs",
     "rank(zscore(negate(ts_corr(returns, volume, 5))) + zscore(div(vwap, close)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("corr_rv_5_esg_gdhs",
     "rank(zscore(negate(ts_corr(returns, volume, 5))) + zscore(esg_hz_score) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # ===== V8 FAMILY 3: gdhs_cnt — Shareholder Count Dynamics =====
    ("gdhs_cnt_delta_5",
     "rank(zscore(negate(ts_delta(gdhs_count_current, 5))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("gdhs_cnt_delta_10",
     "rank(zscore(negate(ts_delta(gdhs_count_current, 10))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("gdhs_cnt_delta_5_vwap",
     "rank(zscore(negate(ts_delta(gdhs_count_current, 5))) + zscore(div(vwap, close)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # ===== V8 FAMILY 4: log/sqrt transforms =====
    ("log_vol_gdhs",
     "rank(zscore(negate(log(volume))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("log_turn_gdhs",
     "rank(zscore(negate(log(turnover_rate_f))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("sqrt_amt_gdhs",
     "rank(zscore(negate(sqrt(amount))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # ===== V8 FAMILY 5: lhb + net_mf =====
    ("lhb_appear_netmf_gdhs",
     "rank(zscore(lhb_stat_appear_times) + zscore(net_mf_vol) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # ===== V8 FAMILY 6: grp_rank =====
    ("grp_vwap_close_gdhs",
     "rank(zscore(negate(group_rank(div(vwap, close), industry))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("grp_netmf_gdhs",
     "rank(zscore(negate(group_rank(net_mf_vol, industry))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # ===== V8 FAMILY 7: esg_quality =====
    ("esg_roe_gdhs",
     "rank(zscore(esg_hz_score) + zscore(yjbb_roe) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("esg_profit_gdhs",
     "rank(zscore(esg_hz_score) + zscore(yjbb_profit_yoy) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # ===== V8 FAMILY 8: vol_vwap_cov =====
    ("vol_vwap_cov_5_gdhs",
     "rank(zscore(negate(ts_cov(volume, div(vwap, close), 5))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("vol_vwap_cov_10_gdhs",
     "rank(zscore(negate(ts_cov(volume, div(vwap, close), 10))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # ===== V8 FAMILY 9: cov_vr + forecast =====
    ("cov_vr_5_fc_gdhs",
     "rank(zscore(negate(ts_cov(volume, returns, 5))) + zscore(forecast_positive_ratio) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("cov_vr_10_fc_gdhs",
     "rank(zscore(negate(ts_cov(volume, returns, 10))) + zscore(forecast_positive_ratio) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # ===== V8 FAMILY 10: ind_mf =====
    ("ind_netmf_rzye_gdhs",
     "rank(zscore(industry_zscore(net_mf_vol)) + zscore(negate(rzye)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # ===== V8 FAMILY 13: meta_ensemble =====
    ("ensemble_vr5_corr5_gdhs",
     "rank(zscore(negate(ts_cov(volume, returns, 5))) + zscore(negate(ts_corr(returns, volume, 5))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("ensemble_vr5_cnt5_gdhs",
     "rank(zscore(negate(ts_cov(volume, returns, 5))) + zscore(negate(ts_delta(gdhs_count_current, 5))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("ensemble_vr5_logvol_gdhs",
     "rank(zscore(negate(ts_cov(volume, returns, 5))) + zscore(negate(log(volume))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
]


def run_pool(pool, horizon=5):
    print(f"\n{'='*70}")
    print(f"  Cross-pool v8: Validating {len(EXPRESSIONS)} factors on {pool} h={horizon}")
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

    out_path = os.path.join(OUTPUT_DIR, f"v8_crosspool_{pool}_h{horizon}.json")
    with open(out_path, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "pool": pool,
            "horizon": horizon,
            "n_factors": len(output_results),
            "results": output_results
        }, f, indent=2, ensure_ascii=False)

    output_results.sort(key=lambda r: -abs(r['rank_ic']))
    print(f"\n  {'Factor':<32s} {'IC':<8s} {'IC_IR':<8s} {'Sharpe':<8s} {'TO':<8s} {'Path':<8s}")
    print(f"  {'─'*70}")
    for d in output_results:
        print(f"  {d['name'][:31]:<32s} {d['rank_ic']:>+7.4f} {d['ic_ir']:>+7.4f} {d['sharpe']:>+7.4f} {d['turnover']:>7.4f} {d['metric_path']:<8s}")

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

    # Cross-pool comparison with v8 csi500/csi1000 references
    print(f"\n{'='*90}")
    print(f"  V8 Cross-Pool Comparison (|IC|>=0.10 on >=1 pool)")
    print(f"{'='*90}")
    print(f"\n  {'Factor':<30s} {'csi500':<8s} {'csi1000':<8s} {'hs300':<8s} {'csi2000':<8s}")
    print(f"  {'─'*70}")

    with open('output/theme_eval/aplus_mining_v8_csi500_h5.json') as f:
        ref500 = {r['name']: r for r in json.load(f)['results']}
    with open('output/theme_eval/aplus_mining_v8_csi1000_h5.json') as f:
        ref1000 = {r['name']: r for r in json.load(f)['results']}

    ranked = []
    for name, _ in EXPRESSIONS:
        ic500 = ref500.get(name, {}).get('rank_ic', 0)
        ic1000 = ref1000.get(name, {}).get('rank_ic', 0)
        ic300 = next((r['rank_ic'] for r in all_results.get('hs300',[]) if r['name']==name), 0)
        ic2000 = next((r['rank_ic'] for r in all_results.get('csi2000',[]) if r['name']==name), 0)
        max_ic = max(abs(ic500), abs(ic1000), abs(ic300), abs(ic2000))
        if max_ic >= 0.10:
            n_ok = sum(1 for ic in [ic500, ic1000, ic300, ic2000] if abs(ic) >= 0.05)
            robust = "✓" if n_ok >= 3 else "~" if n_ok >= 2 else "✗"
            ranked.append((max_ic, name, ic500, ic1000, ic300, ic2000, robust))

    ranked.sort(key=lambda x: -x[0])
    for _, name, ic500, ic1000, ic300, ic2000, robust in ranked:
        print(f"  {robust} {name:<28s} {ic500:>+7.4f} {ic1000:>+7.4f} {ic300:>+7.4f} {ic2000:>+7.4f}")

    cross_robust = sum(1 for r in ranked if r[6] == "✓")
    print(f"\n  Cross-pool robust (|IC|>=0.05 on 3/4 pools): {cross_robust}/{len(ranked)}")
    print(f"  Cross-pool viable (|IC|>=0.05 on 2/4 pools): {sum(1 for r in ranked if r[6]!='✗')}/{len(ranked)}")


if __name__ == "__main__":
    main()
