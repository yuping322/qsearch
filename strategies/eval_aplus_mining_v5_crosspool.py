#!/usr/bin/env python3
"""Cross-pool validation of top v5 A+ factors — test on hs300 and csi2000."""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ['QUANTGPT_EVAL_CACHE'] = '0'
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'output', 'theme_eval')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Top ~20 most promising cross-pool factors from v5 results
EXPRESSIONS = [
    # === LHB cross-domain (proven cross-pool) ===
    ("lhb_forecast_mf",
     "rank(zscore(lhb_stat_appear_times) + zscore(forecast_positive_ratio) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_buy_rzye_mf",
     "rank(zscore(lhb_stat_total_buy) + zscore(negate(rzye)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_esg_mf",
     "rank(zscore(lhb_stat_appear_times) + zscore(esg_hz_score) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_1m_rzye_mf",
     "rank(zscore(lhb_stat_1m_pct) + zscore(negate(rzye)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_appear_rzye_mf",
     "rank(zscore(lhb_stat_appear_times) + zscore(negate(rzye)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_hsgt_mf",
     "rank(zscore(lhb_stat_appear_times) + zscore(hsgt_hold_pct) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # === Operator alchemy (proven cross-pool) ===
    ("cov_close_vol_5_gdhs_mf",
     "rank(zscore(negate(ts_cov(close, volume, 5))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("cov_close_vol_10_gdhs_mf",
     "rank(zscore(negate(ts_cov(close, volume, 10))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("cov_close_vol_20_gdhs_mf",
     "rank(zscore(negate(ts_cov(close, volume, 20))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("kurt20_gdhs_mf",
     "rank(zscore(Kurt(returns, 20)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("skew20_gdhs_mf",
     "rank(zscore(negate(Skew(returns, 20))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("argmax_vol_20_gdhs_mf",
     "rank(zscore(negate(ts_argmax(volume, 20))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("argmin_turn_5_gdhs_mf",
     "rank(zscore(ts_argmin(turnover_rate_f, 5)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # === Fundamental (proven cross-pool) ===
    ("profit_cfps_mf",
     "rank(zscore(yjbb_profit_yoy) + zscore(yjbb_cfps) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("revenue_profit_mf",
     "rank(zscore(yjbb_revenue_yoy) + zscore(yjbb_profit_yoy) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # === LHB raw (test sparse field on larger pools) ===
    ("lhb_appear_mf",
     "rank(zscore(lhb_stat_appear_times) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_total_buy_mf",
     "rank(zscore(lhb_stat_total_buy) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_1m_gdhs_mf",
     "rank(zscore(lhb_stat_1m_pct) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_buy_sell_mf",
     "rank(zscore(lhb_stat_total_buy) + zscore(negate(lhb_stat_total_sell)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    ("lhb_6m_mf",
     "rank(zscore(lhb_stat_6m_pct) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # === gdhs_count_new ===
    ("gdhs_count_mf_zscore",
     "rank(zscore(gdhs_count_current) + zscore(negate(trade_count)) + zscore(negate(rzmre)) + zscore(negate(market_cap)))"),
]


def run_pool(pool, horizon=5):
    print(f"\n{'='*70}")
    print(f"  Validating {len(EXPRESSIONS)} factors on {pool} h={horizon}")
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

    out_path = os.path.join(OUTPUT_DIR, f"v5_crosspool_{pool}_h{horizon}.json")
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
    print(f"  Full pass: {full_pass}/{len(output_results)}")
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

    # Cross-pool comparison table for top factors
    print(f"\n{'='*80}")
    print(f"  Cross-Pool Comparison (|IC|>=0.10 on any pool)")
    print(f"{'='*80}")
    print(f"\n  {'Factor':<28s} {'csi500':<10s} {'csi1000':<10s} {'hs300':<10s} {'csi2000':<10s} {'Robust':<6s}")
    print(f"  {'─'*80}")

    # Load csi500 and csi1000 results
    with open('output/theme_eval/aplus_mining_v5_csi500_h5.json') as f:
        ref500 = {r['name']: r for r in json.load(f)['results']}
    with open('output/theme_eval/aplus_mining_v5_csi1000_h5.json') as f:
        ref1000 = {r['name']: r for r in json.load(f)['results']}

    for name in EXPRESSIONS:
        n = name[0]
        ic500 = ref500.get(n, {}).get('rank_ic', 0)
        ic1000 = ref1000.get(n, {}).get('rank_ic', 0)
        ic300 = next((r['rank_ic'] for r in all_results.get('hs300',[]) if r['name']==n), 0)
        ic2000 = next((r['rank_ic'] for r in all_results.get('csi2000',[]) if r['name']==n), 0)
        if max(abs(ic500), abs(ic1000), abs(ic300), abs(ic2000)) >= 0.10:
            robust = "✓" if (abs(ic300)>=0.05 or abs(ic2000)>=0.05) else "✗"
            print(f"  {n:<28s} {ic500:>+7.4f}  {ic1000:>+7.4f}  {ic300:>+7.4f}  {ic2000:>+7.4f}  {robust:<6s}")


if __name__ == "__main__":
    main()
