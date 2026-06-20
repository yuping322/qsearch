#!/usr/bin/env python3
"""Compare Zhihu factors with existing factors and iterate on hybrid composites.

Strategy:
  1. Extract the best existing building blocks (LHB, GDHS, forecast, etc.)
  2. Extract the best Zhihu building blocks (low TO, low vol, narrow range)
  3. Build hybrid composites: existing + zhihu signals
  4. Build pure market-data composites (no special data)
  5. Evaluate all on the SAME pools (csi500, csi1000, csi2000)
  6. Compare and update factor master
"""
import sys, os, json, time, warnings, re
from datetime import datetime

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "zhihu_mutate")
EXISTING_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
MASTER_PATH = os.path.join(EXISTING_DIR, "factor_master_report.json")
os.makedirs(OUTPUT_DIR, exist_ok=True)
def load_results(path):
    if not os.path.exists(path): return []
    with open(path) as f:
        data = json.load(f)
    return data.get("results", data)
def build_hybrid_composites():
    composites = []
    existing_blocks = [
        "negate(gdhs_change_pct)",
        "negate(trade_count)",
        "negate(market_cap)",
        "negate(log(turnover_rate_f))",
        "negate(ts_argmax(turnover_rate_f, 10))",
        "esg_hz_score",
        "forecast_positive_ratio",
        "negate(ts_cov(returns, turnover_rate_f, 5))",
    ]
    zhihu_blocks = [
        "negate(ts_mean(turnover_rate_f, 5))",
        "negate(ts_mean(turnover_rate_f, 10))",
        "negate(ts_std(returns, 8))",
        "negate(ts_std(returns, 10))",
        "negate(ts_mean(high - low, 5) / ts_mean(close, 5))",
        "negate(ts_mean(high - low, 10) / ts_mean(close, 10))",
        "negate(ts_min(returns, 8))",
    ]
    existing_baselines = [
        ("existing_lhb_gdhs_count", "rank(zscore(lhb_stat_appear_times) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)))"),
        ("existing_lhb_esg_gdhs", "rank(zscore(lhb_stat_appear_times) + zscore(esg_hz_score) + zscore(negate(gdhs_change_pct)))"),
        ("existing_turnover_log_gdhs", "rank(zscore(negate(log(turnover_rate_f))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)))"),
        ("existing_turnover_group", "rank(zscore(negate(group_zscore(turnover_rate_f, industry))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)))"),
    ]
    # Hybrid: existing blocks + Zhihu blocks
    for nb in ["negate(ts_mean(turnover_rate_f, 5))", "negate(ts_mean(turnover_rate_f, 10))"]:
        for vb in ["negate(ts_std(returns, 8))", "negate(ts_std(returns, 10))"]:
            for fb in ["negate(gdhs_change_pct)", "esg_hz_score", "forecast_positive_ratio"]:
                composites.append(("hybrid_zhihu_existing", f"rank(zscore({nb}) + zscore({vb}) + zscore({fb}))"))
    # Pure market-data (4 signals)
    for tw in [5, 10]:
        for vw in [5, 8]:
            for nw in [5, 10]:
                composites.append(("pure_market_4sig", f"rank(zscore(negate(ts_mean(turnover_rate_f,{tw}))) + zscore(negate(ts_std(returns,{vw}))) + zscore(negate(ts_mean(high-low,{nw})/ts_mean(close,{nw}))) + zscore(negate(ts_min(returns,8))))"))
    # Lightweight market-data (3 signals)
    for tw in [5, 10]:
        for vw in [5, 8]:
            composites.append(("lightweight_market", f"rank(zscore(negate(ts_mean(turnover_rate_f,{tw}))) + zscore(negate(ts_std(returns,{vw}))) + zscore(negate(ts_mean(high-low,{tw})/ts_mean(close,{tw}))))"))
    # Dual signal
    composites.append(("zhihu_dual_best", "rank(zscore(negate(ts_mean(turnover_rate_f,5))) + zscore(negate(ts_std(returns,8))))"))
    # Industry neutral
    for tw in [5, 10]:
        composites.append(("ind_neutral_zhihu", f"indneutralize(rank(zscore(negate(ts_mean(turnover_rate_f,{tw}))) + zscore(negate(ts_std(returns,8)))), industry)"))
    print(f"  Built {len(composites)} hybrid composites + {len(existing_baselines)} baselines")
    return composites + existing_baselines
def evaluate_all(formulas, pools, workers=8):
    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider
    dp = DataProvider()
    all_results = {}
    for pool in pools:
        ev = Evaluator(data_provider=dp, universe=pool,
                       start_date="2024-01-01", end_date="2025-06-01",
                       horizon=5, use_mock_fallback=True)
        t0 = time.time()
        res = ev.batch_evaluate(formulas, stock_pool=pool, horizon=5, max_workers=workers)
        elapsed = time.time() - t0
        print(f"  {pool}: {len(res)} formulas in {elapsed:.1f}s")
        pool_res = []
        for i, r in enumerate(res):
            m = r.metrics if hasattr(r, "metrics") else {}
            pool_res.append({
                "expression": formulas[i],
                "rank_ic": m.get("rank_ic", 0) or 0,
                "ic_ir": m.get("ic_ir", 0) or 0,
                "turnover": m.get("turnover", 1.0) or 1.0,
                "metric_path": m.get("metric_path", "mock"),
            })
        all_results[pool] = pool_res
    return all_results
def analyze_results(results):
    all_exprs = {}
    for pool, pool_res in results.items():
        for r in pool_res:
            e = r["expression"]
            if e not in all_exprs:
                all_exprs[e] = {}
            all_exprs[e][pool] = r
    ranked = []
    for expr, perf in all_exprs.items():
        ics = [p["rank_ic"] for p in perf.values() if p["metric_path"] == "full"]
        tos = [p["turnover"] for p in perf.values() if p["metric_path"] == "full"]
        if len(ics) == len(results):
            avg_ic = sum(abs(ic) for ic in ics) / len(ics)
            avg_to = sum(tos) / len(tos)
            ranked.append((avg_ic, avg_to, expr, perf, ics))
    ranked.sort(key=lambda x: -x[0])
    print(f"\n  === BEST CROSS-POOL COMPOSITES === ")
    for avg_ic, avg_to, expr, perf, ics in ranked[:25]:
        ic_str = " | ".join(f"{p}={perf[p]['rank_ic']:+.4f}" for p in results)
        to_str = " | ".join(f"{p}={perf[p]['turnover']:.3f}" for p in results)
        if avg_ic >= 0.05:
            print(f"  ICavg={avg_ic:.4f} TOavg={avg_to:.3f} | {ic_str} | TO:{to_str}")
            print(f"    {expr[:90]}")
    return ranked
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    print("Building composites...")
    composites = build_hybrid_composites()
    names = [n for n, _ in composites]
    exprs = [e for _, e in composites]
    print(f"Evaluating {len(exprs)} expressions on csi500, csi1000, csi2000...")
    results = evaluate_all(exprs, pools=["csi500", "csi1000", "csi2000"], workers=args.workers)
    ranked = analyze_results(results)
    out_path = os.path.join(OUTPUT_DIR, "zhihu_vs_existing_hybrid.json")
    with open(out_path, "w") as f:
        json.dump({"generated_at": datetime.now().isoformat(), "results": results}, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {out_path}")
if __name__ == "__main__":
    main()
