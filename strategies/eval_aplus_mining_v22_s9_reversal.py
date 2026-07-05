#!/usr/bin/env python3
"""A+ Factor Mining v22 — Phase 2: S9 多维反转因子.

场景: S9 震荡市 (ADX<20时的反转+均值回复策略)
从方案 Phase 2 的 3 个主题提取种子表达式:
  S9-A 资金流反转 (Money Flow Reversal)
  S9-B 成交量反转 (Volume Regime Reversal)
  S9-C 截面相对强弱反转 (Cross-Sectional Reversal)

关键创新: 现有反转全部是价格-based(5个), 这是第一次探索非价格维度反转。
"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

EXPRESSIONS = [
    # ═══════════════════════════════════════════
    # S9-A 资金流反转 (Money Flow Reversal)
    # ═══════════════════════════════════════════
    ("s9a_mf_rev_delta",                  "rank(negate(ts_delta(net_mf_vol, 5)))"),
    ("s9a_mf_rev_price",                  "rank(zscore(negate(ts_mean(net_mf_vol, 5))) + zscore(negate(ts_mean(returns, 5))))"),
    ("s9a_mf_sign_cross",                 "rank(mul(negate(sign(ts_delta(net_mf_vol, 5))), sign(ts_delta(returns, 5))))"),
    ("s9a_mf_ret_mul",                    "rank(mul(negate(ts_delta(net_mf_vol, 5)), ts_delta(returns, 5)))"),
    ("s9a_mf_amount_rev",                 "rank(zscore(negate(ts_mean(net_mf_amount, 5))) + zscore(negate(ts_mean(returns, 5))))"),
    ("s9a_north_rev",                     "rank(mul(negate(ts_delta(north_net_inflow, 5)), ts_delta(close, 5)))"),
    ("s9a_mf_delta_plus_vol",             "rank(zscore(negate(ts_delta(net_mf_vol, 5))) + zscore(ts_std(returns, 5)))"),
    ("s9a_mf_ret_corr_rev",               "rank(negate(ts_corr(net_mf_vol, returns, 5)))"),

    # ═══════════════════════════════════════════
    # S9-B 成交量反转 (Volume Regime Reversal)
    # ═══════════════════════════════════════════
    ("s9b_vol_rev_mul",                   "rank(mul(negate(ts_delta(volume, 5)), ts_delta(close, 5)))"),
    ("s9b_vol_rev_price",                 "rank(zscore(negate(ts_mean(volume, 5))) + zscore(negate(ts_mean(returns, 5))))"),
    ("s9b_vol_sign_cross",                "rank(mul(sign(ts_delta(volume, 5)), negate(sign(ts_delta(close, 5)))))"),
    ("s9b_vol_ratio_rev",                 "rank(zscore(div(volume, ts_mean(volume, 20))) + zscore(negate(ts_mean(returns, 5))))"),
    ("s9b_vol_sharpe_rev",                "rank(mul(negate(ts_delta(volume, 5)), div(ts_delta(close, 5), ts_std(returns, 5))))"),
    ("s9b_amount_rev_mul",                "rank(mul(negate(ts_delta(amount, 5)), ts_delta(close, 5)))"),
    ("s9b_vol_ret_corr_rev",              "rank(negate(ts_corr(volume, returns, 5))) * rank(ts_std(returns, 5))"),

    # ═══════════════════════════════════════════
    # S9-C 截面相对强弱反转 (Cross-Sectional Reversal)
    # ═══════════════════════════════════════════
    ("s9c_cs_close_rev",                  "rank(negate(ts_delta(group_rank(close, industry), 5)))"),
    ("s9c_cs_close_price",                "rank(zscore(negate(ts_delta(group_rank(close, industry), 5))) + zscore(negate(ts_mean(returns, 5))))"),
    ("s9c_cs_ma5_rev",                    "rank(negate(ts_delta(group_rank(ts_mean(close, 5), industry), 5)))"),
    ("s9c_cs_indneut_rev",                "indneutralize(rank(negate(ts_delta(close, 5))), industry)"),
    ("s9c_cs_ret_vol",                    "rank(zscore(negate(ts_delta(group_rank(returns, industry), 5))) + zscore(ts_std(returns, 5)))"),
    ("s9c_cs_vwap_rev",                   "rank(negate(ts_delta(group_rank(vwap, industry), 5))) * rank(ts_std(returns, 10))"),
    ("s9c_cs_vol_rev",                    "rank(negate(ts_delta(group_rank(volume, industry), 5))) * rank(negate(ts_delta(close, 5)))"),

    # ═══════════════════════════════════════════
    # 辅助: 扩展窗口探索
    # ═══════════════════════════════════════════
    ("s9x_mf_rev_h10",                    "rank(negate(ts_delta(net_mf_vol, 10)))"),
    ("s9x_vol_rev_h10",                   "rank(mul(negate(ts_delta(volume, 10)), ts_delta(close, 10)))"),
    ("s9x_cs_close_rev_h10",              "rank(negate(ts_delta(group_rank(close, industry), 10)))"),
]


def run_pool(pool="csi500", horizon=5, workers=4):
    print(f"\n{'='*70}")
    print(f"  V22 S9 多维反转因子 Mining — {pool} h={horizon}")
    print(f"  3 主题: 资金流反转 | 成交量反转 | 截面相对强弱反转")
    print(f"{'='*70}")

    formulas = [e[1] for e in EXPRESSIONS]
    names = [e[0] for e in EXPRESSIONS]
    print(f"  Seeds: {len(formulas)} expressions")

    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider
    dp = DataProvider()
    ev = Evaluator(data_provider=dp, universe=pool,
                   start_date="2024-01-01", end_date="2025-06-01",
                   horizon=horizon, use_mock_fallback=True)
    t0 = time.time()
    results = ev.batch_evaluate(formulas, stock_pool=pool, horizon=horizon, max_workers=workers)
    elapsed = time.time() - t0

    output_results = []
    for i, entry in enumerate(results):
        m = entry.metrics if hasattr(entry, "metrics") else {}
        output_results.append({
            "name": names[i], "expression": formulas[i],
            "rank_ic": m.get("rank_ic", 0) or 0,
            "ic_ir": m.get("ic_ir", 0) or 0,
            "sharpe": m.get("sharpe", 0) or 0,
            "turnover": m.get("turnover", 1.0) or 1.0,
            "metric_path": m.get("metric_path", "mock"),
        })

    out_path = os.path.join(OUTPUT_DIR, f"aplus_mining_v22_s9_reversal_{pool}_h{horizon}.json")
    with open(out_path, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "pool": pool, "horizon": horizon,
            "phase": "2-S9-reversal",
            "n_factors": len(output_results), "results": output_results
        }, f, indent=2, ensure_ascii=False)

    output_results.sort(key=lambda r: -abs(r["rank_ic"]))
    full_pass = sum(1 for d in output_results if d["metric_path"] in ("full","ic_approx") and abs(d["rank_ic"]) >= 0.02)
    strong = sum(1 for d in output_results if d["metric_path"] in ("full","ic_approx") and abs(d["rank_ic"]) >= 0.08)
    tier1 = sum(1 for d in output_results if d["metric_path"] in ("full","ic_approx") and abs(d["rank_ic"]) >= 0.12)
    mock_only = sum(1 for d in output_results if d["metric_path"] not in ("full","ic_approx"))

    print(f"\n  ═══ Results ═══")
    print(f"  Time: {elapsed:.1f}s")
    print(f"  |IC|>=0.02: {full_pass}  |IC|>=0.08: {strong}  |IC|>=0.12: {tier1}  (mock: {mock_only})")
    print(f"  {'Name':<32s} {'IC':>8s} {'ICIR':>7s} {'Sharpe':>7s} {'Path':>10s}")
    print(f"  {'─'*64}")
    for i, d in enumerate(output_results[:15]):
        print(f"  {d['name']:<32s} {d['rank_ic']:>+8.4f} {d['ic_ir']:>+7.3f} {d['sharpe']:>+7.3f} {d['metric_path']:>10s}")
    print(f"\n  Saved: {out_path}")
    return output_results


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi500")
    parser.add_argument("--pool2", default=None)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run_pool(args.pool, args.horizon, args.workers)
    if args.pool2:
        run_pool(args.pool2, args.horizon, args.workers)

if __name__ == "__main__":
    main()
