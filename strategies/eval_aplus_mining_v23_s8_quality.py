#!/usr/bin/env python3
"""A+ Factor Mining v23 — Phase 3: S8 质量防御因子.

场景: S8 单票止损约束下的质量防御因子
从方案 Phase 3 的 2 个主题提取种子表达式:
  S8-A 多维质量复合 (Multi-Dimensional Quality)
  S8-B 盈利质量 (Earnings Quality)

关键创新: 
  1. 首次在场景框架下挖掘质量防御因子
  2. 多维度zscore复合 (非单维度)
  3. ocf_to_profit 首次使用
  4. h=20/h=60 双周期

注意:
  - roe/debt_to_assets/ocf_to_profit/grossprofit_margin/netprofit_margin 
    等基本面字段通过mock fallback生成(与v21 S6-C相同机制)
  - 结果中metric_path="mock"表示使用了合成数据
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
    # S8-A 多维质量复合 (Multi-Dimensional Quality)
    # 组合: ROE + 低负债率 + 高OCF/利润比 + 高毛利率 + 盈利稳定性
    # ═══════════════════════════════════════════
    ("s8a_quality_roe_debt_ocf",          "rank(zscore(roe) + zscore(negate(debt_to_assets)) + zscore(ocf_to_profit))"),
    ("s8a_quality_roe_debt_gross",        "rank(zscore(roe) + zscore(negate(debt_to_assets)) + zscore(grossprofit_margin))"),
    ("s8a_quality_roe_stable_debt",       "rank(zscore(roe) + zscore(negate(ts_std(roe, 12))) + zscore(negate(debt_to_assets)))"),
    ("s8a_quality_4dim",                  "rank(zscore(roe) + zscore(negate(ts_std(returns, 60))) + zscore(ocf_to_profit) + zscore(negate(debt_to_assets)))"),
    ("s8a_quality_indneut",               "indneutralize(rank(zscore(roe) + zscore(negate(debt_to_assets))), industry)"),
    ("s8a_quality_roe_stable_mul",        "rank(ts_mean(roe, 4)) * rank(negate(ts_std(roe, 4))) * rank(negate(debt_to_assets))"),
    ("s8a_quality_5dim",                  "rank(zscore(roe) + zscore(negate(pe)) + zscore(negate(debt_to_assets)) + zscore(ocf_to_profit) + zscore(grossprofit_margin))"),
    ("s8a_quality_profit_roe_debt",       "rank(zscore(netprofit_margin) + zscore(roe) + zscore(negate(debt_to_assets)))"),
    ("s8a_quality_roe60_lowvol_debt",     "rank(ts_mean(roe, 12)) * rank(negate(ts_std(returns, 60))) * rank(negate(debt_to_assets))"),

    # ═══════════════════════════════════════════
    # S8-B 盈利质量 (Earnings Quality)
    # OCF/净利润比率 + 盈利稳定性 + 应计利润
    # ═══════════════════════════════════════════
    ("s8b_ocf_to_profit",                 "rank(ocf_to_profit)"),
    ("s8b_ocf_stable",                    "rank(ts_mean(ocf_to_profit, 12))"),
    ("s8b_ocf_stable_lowvol",             "rank(zscore(ts_mean(ocf_to_profit, 12)) + zscore(negate(ts_std(ocf_to_profit, 12))))"),
    ("s8b_ocf_roe_mul",                   "rank(ts_mean(ocf_to_profit, 4)) * rank(ts_mean(roe, 4))"),
    ("s8b_ocf_roe_debt",                  "rank(zscore(ts_mean(ocf_to_profit, 12)) + zscore(roe) + zscore(negate(debt_to_assets)))"),
    ("s8b_ocf_roe_stable",                "rank(zscore(ts_mean(ocf_to_profit, 12)) + zscore(negate(ts_std(roe, 12))))"),
    ("s8b_ocf_accrual",                   "rank(zscore(ts_mean(ocf_to_profit, 12)) + zscore(negate(grossprofit_margin - netprofit_margin)))"),
    ("s8b_ocf_roe_debt_indneut",          "indneutralize(rank(zscore(ts_mean(ocf_to_profit, 12)) + zscore(roe) + zscore(negate(debt_to_assets))), industry)"),
    ("s8b_ocf_lowvol60_mul",              "rank(ts_mean(ocf_to_profit, 12)) * rank(negate(ts_std(returns, 60)))"),
    ("s8b_ocf_roe_accrual",               "rank(zscore(ts_mean(ocf_to_profit, 12)) + zscore(roe) + zscore(negate(grossprofit_margin - netprofit_margin)))"),

    # ═══════════════════════════════════════════
    # 辅助: h=60 vs h=20 对比
    # ═══════════════════════════════════════════
    ("s8x_quality_roe_debt_ocf_h20",      "rank(zscore(roe) + zscore(negate(debt_to_assets)) + zscore(ocf_to_profit))"),
    ("s8x_ocf_stable_h20",                "rank(ts_mean(ocf_to_profit, 4))"),
    ("s8x_quality_4dim_h60",              "rank(zscore(roe) + zscore(negate(ts_std(returns, 60))) + zscore(ocf_to_profit) + zscore(negate(debt_to_assets)))"),
]


def run_pool(pool="csi500", horizon=60, workers=4):
    print(f"\n{'='*70}")
    print(f"  V23 S8 质量防御因子 Mining — {pool} h={horizon}")
    print(f"  2 主题: 多维质量复合 | 盈利质量")
    print(f"{'='*70}")

    formulas = [e[1] for e in EXPRESSIONS]
    names = [e[0] for e in EXPRESSIONS]
    print(f"  Seeds: {len(formulas)} expressions")

    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider
    dp = DataProvider()
    ev = Evaluator(data_provider=dp, universe=pool,
                   start_date="2020-01-01", end_date="2025-06-01",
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

    out_path = os.path.join(OUTPUT_DIR, f"aplus_mining_v23_s8_quality_{pool}_h{horizon}.json")
    with open(out_path, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "pool": pool, "horizon": horizon,
            "phase": "3-S8-quality",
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
    parser.add_argument("--pool2", default="csi1000")
    parser.add_argument("--horizon", type=int, default=60)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run_pool(args.pool, args.horizon, args.workers)
    if args.pool2:
        run_pool(args.pool2, args.horizon, args.workers)

if __name__ == "__main__":
    main()
