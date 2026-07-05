#!/usr/bin/env python3
"""A+ Factor Mining v21 — Phase 1: S6 h=60 长周期因子.

场景: S6 没时间看盘 (h=60低换手,月度调仓)
从方案 Phase 1 的 4 个主题提取种子表达式:
  S6-A 趋势持续强度 (Trend Consistency)
  S6-B 成交量确认趋势 (Volume-Confirmed Trend)
  S6-C 盈利趋势持续 (Earnings Trend Momentum)
  S6-D 风险调整后趋势 (Risk-Adjusted Momentum)

所有历史挖掘(v1-v20)都是h=5, 这是第一次h=60系统挖掘。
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
    # S6-A 趋势持续强度 (Trend Consistency)
    # ═══════════════════════════════════════════
    ("s6a_trend_corr",                    "rank(ts_corr(close, ts_mean(close, 60), 60))"),
    ("s6a_trend_corr_sharpe",             "rank(div(ts_corr(close, ts_mean(close, 60), 60), ts_std(returns, 60)))"),
    ("s6a_trend_corr_decay",              "rank(decay_linear(ts_corr(close, ts_mean(close, 60), 60), 20))"),
    ("s6a_trend_corr_lowvol",             "rank(zscore(ts_corr(close, ts_mean(close, 60), 60)) + zscore(negate(ts_std(returns, 60))))"),
    ("s6a_trend_corr_ema",                "rank(ema(ts_corr(close, ts_mean(close, 60), 60), 10))"),
    ("s6a_trend_corr_x_lowvol",           "rank(ts_corr(close, ts_mean(close, 60), 60)) * rank(negate(ts_std(returns, 60)))"),
    ("s6a_trend_corr_mom20",              "rank(zscore(ts_corr(close, ts_mean(close, 60), 60)) + zscore(ts_mean(returns, 20)))"),

    # ═══════════════════════════════════════════
    # S6-B 成交量确认趋势 (Volume-Confirmed Trend)
    # ═══════════════════════════════════════════
    ("s6b_vol_trend_mul",                 "rank(mul(ts_corr(volume, close, 60), ts_delta(close, 60)))"),
    ("s6b_vol_corr_ma",                   "rank(ts_corr(volume, ts_mean(close, 60), 60))"),
    ("s6b_vol_corr_x_price_corr",         "rank(mul(ts_corr(volume, close, 60), ts_corr(close, ts_mean(close, 60), 60)))"),
    ("s6b_vol_corr_plus_close_delta",     "rank(zscore(ts_corr(volume, close, 60)) + zscore(ts_delta(close, 60)))"),
    ("s6b_vol_corr_30_x_price_corr",      "rank(mul(ts_corr(volume, close, 30), ts_corr(close, ts_mean(close, 60), 60)))"),
    ("s6b_vol_trend_mul_decay",           "rank(decay_linear(mul(ts_corr(volume, close, 60), ts_delta(close, 60)), 10))"),
    ("s6b_vol_corr_x_lowvol",             "rank(ts_corr(volume, close, 60)) * rank(negate(ts_std(returns, 60)))"),

    # ═══════════════════════════════════════════
    # S6-C 盈利趋势持续 (Earnings Trend Momentum)
    # ═══════════════════════════════════════════
    ("s6c_roe_trend",                     "rank(ts_mean(ts_delta(yjbb_roe, 5), 12))"),
    ("s6c_roe_decay",                     "rank(decay_linear(yjbb_roe, 20))"),
    ("s6c_roe_stable",                    "rank(zscore(ts_mean(yjbb_roe, 12)) + zscore(negate(ts_std(yjbb_roe, 12))))"),
    ("s6c_roe_indneut",                   "indneutralize(rank(ts_mean(yjbb_roe, 12)), industry)"),
    ("s6c_scrd_trend",                    "rank(zscore(ts_mean(scrd_score, 12)) + zscore(ts_delta(scrd_score, 12)))"),
    ("s6c_scrd_decay",                    "rank(decay_linear(scrd_score, 10))"),
    ("s6c_rev_profit_trend",              "rank(zscore(ts_mean(yjbb_revenue_yoy, 12)) + zscore(ts_mean(yjbb_profit_yoy, 12)))"),
    ("s6c_roe_netprofit",                 "rank(zscore(ts_mean(roe, 12)) + zscore(ts_mean(netprofit_yoy, 12)))"),
    ("s6c_roe_lowvol60",                  "rank(ts_mean(netprofit_yoy, 12)) * rank(negate(ts_std(returns, 60)))"),

    # ═══════════════════════════════════════════
    # S6-D 风险调整后趋势 (Risk-Adjusted Momentum)
    # ═══════════════════════════════════════════
    ("s6d_ret_60_sharpe",                 "rank(div(ts_delta(close, 60), ts_std(returns, 60)))"),
    ("s6d_ret_sharpe_x_trend",            "rank(mul(div(ts_delta(close, 60), ts_std(returns, 60)), ts_corr(close, ts_mean(close, 60), 60)))"),
    ("s6d_ret_sharpe_decay",              "rank(decay_linear(div(ts_delta(close, 60), ts_std(returns, 60)), 10))"),
    ("s6d_ret_sharpe_plus_trend",         "rank(zscore(div(ts_delta(close, 60), ts_std(returns, 60))) + zscore(ts_corr(close, ts_mean(close, 60), 60)))"),
    ("s6d_multi_horizon_sharpe",          "rank(mul(div(ts_delta(close, 30), ts_std(returns, 30)), div(ts_delta(close, 60), ts_std(returns, 60))))"),
    ("s6d_ret_sharpe_x_lowvol",           "rank(div(ts_delta(close, 60), ts_std(returns, 60))) * rank(negate(ts_std(returns, 60)))"),
    ("s6d_ret_sharpe_vol_dec",            "rank(zscore(div(ts_delta(close, 60), ts_std(returns, 60))) + zscore(negate(ts_delta(volume, 60))))"),

    # ═══════════════════════════════════════════
    # 辅助: ts_corr 窗口探索 (h=60 vs h=120)
    # ═══════════════════════════════════════════
    ("s6x_trend_corr_120",                "rank(ts_corr(close, ts_mean(close, 120), 120))"),
    ("s6x_vol_corr_120",                  "rank(ts_corr(volume, close, 120))"),
    ("s6x_trend_corr_40",                 "rank(ts_corr(close, ts_mean(close, 40), 40))"),
    ("s6x_ret_120_sharpe",                "rank(div(ts_delta(close, 120), ts_std(returns, 120)))"),
]


def run_pool(pool="csi500", horizon=60, workers=4):
    print(f"\n{'='*70}")
    print(f"  V21 S6 h=60 长周期因子 Mining — {pool} h={horizon}")
    print(f"  4 主题: 趋势持续 | 量价确认 | 盈利趋势 | 风险调整动量")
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

    out_path = os.path.join(OUTPUT_DIR, f"aplus_mining_v21_s6_h60_{pool}_h{horizon}.json")
    with open(out_path, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "pool": pool, "horizon": horizon,
            "phase": "1-S6-h60",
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
