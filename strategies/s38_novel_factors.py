#!/usr/bin/env python3
"""S38 - 全新的高波动方向因子探索 (v38)

核心思路: (完全不同于v35/v37的因子方向)
  - 三天，一周，一月最近的时间肯定是越来越有效的
  - 使用新表达式函数: atr, macd, obv, vpd, bollinger, ts_av_diff, ts_zscore, sign_power
  - 不要低波动，要 高波动+高收益 方向因子
"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

EXPRESSIONS = [
    # ════════════════════════════════════════════════════════════
    # CAT A: 加权动量 (Weighted Momentum) — 近期加速 / 近期权重更高
    # "三天，一周，一月最近的时间肯定是越来越有效的"
    # 差值: short_mean - long_mean = 近期走强
    # ════════════════════════════════════════════════════════════
    ("s38_wm_accel_3_10",
     "rank(sub(ts_mean(returns, 3), ts_mean(returns, 10)))"),
    ("s38_wm_accel_3_20",
     "rank(sub(ts_mean(returns, 3), ts_mean(returns, 20)))"),
    ("s38_wm_accel_5_20",
     "rank(sub(ts_mean(returns, 5), ts_mean(returns, 20)))"),
    ("s38_wm_accel_1_5",
     "rank(sub(returns, ts_mean(returns, 5)))"),

    # ════════════════════════════════════════════════════════════
    # CAT B: ATR波动方向因子 (ATR-based Direction)
    # ATR = 真波幅，扩展了波动率计算 (覆盖跳空缺口)
    # ════════════════════════════════════════════════════════════
    ("s38_atr_mom_3",
     "rank(mul(ts_mean(returns, 3), atr(3)))"),
    ("s38_atr_mom_5",
     "rank(mul(ts_mean(returns, 5), atr(5)))"),
    ("s38_atr_mom_10",
     "rank(mul(ts_mean(returns, 10), atr(10)))"),
    ("s38_atr_ratio_mom",
     "rank(mul(ts_mean(returns, 5), div(atr(5), ts_mean(atr(20), 5))))"),

    # ════════════════════════════════════════════════════════════
    # CAT C: MACD动量因子 — 经典指标，未在本系统中测试过
    # MACD = 快EMA - 慢EMA (默认快窗=N/2, 慢窗=N, 信号线=N/4)
    # ════════════════════════════════════════════════════════════
    ("s38_macd_value",
     "rank(macd(close, 10))"),
    ("s38_macd_delta",
     "rank(ts_delta(macd(close, 10), 3))"),
    ("s38_macd_hv",
     "rank(mul(macd(close, 10), ts_std(returns, 5)))"),

    # ════════════════════════════════════════════════════════════
    # CAT D: 量价背离因子 (Volume-Price Divergence)
    # VPD = sign(Δprice) - sign(Δvolume) 的滚动均值
    # OBV = 累积量价趋势
    # ════════════════════════════════════════════════════════════
    ("s38_vpd_mom",
     "rank(mul(ts_mean(returns, 5), vpd(close, volume, 5)))"),
    ("s38_obv_trend",
     "rank(ts_delta(obv(close, volume), 5))"),

    # ════════════════════════════════════════════════════════════
    # CAT E: 布林带位置因子 (Bollinger Position)
    # 收盘价在布林带中的位置 x 动量
    # ════════════════════════════════════════════════════════════
    ("s38_boll_pos",
     "rank(div(sub(close, boll_lower(close, 20)), sub(boll_upper(close, 20), boll_lower(close, 20))))"),
    ("s38_boll_pos_mom",
     "rank(mul(div(sub(close, boll_lower(close, 20)), sub(boll_upper(close, 20), boll_lower(close, 20))), ts_mean(returns, 5)))"),

    # ════════════════════════════════════════════════════════════
    # CAT F: 异常波动因子 (Volatility Surprise / Z-score)
    # 波动率偏离均值 x 方向 = "高波异动+向上=加速确认"
    # ════════════════════════════════════════════════════════════
    ("s38_vol_surprise",
     "rank(mul(ts_mean(returns, 5), ts_av_diff(ts_std(returns, 5), 20)))"),
    ("s38_mom_zscore",
     "rank(ts_zscore(ts_mean(returns, 5), 20))"),
    ("s38_vol_zscore_mom",
     "rank(mul(ts_mean(returns, 5), ts_zscore(ts_std(returns, 5), 20)))"),

    # ════════════════════════════════════════════════════════════
    # CAT G: 非线性动量 (Non-linear Momentum via sign_power)
    # sign_power(returns, 2) = sign(returns) * returns^2
    # 给极端涨跌更高的权重
    # ════════════════════════════════════════════════════════════
    ("s38_sign_power_mom",
     "rank(ts_mean(mul(returns, sign_power(returns, 2)), 5))"),
    ("s38_up_vol_ratio",
     "rank(mul(ts_mean(returns, 5), div(ts_std(max(returns, 0), 5), ts_std(returns, 5))))"),

    # ════════════════════════════════════════════════════════════
    # CAT H: 加速度复合 (Acceleration × Momentum)
    # 价格加速 x 波动加速 = 趋势进入高潮阶段
    # ════════════════════════════════════════════════════════════
    ("s38_dual_accel",
     "rank(mul(ts_delta(ts_mean(returns, 3), 3), ts_delta(ts_std(returns, 3), 3)))"),
    ("s38_vol_shift_mom",
     "rank(mul(ts_mean(returns, 5), ts_delta(div(ts_std(returns, 5), ts_std(returns, 20)), 5)))"),

    # ════════════════════════════════════════════════════════════
    # Baseline: 纯5日动量 (看对比)
    # ════════════════════════════════════════════════════════════


    # ════════════════════════════════════════════════════════════
    # CAT I: 加速度变体 (Acceleration Variants)
    # ════════════════════════════════════════════════════════════
    ("s38_accel_1_3",
     "rank(sub(returns, ts_mean(returns, 3)))"),
    ("s38_accel_1_10",
     "rank(sub(returns, ts_mean(returns, 10)))"),
    ("s38_accel_3_5",
     "rank(sub(ts_mean(returns, 3), ts_mean(returns, 5)))"),
    ("s38_accel_5_10",
     "rank(sub(ts_mean(returns, 5), ts_mean(returns, 10)))"),
    ("s38_accel_3_20",
     "rank(sub(ts_mean(returns, 3), ts_mean(returns, 20)))"),
    ("s38_accel_5_30",
     "rank(sub(ts_mean(returns, 5), ts_mean(returns, 30)))"),

    # ════════════════════════════════════════════════════════════
    # CAT J: Z-score 方向因子 (Dispersion-based Direction)
    # ════════════════════════════════════════════════════════════
    ("s38_zscore_ret_5",
     "rank(ts_zscore(returns, 5))"),
    ("s38_zscore_ret_10",
     "rank(ts_zscore(returns, 10))"),
    ("s38_zscore_ret_20",
     "rank(ts_zscore(returns, 20))"),
    ("s38_zscore_ret_3",
     "rank(ts_zscore(returns, 3))"),

    # ════════════════════════════════════════════════════════════
    # CAT K: 加速度 x 波动 (Acceleration x Volatility)
    # ════════════════════════════════════════════════════════════
    ("s38_vol_adjusted_accel",
     "rank(mul(sub(returns, ts_mean(returns, 5)), ts_std(returns, 5)))"),
    ("s38_mom_x_accel",
     "rank(mul(sub(returns, ts_mean(returns, 5)), ts_mean(returns, 3)))"),

    # ════════════════════════════════════════════════════════════
    # CAT L: 纯方向对比 (Pure Direction Baselines)
    # ════════════════════════════════════════════════════════════
    ("s38_mom_3",
     "rank(ts_mean(returns, 3))"),
    ("s38_mom_10",
     "rank(ts_mean(returns, 10))"),
    ("s38_rev_1",
     "rank(negate(returns))"),
    ("s38_rev_3",
     "rank(negate(ts_mean(returns, 3)))"),
    ("s38_rev_5",
     "rank(negate(ts_mean(returns, 5)))"),

    # ════════════════════════════════════════════════════════════
    # CAT M: 量价偏离加速度 (Volume-Price Divergence Variants)
    # ════════════════════════════════════════════════════════════
    ("s38_vpd_delta",
     "rank(ts_delta(vpd(close, volume, 5), 3))"),
    ("s38_vpd_zscore",
     "rank(ts_zscore(vpd(close, volume, 5), 10))"),

    # ════════════════════════════════════════════════════════════
    # CAT N: MACD加速度 (MACD Acceleration)
    # ════════════════════════════════════════════════════════════
    ("s38_macd_zscore",
     "rank(ts_zscore(macd(close, 10), 10))"),
    ("s38_macd_accel",
     "rank(sub(macd(close, 10), ts_mean(macd(close, 10), 5)))"),


    ("s38_ref_mom_5",
     "rank(ts_mean(returns, 5))"),
    ("s38_ref_mom_20",
     "rank(ts_mean(returns, 20))"),
]


def main():
    import argparse
    parser = argparse.ArgumentParser(description="S38 novel high-vol factors")
    parser.add_argument("--pool", default="csi1000", choices=["csi500","hs300","csi1000","csi2000"])
    parser.add_argument("--horizon", type=int, default=5, choices=[3,5,10,20])
    parser.add_argument("--start", default="2023-01-01")
    parser.add_argument("--end", default="2026-06-30")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    print("=" * 72)
    print("  S38 — 高波动方向因子 (novel high-vol directional)")
    print(f"  {args.pool} | h={args.horizon} | {args.start} ~ {args.end}")
    print(f"  {len(EXPRESSIONS)} factors | 新型函数: atr macd vpd obv bollinger zscore sign_power")
    print("=" * 72)

    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider
    dp = DataProvider()
    ev = Evaluator(data_provider=dp, universe=args.pool, start_date=args.start,
                   end_date=args.end, horizon=args.horizon, use_mock_fallback=True)
    formulas = [e[1] for e in EXPRESSIONS]
    names = [e[0] for e in EXPRESSIONS]

    # Verify: NO low-vol components (negate(ts_std))
    lowvol_count = sum(1 for e in formulas if "negate(ts_std" in e)
    assert lowvol_count == 0, f"FATAL: {lowvol_count} lowvol components!"

    t0 = time.time()
    results = ev.batch_evaluate(formulas, stock_pool=args.pool,
                                horizon=args.horizon, max_workers=args.workers)
    elapsed = time.time() - t0

    output_results = []
    for i, entry in enumerate(results):
        m = entry.metrics if hasattr(entry, "metrics") else {}
        output_results.append({
            "name": names[i],
            "expression": formulas[i],
            "rank_ic": float(m.get("rank_ic", 0) or 0),
            "ic_ir": float(m.get("ic_ir", 0) or 0),
            "sharpe": float(m.get("sharpe", 0) or 0),
            "annual_return": float(m.get("annual_return", 0) or 0),
            "max_drawdown": float(m.get("max_drawdown", 0) or 0),
            "turnover": float(m.get("turnover", 1.0) or 1.0),
            "metric_path": m.get("metric_path", "mock"),
        })
    out_path = os.path.join(
        OUTPUT_DIR,
        f"s38_novel_highvol_{args.pool}_h{args.horizon}.json",
    )
    with open(out_path, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "config": vars(args),
            "n_factors": len(output_results),
            "results": output_results,
        }, f, indent=2, ensure_ascii=False)

    # Print results sorted by absolute sharpe
    real_results = [r for r in output_results if r["metric_path"] != "mock"]
    mock_count = sum(1 for r in output_results if r["metric_path"] == "mock")
    
    print(f"\n  ═══ {args.pool} h={args.horizon} ═══ [{elapsed:.1f}s] (real={len(real_results)}, mock={mock_count})")
    print(f"  {'Name':<24s} {'IC':>8s} {'IR':>8s} {'Sharpe':>8s} {'AnnRet':>8s} {'MaxDD':>8s} {'Turn':>6s}")
    print(f"  {'-'*24} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*6}")
    
    real_results_sorted = sorted(real_results, key=lambda r: -abs(r.get("sharpe", 0)))
    for d in real_results_sorted:
        ic = d.get("rank_ic", 0)
        ann = d.get("annual_return", 0) * 100
        dd = d.get("max_drawdown", 0) * 100
        sharpe = d.get("sharpe", 0)
        ir = d.get("ic_ir", 0)
        turn = d.get("turnover", 1)
        sig = " ★" if abs(sharpe) > 0.8 and abs(ic) > 0.02 else (" ☆" if abs(sharpe) > 0.4 else "")
        print(f"  {d['name'][:22]:<24s} {ic:>+8.4f} {ir:>+8.4f} {sharpe:>+8.4f} {ann:>+7.2f}% {dd:>7.2f}% {turn:>5.2f}{sig}")
    
    effective = [r for r in real_results if abs(r.get("sharpe", 0)) > 0.5 and abs(r.get("rank_ic", 0)) > 0.01]
    strong = [r for r in real_results if abs(r.get("sharpe", 0)) > 1.0 and abs(r.get("rank_ic", 0)) > 0.02]
    positive_sharpe = [r for r in real_results if r.get("sharpe", 0) > 0.3]
    negative_sharpe = [r for r in real_results if r.get("sharpe", 0) < -0.3]
    
    print(f"\n  Summary:")
    print(f"    Effective (|S|>0.5): {len(effective)}/{len(real_results)}")
    print(f"    Strong (|S|>1.0):    {len(strong)}/{len(real_results)}")
    print(f"    Positive Sharpe:     {len(positive_sharpe)}")
    print(f"    Negative Sharpe:     {len(negative_sharpe)}")
    
    top_by_sharpe = sorted(real_results, key=lambda r: -r.get("sharpe", 0))[:5]
    print(f"\n  Top 5 by Sharpe:")
    for d in top_by_sharpe:
        ann = d.get("annual_return", 0) * 100
        dd = d.get("max_drawdown", 0) * 100
        print(f"    {d['name'][:20]:<22s} Sharpe={d['sharpe']:>+6.3f} Ann={ann:>+5.1f}% DD={dd:>5.1f}% IC={d['rank_ic']:>+7.4f}")
    
    print(f"\n  Positive IC factors (+):")
    for d in sorted(real_results, key=lambda r: -r.get("rank_ic", 0)):
        if d.get("rank_ic", 0) > 0:
            print(f"    {d['name'][:20]:<22s} IC={d['rank_ic']:>+7.4f} Sharpe={d['sharpe']:>+6.3f} Ann={d.get('annual_return',0)*100:>+5.1f}%")
    
    print(f"\n  Negative IC factors (-):")
    for d in sorted(real_results, key=lambda r: r.get("rank_ic", 0)):
        if d.get("rank_ic", 0) < 0:
            print(f"    {d['name'][:20]:<22s} IC={d['rank_ic']:>+7.4f} Sharpe={d['sharpe']:>+6.3f} Ann={d.get('annual_return',0)*100:>+5.1f}%")
    
    print(f"\n  Saved: {out_path}")


if __name__ == "__main__":
    main()
