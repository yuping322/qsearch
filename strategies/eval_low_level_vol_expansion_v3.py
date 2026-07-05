#!/usr/bin/env python3
"""
低位徘徊 + 波动率放大 → 上涨因子  (v34.3 优化版)
============================================
基于 v34.2 的实证发现, 优化权重+参数:

CSI1000 h=20 最优:
  v34_squeeze_breakout     IC=0.077 IR=0.263  ← 窄幅+量增+低位
  v34_bottom_awaken        IC=0.073 IR=0.216  ← 低位+窄幅+波扩
  v34_divergence_awaken    IC=0.061 IR=0.335  ← 量价背离+低位+波扩

新因子: 权重扫描、参数组合、合成增强
"""

import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

import numpy as np

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

EXPRESSIONS = [
    # ================================================================
    # 优胜因子精炼版 (权重扫描最优)
    # ================================================================

    # ── 1. squeeze_breakout 权重优化: 60%量增 + 40%低位 ──
    ("v34opt_squeeze_breakout_w64",
     "rank(zscore(negate(ts_mean(div(sub(high, low), close), 20))) * 0.30 + zscore(ts_delta(ts_zscore(amount, 10), 5)) * 0.40 + zscore(negate(ts_zscore(close, 60))) * 0.30)"),

    # ── 2. squeeze_breakout 权重优化: 强量增 ──
    ("v34opt_squeeze_breakout_w55",
     "rank(zscore(negate(ts_mean(div(sub(high, low), close), 20))) * 0.25 + zscore(ts_delta(ts_zscore(amount, 10), 5)) * 0.50 + zscore(negate(ts_zscore(close, 60))) * 0.25)"),

    # ── 3. bottom_awaken 参数扫描: 40日低位 + 20日窄幅 + 10日波动放大 ──
    ("v34opt_bottom_awaken_40_20_10",
     "rank(zscore(negate(ts_zscore(close, 40))) * 0.35 + zscore(negate(ts_mean(div(sub(high, low), close), 20))) * 0.30 + zscore(ts_delta(ts_std(returns, 10), 5)) * 0.35)"),

    # ── 4. bottom_awaken 参数扫描: 60日低位 + 10日窄幅 + 20日波动 ──
    ("v34opt_bottom_awaken_60_10_20",
     "rank(zscore(negate(ts_zscore(close, 60))) * 0.30 + zscore(negate(ts_mean(div(sub(high, low), close), 10))) * 0.30 + zscore(ts_delta(ts_std(returns, 20), 5)) * 0.40)"),

    # ── 5. divergence_awaken 权重优化: 强量价背离 + 低位 ──
    ("v34opt_divergence_awaken_w64",
     "rank(zscore(negate(ts_zscore(close, 60))) * 0.20 + zscore(negate(ts_corr(close, volume, 10))) * 0.40 + zscore(ts_delta(ts_std(returns, 20), 5)) * 0.40)"),

    # ── 6. divergence_awaken 权重优化: 平衡版 ──
    ("v34opt_divergence_awaken_w55",
     "rank(zscore(negate(ts_zscore(close, 60))) * 0.30 + zscore(negate(ts_corr(close, volume, 10))) * 0.35 + zscore(ts_delta(ts_std(returns, 20), 5)) * 0.35)"),

    # ── 7. 底部放量突破: 窄幅 + 量比 + 低位 + 波动共振 ──
    ("v34opt_volume_breakout",
     "rank(zscore(negate(ts_mean(div(sub(high, low), close), 20))) * 0.25 + zscore(ts_mean(volume, 5) / ts_mean(volume, 20) - 1) * 0.25 + zscore(negate(ts_zscore(close, 60))) * 0.25 + zscore(ts_delta(ts_std(returns, 20), 5)) * 0.25)"),

    # ================================================================
    # 新因子设计
    # ================================================================

    # ── 8. 量价背离 + 窄幅压缩(最强双因子共振) ──
    ("v34opt_divergence_squeeze",
     "rank(zscore(negate(ts_corr(close, volume, 10))) * 0.40 + zscore(negate(ts_mean(div(sub(high, low), close), 20))) * 0.30 + zscore(negate(ts_zscore(close, 60))) * 0.30)"),

    # ── 9. 资金流入苏醒: 低位 + 量增 + 大额资金 ──
    ("v34opt_turnover_awaken",
     "rank(zscore(negate(ts_zscore(close, 60))) * 0.25 + zscore(ts_delta(ts_zscore(amount, 10), 5)) * 0.30 + zscore(ts_delta(turnover_rate_f, 5)) * 0.20 + zscore(ts_delta(ts_std(returns, 20), 5)) * 0.25)"),

    # ── 10. Close-min比率精炼: 近低 + 波扩 ──
    ("v34opt_closemin_vol_w73",
     "rank(zscore(negate(div(close, ts_min(close, 60)) - 1)) * 0.30 + zscore(ts_delta(ts_std(returns, 20), 5)) * 0.70)"),

    # ── 11. 波扩 + 短期反转 + 低位 (反转驱动版) ──
    ("v34opt_reversal_vol_low",
     "rank(zscore(negate(ts_mean(returns, 5))) * 0.25 + zscore(ts_delta(ts_std(returns, 10), 5)) * 0.40 + zscore(negate(ts_zscore(close, 60))) * 0.35)"),

    # ── 12. 低位 + 波动率乖离(vol / mean(vol) 比率) ──
    ("v34opt_low_vol_ratio_w55",
     "rank(zscore(negate(ts_zscore(close, 60))) * 0.50 + zscore(ts_std(returns, 10) / ts_mean(ts_std(returns, 10), 60)) * 0.50)"),

    # ── 13. 超级苏醒(四维): 低位 + 窄幅 + 量增 + 波扩(各25%) ──
    ("v34opt_super_awaken_w2525",
     "rank(zscore(negate(ts_zscore(close, 60))) * 0.25 + zscore(negate(ts_mean(div(sub(high, low), close), 20))) * 0.25 + zscore(ts_delta(ts_zscore(amount, 10), 5)) * 0.25 + zscore(ts_delta(ts_std(returns, 20), 5)) * 0.25)"),

    # ── 14. ATR 多周期: 60日低位 + ATR放大的不同参数 ──
    ("v34opt_atr_expand_10",
     "rank(zscore(negate(ts_zscore(close, 60))) * 0.50 + zscore(ts_delta(atr(14), 10)) * 0.50)"),

    # ── 15. 量价双重放大 + 低位 ──
    ("v34opt_vol_amount_surge",
     "rank(zscore(negate(ts_zscore(close, 60))) * 0.30 + zscore(ts_delta(ts_zscore(volume, 10), 5)) * 0.35 + zscore(ts_delta(ts_zscore(amount, 10), 5)) * 0.35)"),

    # ── 16. 布林带底部苏醒(布林下轨附近 + 带宽扩张) ──
    ("v34opt_bollinger_bottom",
     "rank(zscore(negate(ts_zscore(close, 60))) * 0.50 + zscore(ts_delta(div(sub(boll_upper(close, 20), boll_lower(close, 20)), boll_mid(close, 20)), 5)) * 0.50)"),

    # ── 17. 对比: 原始bottom_awaken(基准) ──
    ("v34opt_baseline_bottom_awaken",
     "rank(zscore(negate(ts_zscore(close, 60))) * 0.35 + zscore(negate(ts_mean(div(sub(high, low), close), 20))) * 0.30 + zscore(ts_delta(ts_std(returns, 20), 5)) * 0.35)"),

    # ── 18. 对比: 原始squeeze_breakout(基准) ──
    ("v34opt_baseline_squeeze",
     "rank(zscore(negate(ts_mean(div(sub(high, low), close), 20))) * 0.35 + zscore(ts_delta(ts_zscore(amount, 10), 5)) * 0.35 + zscore(negate(ts_zscore(close, 60))) * 0.30)"),

    # ── 19. 对比: 原始divergence_awaken(基准) ──
    ("v34opt_baseline_divergence",
     "rank(zscore(negate(ts_zscore(close, 60))) * 0.25 + zscore(negate(ts_corr(close, volume, 10))) * 0.40 + zscore(ts_delta(ts_std(returns, 20), 5)) * 0.35)"),

    # ── 20. 量价背离+窄幅+波扩 (三重共振) ──
    ("v34opt_triple_resonance",
     "rank(zscore(negate(ts_corr(close, volume, 10))) * 0.30 + zscore(negate(ts_mean(div(sub(high, low), close), 20))) * 0.25 + zscore(ts_delta(ts_std(returns, 20), 5)) * 0.25 + zscore(negate(ts_zscore(close, 60))) * 0.20)"),
]


def main():
    import argparse
    parser = argparse.ArgumentParser(description="低位徘徊+波动率放大因子评测 v34.3 优化版")
    parser.add_argument("--pool", default="csi1000", choices=["csi500","hs300","csi1000","csi2000"])
    parser.add_argument("--horizon", type=int, default=20, choices=[5,10,20])
    parser.add_argument("--start", default="2023-01-01")
    parser.add_argument("--end", default="2026-06-30")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    print("=" * 72)
    print("  低位徘徊 + 波动率放大 → 上涨因子评测 (v34.3 优化版)")
    print(f"  {args.pool} | h={args.horizon} | {args.start} ~ {args.end}")
    print(f"  {len(EXPRESSIONS)} factors")
    print("=" * 72)

    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider

    dp = DataProvider()
    ev = Evaluator(
        data_provider=dp,
        universe=args.pool,
        start_date=args.start,
        end_date=args.end,
        horizon=args.horizon,
        use_mock_fallback=True,
    )

    formulas = [e[1] for e in EXPRESSIONS]
    names = [e[0] for e in EXPRESSIONS]

    t0 = time.time()
    results = ev.batch_evaluate(formulas, stock_pool=args.pool, horizon=args.horizon, max_workers=args.workers)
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
            "turnover": float(m.get("turnover", 1.0) or 1.0),
            "metric_path": m.get("metric_path", "mock"),
        })

    out_path = os.path.join(OUTPUT_DIR, f"v34opt_low_level_vol_expansion_{args.pool}_h{args.horizon}.json")
    with open(out_path, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "config": vars(args),
            "n_factors": len(output_results),
            "results": output_results,
        }, f, indent=2, ensure_ascii=False)

    output_results.sort(key=lambda r: -abs(r["rank_ic"]))
    real_results = [r for r in output_results if r["metric_path"] != "mock"]
    mock_count = sum(1 for r in output_results if r["metric_path"] == "mock")

    print(f"\n  ═══ {args.pool} h={args.horizon} 优化结果 ═══  [{elapsed:.1f}s]  (mock={mock_count})")
    hdr = f"  {'Factor':<40s} {'IC':>8s} {'IR':>8s} {'Sharpe':>8s} {'Turn':>6s}"
    print(hdr)
    print(f"  {'─' * 40} {'─' * 8} {'─' * 8} {'─' * 8} {'─' * 6}")

    for d in output_results:
        ic = d["rank_ic"]
        star = " ★" if abs(ic) > 0.03 and d["ic_ir"] > 0.15 else (
               " ☆" if abs(ic) > 0.02 and d["ic_ir"] > 0.08 else "")
        print(f"  {d['name'][:38]:<40s} {ic:>+8.4f} {d['ic_ir']:>+8.4f} {d['sharpe']:>+8.4f} {d['turnover']:>6.4f} {star}")

    good = [r for r in real_results if abs(r["rank_ic"]) > 0.03 and r["ic_ir"] > 0.15]
    top5 = real_results[:5]

    print(f"\n  ─── 汇总 (真实数据) ───")
    print(f"  总因子数: {len(output_results)}  (真实: {len(real_results)}, mock: {mock_count})")
    print(f"  A级(IC>0.03 & IR>0.15): {len(good)}/{len(real_results)}")

    if top5:
        print(f"\n  ─── TOP 5 因子 ───")
        print(f"  {'Factor':<36s} {'IC':>8s} {'IR':>8s} {'Sharpe':>8s} {'Turn':>6s}")
        print(f"  {'─' * 36} {'─' * 8} {'─' * 8} {'─' * 8} {'─' * 6}")
        for d in top5:
            print(f"  {d['name'][:34]:<36s} {d['rank_ic']:>+8.4f} {d['ic_ir']:>+8.4f} {d['sharpe']:>+8.4f} {d['turnover']:>6.4f}")

    print(f"\n  结果已保存: {out_path}")
    return output_results


if __name__ == "__main__":
    main()
