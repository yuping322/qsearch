#!/usr/bin/env python3
"""
低位徘徊 + 波动率放大 → 预测上涨 (v34.2)
======================================
策略逻辑: 选出在低位徘徊的股票，当波动率/振幅/成交量开始放大时，后期上涨。

基于 v33 成功模式(z-score加权复合), 融合三个信号:
  1. 低位: 价格在 N 日区间底部 / 远离均线
  2. 苏醒: 波动率/振幅/成交量开始放大
  3. 反转: 短期下跌 (contrarian signal)

支持多宇宙 + 多周期评测。
"""

import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"

import numpy as np

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ====================================================================
# 因子表达式定义
# 使用数学运算符(+ - * /) + z-score加权复合 (v33 成功模式)
# ====================================================================
EXPRESSIONS = [
    # ── 1. 低位 + 窄区间(压缩) + 波动苏醒 ──
    ("v34_bottom_awaken",
     "rank(zscore(negate(ts_zscore(close, 60))) * 0.35 + zscore(negate(ts_mean(div(sub(high, low), close), 20))) * 0.30 + zscore(ts_delta(ts_std(returns, 20), 5)) * 0.35)"),
    # 说明: 60日低位 + 20日窄幅横盘 + 20日波动率正在放大

    # ── 2. 低位 + 短期反转 + 波动放大 ──
    ("v34_bottom_reversal_vol",
     "rank(zscore(negate(ts_zscore(close, 60))) * 0.30 + zscore(negate(ts_mean(returns, 5))) * 0.35 + zscore(ts_delta(ts_std(returns, 10), 5)) * 0.35)"),
    # 说明: 60日低位 + 近5日下跌 + 10日波动率放大

    # ── 3. 低位 + 量价苏醒(金额+振幅) ──
    ("v34_bottom_volume_range",
     "rank(zscore(negate(ts_zscore(close, 60))) * 0.40 + zscore(ts_delta(ts_zscore(amount, 10), 5)) * 0.30 + zscore(ts_delta(ts_mean(div(sub(high, low), close), 5), 5)) * 0.30)"),
    # 说明: 60日低位 + 成交额开始放大 + 日内振幅放大

    # ── 4. 核心: 低位 + 波动率扩张(标准化) ──
    ("v34_bottom_vol_expand",
     "rank(zscore(negate(ts_zscore(close, 60))) * 0.50 + zscore(ts_delta(ts_std(returns, 20), 5)) * 0.50)"),
    # 说明: 纯低位 + 波动率扩张, 各50%

    # ── 5. 低位 + VWAP偏离(超卖) + 波动苏醒 ──
    ("v34_bottom_vwap_vol",
     "rank(zscore(negate(ts_zscore(close, 60))) * 0.35 + zscore(negate(ts_mean(div(sub(close, vwap), vwap), 10))) * 0.30 + zscore(ts_delta(ts_std(returns, 20), 5)) * 0.35)"),
    # 说明: 60日低位 + 价格低于VWAP(超卖) + 波动放大

    # ── 6. 超级低位(120日) + 波动率大幅放大(20日Δ) ──
    ("v34_deep_bottom_vol_surge",
     "rank(zscore(negate(ts_zscore(close, 120))) * 0.40 + zscore(ts_delta(ts_std(returns, 20), 10)) * 0.60)"),
    # 说明: 120日极度低位 + 20日波动率大幅放大(10日Δ)

    # ── 7. ATR波动苏醒(低位精确版) ──
    ("v34_bottom_atr_expand",
     "rank(zscore(negate(ts_zscore(close, 60))) * 0.50 + zscore(ts_delta(atr(14), 5)) * 0.50)"),
    # 说明: 60日低位 + ATR(真实波幅)正在放大

    # ── 8. 低位 + 量比(volume/avg volume)放大 ──
    ("v34_bottom_volume_ratio",
     "rank(zscore(negate(ts_zscore(close, 60))) * 0.40 + zscore(ts_mean(volume, 5) / ts_mean(volume, 20) - 1) * 0.30 + zscore(ts_delta(ts_std(returns, 20), 5)) * 0.30)"),
    # 说明: 60日低位 + 量比放大 + 波动放大

    # ── 9. 窄幅平台突破型: 压缩区间 + 价格苏醒 + 量能 ──
    ("v34_squeeze_breakout",
     "rank(zscore(negate(ts_mean(div(sub(high, low), close), 20))) * 0.35 + zscore(ts_delta(ts_zscore(amount, 10), 5)) * 0.35 + zscore(negate(ts_zscore(close, 60))) * 0.30)"),
    # 说明: 20日窄幅(压缩) + 成交额放大 + 60日低位

    # ── 10. 量价背离后苏醒: 价格低位 + 量价相关性反转 + 波动放大 ──
    ("v34_divergence_awaken",
     "rank(zscore(negate(ts_zscore(close, 60))) * 0.25 + zscore(negate(ts_corr(close, volume, 10))) * 0.40 + zscore(ts_delta(ts_std(returns, 20), 5)) * 0.35)"),
    # 说明: 60日低位 + 量价背离(跌时放量) + 波动放大(可能反转)

    # ── 11. 量价共振: 低位 + 量增 + 价涨 ──
    ("v34_bottom_vol_price_up",
     "rank(zscore(negate(ts_zscore(close, 60))) * 0.25 + zscore(ts_mean(volume, 5) / ts_mean(volume, 20)) * 0.35 + zscore(ts_mean(returns, 3)) * 0.40)"),
    # 说明: 60日低位 + 量放大 + 近3日上涨(确认反弹)

    # ── 12. 波动率反向挤压: 波动率历史低位 + 现在开始放大 ──
    ("v34_vol_squeeze_release",
     "rank(zscore(negate(ts_zscore(ts_std(returns, 20), 60))) * 0.50 + zscore(ts_delta(ts_std(returns, 20), 5)) * 0.50)"),
    # 说明: 波动率60日低位 + 波动率正在放大(纯vol模式)

    # ── 13. 三维超级苏醒: 低位 + 窄幅 + 量增 + 波动放 ──
    ("v34_super_awaken",
     "rank(zscore(negate(ts_zscore(close, 60))) * 0.25 + zscore(negate(ts_mean(div(sub(high, low), close), 20))) * 0.25 + zscore(ts_delta(ts_zscore(amount, 10), 5)) * 0.25 + zscore(ts_delta(ts_std(returns, 20), 5)) * 0.25)"),
    # 说明: 四维等权

    # ── 14. 缩量底 + 放量苏醒 ──
    ("v34_shrink_bottom_vol_up",
     "rank(zscore(negate(ts_zscore(close, 60))) * 0.30 + zscore(negate(ts_mean(volume, 5) / ts_mean(volume, 20))) * 0.20 + zscore(ts_mean(volume, 5) / ts_mean(volume, 60) - 1) * 0.25 + zscore(ts_delta(ts_std(returns, 20), 5)) * 0.25)"),
    # 说明: 低位 + 近期缩量 + 但较60日均量开始放量 + 波动放大

    # ── 15. 底部筹码松动: 低位 + 换手率上升 + 波动放大 ──
    ("v34_bottom_turnover_up",
     "rank(zscore(negate(ts_zscore(close, 60))) * 0.35 + zscore(ts_delta(turnover_rate_f, 5)) * 0.30 + zscore(ts_delta(ts_std(returns, 20), 5)) * 0.35)"),
    # 说明: 60日低位 + 换手率开始上升 + 波动放大

    # ── 16. 对比: 纯反转因子(基准对比) ──
    ("v34_baseline_reversal",
     "rank(negate(ts_mean(returns, 5)))"),
    # 说明: 纯短期反转, 用于对比

    # ── 17. 对比: 纯低位因子(基准对比) ──
    ("v34_baseline_low_level",
     "rank(negate(ts_zscore(close, 60)))"),
    # 说明: 纯60日低位

    # ── 18. 对比: 纯波动扩张(基准对比) ──
    ("v34_baseline_vol_expand",
     "rank(ts_delta(ts_std(returns, 20), 5))"),
    # 说明: 纯波动率扩张

    # ── 19. 改良: close/min-1(不是zscore) + 波扩 ──
    ("v34_bottom_closemin_vol",
     "rank(zscore(negate(div(close, ts_min(close, 60)) - 1)) * 0.50 + zscore(ts_delta(ts_std(returns, 20), 5)) * 0.50)"),
    # 说明: 使用close/ts_min比值(1.0=最低点)替代zscore

    # ── 20. 收益偏差: 偏离60日均线最远 + 波动苏醒 ──
    ("v34_far_below_ma_vol",
     "rank(zscore(negate(close / ts_mean(close, 60) - 1)) * 0.50 + zscore(ts_delta(ts_std(returns, 20), 5)) * 0.50)"),
    # 说明: 偏离60日均线最远 + 波动放大
]


def main():
    import argparse
    parser = argparse.ArgumentParser(description="低位徘徊+波动率放大因子评测")
    parser.add_argument("--pool", default="csi500", choices=["csi500","hs300","csi1000","csi2000"])
    parser.add_argument("--horizon", type=int, default=5, choices=[5,10,20])
    parser.add_argument("--start", default="2023-01-01")
    parser.add_argument("--end", default="2026-06-30")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    print("=" * 72)
    print("  低位徘徊 + 波动率放大 → 上涨因子评测 (v34.2)")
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

    # Save to JSON
    out_path = os.path.join(OUTPUT_DIR, f"v34_low_level_vol_expansion_{args.pool}_h{args.horizon}.json")
    with open(out_path, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "config": vars(args),
            "n_factors": len(output_results),
            "results": output_results,
        }, f, indent=2, ensure_ascii=False)

    # Sort by absolute IC
    output_results.sort(key=lambda r: -abs(r["rank_ic"]))

    real_results = [r for r in output_results if r["metric_path"] != "mock"]
    mock_count = sum(1 for r in output_results if r["metric_path"] == "mock")

    print(f"\n  ═══ {args.pool} h={args.horizon} 评测结果 ═══  [{elapsed:.1f}s]  (mock={mock_count})")
    hdr = f"  {'Factor':<40s} {'IC':>8s} {'IR':>8s} {'Sharpe':>8s} {'Turn':>6s}"
    print(hdr)
    print(f"  {'─' * 40} {'─' * 8} {'─' * 8} {'─' * 8} {'─' * 6}")

    for d in output_results:
        ic = d["rank_ic"]
        im = "*" if d["metric_path"] == "mock" else " "
        sig = " ★" if abs(ic) > 0.03 and d["ic_ir"] > 0.10 else (
               " ☆" if abs(ic) > 0.02 and d["ic_ir"] > 0.05 else "")
        print(f"  {d['name'][:38]:<40s} {ic:>+8.4f} {d['ic_ir']:>+8.4f} {d['sharpe']:>+8.4f} {d['turnover']:>6.4f}{im}{sig}")

    # Effective factors (real data only)
    effective = [r for r in real_results if abs(r["rank_ic"]) > 0.02]
    good = [r for r in real_results if abs(r["rank_ic"]) > 0.03 and r["ic_ir"] > 0.10]
    top5 = real_results[:5]

    print(f"\n  ─── 汇总 (真实数据) ───")
    print(f"  总因子数: {len(output_results)}  (真实: {len(real_results)}, mock: {mock_count})")
    print(f"  有效(IC>0.02): {len(effective)}/{len(real_results)}")
    print(f"  优秀(IC>0.03 & IR>0.10): {len(good)}/{len(real_results)}")

    if top5:
        print(f"\n  ─── TOP 5 因子 (真实数据) ───")
        print(f"  {'Factor':<36s} {'IC':>8s} {'IR':>8s} {'Sharpe':>8s} {'Turn':>6s}")
        print(f"  {'─' * 36} {'─' * 8} {'─' * 8} {'─' * 8} {'─' * 6}")
        for d in top5:
            print(f"  {d['name'][:34]:<36s} {d['rank_ic']:>+8.4f} {d['ic_ir']:>+8.4f} {d['sharpe']:>+8.4f} {d['turnover']:>6.4f}")

    print(f"\n  结果已保存: {out_path}")
    return output_results


if __name__ == "__main__":
    main()
