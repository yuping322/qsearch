#!/usr/bin/env python3
"""A+ Factor Mining v36 — 短期反转+突破增强因子 (s20)

基于v35的实证发现：
1. CSI1000/CSI2000 上高波动×高收益因子一致呈现强负IC → 短期反转
2. v35_vol_break_combo (量×突破×动量) 是唯一正IC因子
3. 最简表达式（纯反转, drawdown+vol）表现最稳定

v36设计思路：
- Group A: 核心反转 (跌+波动/量/震荡确认)
- Group B: 极端反转 (drawdown climax, vol climax, range climax)
- Group C: 量价背离 (corr负, spike, 趋势)
- Group D: K线形态 (下影线, 上影线, 实体大小)
- Group E: 突破增强 (MA偏离, 新高频次, 加速度)
- Group F: 波动结构 (三重确认, 区间扩张, 波动压缩, 趋势)
"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

EXPRESSIONS = [
    # ═══════════════════════════════════════════════════
    # A. 核心反转 (Core Reversal)
    # ═══════════════════════════════════════════════════
    # A1: 纯反转 — 过去5天跌最多的未来涨最多 (baseline)
    ("v36_reversal_pure",
     "rank(negate(ts_mean(returns, 5)))"),
    # A2: 反转+高波 — 跌+高波动=反转确定性更高
    ("v36_reversal_vol",
     "rank(mul(negate(ts_mean(returns, 5)), ts_std(returns, 5)))"),
    # A3: 反转+大幅震荡 — 跌+大幅摆动=恐慌盘出清
    ("v36_reversal_range",
     "rank(mul(negate(ts_mean(returns, 5)), ts_mean(div(sub(high, low), close), 5)))"),
    # A4: 反转+放量 — 放量下跌=买盘介入信号
    ("v36_reversal_volspike",
     "rank(mul(negate(ts_mean(returns, 5)), div(volume, ts_mean(volume, 20))))"),

    # ═══════════════════════════════════════════════════
    # B. 极端反转 (Extreme Reversal)
    # ═══════════════════════════════════════════════════
    # B1: 最差收益+高波 — 5日最大回撤+恐慌=反转信号
    ("v36_extreme_dd",
     "rank(mul(negate(ts_min(returns, 5)), ts_std(returns, 5)))"),
    # B2: 成交量高潮+下跌 — 放量跌到极致=底部
    ("v36_climax_vol",
     "rank(mul(negate(ts_min(returns, 5)), ts_max(div(volume, ts_mean(volume, 20)), 5)))"),
    # B3: 波动率扩散+下跌 — 波幅持续扩大+跌=反转前兆
    ("v36_climax_range",
     "rank(mul(negate(ts_mean(returns, 5)), ts_delta(ts_mean(div(sub(high, low), close), 5), 3)))"),

    # ═══════════════════════════════════════════════════
    # C. 量价背离 (Volume-Price Divergence)
    # ═══════════════════════════════════════════════════
    # C1: 收益-成交量负相关 — 价跌量增=吸筹信号
    ("v36_vol_ret_div",
     "rank(negate(ts_corr(returns, volume, 5)))"),
    # C2: 成交量激增+3日反转 — 短周期反转+放量确认
    ("v36_vol_spike_neg",
     "rank(mul(div(volume, ts_mean(volume, 5)), negate(ts_mean(returns, 3))))"),
    # C3: 成交量趋势上升+下跌 — 量能堆积+价跌=吸筹
    ("v36_vol_trend_neg",
     "rank(mul(negate(ts_mean(returns, 5)), div(ts_mean(volume, 5), ts_mean(volume, 20))))"),

    # ═══════════════════════════════════════════════════
    # D. K线形态 (Candlestick Patterns)
    # ═══════════════════════════════════════════════════
    # D1: 下影线 — 收盘靠近顶部=买盘支撑
    ("v36_lower_shadow",
     "rank(ts_mean(div(sub(close, low), sub(high, low)), 5))"),
    # D2: 上影线 — 收盘靠近底部=抛压
    ("v36_upper_shadow",
     "rank(ts_mean(div(sub(high, close), sub(high, low)), 5))"),
    # D3: 大实体K线+高波 — 大实体K线(涨或跌)+大波动=趋势延续
    ("v36_candle_body_abs",
     "rank(mul(abs(div(sub(close, open), sub(high, low))), ts_std(returns, 5)))"),

    # ═══════════════════════════════════════════════════
    # E. 突破增强 (Breakthrough Enhancement)
    # ═══════════════════════════════════════════════════
    # E1: 价格距5日均线偏离 — 突破动能强度
    ("v36_break_ma",
     "rank(ts_mean(div(sub(close, ts_mean(close, 5)), ts_std(close, 5)), 3))"),
    # E2: 创新高频次 — 10日新高次数越多趋势越强
    ("v36_new_high_freq",
     "rank(ts_sum(sign(sub(close, ts_max(high, 10))), 5))"),
    # E3: 突破加速度 — 突破速度加快=趋势强化
    ("v36_break_accel",
     "rank(ts_delta(div(sub(close, ts_mean(close, 5)), ts_std(close, 5)), 3))"),

    # ═══════════════════════════════════════════════════
    # F. 波动结构 (Volatility Structure)
    # ═══════════════════════════════════════════════════
    # F1: 三重确认 — 量×波动×方向 (基于v35_vol_break_combo简化)
    ("v36_triple_conf",
     "rank(mul(mul(ts_std(returns, 5), div(volume, ts_mean(volume, 20))), ts_mean(returns, 5)))"),
    # F2: 波动区间扩张+放量 — 暴风雨前奏→突破
    ("v36_range_vol_expand",
     "rank(mul(ts_delta(ts_mean(div(sub(high, low), close), 5), 3), div(volume, ts_mean(volume, 20))))"),
    # F3: 反转+波动率压缩 — 跌完后波动率收缩=企稳确认
    ("v36_reversal_squeeze",
     "rank(mul(negate(ts_mean(returns, 5)), div(ts_std(returns, 20), ts_std(returns, 5))))"),
    # F4: 趋势确认 — 中波动量趋势
    ("v36_trend_conf",
     "rank(mul(ts_mean(returns, 10), div(ts_std(returns, 10), ts_mean(ts_std(returns, 20), 10))))"),
]


def main():
    import argparse
    parser = argparse.ArgumentParser(description="v36 reversal + break factor")
    parser.add_argument("--pool", default="csi500", choices=["csi500","hs300","csi1000","csi2000"])
    parser.add_argument("--horizon", type=int, default=5, choices=[3,5,10,20])
    parser.add_argument("--start", default="2023-01-01")
    parser.add_argument("--end", default="2026-06-30")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    print("=" * 72)
    print("  A+ Mining v36 — Reversal + Breakthrough (s20)")
    print(f"  {args.pool} | h={args.horizon} | {args.start} ~ {args.end}")
    print(f"  {len(EXPRESSIONS)} factors, theme=short-term-reversal+breakthrough")
    print("=" * 72)

    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider
    dp = DataProvider()
    ev = Evaluator(data_provider=dp, universe=args.pool, start_date=args.start,
                   end_date=args.end, horizon=args.horizon, use_mock_fallback=True)
    formulas = [e[1] for e in EXPRESSIONS]
    names = [e[0] for e in EXPRESSIONS]

    # Verify: no classical low-vol components (negate(ts_std...))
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
            "turnover": float(m.get("turnover", 1.0) or 1.0),
            "metric_path": m.get("metric_path", "mock"),
        })
    out_path = os.path.join(
        OUTPUT_DIR,
        f"aplus_mining_v36_s20_reversal_break_{args.pool}_h{args.horizon}.json",
    )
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
    print(f"\n  ═══ {args.pool} h={args.horizon} ═══ [{elapsed:.1f}s] (mock={mock_count})")
    for d in output_results:
        ic = d["rank_ic"]
        sig = (" ★" if abs(ic) > 0.03 and d["ic_ir"] > 0.10
               else " ☆" if abs(ic) > 0.02 and d["ic_ir"] > 0.05
               else "")
        print(f"  {d['name'][:35]:<36s} IC={ic:>+7.4f} IR={d['ic_ir']:>+7.4f} "
              f"S={d['sharpe']:>+7.4f}{'*' if d['metric_path']=='mock' else ' '}{sig}")

    effective = [r for r in real_results if abs(r["rank_ic"]) > 0.02]
    good = [r for r in real_results if abs(r["rank_ic"]) > 0.03 and r["ic_ir"] > 0.10]
    top5 = real_results[:5]
    print(f"  Effective: {len(effective)}/{len(real_results)}  "
          f"Good: {len(good)}  LowVol=0:✓")
    if top5:
        print(f"  TOP5:")
        for d in top5:
            print(f"    {d['name'][:30]:<32s} IC={d['rank_ic']:>+7.4f} "
                  f"IR={d['ic_ir']:>+7.4f} S={d['sharpe']:>+7.4f} "
                  f"Turn={d['turnover']:>6.4f}")
    print(f"  Saved: {out_path}")


if __name__ == "__main__":
    main()
