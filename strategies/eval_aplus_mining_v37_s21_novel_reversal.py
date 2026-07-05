#!/usr/bin/env python3
"""A+ Factor Mining v37 — 新型反转因子探索 (s21)

基于v35+v36的实证发现，探索全新因子方向：
- A: 多窗口反转 (Multi-window Reversal)
- B: 价格位置反转 (Price Position)
- C: 波动率结构 (Volatility Structure)
- D: 连续形态 (Consecutive Patterns)
- E: 量价复合 (Volume-Price Composites)
- F: 趋势延续 (Momentum Continuation)
"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

EXPRESSIONS = [
    # ════════════════════════════════════
    # A. 多窗口反转 (Multi-window Reversal)
    # ════════════════════════════════════
    # A1: 10日纯反转 (比5日更强, 确认了单调性)
    ("v37_reversal_10",
     "rank(negate(ts_mean(returns, 10)))"),
    # A2: 10日反转+10日高波
    ("v37_reversal_10_vol",
     "rank(mul(negate(ts_mean(returns, 10)), ts_std(returns, 10)))"),
    # A3: 5日反转+10日高波 (跨窗口组合)
    ("v37_reversal_5_10",
     "rank(mul(negate(ts_mean(returns, 5)), ts_std(returns, 10)))"),
    # A4: 3日反转+10日高波
    ("v37_reversal_3_10",
     "rank(mul(negate(ts_mean(returns, 3)), ts_std(returns, 10)))"),

    # ════════════════════════════════════
    # B. 价格位置反转 (Price Position Reversal)
    # ════════════════════════════════════
    # B1: 价格在10日区间低位 × 反转
    ("v37_range_low_reversal",
     "rank(mul(negate(ts_mean(returns, 5)), div(sub(close, ts_min(low, 10)), sub(ts_max(high, 10), ts_min(low, 10)))))"),
    # B2: 价格在10日区间低位 × 高波 (无需returns分方向)
    ("v37_range_low_vol",
     "rank(mul(div(sub(close, ts_min(low, 10)), sub(ts_max(high, 10), ts_min(low, 10))), ts_std(returns, 5)))"),

    # ════════════════════════════════════
    # C. 波动率结构 (Volatility Structure)
    # ════════════════════════════════════
    # C1: 波动率加速+反转 (恐慌加剧→反转信号)
    ("v37_vol_accel_reversal",
     "rank(mul(negate(ts_mean(returns, 5)), ts_delta(ts_std(returns, 5), 3)))"),
    # C2: 波动率比率+反转 (短期vs中期波动)
    ("v37_vol_ratio_reversal",
     "rank(mul(negate(ts_mean(returns, 10)), div(ts_std(returns, 5), ts_std(returns, 10))))"),
    # C3: 10日反转+5日高波 (短波搭配)
    ("v37_vol_short_reversal",
     "rank(mul(negate(ts_mean(returns, 10)), ts_std(returns, 5)))"),

    # ════════════════════════════════════
    # D. 连续形态 (Consecutive Patterns)
    # ════════════════════════════════════
    # D1: 连跌天数×放量 (连跌放量=反转确认)
    ("v37_consec_loss_vol",
     "rank(mul(ts_sum(sign(negate(returns)), 5), div(volume, ts_mean(volume, 20))))"),
    # D2: 阴阳线收益比 (10日空头收益/多头收益)
    ("v37_bear_bull_ratio",
     "rank(div(ts_sum(max(negate(returns), 0), 10), ts_sum(max(returns, 0), 10)))"),
    # D3: 最大回撤×连跌天数 (深度+广度=超卖)
    ("v37_drawdown_depth",
     "rank(mul(negate(ts_min(returns, 10)), ts_sum(sign(negate(returns)), 5)))"),
    # D4: 下跌天数占比 (10日中有多少日下跌)
    ("v37_down_day_ratio",
     "rank(ts_mean(sign(negate(returns)), 10))"),

    # ════════════════════════════════════
    # E. 量价复合 (Volume-Price Composites)
    # ════════════════════════════════════
    # E1: 反转×区间×放量三重确认
    ("v37_triple_reversal",
     "rank(mul(mul(negate(ts_mean(returns, 5)), ts_mean(div(sub(high, low), close), 5)), div(volume, ts_mean(volume, 20))))"),
    # E2: 反转×量价负相关 (放量下跌=吸筹)
    ("v37_corr_reversal",
     "rank(mul(negate(ts_mean(returns, 5)), ts_corr(returns, volume, 10)))"),
    # E3: 10日反转×10日收盘位置 (收在低位的反转更强)
    ("v37_close_position_reversal",
     "rank(mul(negate(ts_mean(returns, 10)), ts_mean(div(sub(close, low), sub(high, low)), 10)))"),

    # ════════════════════════════════════
    # F. 趋势延续 (Momentum Continuation)
    # ════════════════════════════════════
    # F1: 趋势+波动加速 (价格加速+波动加剧=趋势加强)
    ("v37_mom_vol_accel",
     "rank(mul(ts_mean(returns, 10), ts_delta(ts_std(returns, 5), 3)))"),
    # F2: 趋势+放量确认 (放量上涨=趋势健康)
    ("v37_mom_vol_conf",
     "rank(mul(ts_mean(returns, 10), div(volume, ts_mean(volume, 20))))"),
    # F3: 趋势+突破 (突破前高=趋势确认)
    ("v37_mom_break",
     "rank(mul(ts_mean(returns, 10), div(sub(close, ts_max(high, 10)), ts_std(close, 10))))"),
    # F4: 趋势+收盘位置 (强者恒强, 收在高位)
    ("v37_mom_close_position",
     "rank(mul(ts_mean(returns, 10), ts_mean(div(sub(close, low), sub(high, low)), 5)))"),
]


def main():
    import argparse
    parser = argparse.ArgumentParser(description="v37 novel reversal factors")
    parser.add_argument("--pool", default="csi500", choices=["csi500","hs300","csi1000","csi2000"])
    parser.add_argument("--horizon", type=int, default=5, choices=[3,5,10,20])
    parser.add_argument("--start", default="2023-01-01")
    parser.add_argument("--end", default="2026-06-30")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    print("=" * 72)
    print("  A+ Mining v37 — Novel Reversal Factors (s21)")
    print(f"  {args.pool} | h={args.horizon} | {args.start} ~ {args.end}")
    print(f"  {len(EXPRESSIONS)} factors, themes=multi-window+position+pattern+composite")
    print("=" * 72)

    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider
    dp = DataProvider()
    ev = Evaluator(data_provider=dp, universe=args.pool, start_date=args.start,
                   end_date=args.end, horizon=args.horizon, use_mock_fallback=True)
    formulas = [e[1] for e in EXPRESSIONS]
    names = [e[0] for e in EXPRESSIONS]

    # Verify: no classical low-vol components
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
        f"aplus_mining_v37_s21_novel_reversal_{args.pool}_h{args.horizon}.json",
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
