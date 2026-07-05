#!/usr/bin/env python3
"""A+ Factor Mining v35 — 高波动高收益短期因子 (s19)"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

EXPRESSIONS = [
    # A. 放量动量
    ("v35_vol_ratio_mom",
     "rank(mul(div(volume, ts_mean(volume, 20)), ts_mean(returns, 5)))"),
    ("v35_vol_surge_strength",
     "rank(ts_mean(mul(returns, div(volume, ts_mean(volume, 20))), 5))"),
    ("v35_vol_resonance",
     "rank(mul(ts_corr(returns, volume, 5), ts_mean(returns, 5)))"),
    ("v35_vol_ratio_accel",
     "rank(mul(ts_delta(div(volume, ts_mean(volume, 20)), 3), ts_mean(returns, 5)))"),
    # B. 价格加速度
    ("v35_ret_accel_3",
     "rank(ts_delta(ts_mean(returns, 5), 3))"),
    ("v35_ret_accel_5",
     "rank(ts_delta(ts_mean(returns, 10), 5))"),
    ("v35_range_expand_mom",
     "rank(mul(ts_delta(ts_mean(div(sub(high, low), close), 5), 3), ts_mean(returns, 5)))"),
    ("v35_vol_jump_mom",
     "rank(mul(ts_delta(ts_std(returns, 5), 3), ts_mean(returns, 5)))"),
    # C. 趋势强度
    ("v35_sharpe_strength_5",
     "rank(mul(div(ts_mean(returns, 5), ts_std(returns, 5)), ts_mean(returns, 5)))"),
    ("v35_sharpe_mom_10",
     "rank(div(ts_mean(returns, 10), ts_std(returns, 10)))"),
    ("v35_vol_adj_mom",
     "rank(mul(ts_mean(returns, 5), div(ts_std(returns, 5), ts_std(returns, 20))))"),
    ("v35_vol_expand_mom",
     "rank(mul(ts_mean(returns, 5), div(ts_std(returns, 20), ts_mean(ts_std(returns, 60), 20))))"),
    # D. 突破信号
    ("v35_new_high_5d",
     "rank(div(sub(close, ts_max(high, 5)), ts_std(close, 20)))"),
    ("v35_breakout_vol_conf",
     "rank(mul(div(sub(close, ts_max(high, 10)), ts_std(close, 10)), div(volume, ts_mean(volume, 20))))"),
    ("v35_vol_break_combo",
     "rank(mul(mul(div(volume, ts_mean(volume, 20)), div(sub(close, ts_max(high, 5)), ts_std(close, 20))), ts_mean(returns, 5)))"),
    # E. 连续K线模式
    ("v35_consec_up_net",
     "rank(ts_sum(sign(returns), 5))"),
    ("v35_range_vol_synergy",
     "rank(mul(mul(ts_mean(div(sub(high, low), close), 5), div(volume, ts_mean(volume, 20))), ts_mean(returns, 5)))"),
    ("v35_candle_body_mom",
     "rank(ts_mean(mul(div(sub(close, open), sub(high, low)), returns), 5))"),
    # F. 高波×方向
    ("v35_highvol_mom_5",
     "rank(mul(ts_mean(returns, 5), ts_std(returns, 5)))"),
    ("v35_highvol_mom_10",
     "rank(mul(ts_mean(returns, 10), ts_std(returns, 10)))"),
    ("v35_highvol_mom_3",
     "rank(mul(ts_mean(returns, 3), ts_std(returns, 5)))"),
    ("v35_ret_amplitude",
     "rank(mul(ts_mean(returns, 5), ts_mean(div(sub(high, low), close), 5)))"),
    ("v35_vshape_reversal",
     "rank(mul(negate(ts_min(returns, 5)), div(volume, ts_mean(volume, 20))))"),
    ("v35_range_accel_mom",
     "rank(mul(ts_delta(ts_std(div(sub(high, low), close), 10), 5), ts_mean(returns, 5)))"),
]


def main():
    import argparse
    parser = argparse.ArgumentParser(description="v35 highvol return factor")
    parser.add_argument("--pool", default="csi500", choices=["csi500","hs300","csi1000","csi2000"])
    parser.add_argument("--horizon", type=int, default=5, choices=[3,5,10,20])
    parser.add_argument("--start", default="2023-01-01")
    parser.add_argument("--end", default="2026-06-30")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    print("=" * 72)
    print("  A+ Mining v35 — HighVol HighReturn Short-term (s19)")
    print(f"  {args.pool} | h={args.horizon} | {args.start} ~ {args.end}")
    print(f"  {len(EXPRESSIONS)} factors, ZERO low-vol components")
    print("=" * 72)

    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider
    dp = DataProvider()
    ev = Evaluator(data_provider=dp, universe=args.pool, start_date=args.start, end_date=args.end, horizon=args.horizon, use_mock_fallback=True)
    formulas = [e[1] for e in EXPRESSIONS]
    names = [e[0] for e in EXPRESSIONS]
    lowvol_count = sum(1 for e in formulas if "negate(ts_std" in e)
    assert lowvol_count == 0, f"FATAL: {lowvol_count} lowvol components!"

    t0 = time.time()
    results = ev.batch_evaluate(formulas, stock_pool=args.pool, horizon=args.horizon, max_workers=args.workers)
    elapsed = time.time() - t0
    output_results = []
    for i, entry in enumerate(results):
        m = entry.metrics if hasattr(entry, "metrics") else {}
        output_results.append({"name": names[i], "expression": formulas[i], "rank_ic": float(m.get("rank_ic",0) or 0), "ic_ir": float(m.get("ic_ir",0) or 0), "sharpe": float(m.get("sharpe",0) or 0), "turnover": float(m.get("turnover",1.0) or 1.0), "metric_path": m.get("metric_path","mock")})
    out_path = os.path.join(OUTPUT_DIR, f"aplus_mining_v35_s19_highvol_mom_{args.pool}_h{args.horizon}.json")
    with open(out_path, "w") as f:
        json.dump({"generated_at": datetime.now().isoformat(), "config": vars(args), "n_factors": len(output_results), "results": output_results}, f, indent=2, ensure_ascii=False)
    output_results.sort(key=lambda r: -abs(r["rank_ic"]))
    real_results = [r for r in output_results if r["metric_path"] != "mock"]
    mock_count = sum(1 for r in output_results if r["metric_path"] == "mock")
    print(f"\n  ═══ {args.pool} h={args.horizon} ═══ [{elapsed:.1f}s] (mock={mock_count})")
    for d in output_results:
        ic = d["rank_ic"]
        sig = " ★" if abs(ic) > 0.03 and d["ic_ir"] > 0.10 else (" ☆" if abs(ic) > 0.02 and d["ic_ir"] > 0.05 else "")
        print(f"  {d['name'][:35]:<36s} IC={ic:>+7.4f} IR={d['ic_ir']:>+7.4f} S={d['sharpe']:>+7.4f}{'*' if d['metric_path']=='mock' else ' '}{sig}")
    effective = [r for r in real_results if abs(r["rank_ic"]) > 0.02]
    good = [r for r in real_results if abs(r["rank_ic"]) > 0.03 and r["ic_ir"] > 0.10]
    top5 = real_results[:5]
    print(f"  Effective: {len(effective)}/{len(real_results)}  Good: {len(good)}  LowVol=0:✓")
    if top5:
        print(f"  TOP5:")
        for d in top5:
            print(f"    {d['name'][:30]:<32s} IC={d['rank_ic']:>+7.4f} IR={d['ic_ir']:>+7.4f} S={d['sharpe']:>+7.4f} Turn={d['turnover']:>6.4f}")
    print(f"  Saved: {out_path}")

if __name__ == "__main__":
    main()
