#!/usr/bin/env python3
"""评估从 analysis_v2 迁移的新因子 (真实数据)"""
import sys, os, json, time, warnings
warnings.filterwarnings("ignore")
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)
sys.path.insert(0, os.path.join(SCRIPT_DIR, ".."))
os.environ.setdefault("QUANTGPT_CACHE_ROOT", "/Users/fengzhi/Downloads/git2/QuantGPT/data")

from qsearch.strategy._runner import run_mining

ALL_FACTORS = [
    # v1 — 第一轮 7 个
    ("clv_20",            "rank((close - low) / (high - low + 0.001))"),
    ("force_index_13",    "rank(ema(ts_delta(close, 1) * volume, 13))"),
    ("efficiency_ratio_20", "rank(abs(ts_delta(close, 20)) / ts_sum(abs(ts_delta(close, 1)), 20))"),
    ("max_drawdown_20",   "rank((close - ts_max(close, 20)) / ts_max(close, 20))"),
    ("breakout_strength_20", "rank(close / ts_max(ts_shift(close, 1), 19))"),
    ("parkinson_vol_20",  "rank(sqrt(ts_mean(power(log(high / low), 2), 20) / (4 * log(2))))"),
    ("cmf_20",            "rank(ts_sum(((close - low) - (high - close)) / (high - low + 0.001) * volume, 20) / ts_sum(volume, 20))"),
    # v2 — 第二轮 10 个
    ("bias_20",            "rank((close / ema(close, 20) - 1))"),
    ("volume_zscore_20",   "rank((volume - ts_mean(volume, 20)) / (ts_stddev(volume, 20) + 0.001))"),
    ("close_position_20",  "rank((close - ts_min(low, 20)) / (ts_max(high, 20) - ts_min(low, 20) + 0.001))"),
    ("momentum_accel",     "rank(ts_delta(close / ts_shift(close, 10), 5))"),
    ("reversal_10",        "rank(-(close / ts_shift(close, 10) - 1))"),
    ("close_open_ratio",   "rank(close / open)"),
    ("log_return_20",      "rank(ts_sum(log(close / ts_shift(close, 1)), 20))"),
    ("volatility_regime_20", "rank(ts_stddev(close, 20) / ts_mean(close, 20))"),
    ("volume_ma_ratio_20", "rank(volume / ts_mean(volume, 20))"),
    ("price_volume_corr_20", "rank(ts_corr(close, volume, 20))"),
]

V1_NAMES = set(n for n, _ in ALL_FACTORS[:7])

if __name__ == "__main__":
    print("=" * 70)
    print("  Eval: analysis_v2 -> QuantGPT 因子迁移 (csi500 h=5)")
    print("=" * 70)
    print(f"\n  总因子: {len(ALL_FACTORS)} 个 (v1=7, v2={len(ALL_FACTORS)-7})")
    print()

    for name, expr in ALL_FACTORS:
        print(f"    {name:<24} {expr[:60]}")
    print(flush=True)

    t0 = time.time()
    results = run_mining(
        ALL_FACTORS,
        pool="csi500",
        horizon=5,
        fast_mode=True,
        checkpoint=False,
        name="eval_analysis_v2",
        output_dir="output/research",
    )
    elapsed = time.time() - t0

    print(f"\n{'=' * 70}")
    print(f"  Done: {len(results)} factors in {elapsed:.1f}s")
    print(f"{'=' * 70}")
    print()
    print(f"  {'Factor':<24s} {'Grade':<8s} {'IC_IR':<9s} {'Rank_IC':<10s} {'Sharpe':<9s} 来源")
    print(f"  {'-' * 65}")
    results.sort(key=lambda r: r.sharpe if hasattr(r, 'sharpe') else 0, reverse=True)
    for r in results:
        d = r.to_dict() if hasattr(r, 'to_dict') else getattr(r, '__dict__', {})
        name = d.get('name', '?')
        grade = d.get('grade', '?')
        ic_ir = d.get('ic_ir', 0) or 0
        rank_ic = d.get('rank_ic', 0) or 0
        sharpe = d.get('sharpe', 0) or 0
        src = "v1" if name in V1_NAMES else "v2"
        print(f"  {name:<24s} {grade:<8s} {ic_ir:<+9.4f} {rank_ic:<+10.4f} {sharpe:<+9.4f}  {src}")

    output_path = os.path.join("output", "research", "eval_analysis_v2_results.json")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    output = [r.to_dict() if hasattr(r, 'to_dict') else r for r in results]
    with open(output_path, "w") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\n  已保存: {output_path}")
    print(f"  v1=第1轮(7)  v2=第2轮(10)")
