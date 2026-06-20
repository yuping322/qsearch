#!/usr/bin/env python3
"""A+ Factor Mining v10 — RSI多周期、量价背离+大单资金确认、统计反转

Design:
- 3 themes using ONLY fields available from the loaded DataProvider
- ~35 expressions across the identified Gaps
- Available fields: close, volume, vwap, returns, amount, turnover_rate_f, volume_ratio,
  total_mv, circ_mv, buy_lg_vol, sell_lg_vol, net_mf_vol, net_mf_amount, rzye, pe, pb
"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Helper: base size/turnover filter using available fields ───
def G(sig):
    """Raw signal with small-cap + low-volume filter"""
    return "rank(zscore(" + sig + ") + zscore(negate(log(total_mv))) + zscore(negate(turnover_rate_f)))"

def H(sig_a, sig_b):
    """Two-signal composite with filter"""
    return "rank(zscore(" + sig_a + ") + zscore(" + sig_b + ") + zscore(negate(log(total_mv))) + zscore(negate(turnover_rate_f)))"

def RAW(sig):
    """Unfiltered raw signal"""
    return "rank(zscore(" + sig + "))"

EXPRESSIONS = [
    # ═══════════════════════════════════════════════════════════════
    # Theme 1: RSI多周期强势确认与趋势加速 (★★★★★ Gap最大)
    # ═══════════════════════════════════════════════════════════════
    # Only needs close + volume — both available from stock data

    # F1: 单周期RSI基础信号
    ("rsi_14",                  RAW("rsi(close, 14)")),
    ("rsi_7",                   RAW("rsi(close, 7)")),
    ("rsi_21",                  RAW("rsi(close, 21)")),

    # F2: RSI多周期差值 — 短中长期RSI背离
    ("rsi_7_14_diff",           RAW("negate(rsi(close, 7) - rsi(close, 14))")),
    ("rsi_7_21_diff",           RAW("negate(rsi(close, 7) - rsi(close, 21))")),
    ("rsi_14_21_diff",          RAW("negate(rsi(close, 14) - rsi(close, 21))")),

    # F3: RSI共振 — 多周期RSI之和
    ("rsi_7_14_sum",            RAW("rsi(close, 7) + rsi(close, 14) + rsi(close, 21)")),

    # F4: RSI趋势加速 — RSI的delta
    ("rsi_14_accel",            RAW("ts_delta(rsi(close, 14), 5)")),
    ("rsi_7_accel",             RAW("ts_delta(rsi(close, 7), 3)")),
    ("rsi_14_slope_neg",        RAW("negate(ts_delta(rsi(close, 14), 3))")),

    # F5: RSI趋势强度 — zscore of RSI
    ("rsi_14_trend",            RAW("ts_zscore(rsi(close, 14), 20)")),

    # F6: RSI均线平滑
    ("rsi_14_sma",              RAW("ts_mean(rsi(close, 14), 5)")),
    ("rsi_7_sma",               RAW("ts_mean(rsi(close, 7), 3)")),

    # F7: RSI + 成交量确认
    ("rsi_14_vol_boost",        RAW("mul(rsi(close, 14), div(volume, ts_mean(volume, 20)))")),
    ("rsi_7_vol_surf",          RAW("rank(rsi(close, 7)) * rank(div(volume, ts_mean(volume, 20)))")),

    # F8: RSI + 小市值过滤版
    ("rsi_7_14_diff_sm",        G("negate(rsi(close, 7) - rsi(close, 14))")),
    ("rsi_14_accel_sm",         G("ts_delta(rsi(close, 14), 5)")),
    ("rsi_14_trend_sm",         G("ts_zscore(rsi(close, 14), 20)")),

    # ═══════════════════════════════════════════════════════════════
    # Theme 3: 价量背离过滤与大单资金确认 (★★★★☆ vpd+大单未挖)
    # ═══════════════════════════════════════════════════════════════
    # Available: close, volume, vwap, returns, turnover_rate_f, volume_ratio,
    #            buy_lg_vol, sell_lg_vol, net_mf_vol, net_mf_amount

    # F9: 量价相关性变化 — 背离检测
    ("corr_rv_5",               RAW("negate(ts_corr(returns, volume, 5))")),
    ("corr_rv_10",              RAW("negate(ts_corr(returns, volume, 10))")),
    ("corr_rv_ratio_5_20",      RAW("ts_corr(returns, volume, 5) - ts_corr(returns, volume, 20)")),

    # F10: VPD价量背离 — 直接使用vpd算子
    ("vpd_10",                  RAW("negate(vpd(close, volume, 10))")),
    ("vpd_20",                  RAW("negate(vpd(close, volume, 20))")),
    ("vpd_5",                   RAW("negate(vpd(close, volume, 5))")),

    # F11: OBV资金流确认
    ("obv_ratio",               RAW("div(obv(close, volume), ts_mean(obv(close, volume), 20))")),

    # F12: OBV + 大单资金流复合
    ("obv_buy_lg",              H("zscore(div(obv(close, volume), ts_mean(obv(close, volume), 20)))", "zscore(buy_lg_vol)")),

    # F13: 大单资金流信号
    ("buy_lg_vol_raw",          RAW("buy_lg_vol")),
    ("net_mf_vol_raw",          RAW("net_mf_vol")),

    # F14: 大单资金流 + 量价协方差
    ("buy_lg_vol_corr_5",       RAW("negate(ts_corr(buy_lg_vol, returns, 5))")),
    ("buy_lg_vol_corr_10",      RAW("negate(ts_corr(buy_lg_vol, returns, 10))")),
    ("net_mf_vol_corr_5",       RAW("negate(ts_corr(net_mf_vol, returns, 5))")),

    # F15: 量价协方差方向变化
    ("cov_vr_delta_5",          RAW("negate(ts_delta(ts_cov(volume, returns, 5), 5))")),
    ("cov_vr_delta_10",         RAW("negate(ts_delta(ts_cov(volume, returns, 10), 5))")),

    # F16: VPD + 大单联合
    ("vpd_10_buy_lg",           H("negate(vpd(close, volume, 10))", "zscore(buy_lg_vol)")),
    ("vpd_20_netmf",            H("negate(vpd(close, volume, 20))", "zscore(net_mf_vol)")),

    # F17: 量价相关性斜率(加速度)
    ("corr_rv_5_slope",         RAW("negate(ts_delta(ts_corr(returns, volume, 5), 5))")),
    ("corr_rv_10_slope",        RAW("negate(ts_delta(ts_corr(returns, volume, 10), 5))")),

    # ═══════════════════════════════════════════════════════════════
    # Theme 2 (Revised): 纯统计反转因子 (★★★☆☆ 统计反转空白)
    # ═══════════════════════════════════════════════════════════════
    # Instead of forecast fields (no data), use pure statistical
    # reversal signals from available price/volume data

    # F18: 振幅反转 — 大振幅后的均值回归
    ("amplitude_5",             RAW("negate(div(high - low, close))")),
    ("amplitude_20",            RAW("negate(ts_mean(div(high - low, close), 5))")),

    # F19: 收益偏度反转 — 正偏→回归
    ("skew_20_rev",             RAW("negate(Skew(returns, 20))")),
    ("skew_10_rev",             RAW("negate(Skew(returns, 10))")),

    # F20: 峰度反转 — 尾部厚→回归
    ("kurt_20_rev",             RAW("Kurt(returns, 20)")),

    # F21: 极端成交量反转 — 天量后回归
    ("vol_surge_5",             RAW("negate(div(volume, ts_mean(volume, 5)))")),
    ("vol_surge_20",            RAW("negate(div(volume, ts_mean(volume, 20)))")),
    ("vol_zscore_20",           RAW("negate(ts_zscore(volume, 20))")),

    # F22: VWAP偏离反转 — 价格远离均价后回归
    ("vwap_dev_5",              RAW("negate(abs(div(close, vwap) - 1))")),
    ("vwap_dev_10",             RAW("negate(abs(div(close, ts_mean(close, 10)) - 1))")),

    # F23: 短期收益反转
    ("ret_rev_5",               RAW("negate(ts_mean(returns, 5))")),
    ("ret_rev_10",              RAW("negate(ts_mean(returns, 10))")),

    # F24: 价量背离 + 反转联合
    ("vpd_10_ret_rev",          H("negate(vpd(close, volume, 10))", "negate(ts_mean(returns, 5))")),
]

# Deduplicate
seen = set()
unique = []
for name, expr in EXPRESSIONS:
    if expr not in seen:
        seen.add(expr)
        unique.append((name, expr))
EXPRESSIONS = unique
print(f"Total unique expressions: {len(EXPRESSIONS)}")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi1000")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2025-06-01")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    print(f"Evaluating {len(EXPRESSIONS)} A+ v10 expressions on {args.pool} h={args.horizon}")
    print()
    for i, (name, expr) in enumerate(EXPRESSIONS):
        print(f"  [{i+1:02d}/{len(EXPRESSIONS)}] {name:<28s} = {expr}")

    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider

    t0 = time.time()
    dp = DataProvider()
    ev = Evaluator(data_provider=dp, universe=args.pool,
                   start_date=args.start, end_date=args.end,
                   horizon=args.horizon, use_mock_fallback=True)
    print(f"\nEvaluator init: {time.time()-t0:.1f}s")

    formulas = [e[1] for e in EXPRESSIONS]
    names = [e[0] for e in EXPRESSIONS]

    t0 = time.time()
    results = ev.batch_evaluate(formulas, stock_pool=args.pool, horizon=args.horizon, max_workers=args.workers)
    elapsed = time.time() - t0
    print(f"Batch evaluate {len(results)} formulas: {elapsed:.1f}s ({elapsed/len(results):.1f}s each)")

    output_results = []
    for i, entry in enumerate(results):
        m = entry.metrics if hasattr(entry, "metrics") else {}
        d = {
            "name": names[i],
            "expression": formulas[i],
            "rank_ic": m.get("rank_ic", 0) or 0,
            "ic_ir": m.get("ic_ir", 0) or 0,
            "sharpe": m.get("sharpe", 0) or 0,
            "turnover": m.get("turnover", 1.0) or 1.0,
            "metric_path": m.get("metric_path", "mock"),
        }
        output_results.append(d)

    out_path = os.path.join(OUTPUT_DIR, f"aplus_mining_v10_{args.pool}_h{args.horizon}.json")
    with open(out_path, "w") as ff:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "config": vars(args),
            "n_factors": len(output_results),
            "results": output_results
        }, ff, indent=2, ensure_ascii=False)

    output_results.sort(key=lambda r: -abs(r["rank_ic"]))
    print()
    print("=" * 80)
    print(f"  A+ Mining v10 Results: pool={args.pool} h={args.horizon}")
    print("=" * 80)
    print()
    print(f"  {'Factor':<30s} {'IC':<8s} {'IC_IR':<8s} {'Sharpe':<8s} {'TO':<8s} {'Path':<8s}")
    print(f"  {'─' * 76}")
    for d in output_results:
        path_mark = "\u2713" if d["metric_path"] == "full" else "~"
        print(f"  {path_mark} {d['name'][:28]:<29s} {d['rank_ic']:>+7.4f} {d['ic_ir']:>+7.4f} {d['sharpe']:>+7.4f} {d['turnover']:>7.4f} {d['metric_path']:<8s}")

    # Summary by sub-theme
    print()
    print("─" * 40)
    print("  Sub-Theme Summary")
    print("─" * 40)

    sub_themes = {
        "T1 RSI基础": [d for d in output_results if d["name"].startswith(("rsi_7", "rsi_14", "rsi_21")) and "sm" not in d["name"]],
        "T1 RSI复合": [d for d in output_results if d["name"].startswith(("rsi_7_14", "rsi_14_accel", "rsi_14_trend", "rsi_7_accel", "rsi_14_slope", "rsi_7_sma", "rsi_14_sma"))],
        "T1 RSI+量": [d for d in output_results if d["name"].startswith(("rsi_14_vol", "rsi_7_vol"))],
        "T1 RSI小盘": [d for d in output_results if d["name"].endswith("_sm")],
        "T3 量价协方": [d for d in output_results if d["name"].startswith(("corr_rv", "cov_vr", "corr_cov"))],
        "T3 VPD价量": [d for d in output_results if d["name"].startswith("vpd_")],
        "T3 OBV": [d for d in output_results if d["name"].startswith("obv_")],
        "T3 大单资金": [d for d in output_results if d["name"].startswith(("buy_lg", "net_mf"))],
        "T2 振幅反转": [d for d in output_results if d["name"].startswith("amplitude")],
        "T2 偏度峰度": [d for d in output_results if d["name"].startswith(("skew", "kurt"))],
        "T2 成交量反转": [d for d in output_results if d["name"].startswith("vol_surge")],
        "T2 VWAP偏离": [d for d in output_results if d["name"].startswith("vwap_dev")],
        "T2 收益反转": [d for d in output_results if d["name"].startswith("ret_rev")],
    }
    for st_name, st_results in sub_themes.items():
        if not st_results:
            continue
        st_results.sort(key=lambda r: -abs(r["rank_ic"]))
        full_count = sum(1 for d in st_results if d["metric_path"] == "full")
        print(f"\n  {st_name} ({len(st_results)} items, {full_count} full):")
        for d in st_results[:3]:
            path_mark = "\u2713" if d["metric_path"] == "full" else "~"
            print(f"    {path_mark} {d['name'][:22]:<23s} IC={d['rank_ic']:>+7.4f}  IR={d['ic_ir']:>+7.4f}  Sharpe={d['sharpe']:>+7.4f}")

    full_pass = sum(1 for d in output_results if d["metric_path"] in ("full",) and abs(d["rank_ic"]) >= 0.02)
    ic_pass = sum(1 for d in output_results if d["metric_path"] == "ic_approx" and abs(d["rank_ic"]) >= 0.02)
    tier1 = sum(1 for d in output_results if d["metric_path"] == "full" and abs(d["rank_ic"]) >= 0.15)
    tier2 = sum(1 for d in output_results if d["metric_path"] == "full" and abs(d["rank_ic"]) >= 0.10)
    print()
    print(f"  Full path passed (|IC|>=0.02): {full_pass}/{len(output_results)}")
    print(f"  ic_approx passed (|IC|>=0.02): {ic_pass}/{len(output_results)}")
    print(f"  Tier 1 full (IC>=0.15): {tier1}")
    print(f"  Tier 2 full (IC>=0.10): {tier2}")
    print(f"  Saved: {out_path}")

    # Best findings
    print()
    print("=" * 80)
    print("  Top 10 Factors (by |rank_ic|)")
    print("=" * 80)
    for d in output_results[:10]:
        print(f"  {d['name'][:28]:<28s} IC={d['rank_ic']:>+7.4f} IR={d['ic_ir']:>+7.4f} Sharpe={d['sharpe']:>+7.4f} [{d['metric_path'][:7]}] {d['expression'][:60]}")

if __name__ == "__main__":
    main()
