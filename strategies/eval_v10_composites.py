#!/usr/bin/env python3
"""A+ Factor Mining v10 — 复合因子验证 (Composite Factor Evaluation)

Purpose: Combine top v10 signals into composites and test IC improvement.
Also test hs300 cross-pool verification and new factor variations.

Design:
- Composite zscore factors combining top orthogonal signals
- New factor variations based on v10 learnings
- Across-pool validation (csi1000, csi500)
"""

import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ── Helper: composite builder functions ───
def Z(sig):
    """zscore wrapper"""
    return "zscore(" + sig + ")"

def R(sig):
    """rank wrapper"""
    return "rank(zscore(" + sig + "))"

def ZSUM(*sigs):
    """Simple zscore sum — rank(zscore(sig1) + zscore(sig2) + ... + zscore(sigN))"""
    inner = " + ".join(Z(s) for s in sigs)
    return R(inner)

def ZSUM_WITH_FILTER(*sigs):
    """zscore sum with small-cap + low-turnover filter"""
    inner = " + ".join(Z(s) for s in sigs) + " + zscore(negate(log(total_mv))) + zscore(negate(turnover_rate_f))"
    return R(inner)


# ── Core signal expressions (from v10 top results) ───
# These are the building blocks for composites

# Group A: Amplitude/Volatility Reversal (most robust signal, cross-pool IC=0.084)
AMP_20 = "negate(ts_mean(div(high - low, close), 5))"       # amplitude_20
AMP_5  = "negate(div(high - low, close))"                    # amplitude_5

# Group B: VWAP/Price Deviation Reversal (stable, cross-pool IC=0.052)
VWAP_DEV_10 = "negate(abs(div(close, ts_mean(close, 10)) - 1))"  # vwap_dev_10
VWAP_DEV_5  = "negate(abs(div(close, vwap) - 1))"                # vwap_dev_5

# Group C: VPD Divergence (strong on csi1000, attenuates on csi500)
VPD_10 = "negate(vpd(close, volume, 10))"                   # vpd_10
VPD_20 = "negate(vpd(close, volume, 20))"                   # vpd_20

# Group D: Short-term Return Reversal
RET_REV_5  = "negate(ts_mean(returns, 5))"                  # ret_rev_5
RET_REV_10 = "negate(ts_mean(returns, 10))"                  # ret_rev_10

# Group E: RSI Multi-period Diff (strong with small-cap filter)
RSI_7_14_DIFF = "negate(rsi(close, 7) - rsi(close, 14))"    # rsi_7_14_diff
RSI_14_ACCEL  = "ts_delta(rsi(close, 14), 5)"               # rsi_14_accel
RSI_14_TREND  = "ts_zscore(rsi(close, 14), 20)"             # rsi_14_trend

# Group F: Volume-based signals
OBV_RATIO  = "div(obv(close, volume), ts_mean(obv(close, volume), 20))"  # obv_ratio
VOL_SURGE_20 = "negate(div(volume, ts_mean(volume, 20)))"                 # vol_surge_20
VOL_ZSCORE_20 = "negate(ts_zscore(volume, 20))"                           # vol_zscore_20

# Group G: Large Order Money Flow
BUY_LG_VOL = "buy_lg_vol"                                    # buy_lg_vol_raw
NET_MF_VOL = "net_mf_vol"                                    # net_mf_vol_raw

# Group H: Volume-Price Correlation
CORR_RV_NEG_5 = "negate(ts_corr(returns, volume, 5))"        # corr_rv_5
COV_VR_DELTA_5 = "negate(ts_delta(ts_cov(volume, returns, 5), 5))"  # cov_vr_delta_5

# Group I: Distribution signals (from negative IC learnings)
# 高RSI+高成交量 = 出货信号
RSI_DISTRIBUTION = "zscore(rsi(close, 14)) * zscore(div(volume, ts_mean(volume, 20)))"
# 大单买入+高RSI = 主力出货
LARGE_BUY_DISTRIBUTION = "zscore(buy_lg_vol) * zscore(rsi(close, 14))"


# ── Composite Factor Definitions ───
COMPOSITES = [
    # ═════════════════════════════════════════════════════
    # Family 1: Pure Statistical Reversal Composites
    # Combines amplitude, VWAP deviation, and return reversal
    # Hypothesis: Multiple reversal signals should reinforce each other
    # ═════════════════════════════════════════════════════
    ("rev_amp_vwap",                    ZSUM(AMP_20, VWAP_DEV_10)),
    ("rev_amp_ret5",                    ZSUM(AMP_20, RET_REV_5)),
    ("rev_amp_vwap_ret5",               ZSUM(AMP_20, VWAP_DEV_10, RET_REV_5)),
    ("rev_amp_vwap_vol20",              ZSUM(AMP_20, VWAP_DEV_10, VOL_SURGE_20)),
    ("rev_all",                         ZSUM(AMP_20, VWAP_DEV_10, RET_REV_10, VOL_ZSCORE_20)),

    # ═════════════════════════════════════════════════════
    # Family 2: VPD Divergence + Confirmation
    # Combines VPD with money flow signals
    # ═════════════════════════════════════════════════════
    ("vpd_amp",                         ZSUM(VPD_10, AMP_20)),
    ("vpd_ret5",                        ZSUM(VPD_10, RET_REV_5)),
    ("vpd_netmf",                       ZSUM(VPD_10, NET_MF_VOL)),
    ("vpd_obv",                         ZSUM(VPD_10, OBV_RATIO)),
    ("vpd_corr_rv",                     ZSUM(VPD_10, CORR_RV_NEG_5)),
    ("vpd_super",                       ZSUM(VPD_10, NET_MF_VOL, CORR_RV_NEG_5)),

    # ═════════════════════════════════════════════════════
    # Family 3: RSI Trend + Reversal
    # RSI multi-period diff captures trend acceleration
    # Combined with reversal signals for an orthogonal mix
    # ═════════════════════════════════════════════════════
    ("rsi_amp",                         ZSUM(RSI_7_14_DIFF, AMP_20)),
    ("rsi_vwap",                        ZSUM(RSI_7_14_DIFF, VWAP_DEV_10)),
    ("rsi_vpd",                         ZSUM(RSI_7_14_DIFF, VPD_10)),
    ("rsi_ret5",                        ZSUM(RSI_7_14_DIFF, RET_REV_5)),
    ("rsi_amp_vwap",                    ZSUM(RSI_7_14_DIFF, AMP_20, VWAP_DEV_10)),

    # ═════════════════════════════════════════════════════
    # Family 4: V10 Super Composites — combine all top families
    # ═════════════════════════════════════════════════════
    ("super_rev_vpd",                   ZSUM(AMP_20, VWAP_DEV_10, VPD_10)),
    ("super_rev_rsi_vpd",               ZSUM(AMP_20, VWAP_DEV_10, RSI_7_14_DIFF, VPD_10)),
    ("super_all",                       ZSUM(AMP_20, VWAP_DEV_10, VPD_10, RET_REV_10, RSI_7_14_DIFF)),
    ("super_rev_obv",                   ZSUM(AMP_20, VWAP_DEV_10, OBV_RATIO)),

    # ═════════════════════════════════════════════════════
    # Family 5: Small-cap filtered versions of best composites
    # ═════════════════════════════════════════════════════
    ("rev_amp_vwap_sm",                 ZSUM_WITH_FILTER(AMP_20, VWAP_DEV_10)),
    ("rev_amp_vwap_ret5_sm",            ZSUM_WITH_FILTER(AMP_20, VWAP_DEV_10, RET_REV_5)),
    ("vpd_amp_sm",                      ZSUM_WITH_FILTER(VPD_10, AMP_20)),
    ("vpd_ret5_sm",                     ZSUM_WITH_FILTER(VPD_10, RET_REV_5)),
    ("rsi_amp_vwap_sm",                 ZSUM_WITH_FILTER(RSI_7_14_DIFF, AMP_20, VWAP_DEV_10)),
    ("super_rev_vpd_sm",                ZSUM_WITH_FILTER(AMP_20, VWAP_DEV_10, VPD_10)),
    ("super_rev_rsi_vpd_sm",            ZSUM_WITH_FILTER(AMP_20, VWAP_DEV_10, RSI_7_14_DIFF, VPD_10)),

    # ═════════════════════════════════════════════════════
    # Family 6: New signal discovery — Distribution & Negative IC exploitation
    # v10 found high RSI → negative IC (overbought reversal)
    # and buy_lg_vol → negative IC (large buy = distribution)
    # These negative signals can be valuable when used directly
    # ═════════════════════════════════════════════════════
    ("dist_rsi_vol_14",                 R(RSI_DISTRIBUTION)),
    ("dist_buy_rsi",                    R(LARGE_BUY_DISTRIBUTION)),
    ("dist_rsi_vol_amp",                ZSUM(RSI_DISTRIBUTION, CORR_RV_NEG_5)),

    # ═════════════════════════════════════════════════════
    # Family 7: New individual factor variations
    # ═════════════════════════════════════════════════════
    # Short-horizon reversal with amplitude confirmation
    ("rev_amp_ret5_comb",               R("mul(zscore(" + AMP_20 + "), zscore(" + RET_REV_5 + "))")),
    # VPD + covariance delta (both capture regime change)
    ("vpd_cov_vr",                      ZSUM(VPD_10, COV_VR_DELTA_5)),

    # Smart reversal: only reverse when amplitude is high
    ("rev_smart",                       R("mul(zscore(" + AMP_20 + "), zscore(negate(ts_mean(returns, 10))))")),

    # 统计反转组合: 振幅+偏度+峰度
    ("rev_stat",                        R("zscore(" + AMP_20 + ") + zscore(negate(ts_skewness(returns, 20))) + zscore(ts_kurtosis(returns, 20))")),
]


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi1000", choices=["csi1000", "csi500", "hs300"])
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2025-06-01")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    print(f"Evaluating {len(COMPOSITES)} v10 composite factors on {args.pool} h={args.horizon}")
    print()
    for i, (name, expr) in enumerate(COMPOSITES):
        print(f"  [{i+1:02d}/{len(COMPOSITES)}] {name:<32s}")
        print(f"       {expr}")
        print()

    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider

    t0 = time.time()
    dp = DataProvider()
    ev = Evaluator(data_provider=dp, universe=args.pool,
                   start_date=args.start, end_date=args.end,
                   horizon=args.horizon, use_mock_fallback=True)
    print(f"Evaluator init: {time.time()-t0:.1f}s")

    formulas = [e[1] for e in COMPOSITES]
    names = [e[0] for e in COMPOSITES]

    t0 = time.time()
    results = ev.batch_evaluate(formulas, stock_pool=args.pool, horizon=args.horizon, max_workers=args.workers)
    elapsed = time.time() - t0
    print(f"Batch evaluate {len(results)} formulas: {elapsed:.1f}s ({elapsed/len(results):.1f}s each)")
    print()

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

    out_path = os.path.join(OUTPUT_DIR, f"v10_composites_{args.pool}_h{args.horizon}.json")
    with open(out_path, "w") as ff:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "config": vars(args),
            "n_factors": len(output_results),
            "results": output_results
        }, ff, indent=2, ensure_ascii=False)

    # Sort and display
    output_results.sort(key=lambda r: -abs(r["rank_ic"]))

    print("=" * 90)
    print(f"  v10 Composite Results: pool={args.pool} h={args.horizon}")
    print("=" * 90)
    print()
    print(f"  {'Family':<12s} {'Factor':<30s} {'IC':>9s} {'IC_IR':>9s} {'Sharpe':>9s} {'TO':>8s} {'Path':<7s}")
    print(f"  {'─' * 85}")

    families = {
        "rev":   "Reversal",
        "vpd":   "VPD",
        "rsi":   "RSI",
        "super": "Super",
        "sm":    "SmallCap",
        "dist":  "Distrib",
    }

    for d in output_results:
        path_mark = "\u2713" if d["metric_path"] == "full" else "~"
        # Determine family
        fam = "Other"
        for prefix, label in families.items():
            if d["name"].startswith(prefix):
                fam = label
                break
        ic_str = f'{d["rank_ic"]:>+8.4f}'
        print(f"  {fam:<12s} {d['name'][:28]:<30s} {ic_str} {d['ic_ir']:>+8.4f} {d['sharpe']:>+8.4f} {d['turnover']:>7.2f} {path_mark:<1s} {d['metric_path'][:7]}")

    # Summary stats
    full_pass = sum(1 for d in output_results if d["metric_path"] == "full" and abs(d["rank_ic"]) >= 0.02)
    ic_pass = sum(1 for d in output_results if d["metric_path"] == "ic_approx" and abs(d["rank_ic"]) >= 0.02)
    tier1 = sum(1 for d in output_results if d["metric_path"] == "full" and abs(d["rank_ic"]) >= 0.15)
    tier2 = sum(1 for d in output_results if d["metric_path"] == "full" and abs(d["rank_ic"]) >= 0.10)

    print()
    print(f"  Full path passed (|IC|>=0.02): {full_pass}/{len(output_results)}")
    print(f"  ic_approx passed (|IC|>=0.02): {ic_pass}/{len(output_results)}")
    print(f"  Tier 1 full (IC>=0.15): {tier1}")
    print(f"  Tier 2 full (IC>=0.10): {tier2}")
    print(f"  Saved: {out_path}")

    # Top 15
    print()
    print("=" * 90)
    print("  Top 15 Factors (by |rank_ic|)")
    print("=" * 90)
    for d in output_results[:15]:
        print(f"  {d['name'][:28]:<28s} IC={d['rank_ic']:>+7.4f} IR={d['ic_ir']:>+7.4f} Sharpe={d['sharpe']:>+7.4f} [{d['metric_path'][:7]}]")

    # Best composite improvement over individual
    print()
    print("─" * 50)
    print("  Best Composites vs v10 Single Best (amplitude_20 IC=0.084)")
    print("─" * 50)
    best_ic = max(abs(d["rank_ic"]) for d in output_results if d["metric_path"] == "full")
    best_name = next((d["name"] for d in output_results if abs(d["rank_ic"]) == best_ic and d["metric_path"] == "full"), "?")
    improvement = (best_ic / 0.084 - 1) * 100
    print(f"  Best composite: {best_name} |IC|={best_ic:.4f} ({improvement:+.1f}% vs amplitude_20)")


if __name__ == "__main__":
    main()
