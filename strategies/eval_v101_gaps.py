#!/usr/bin/env python3
"""A+ Factor Mining v10.1 — 缺口填充: 动量/低波/行业中性/极端反转

PURPOSE: Fill remaining gaps in the 5 economic perspectives:
1. 动量 — Pure momentum (20d, 60d), risk-adjusted, industry-neutral
2. 低波 — Return volatility, amplitude volatility, risk-adjusted return
3. 反转 — Industry-neutral reversal, extreme reversal (max/min returns)
4. 量价 — Momentum + volume confirmation combos
5. RSI — Industry-neutral RSI combos

Key hypotheses from v10 findings:
- amplitude_20 is the single best individual factor (IC=0.084, delta=0.008 cross-pool)
- VPD divergence only works on csi1000 (small-mid cap phenomenon)
- Small-cap filter (total_mv + turnover) helps on csi1000 but hurts on hs300
- Pure momentum at longer horizons (20d, 60d) was NEVER tested
"""

import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ── Helper functions ───
def Z(sig):
    return "zscore(" + sig + ")"

def R(sig):
    return "rank(zscore(" + sig + "))"

def ZSUM(*sigs):
    inner = " + ".join(Z(s) for s in sigs)
    return R(inner)

def ZSUM_FILTER(*sigs):
    inner = " + ".join(Z(s) for s in sigs) + " + zscore(negate(log(total_mv))) + zscore(negate(turnover_rate_f))"
    return R(inner)

# ── Pre-defined building blocks ───
AMP_20       = "negate(ts_mean(div(high - low, close), 5))"
VWAP_DEV_10  = "negate(abs(div(close, ts_mean(close, 10)) - 1))"
RET_REV_5    = "negate(ts_mean(returns, 5))"
RSI_7_14_DIFF = "negate(rsi(close, 7) - rsi(close, 14))"
VPD_10       = "negate(vpd(close, volume, 10))"

# New building blocks
MOM_20  = "ts_mean(returns, 20)"
MOM_60  = "ts_mean(returns, 60)"
LV_20   = "negate(ts_std(returns, 20))"
LV_60   = "negate(ts_std(returns, 60))"
LV_AMP  = "negate(ts_std(div(high - low, close), 20))"
RET_RISK_20 = "div(ts_mean(returns, 20), ts_std(returns, 20))"
MAX_RET_20  = "negate(ts_max(returns, 20))"
MIN_RET_20  = "negate(ts_min(returns, 20))"
OBV_RATIO   = "div(obv(close, volume), ts_mean(obv(close, volume), 20))"
NET_MF_VOL  = "net_mf_vol"

EXPRESSIONS = [
    # ── Family 1: Pure Momentum ──
    ("mom_20",                      R(MOM_20)),
    ("mom_60",                      R(MOM_60)),
    ("mom_20_sm",                   R(Z(MOM_20) + " + " + Z("negate(log(total_mv))") + " + " + Z("negate(turnover_rate_f)"))),
    ("mom_20_voladj",               R(RET_RISK_20)),
    ("mom_20_indneu",               R("indneutralize(" + MOM_20 + ", industry)")),

    # ── Family 2: Momentum + Reversal Hybrid ──
    ("mom_rev_20_5",                ZSUM(MOM_20, RET_REV_5)),
    ("mom_rev_20_10",               ZSUM(MOM_20, "negate(ts_mean(returns, 10))")),
    ("mom_rev_60_5",                ZSUM(MOM_60, RET_REV_5)),
    ("mom_rev_20_amp",              ZSUM(MOM_20, AMP_20)),
    ("mom_rev_20_vwap",             ZSUM(MOM_20, VWAP_DEV_10)),
    ("mom_rev_20_rsi",              ZSUM(MOM_20, RSI_7_14_DIFF)),
    ("mom_rev_all",                 ZSUM(MOM_20, AMP_20, VWAP_DEV_10, RET_REV_5)),

    # ── Family 3: Low Volatility ──
    ("lv_20",                       R(LV_20)),
    ("lv_60",                       R(LV_60)),
    ("lv_amp",                      R(LV_AMP)),
    ("lv_retadj_20",                R(RET_RISK_20)),
    ("lv_amp_retadj",               R(Z(LV_AMP) + " + " + Z(RET_RISK_20))),

    # ── Family 4: Industry-Neutral Reversal ──
    ("ind_amp_vwap",                ZSUM("indneutralize(" + AMP_20 + ", industry)", "indneutralize(" + VWAP_DEV_10 + ", industry)")),
    ("ind_amp_ret5",                ZSUM("indneutralize(" + AMP_20 + ", industry)", "indneutralize(" + RET_REV_5 + ", industry)")),
    ("ind_amp_vwap_ret5",           ZSUM("indneutralize(" + AMP_20 + ", industry)", "indneutralize(" + VWAP_DEV_10 + ", industry)", "indneutralize(" + RET_REV_5 + ", industry)")),
    ("ind_rsi_amp",                 ZSUM("indneutralize(" + RSI_7_14_DIFF + ", industry)", "indneutralize(" + AMP_20 + ", industry)")),
    ("ind_amp",                     R("indneutralize(" + AMP_20 + ", industry)")),

    # ── Family 5: Extreme Reversal ──
    ("rev_max_20",                  R(MAX_RET_20)),
    ("rev_min_20",                  R(MIN_RET_20)),
    ("rev_extreme_20",              R("negate(ts_max(returns, 20) - ts_min(returns, 20))")),
    ("rev_amp_max",                 ZSUM(AMP_20, MAX_RET_20)),
    ("rev_extreme_vwap",            ZSUM(MAX_RET_20, VWAP_DEV_10)),

    # ── Family 6: Momentum + Volume Confirmation ──
    ("mom_vol_20",                  ZSUM(MOM_20, OBV_RATIO)),
    ("mom_vol_20_vpd",              ZSUM(MOM_20, VPD_10)),
    ("mom_vol_20_netmf",            ZSUM(MOM_20, NET_MF_VOL)),

    # ── Family 7: New RSI Combinations ──
    ("rsi_amp_ind",                 ZSUM("indneutralize(" + RSI_7_14_DIFF + ", industry)", "indneutralize(" + AMP_20 + ", industry)")),
    ("rsi_mom_20",                  ZSUM(RSI_7_14_DIFF, MOM_20)),
    ("rsi_lv_20",                   "rank(zscore(" + RSI_7_14_DIFF + ") * zscore(" + LV_20 + "))"),

    # ── Family 8: Mega Composites ──
    ("mega_rev_mom",                ZSUM(AMP_20, VWAP_DEV_10, RET_REV_5, MOM_20)),
    ("mega_rev_lv",                 ZSUM(AMP_20, VWAP_DEV_10, RET_REV_5, LV_20)),
    ("mega_ind_all",                ZSUM("indneutralize(" + AMP_20 + ", industry)", "indneutralize(" + VWAP_DEV_10 + ", industry)", "indneutralize(" + RET_REV_5 + ", industry)")),

    # ── Family 9: Money Flow Combos ──
    ("mf_amp",                      ZSUM(NET_MF_VOL, AMP_20)),
    ("mf_ret5",                     ZSUM(NET_MF_VOL, RET_REV_5)),
    ("mf_vwap",                     ZSUM(NET_MF_VOL, VWAP_DEV_10)),
    ("mf_amp_vwap",                 ZSUM(NET_MF_VOL, AMP_20, VWAP_DEV_10)),

    # ── Family 10: 量价背离 at different scales ──
    ("corr_rv_20",                  "rank(zscore(negate(ts_corr(returns, volume, 20))))"),
    ("corr_rv_5_delta",             "rank(zscore(negate(ts_delta(ts_corr(returns, volume, 5), 5))))"),
]

# Deduplicate
seen = set()
unique = []
for name, expr in EXPRESSIONS:
    normalized = expr.replace(" ", "")
    if normalized not in seen:
        seen.add(normalized)
        unique.append((name, expr))
EXPRESSIONS = unique
print(f"Total unique v10.1 gap-filling expressions: {len(EXPRESSIONS)}")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi1000", choices=["csi1000", "csi500", "hs300"])
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2025-06-01")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    print(f"Evaluating {len(EXPRESSIONS)} v10.1 gap-filling factors on {args.pool} h={args.horizon}")
    print()
    for i, (name, expr) in enumerate(EXPRESSIONS):
        print(f"  [{i+1:02d}/{len(EXPRESSIONS)}] {name:<32s}")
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

    formulas = [e[1] for e in EXPRESSIONS]
    names = [e[0] for e in EXPRESSIONS]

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

    out_path = os.path.join(OUTPUT_DIR, f"v101_gaps_{args.pool}_h{args.horizon}.json")
    with open(out_path, "w") as ff:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "config": vars(args),
            "n_factors": len(output_results),
            "results": output_results
        }, ff, indent=2, ensure_ascii=False)

    output_results.sort(key=lambda r: -abs(r["rank_ic"]))

    print("=" * 100)
    print(f"  v10.1 Gap-Filling Results: pool={args.pool} h={args.horizon}")
    print("=" * 100)
    print()
    print(f"  {'Family':<14s} {'Factor':<30s} {'IC':>9s} {'IC_IR':>9s} {'Sharpe':>9s} {'TO':>7s} {'Path':<7s}")
    print(f"  {'─' * 85}")

    families = {
        "mom_":    "Momentum",
        "mom_rev": "MomRev",
        "lv_":     "LowVol",
        "ind_":    "IndNeut",
        "rev_":    "Reversal",
        "rsi_":    "RSI",
        "mega_":   "Mega",
        "mf_":     "MoneyFlow",
        "corr_":   "CorrVol",
    }

    for d in output_results:
        path_mark = "\u2713" if d["metric_path"] == "full" else "~"
        fam = "Other"
        for prefix, label in families.items():
            if d["name"].startswith(prefix):
                fam = label
                break
        print(f"  {fam:<14s} {d['name'][:28]:<30s} {d['rank_ic']:>+8.4f} {d['ic_ir']:>+8.4f} {d['sharpe']:>+8.4f} {d['turnover']:>6.2f} {path_mark:<1s} {d['metric_path'][:7]}")

    full_pass = sum(1 for d in output_results if d["metric_path"] == "full" and abs(d["rank_ic"]) >= 0.02)
    ic_pass = sum(1 for d in output_results if d["metric_path"] == "ic_approx" and abs(d["rank_ic"]) >= 0.02)
    tier2 = sum(1 for d in output_results if d["metric_path"] == "full" and abs(d["rank_ic"]) >= 0.10)
    tier3 = sum(1 for d in output_results if d["metric_path"] == "full" and abs(d["rank_ic"]) >= 0.08)

    print()
    print(f"  Full path passed (|IC|>=0.02): {full_pass}/{len(output_results)}")
    print(f"  ic_approx passed (|IC|>=0.02): {ic_pass}/{len(output_results)}")
    print(f"  Tier 2 full (IC>=0.10): {tier2}")
    print(f"  Tier 3 full (IC>=0.08): {tier3}")
    print(f"  Saved: {out_path}")

    print()
    print("=" * 100)
    print("  Top 15 Gap-Filling Factors (by |rank_ic|)")
    print("=" * 100)
    for d in output_results[:15]:
        print(f"  {d['name'][:28]:<28s} IC={d['rank_ic']:>+7.4f} IR={d['ic_ir']:>+7.4f} Sharpe={d['sharpe']:>+7.4f} [{d['metric_path'][:7]}]")

    print()
    print("─" * 50)
    print("  Key Gaps Status:")
    print("─" * 50)
    mom_factors = [d for d in output_results if d['name'].startswith('mom_') and d['metric_path'] == 'full']
    lv_factors = [d for d in output_results if d['name'].startswith('lv_') and d['metric_path'] == 'full']
    ind_factors = [d for d in output_results if d['name'].startswith('ind_') and d['metric_path'] == 'full']
    mf_factors = [d for d in output_results if d['name'].startswith('mf_') and d['metric_path'] == 'full']

    if mom_factors:
        best_mom = max(mom_factors, key=lambda x: abs(x['rank_ic']))
        print(f"  ★ 动量: best={best_mom['name']} IC={best_mom['rank_ic']:+.4f}")
    else:
        print(f"  ☆ 动量: 无通过因子")

    if lv_factors:
        best_lv = max(lv_factors, key=lambda x: abs(x['rank_ic']))
        print(f"  ★ 低波: best={best_lv['name']} IC={best_lv['rank_ic']:+.4f}")
    else:
        print(f"  ☆ 低波: 无通过因子")

    if ind_factors:
        best_ind = max(ind_factors, key=lambda x: abs(x['rank_ic']))
        print(f"  ★ 行业中性: best={best_ind['name']} IC={best_ind['rank_ic']:+.4f}")
    else:
        print(f"  ☆ 行业中性: 无通过因子")

    if mf_factors:
        best_mf = max(mf_factors, key=lambda x: abs(x['rank_ic']))
        print(f"  ★ 资金流: best={best_mf['name']} IC={best_mf['rank_ic']:+.4f}")
    else:
        print(f"  ☆ 资金流: 无通过因子")


if __name__ == "__main__":
    main()
