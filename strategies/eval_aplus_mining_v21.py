#!/usr/bin/env python3
"""A+ Factor Mining v21 — cross-operator combos + skew/kurt + turnover structure + valuation momentum + cross-sectional timing + ts_argmax/argmin.

Directions (6 thematic axes):
  1. decay_linear + ts_corr + indneutralize cross-operator combos
  2. Skew / Kurt tail-risk (left-tail premium, fat-tail premium)
  3. Turnover-rate multi-period delta / structure
  4. Valuation momentum — PE/PB rate of change (not static rank)
  5. Cross-sectional timing — group_rank / group_zscore
  6. TS_ArgMax / TS_ArgMin time-series momentum (new-high/new-low)
"""
import sys, os, json, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["QUANTGPT_EVAL_CACHE"] = "0"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "theme_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

EXPRESSIONS = [
    # ═══════════════════════════════════════════════════════════════
    # Direction 1: Cross-operator combos — decay_linear + ts_corr + indneutralize
    # ═══════════════════════════════════════════════════════════════
    ("decay_cross_cv20_5",
     "rank(decay_linear(ts_corr(close, volume, 20), 5))"),
    ("ind_decay_cross_ra10_10",
     "rank(indneutralize(decay_linear(ts_corr(returns, amount, 10), 10), industry))"),
    ("decay_cross_vol_turn10_5",
     "rank(decay_linear(ts_corr(ts_std(returns, 20), turnover_rate_f, 10), 5))"),
    ("decay_indneut_ret10",
     "rank(decay_linear(indneutralize(returns, industry), 10))"),
    ("ind_rank_decay_cross_cv10_5",
     "indneutralize(rank(decay_linear(ts_corr(close, volume, 10), 5)), industry)"),
    ("decay_cross_rturn_f10_5",
     "rank(decay_linear(ts_corr(returns, turnover_rate_f, 10), 5))"),

    # ═══════════════════════════════════════════════════════════════
    # Direction 2: Skew / Kurt tail risk
    # ═══════════════════════════════════════════════════════════════
    ("neg_skew_60",
     "rank(negate(skew(returns, 60)))"),
    ("kurt_20",
     "rank(kurt(returns, 20))"),
    ("skew_vol_20",
     "rank(skew(volume, 20))"),
    ("ind_neut_neg_skew_40",
     "indneutralize(rank(negate(skew(returns, 40))), industry)"),
    ("neg_skew_20",
     "rank(negate(skew(returns, 20)))"),
    ("kurt_60",
     "rank(kurt(returns, 60))"),
    ("skew_turn_20",
     "rank(skew(turnover_rate_f, 20))"),

    # ═══════════════════════════════════════════════════════════════
    # Direction 3: Turnover-rate multi-period delta / structure
    # ═══════════════════════════════════════════════════════════════
    ("turn_delta_20",
     "rank(ts_delta(turnover_rate_f, 20))"),
    ("neg_corr_ret_turndelta_5_10",
     "rank(negate(ts_corr(returns, ts_delta(turnover_rate_f, 5), 10)))"),
    ("turn_std_10",
     "rank(ts_std(turnover_rate_f, 10))"),
    ("ind_neut_neg_turndecay_10",
     "indneutralize(rank(negate(decay_linear(turnover_rate_f, 10))), industry)"),
    ("turn_delta_5",
     "rank(ts_delta(turnover_rate_f, 5))"),
    ("neg_corr_ret_turn_10",
     "rank(negate(ts_corr(returns, turnover_rate_f, 10)))"),
    ("turn_zscore_20",
     "rank(ts_zscore(turnover_rate_f, 20))"),
    ("turn_std_5",
     "rank(ts_std(turnover_rate_f, 5))"),
    ("neg_corr_ret_turndelta_10_20",
     "rank(negate(ts_corr(returns, ts_delta(turnover_rate_f, 10), 20)))"),

    # ═══════════════════════════════════════════════════════════════
    # Direction 4: Valuation momentum — PE/PB rate of change
    # ═══════════════════════════════════════════════════════════════
    ("neg_pe_delta_60",
     "rank(negate(ts_delta(pe, 60)))"),
    ("pe_delta_60_zscore",
     "rank(zscore(negate(ts_delta(pe, 60))))"),
    ("pb_delta_20_div_pb_mean_60",
     "rank(div(ts_delta(pb, 20), ts_mean(pb, 60)))"),
    ("ind_neut_neg_pe_delta_20",
     "indneutralize(rank(negate(ts_delta(pe, 20))), industry)"),
    ("neg_pb_delta_20",
     "rank(negate(ts_delta(pb, 20)))"),
    ("corr_pe_delta_ret_10_10",
     "rank(ts_corr(ts_delta(pe, 10), returns, 10))"),
    ("pe_delta_10_div_pe_mean_60",
     "rank(div(ts_delta(pe, 10), ts_mean(pe, 60)))"),
    ("neg_pe_delta_20",
     "rank(negate(ts_delta(pe, 20)))"),
    ("corr_pb_delta_ret_20_10",
     "rank(ts_corr(ts_delta(pb, 20), returns, 10))"),
    ("neg_pe_delta_10_div_pe_std_60",
     "rank(negate(div(ts_delta(pe, 10), ts_std(pe, 60))))"),
    ("pe_to_pb_ratio",
     "rank(negate(div(pe, pb)))"),

    # ═══════════════════════════════════════════════════════════════
    # Direction 5: Cross-sectional timing — group_rank / group_zscore
    # ═══════════════════════════════════════════════════════════════
    ("grp_rank_std_ret_20",
     "group_rank(ts_std(returns, 20), industry)"),
    ("grp_zscore_delta_amount_10",
     "group_zscore(ts_delta(amount, 10), industry)"),
    ("grp_rank_corr_close_amount_20",
     "group_rank(ts_corr(close, amount, 20), industry)"),
    ("grp_zscore_mean_ret_5",
     "group_zscore(ts_mean(returns, 5), industry)"),
    ("grp_rank_delta_vol_20",
     "group_rank(ts_delta(volume, 20), industry)"),
    ("grp_zscore_std_vol_20",
     "group_zscore(ts_std(volume, 20), industry)"),

    # ═══════════════════════════════════════════════════════════════
    # Direction 6: TS_ArgMax / TS_ArgMin time-series momentum
    # ═══════════════════════════════════════════════════════════════
    ("argmax_close_60",
     "rank(ts_argmax(close, 60))"),
    ("argmin_close_60",
     "rank(ts_argmin(close, 60))"),
    ("argmax_delta_close_20_10",
     "rank(ts_argmax(ts_delta(close, 20), 10))"),
    ("argmax_vol_20_sub_argmin_vol_20",
     "rank(sub(ts_argmax(volume, 20), ts_argmin(volume, 20)))"),
    ("argmax_ret_20",
     "rank(ts_argmax(returns, 20))"),
    ("argmin_ret_20",
     "rank(ts_argmin(returns, 20))"),
    ("argmax_std_ret_10_20",
     "rank(ts_argmax(ts_std(returns, 10), 20))"),
    ("argmax_turn_20",
     "rank(ts_argmax(turnover_rate_f, 20))"),
    ("argmin_turn_20",
     "rank(ts_argmin(turnover_rate_f, 20))"),

    # ═══════════════════════════════════════════════════════════════
    # D7: Enhanced combos — longer-horizon + z-score + cross-factor
    # (D4 extensions) PE/PB longer horizon
    # ═══════════════════════════════════════════════════════════════
    ("neg_pe_delta_120",
     "rank(negate(ts_delta(pe, 120)))"),
    ("neg_pb_delta_60",
     "rank(negate(ts_delta(pb, 60)))"),
    ("pe_zscore_60",
     "rank(ts_zscore(pe, 60))"),
    ("neg_pe_delta_smoothed_10_20",
     "rank(negate(ts_mean(ts_delta(pe, 10), 20)))"),
    ("neg_pb_delta_10_div_pb_mean_60",
     "rank(negate(div(ts_delta(pb, 10), ts_mean(pb, 60))))"),

    # (D3 extensions) Turnover z-score + stronger decay
    ("turn_neg_zscore_20",
     "rank(negate(ts_zscore(turnover_rate_f, 20)))"),
    ("turn_neg_mean_5",
     "rank(negate(ts_mean(turnover_rate_f, 5)))"),

    # Cross-direction: PE change × turnover change correlation
    ("neg_corr_pe_delta_turn_10_10",
     "rank(negate(ts_corr(ts_delta(pe, 10), ts_delta(turnover_rate_f, 10), 10)))"),
    ("neg_corr_pe_delta_turn_20_20",
     "rank(negate(ts_corr(ts_delta(pe, 20), ts_delta(turnover_rate_f, 10), 20)))"),

    # (D2 extension) Longer-horizon skew
    ("neg_skew_120",
     "rank(negate(skew(returns, 120)))"),

    # (D6 extension) Argmax/argmin ratio — how close to the high/low
    ("argmax_min_ratio_close_60",
     "rank(div(ts_argmax(close, 60), add(ts_argmin(close, 60), 1)))"),

    # Combined: PE z-score + turnover z-score (negative sum = improving + liquidating)
    ("pe_turn_cross_sum",
     "rank(negate(add(ts_zscore(pe, 60), ts_zscore(turnover_rate_f, 20))))"),
]


def run_pool(pool="hs300", horizon=5, workers=4):
    print(f"\n{'='*65}")
    print(f"  V21 Cross-operator + Tail-Risk + Valuation — {pool} h={horizon}")
    formulas = [e[1] for e in EXPRESSIONS]
    names = [e[0] for e in EXPRESSIONS]
    from qsearch.engine.evaluator import Evaluator
    from qsearch.data.provider import DataProvider
    dp = DataProvider()
    ev = Evaluator(data_provider=dp, universe=pool,
                   start_date="2024-01-01", end_date="2025-06-01",
                   horizon=horizon, use_mock_fallback=True)
    results = ev.batch_evaluate(formulas, stock_pool=pool, horizon=horizon, max_workers=workers)
    output_results = []
    for i, entry in enumerate(results):
        m = entry.metrics if hasattr(entry, "metrics") else {}
        metric_path = m.get("metric_path", "mock")
        rank_ic = m.get("rank_ic", 0) or 0
        ic_ir = m.get("ic_ir", 0) or 0
        sharpe = m.get("sharpe", 0) or 0
        turnover = m.get("turnover", 1.0) or 1.0
        output_results.append({
            "name": names[i], "expression": formulas[i],
            "rank_ic": rank_ic,
            "ic_ir": ic_ir,
            "sharpe": sharpe,
            "turnover": turnover,
            "metric_path": metric_path,
        })
    out_path = os.path.join(OUTPUT_DIR, f"aplus_mining_v21_{pool}_h{horizon}.json")
    with open(out_path, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "pool": pool, "horizon": horizon,
            "n_factors": len(output_results), "results": output_results
        }, f, indent=2, ensure_ascii=False)
    # Sorted display copy (don't mutate original - print_analysis uses original indices)
    display_sorted = sorted(output_results, key=lambda r: -abs(r["rank_ic"]))
    full_pass = sum(1 for d in output_results if d["metric_path"] in ("full","ic_approx") and abs(d["rank_ic"]) >= 0.02)
    strong = sum(1 for d in output_results if d["metric_path"] in ("full","ic_approx") and abs(d["rank_ic"]) >= 0.10)
    tier1 = sum(1 for d in output_results if d["metric_path"] in ("full","ic_approx") and abs(d["rank_ic"]) >= 0.15)
    print(f"  |IC|>=0.02: {full_pass}  |IC|>=0.10: {strong}  |IC|>=0.15: {tier1}")
    for i, d in enumerate(display_sorted[:20]):
        print(f"  {d['name'][:30]:<30s} IC={d['rank_ic']:+.4f} S={d['sharpe']:+.3f} {d['metric_path']}")
    print(f"  Saved: {out_path}")
    return output_results


def print_analysis(output_results):
    """Print per-direction analysis."""
    direction_ranges = [
        ("D1: decay+corr+indneut", range(0, 6)),
        ("D2: skew/kurt",         range(6, 13)),
        ("D3: turnover delta",    range(13, 22)),
        ("D4: PE/PB momentum",    range(22, 33)),
        ("D5: group_rank/zscore",  range(33, 39)),
        ("D6: ts_argmax/argmin",   range(39, 48)),
        ("D7: enhanced combos",    range(48, 60)),
    ]
    print(f"\n{'─'*60}")
    print(f"  Per-Direction Summary")
    print(f"{'─'*60}")
    for label, rng in direction_ranges:
        group = [output_results[i] for i in rng if i < len(output_results)]
        real = [d for d in group if d["metric_path"] in ("full","ic_approx")]
        n_real = len(real)
        n_total = len(group)
        best = max(real, key=lambda x: abs(x["rank_ic"])) if real else None
        mean_ic = sum(d["rank_ic"] for d in real) / len(real) if real else 0
        mean_abs_ic = sum(abs(d["rank_ic"]) for d in real) / len(real) if real else 0
        strong = sum(1 for d in real if abs(d["rank_ic"]) >= 0.10)
        print(f"  {label:<30s}  n={n_total} real={n_real}/{n_total}  strong={strong}"
              f"  mean|IC|={abs(mean_ic):.4f}  mean|absIC|={mean_abs_ic:.4f}")
        if best:
            print(f"  {'':>30s}  best={best['name']} IC={best['rank_ic']:+.4f}")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi500")
    parser.add_argument("--pool2", default=None)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    results = run_pool(args.pool, args.horizon, args.workers)
    print_analysis(results)
    if args.pool2:
        results2 = run_pool(args.pool2, args.horizon, args.workers)
        print_analysis(results2)

if __name__ == "__main__":
    main()
