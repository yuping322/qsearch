#!/usr/bin/env python3
"""
V12 Theme Factor Orthogonality Analysis v2
Forces fresh evaluation (disables caching) to get correct IC time series.
Computes daily IC time-series correlations between top-tier factors.

Usage:
    .venv/bin/python scripts/run_orthogonality_v12.py [--pool csi1000] [--horizon 10]
"""
from __future__ import annotations
import argparse, gc, json, logging, sys, time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s %(message)s")
logger = logging.getLogger("v12_orthogonality")

from qsearch.engine._batch_run import create_evaluator

# ── Top 12 factors across all 6 themes ──────────────────────────
FACTORS = [
    # Theme 1: decay_linear + ts_corr
    ("decay_lin_ts_corr_close_div_mean20_vol_10_10",
     "rank(decay_linear(ts_corr(close / ts_mean(close, 20), volume, 10), 10))",
     "跨算子1: 价量相关性衰减(相对价格)"),
    ("decay_lin_ts_corr_ts_delta_close5_vol5_10_5",
     "rank(decay_linear(ts_corr(ts_delta(close, 5), ts_delta(volume, 5), 10), 5))",
     "跨算子2: 价量变化相关性衰减"),
    ("indneu_decay_lin_ts_corr_vwap_vol_20_5",
     "indneutralize(rank(decay_linear(ts_corr(vwap, volume, 20), 5)), industry)",
     "跨算子3: 行业中性化VWAP-量衰减相关性"),

    # Theme 4: valuation momentum
    ("ts_delta_pe_ttm_20_div_ts_mean_pe_ttm_60",
     "rank(ts_delta(pe_ttm, 20) / ts_mean(pe_ttm, 60))",
     "估值1: PE标准化变化率"),
    ("ts_delta_pb_20_div_ts_mean_pb_60",
     "rank(ts_delta(pb, 20) / ts_mean(pb, 60))",
     "估值2: PB标准化变化率"),
    ("indneu_neg_ts_delta_pe_ttm_20",
     "indneutralize(rank(negate(ts_delta(pe_ttm, 20))), industry)",
     "估值3: 行业中性化PE下降"),

    # Theme 5: group_rank/zscore
    ("group_rank_ts_std_returns_20_industry",
     "group_rank(ts_std(returns, 20), industry)",
     "截面1: 行业内波动率排名"),
    ("group_rank_ts_delta_amount_20_div_mean_60_industry",
     "group_rank(ts_delta(amount, 20) / ts_mean(amount, 60), industry)",
     "截面2: 行业内成交额变化率排名"),
    ("group_rank_ts_corr_close_amount_20_sector",
     "group_rank(ts_corr(close, amount, 20), sector)",
     "截面3: 行业内价量相关性排名"),

    # Theme 3 (volume proxy for turnover_rate):
    ("neg_ts_corr_close_vol_10",
     "rank(negate(ts_corr(close, volume, 10)))",
     "量价1: 价量负相关"),
    ("ts_mean_vol_5_div_ts_mean_vol_60_minus_1",
     "rank(ts_mean(volume, 5) / ts_mean(volume, 60) - 1)",
     "量价2: 成交量短期相对趋势"),

    # Theme 6: ts_argmax/argmin
    ("ts_argmax_close_20_minus_ts_argmin_close_20",
     "rank(ts_argmax(close, 20) - ts_argmin(close, 20))",
     "高低点: 近期价格位置宽幅震荡"),
]

# Baseline factors for comparison
BASELINES = [
    ("rank_neg_ts_std_returns_20", "rank(-ts_std(returns, 20))", "低波动"),
    ("rank_ts_mean_returns_20", "rank(ts_mean(returns, 20))", "动量(20d)"),
    ("rank_neg_pe_ttm", "rank(negate(pe_ttm))", "估值(负PE)"),
    ("rank_neg_pb", "rank(negate(pb))", "估值(负PB)"),
    ("rank_neg_ts_std_volume_10", "rank(-ts_std(volume, 10))", "低量波动"),
]


def compute_orthogonality(pool="csi1000", horizon=10, output_prefix="v12_orthogonality"):
    """Main orthogonality computation. Uses fast_mode to bypass cache and force fresh IC series."""
    
    logger.info(f"Creating evaluator: pool={pool}, horizon={horizon}")
    evaluator, _ = create_evaluator(universe=pool, holding_period=horizon)
    logger.info(f"Method: full evaluate() with fast_mode=True (fresh IC series per factor)")

    # Get dates from evaluator
    all_factors = FACTORS + BASELINES

    results = {}
    ic_series_map = {}   # {name: np.array of rank IC values}
    ic_dates_map = {}    # {name: list of dates}

    total = len(all_factors)
    for idx, (name, expr, label) in enumerate(all_factors):
        t0 = time.time()
        logger.info(f"[{idx+1}/{total}] {label} ({name[:35]})...")
        try:
            # Use fast_mode=True to force fresh evaluation (bypass cache)
            entry = evaluator.evaluate(expr, fast_mode=True)
            metrics = entry.metrics if hasattr(entry, 'metrics') else {}
            ic = metrics.get('rank_ic', 0)
            ir = metrics.get('ic_ir', 0)
            
            # Snapshot IC time series from evaluator internal state (set during fresh eval)
            ic_vals = evaluator._rank_ic_series_cached.copy()
            n_ics = len(ic_vals)
            
            results[name] = {
                "expression": expr,
                "label": label,
                "rank_ic": float(ic),
                "ic_ir": float(ir),
                "n_dates": n_ics,
                "elapsed_s": round(time.time() - t0, 2),
            }
            ic_series_map[name] = ic_vals
            
            logger.info(f"  → IC={ic:+.4f} IR={ir:+.4f} n_dates={n_ics} ({time.time()-t0:.1f}s)")
            
        except Exception as e:
            logger.warning(f"  ✗ FAILED: {e}")
            results[name] = {"expression": expr, "label": label, "error": str(e)}
            ic_series_map[name] = np.array([])

    # ── Build correlation matrix ──
    valid_series = {n: s for n, s in ic_series_map.items() if len(s) > 0}
    all_names = list(valid_series.keys())
    
    if len(all_names) < 2:
        logger.error("Need at least 2 valid factors for correlation matrix")
        return None
    
    # Align all IC series to common dates
    # Find minimum length and take last N from each series
    min_len = min(len(s) for s in valid_series.values())
    aligned = {}
    for name, series in valid_series.items():
        aligned[name] = series[-min_len:]  # Align to end (most recent dates)
    
    aligned_df = pd.DataFrame(aligned)
    
    # Spearman correlation matrix (pairwise complete)
    corr_matrix = aligned_df.corr(method='spearman')
    
    # Identify factor vs baseline groups
    f_names_set = {n for n, _, _ in FACTORS}
    b_names_set = {n for n, _, _ in BASELINES}
    f_names = [n for n in all_names if n in f_names_set]
    b_names = [n for n in all_names if n in b_names_set]
    
    # ── Compute summary ──
    summary = {}
    
    # 1. Factor-vs-baseline max correlation
    f_vs_b = {}
    for fn in f_names:
        max_corr = 0.0
        max_bl = ""
        for bn in b_names:
            try:
                c = abs(corr_matrix.loc[fn, bn])
                if c > max_corr:
                    max_corr = c
                    max_bl = bn
            except KeyError:
                pass
        f_vs_b[fn] = {
            "max_abs_corr": round(float(max_corr), 4),
            "most_correlated_baseline": max_bl
        }
    summary["factor_vs_baseline"] = f_vs_b
    
    # 2. Mutual correlation within factors (excluding self)
    mutual_max = {}
    pairs = []
    for i, n1 in enumerate(f_names):
        max_c = 0.0
        max_n = ""
        for j, n2 in enumerate(f_names):
            if i < j:
                c = abs(corr_matrix.loc[n1, n2])
                pairs.append((n1, n2, c))
                if c > max_c:
                    max_c = c
                    max_n = n2
        mutual_max[n1] = {"max_abs_corr": round(float(max_c), 4), "with": max_n}
    summary["factor_mutual_max"] = mutual_max
    
    avg_mutual = float(np.mean([p[2] for p in pairs])) if pairs else 0
    summary["avg_pairwise_abs_corr_within_factors"] = round(avg_mutual, 4)
    
    # 3. Orthogonality verdict
    verdicts = {}
    orthogonal_count = 0
    for fn in f_names:
        max_vs_baseline = f_vs_b.get(fn, {}).get("max_abs_corr", 0)
        max_vs_factors = mutual_max.get(fn, {}).get("max_abs_corr", 0)
        overall_max = max(max_vs_baseline, max_vs_factors)
        is_orthogonal = overall_max < 0.5
        if is_orthogonal:
            orthogonal_count += 1
        verdicts[fn] = {
            "is_orthogonal": is_orthogonal,
            "max_abs_corr_any": round(float(overall_max), 4),
            "vs_baseline": round(float(max_vs_baseline), 4),
            "vs_factors": round(float(max_vs_factors), 4)
        }
    summary["verdicts"] = verdicts
    summary["orthogonal_factors"] = orthogonal_count
    summary["total_factors"] = len(f_names)
    summary["orthogonality_ratio"] = round(orthogonal_count / max(len(f_names), 1), 2)
    
    # 4. Factor IC/IR
    ic_ir_table = {}
    for fn in f_names:
        r = results.get(fn, {})
        ic_ir_table[fn] = {
            "rank_ic": r.get("rank_ic", 0),
            "ic_ir": r.get("ic_ir", 0),
        }
    summary["factor_ic_ir"] = ic_ir_table
    
    # 5. Full correlation matrix (serializable)
    corr_dict = {}
    for name in all_names:
        corr_dict[name] = {
            cf: round(float(corr_matrix.loc[name, cf]), 4)
            for cf in all_names
        }
    
    # 6. Pick orthogonal factors sorted by |IC|
    orthogonal_factors = []
    for fn in f_names:
        v = verdicts.get(fn, {})
        r = results.get(fn, {})
        if v.get("is_orthogonal") and r.get("rank_ic"):
            orthogonal_factors.append({
                "name": fn,
                "label": r.get("label", ""),
                "expression": r.get("expression", ""),
                "rank_ic": r.get("rank_ic", 0),
                "ic_ir": r.get("ic_ir", 0),
                "max_abs_corr": v.get("max_abs_corr_any", 0),
            })
    orthogonal_factors.sort(key=lambda x: -abs(x["rank_ic"]))
    summary["recommended_combo"] = orthogonal_factors
    
    output = {
        "generated_at": datetime.now().isoformat(),
        "config": {"pool": pool, "horizon": horizon},
        "n_v12_factors": len(f_names),
        "n_baselines": len(b_names),
        "results": results,
        "summary": summary,
        "correlation_matrix": corr_dict,
        "MIN_CORR_THRESHOLD": 0.5,
        "interpretation": (
            "Factors with max_abs_corr_any < 0.5 are considered orthogonal. "
            "The recommended_combo lists orthogonal factors sorted by |IC|. "
            "Combine them with equal weight or use IC-weighted ensemble."
        )
    }
    
    out_dir = REPO_ROOT / "output" / "theme_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{output_prefix}_{pool}_h{horizon}.json"
    with open(out_path, "w") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    logger.info(f"Saved → {out_path}")
    
    return output


def print_report(output):
    if not output:
        return
    
    summary = output["summary"]
    corr = output["correlation_matrix"]
    results = output["results"]
    f_names = [n for n in results if results[n].get("rank_ic") is not None]
    
    print("\n" + "="*110)
    print("  V12 THEME FACTOR ORTHOGONALITY ANALYSIS")
    print(f"  Pool: {output['config']['pool']}  Horizon: {output['config']['horizon']}d")
    print(f"  Generated: {output['generated_at']}")
    print("="*110)
    
    # IC/IR table
    print(f"\n{'─'*80}")
    print(f"  1. FACTOR IC/IR SUMMARY")
    print(f"{'─'*80}")
    print(f"  {'Factor':40s} {'IC':>8s} {'IR':>8s} {'Max|ρ|':>8s} {'Status':>12s}")
    print(f"  {'─'*40} {'─'*8} {'─'*8} {'─'*8} {'─'*12}")
    
    for fn in f_names:
        r = results[fn]
        v = summary["verdicts"].get(fn, {})
        max_rho = v.get("max_abs_corr_any", 0)
        tag = "✅" if v.get("is_orthogonal") else "⚠️"
        label = r.get("label", "")
        print(f"  {label:40s} {r['rank_ic']:+8.4f} {r['ic_ir']:+8.2f}  {max_rho:7.3f}  {tag}")
    
    # Pairwise mutual correlation table
    print(f"\n{'─'*110}")
    print(f"  2. MUTUAL CORRELATION MATRIX (v12 factors only)")
    print(f"{'─'*110}")
    
    f_only = [n for n in f_names if n in {fn for fn, _, _ in FACTORS}]
    labels = {}
    for fn, _, lb in FACTORS:
        labels[fn] = lb[:20] + ".." if len(lb) > 20 else lb
    
    # Compact header
    print(f"  {'':28s} " + " ".join(f"{i+1:>7d}" for i in range(len(f_only))))
    for i, fn1 in enumerate(f_only):
        vals = []
        for j, fn2 in enumerate(f_only):
            c = corr.get(fn1, {}).get(fn2, 0)
            if fn1 == fn2:
                vals.append(f"{'──':>7s}")
            else:
                vals.append(f"{c:+7.3f}")
        print(f"  {i+1:2d} {labels.get(fn1, fn1[:25]):26s} " + " ".join(vals))
    
    # Orthogonality verdict
    print(f"\n{'─'*80}")
    print(f"  3. ORTHOGONALITY VERDICT")
    print(f"{'─'*80}")
    
    for fn in f_names:
        v = summary["verdicts"].get(fn, {})
        r = results.get(fn, {})
        label = r.get("label", fn)
        status = "✅ ORTHOGONAL" if v.get("is_orthogonal") else "⚠️ CORRELATED"
        print(f"  {label:40s} {status:14s} max|ρ|={v.get('max_abs_corr_any',0):.3f} "
              f"(baseline={v.get('vs_baseline',0):.3f}, factors={v.get('vs_factors',0):.3f})")
    
    print(f"\n  ✅ Orthogonal factors: {summary['orthogonal_factors']}/{summary['total_factors']}")
    print(f"  📊 Average pairwise |ρ| within v12 factors: {summary['avg_pairwise_abs_corr_within_factors']:.3f}")
    
    # Recommended combo
    print(f"\n{'─'*80}")
    print(f"  4. RECOMMENDED ORTHOGONAL FACTOR COMBO")
    print(f"{'─'*80}")
    combo = summary.get("recommended_combo", [])
    if combo:
        for i, f in enumerate(combo):
            print(f"  {i+1}. {f['label']:35s} |IC|={abs(f['rank_ic']):.4f} IR={f['ic_ir']:+.2f} max|ρ|={f['max_abs_corr']:.3f}")
        print(f"\n  Equal-weight ensemble avg |IC| estimation:")
        avg_ic = np.mean([abs(f['rank_ic']) for f in combo]) if combo else 0
        print(f"    ≈ {avg_ic:.4f} (before diversification benefit)")
        
        # Combined diversification ratio
        if len(combo) >= 2:
            n = len(combo)
            # If all pairwise correlations were 0, diversification ratio = sqrt(n)
            dr = np.sqrt(n)
            print(f"    Diversification ratio (if fully orthogonal): ≈{dr:.2f}x")
    else:
        print(f"  ⚠️ No fully orthogonal factors. Consider relaxing threshold to 0.6.")
        # Show factors with max|ρ| < 0.6
        near_orthogonal = []
        for fn in f_names:
            v = summary["verdicts"].get(fn, {})
            if v.get("max_abs_corr_any", 1) < 0.6:
                near_orthogonal.append((fn, v.get("max_abs_corr_any", 0)))
        if near_orthogonal:
            near_orthogonal.sort(key=lambda x: x[1])
            print(f"  Factors with max|ρ| < 0.6:")
            for fn, rho in near_orthogonal:
                r = results.get(fn, {})
                print(f"    {r.get('label', fn):35s} max|ρ|={rho:.3f} IC={r.get('rank_ic',0):+.4f}")
    
    print("="*110)


def main():
    parser = argparse.ArgumentParser(description="V12 Orthogonality Analysis")
    parser.add_argument("--pool", default="csi1000")
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--output", default="v12_orthogonality")
    args = parser.parse_args()
    
    output = compute_orthogonality(args.pool, args.horizon, args.output)
    if output:
        print_report(output)


if __name__ == "__main__":
    main()
