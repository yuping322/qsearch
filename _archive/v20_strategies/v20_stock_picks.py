#!/usr/bin/env python3
"""V20 六大方向因子 - 06/22 选股分析.

Compute all 56 factors as of 2026-06-22, build equal-weight composite,
rank and output Top 20 candidates.
"""
import sys, os, warnings, time
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd, numpy as np
from qsearch.data.provider import DataProvider
from qsearch.lib.expression import parse_expression

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "output", "factor_data", "v20")
os.makedirs(OUTPUT_DIR, exist_ok=True)

FACTORS = [
    ("d1_decay_corr_cv_20_5",          "rank(decay_linear(ts_corr(close, volume, 20), 5))"),
    ("d1_decay_corr_ra_10_10",         "rank(decay_linear(ts_corr(returns, amount, 10), 10))"),
    ("d1_decay_corr_std_amt_10_5",     "rank(decay_linear(ts_corr(ts_std(returns, 20), amount, 10), 5))"),
    ("d1_decay_corr_ca_20_5",          "rank(decay_linear(ts_corr(close, amount, 20), 5))"),
    ("d1_decay_corr_rv_10_10",         "rank(decay_linear(ts_corr(returns, volume, 10), 10))"),
    ("d1_decay_corr_av_10_5",          "rank(decay_linear(ts_corr(amount, volume, 10), 5))"),
    ("d1_decay_corr_std_rv_5_5",       "rank(decay_linear(ts_corr(ts_std(returns, 5), volume, 10), 5))"),
    ("d1_decay_corr_ret_vw_10_5",      "rank(decay_linear(ts_corr(returns, vwap, 10), 5))"),
    ("d2_neg_skew_ret_60",             "rank(negate(ts_skew(returns, 60)))"),
    ("d2_kurt_ret_20",                 "rank(ts_kurt(returns, 20))"),
    ("d2_skew_vol_20",                 "rank(ts_skew(volume, 20))"),
    ("d2_neg_skew_ret_40",             "rank(negate(ts_skew(returns, 40)))"),
    ("d2_neg_kurt_ret_60",             "rank(negate(ts_kurt(returns, 60)))"),
    ("d2_skew_amt_20",                 "rank(ts_skew(amount, 20))"),
    ("d2_neg_skew_amt_20",             "rank(negate(ts_skew(amount, 20)))"),
    ("d2_kurt_amt_20",                 "rank(ts_kurt(amount, 20))"),
    ("d2_skew_vw_20",                  "rank(ts_skew(vwap, 20))"),
    ("d3_delta_amt_20",                "rank(ts_delta(amount, 20))"),
    ("d3_neg_corr_ret_damt5_10",       "rank(negate(ts_corr(returns, ts_delta(amount, 5), 10)))"),
    ("d3_std_amt_10",                  "rank(ts_std(amount, 10))"),
    ("d3_neg_decay_amt_10",            "rank(negate(ts_decay_linear(amount, 10)))"),
    ("d3_delta_amt_5",                 "rank(ts_delta(amount, 5))"),
    ("d3_zscore_amt_20",               "rank(ts_zscore(amount, 20))"),
    ("d3_neg_corr_ret_amt_10",         "rank(negate(ts_corr(returns, amount, 10)))"),
    ("d3_neg_decay_amt_20",            "rank(negate(ts_decay_linear(amount, 20)))"),
    ("d3_amt_div_vol",                 "rank(amount / volume)"),
    ("d3_delta_amt_div_vol_10",        "rank(ts_delta(amount / volume, 10))"),
    ("d4_neg_delta_close_60",          "rank(negate(ts_delta(close, 60)))"),
    ("d4_corr_d_close_d_ret_20_10",    "rank(ts_corr(ts_delta(close, 20), ts_delta(returns, 20), 10))"),
    ("d4_delta_close_20_r_mean_60",    "rank(ts_delta(close, 20) / ts_mean(close, 60))"),
    ("d4_neg_delta_close_20",          "rank(negate(ts_delta(close, 20)))"),
    ("d4_neg_delta_close_120",         "rank(negate(ts_delta(close, 120)))"),
    ("d4_mean_ret_20",                 "rank(ts_mean(returns, 20))"),
    ("d4_corr_close_amt_20",           "rank(ts_corr(close, amount, 20))"),
    ("d4_neg_delta_vw_20",             "rank(negate(ts_delta(vwap, 20)))"),
    ("d4_delta_vw_20_r_mean_60",       "rank(ts_delta(vwap, 20) / ts_mean(vwap, 60))"),
    ("d5_grp_rank_std_ret_20",         "group_rank(ts_std(returns, 20), volume)"),
    ("d5_zscore_d_amt_10",             "zscore(ts_delta(amount, 10))"),
    ("d5_grp_rank_corr_ca_20",         "group_rank(ts_corr(close, amount, 20), volume)"),
    ("d5_zscore_neg_ret",              "zscore(negate(returns))"),
    ("d5_grp_rank_decay_corr_cv_5",    "group_rank(decay_linear(ts_corr(close, volume, 20), 5), amount)"),
    ("d5_zscore_neg_vw",               "zscore(negate(vwap))"),
    ("d6_argmax_close_60",             "rank(ts_argmax(close, 60))"),
    ("d6_argmin_close_60",             "rank(ts_argmin(close, 60))"),
    ("d6_argmax_d_close_20_10",        "rank(ts_argmax(ts_delta(close, 20), 10))"),
    ("d6_argmax_v_sub_argmin_v_20",    "rank(ts_argmax(volume, 20) - ts_argmin(volume, 20))"),
    ("d6_argmax_ret_60",               "rank(ts_argmax(returns, 60))"),
    ("d6_argmin_ret_60",               "rank(ts_argmin(returns, 60))"),
    ("d6_argmax_d_amt_20_10",          "rank(ts_argmax(ts_delta(amount, 20), 10))"),
    ("d6_argmax_close_120",            "rank(ts_argmax(close, 120))"),
    ("d6_argmin_vol_60",               "rank(ts_argmin(volume, 60))"),
    ("d6_argmax_ret_sub_amin_ret_40",  "rank(ts_argmax(returns, 40) - ts_argmin(returns, 40))"),
    ("d6_argmax_vol_20",               "rank(ts_argmax(volume, 20))"),
    ("d6_argmin_close_120",            "rank(ts_argmin(close, 120))"),
    ("d6_argmax_amt_20",               "rank(ts_argmax(amount, 20))"),
    ("d6_argmin_amt_20",               "rank(ts_argmin(amount, 20))"),
]

DIRECTION_NAMES = {
    "d1": "D1-跨算子组合",
    "d2": "D2-尾部风险",
    "d3": "D3-换手结构",
    "d4": "D4-价格动量",
    "d5": "D5-截面时序",
    "d6": "D6-时序动量",
}


def compute_factor(df, name, expr, cache_dir=None):
    if cache_dir:
        cache_path = os.path.join(cache_dir, f"{name}.parquet")
        if os.path.exists(cache_path):
            try:
                return pd.read_parquet(cache_path)
            except Exception:
                pass
    t0 = time.time()
    try:
        fn = parse_expression(expr)
        values = fn(df)
        if values is None or (isinstance(values, pd.Series) and values.isna().all()):
            print(f"  FAIL {name:<35s} all NaN [{time.time()-t0:.1f}s]")
            return None
        if isinstance(values, pd.Series) and isinstance(values.index, pd.MultiIndex):
            out = pd.DataFrame({
                "trade_date": values.index.get_level_values("trade_date"),
                "stock_code": values.index.get_level_values("stock_code"),
                "value": values.values,
            })
        else:
            out = df[["trade_date", "stock_code"]].copy()
            out["value"] = values.values if isinstance(values, pd.Series) else values
        out = out.dropna(subset=["value"])
        if cache_dir:
            out.to_parquet(cache_path, index=False)
        print(f"  OK  {name:<35s} {len(out):>7,} values [{time.time()-t0:.1f}s]")
        return out
    except Exception as e:
        print(f"  FAIL {name:<35s} {str(e)[:60]} [{time.time()-t0:.1f}s]")
        return None


def main():
    print("=" * 70)
    print("V20 六大方向因子 \u2014 2026-06-22 选股分析")
    print("=" * 70)

    print(f"\n[1/4] Loading data...")
    dp = DataProvider()
    df = dp.load_price_data(stock_codes="csi500", start_date="2024-01-01", end_date="2026-06-22")
    print(f"  {len(df):,} rows, {df['stock_code'].nunique()} stocks, "
          f"{df['trade_date'].min().date()} ~ {df['trade_date'].max().date()}")

    target_date = pd.Timestamp("2026-06-22")
    if target_date not in df["trade_date"].values:
        target_date = df["trade_date"].max()
    print(f"  Target date: {target_date.date()}")

    print(f"\n[2/4] Computing {len(FACTORS)} factors (cache: {OUTPUT_DIR})...")
    factor_results = {}
    for idx, (name, expr) in enumerate(FACTORS):
        result = compute_factor(df, name, expr, cache_dir=OUTPUT_DIR)
        if result is not None:
            factor_results[name] = result

    n_ok = len(factor_results)
    print(f"  Done: OK={n_ok}, FAIL={len(FACTORS)-n_ok}")

    print(f"\n[3/4] Building cross-section at {target_date.date()}...")
    all_vals = {}
    for name, fdf in factor_results.items():
        sub = fdf[fdf["trade_date"] == target_date]
        if len(sub) == 0:
            continue
        vals = sub.set_index("stock_code")["value"]
        all_vals[name] = vals

    cross = pd.DataFrame(all_vals)
    print(f"  Cross-section: {cross.shape} ({len(cross)} stocks, {len(cross.columns)} factors)")

    # Z-score normalize each factor cross-sectionally
    for col in cross.columns:
        cross[col + "_z"] = (cross[col] - cross[col].mean()) / cross[col].std()

    # Direction group composites
    prefix_groups = {p: [] for p in ["d1","d2","d3","d4","d5","d6"]}
    for col in cross.columns:
        if col.endswith('_z'):
            continue
        p = col[:2]
        if p in prefix_groups:
            prefix_groups[p].append(col + "_z")

    for p, cols in prefix_groups.items():
        if cols:
            cross["composite_" + p] = cross[cols].mean(axis=1)

    # Overall composite
    comp_cols = [c for c in cross.columns if c.startswith("composite_d")]
    cross["composite"] = cross[comp_cols].mean(axis=1)
    cross["agreement"] = cross[comp_cols].std(axis=1)  # lower = more agreement

    # Latest price metadata
    latest = df[df["trade_date"] == target_date].set_index("stock_code")

    print(f"\n[4/4] Ranking and reporting...")
    ranked = cross.sort_values("composite", ascending=False).head(20)

    # Print header
    print()
    print("-" * 120)
    print(f"  2026-06-22 V20 Composite \u2014 Top 20 Picks")
    print("-" * 120)
    header = f"  {'#':>3s} {'Code':>8s} {'Price':>8s} {'Chg%':>7s} {'Comp':>7s} {'Agree':>7s}"
    for p in ["d1","d2","d3","d4","d5","d6"]:
        header += f" {p:>7s}"
    print(header)
    print("-" * 120)

    results = []
    for rank_i, (sc, row) in enumerate(ranked.iterrows(), 1):
        stk = latest.loc[sc] if sc in latest.index else None
        close_v = stk["close"] if stk is not None else np.nan
        pct_v = stk["pct_change"] if stk is not None else np.nan
        close_s = f"{close_v:.2f}" if not np.isnan(close_v) else "N/A"
        pct_s = f"{pct_v:+.2f}%" if not np.isnan(pct_v) else "N/A"

        dirs = {}
        for p in ["d1","d2","d3","d4","d5","d6"]:
            cname = "composite_" + p
            dirs[p] = row.get(cname, 0.0)

        line = f"  {rank_i:3d} {sc:>8s} {close_s:>8s} {pct_s:>7s} {row['composite']:+7.4f} {row['agreement']:7.4f}"
        for p in ["d1","d2","d3","d4","d5","d6"]:
            line += f" {dirs[p]:+7.3f}"
        print(line)

        results.append({
            "rank": rank_i, "stock": sc, "close": close_v, "pct_chg": pct_v,
            "composite": row["composite"], "agreement": row["agreement"],
            "d1": dirs["d1"], "d2": dirs["d2"], "d3": dirs["d3"],
            "d4": dirs["d4"], "d5": dirs["d5"], "d6": dirs["d6"],
        })

    # Top 5 detail
    print()
    print("-" * 120)
    print("  Top 5 Detailed Analysis")
    print("-" * 120)
    for r in results[:5]:
        parts = [f"  [{r['rank']}] {r['stock']} — Composite={r['composite']:+.4f}"]
        for p, label in [("d1","D1-跨算子"),("d2","D2-尾部风险"),("d3","D3-换手"),
                          ("d4","D4-价格"),("d5","D5-截面"),("d6","D6-时序")]:
            s = r[p]
            stars = "\u2605" * max(1, min(5, int(abs(s)*2+1))) if s > 0 else "\u2606" * max(1, min(5, int(abs(s)*2+1)))
            parts.append(f"    {label}: {s:+.3f} {stars}")
        print("\n".join(parts))
        print()

    # Agreement / quality analysis
    print("-" * 120)
    print("  Signal Quality Summary")
    print("-" * 120)
    comp_mean = cross["composite"].mean()
    comp_std = cross["composite"].std()
    print(f"  Composite mean={comp_mean:.4f}, std={comp_std:.4f}")

    top3_parts = [f'{r["stock"]}({r["composite"]:+.3f})' for r in results[:3]]
    print("  Top 3: " + ", ".join(top3_parts))

    # Correlation between direction composites
    print()
    print("-" * 120)
    print("  Cross-Direction Correlation")
    print("-" * 120)
    comp_cols_sorted = sorted(comp_cols)
    corr = cross[comp_cols_sorted].corr()
    labels = ["D1:跨算子", "D2:尾部风险", "D3:换手", "D4:价格", "D5:截面", "D6:时序"]
    print("  " + " " * 14 + " ".join(f"{l:>8s}" for l in "D1 D2 D3 D4 D5 D6".split()))
    for i, p in enumerate(["d1","d2","d3","d4","d5","d6"]):
        row_l = f"  {labels[i]:>12s}"
        for q in ["d1","d2","d3","d4","d5","d6"]:
            row_l += f" {corr.loc['composite_'+p, 'composite_'+q]:+8.3f}"
        print(row_l)

    print()
    print("=" * 70)
    print("Done")
    print("=" * 70)

    return cross, ranked, results


if __name__ == "__main__":
    cross, ranked, results = main()
