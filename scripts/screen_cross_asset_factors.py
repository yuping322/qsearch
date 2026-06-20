#!/usr/bin/env python3
"""Cross-Asset Factor Screening — comprehensive evaluation of cross-asset derived factors.

Optimized: computes each expression once, evaluates all horizons from same factor values.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("screen_cross_asset")

from qsearch.lib.expression import compute_factor_values


# ═══ 1. LOAD DATA ═══

def load_data(pool: str, start_date: str, end_date: str) -> pd.DataFrame:
    from qsearch.data.provider import DataProvider
    dp = DataProvider(cache_dir="data")
    logger.info("Loading %s %s ~ %s ...", pool, start_date, end_date)
    t0 = time.time()
    df = dp.load_price_data(pool, start_date, end_date)
    logger.info("Loaded: %d rows, %d stocks, %d dates (%.1fs)",
                len(df), df["stock_code"].nunique(), df["trade_date"].nunique(),
                time.time() - t0)
    cross_cols = [c for c in df.columns if c.startswith(("if_","ih_","qvix_","pcr_","hv_","iv_","rv_"))]
    logger.info("Cross-asset columns: %s", cross_cols)
    return df


def add_forward_returns(df: pd.DataFrame, horizons: list[int]) -> pd.DataFrame:
    df = df.sort_values(["stock_code", "trade_date"]).copy()
    for h in horizons:
        col = f"ret_{h}d"
        if col not in df.columns:
            df[col] = df.groupby("stock_code")["close"].pct_change(periods=-h).shift(-h)
    return df


# ═══ 2. IC COMPUTATION ═══

def compute_daily_ic(factor_vals: pd.Series, fwd_ret: pd.Series) -> float | None:
    mask = factor_vals.notna() & fwd_ret.notna()
    if mask.sum() < 10:
        return None
    try:
        ic, _ = spearmanr(factor_vals[mask], fwd_ret[mask])
        return ic if not np.isnan(ic) else None
    except Exception:
        return None


def evaluate_expression_all_horizons(expr: str, df: pd.DataFrame, horizons: list[int], quiet: bool = False) -> list[dict]:
    """Compute expression once, evaluate IC for all horizons."""
    try:
        t0 = time.time()
        factor_vals = compute_factor_values(expr, df)
        if factor_vals is None:
            return []
    except Exception:
        return []

    if not isinstance(factor_vals, pd.Series):
        return []
    n_unique = factor_vals.nunique()
    if n_unique <= 1 or (n_unique <= 5 and factor_vals.var() < 1e-12):
        return []

    results = []
    for h in horizons:
        fwd_col = f"ret_{h}d"
        tmp = df[["trade_date"]].copy()
        tmp["factor_val"] = factor_vals
        tmp["fwd_ret"] = df[fwd_col]
        tmp = tmp.dropna(subset=["factor_val", "fwd_ret"])
        if len(tmp) < 100:
            continue

        def _ic_for_date(g):
            return compute_daily_ic(g["factor_val"], g["fwd_ret"])

        ic_by_date = tmp.groupby("trade_date", sort=True).apply(_ic_for_date, include_groups=False)
        ic_by_date = ic_by_date.dropna()
        if len(ic_by_date) < 20:
            continue

        ic_vals = ic_by_date.values
        mean_ic = float(np.mean(ic_vals))
        std_ic = float(np.std(ic_vals))
        ic_ir = mean_ic / max(std_ic, 1e-8)
        pos_pct = float(np.mean(ic_vals > 0))
        t_stat = mean_ic / max(std_ic / np.sqrt(len(ic_vals)), 1e-8)

        results.append({
            "expression": expr,
            "horizon": h,
            "n_days": len(ic_by_date),
            "mean_ic": round(mean_ic, 5),
            "std_ic": round(std_ic, 5),
            "ic_ir": round(ic_ir, 3),
            "pos_pct": round(pos_pct, 3),
            "t_stat": round(t_stat, 3),
            "mean_ic_abs": round(abs(mean_ic), 5),
        })
    return results


# ═══ 3. EXPRESSION DEFINITIONS ═══

def build_expression_list() -> list[tuple[str, str, str]]:
    expressions = []

    # ── A: Single-variable z-scores (for completeness) ──
    ca_vars = ["if_basis", "if_basis_csi500", "ih_basis", "qvix_300", "qvix_500", "qvix_50",
               "hv_iv_spread", "pcr_50etf", "pcr_300etf", "pcr_500etf"]
    for var in ca_vars:
        for w in [5, 10, 20, 40, 60]:
            expressions.append(("A_zscore", f"ts_z({var},{w})", f"ts_zscore({var}, {w})"))

    # ── B: Basis × stock-level ──
    basis_variants = [
        ("B_basis", "raw_basis", "(-1) * if_basis"),
        ("B_basis", "basis_delta_5", "(-1) * (if_basis - ts_mean(if_basis, 5))"),
        ("B_basis", "basis_delta_20", "(-1) * (if_basis - ts_mean(if_basis, 20))"),
        ("B_basis", "basis_x_stdvol", "(-1) * if_basis * rank(-ts_std(returns, 20))"),
        ("B_basis", "basis_x_amount", "(-1) * if_basis * rank(amount)"),
        ("B_basis", "basis_x_adv20", "(-1) * if_basis * rank(adv20)"),
        ("B_basis", "basis_x_ret_sign", "(-1) * if_basis * sign(ts_mean(returns, 20))"),
        ("B_basis", "basis_x_ret_zscore", "(-1) * if_basis * ts_zscore(ts_mean(returns, 20), 20)"),
        ("B_basis", "basis_x_rank_ret", "(-1) * if_basis * rank(ts_mean(returns, 20))"),
        ("B_basis", "basis_x_vwap_dev", "(-1) * if_basis * (close / vwap - 1)"),
        ("B_basis", "basis_x_ret_1d", "(-1) * if_basis * returns"),
        ("B_basis", "basis_x_intra_strength", "(-1) * if_basis * (close - open) / (high - low + 1e-8)"),
        ("B_basis", "z_basis_x_stdvol", "(-1) * ts_zscore(if_basis, 20) * rank(-ts_std(returns, 20))"),
        ("B_basis", "z_basis_x_amount", "(-1) * ts_zscore(if_basis, 20) * rank(amount)"),
        ("B_basis", "z_basis_x_rank_ret", "(-1) * ts_zscore(if_basis, 20) * rank(ts_mean(returns, 20))"),
    ]
    for cat, name, expr in basis_variants:
        expressions.append((cat, name, expr))

    # ── C: IC/IH basis × stock-level ──
    for var in ["if_basis_csi500", "ih_basis"]:
        for suffix, extra in [("stdvol", "rank(-ts_std(returns, 20))"), ("amount", "rank(amount)"),
                              ("ret_sign", "sign(ts_mean(returns, 20))")]:
            expressions.append(("C_ic_ih", f"{var}_x_{suffix}", f"(-1) * {var} * {extra}"))

    # ── D: QVIX × stock-level ──
    for var in ["qvix_300", "qvix_500", "qvix_50", "hv_iv_spread"]:
        for suffix, extra in [("stdvol", "rank(-ts_std(returns, 20))"), ("amount", "rank(amount)"),
                              ("ret_sign", "sign(ts_mean(returns, 20))")]:
            expressions.append(("D_qvix", f"z_{var}_x_{suffix}", f"(-1) * ts_zscore({var}, 20) * {extra}"))

    # ── E: PCR × stock-level ──
    for var in ["pcr_50etf", "pcr_300etf", "pcr_500etf"]:
        for suffix, extra in [("stdvol", "rank(-ts_std(returns, 20))"), ("amount", "rank(amount)"),
                              ("ret_sign", "sign(ts_mean(returns, 20))")]:
            expressions.append(("E_pcr", f"z_{var}_x_{suffix}", f"(-1) * ts_zscore({var}, 20) * {extra}"))

    # ── F: Multi-asset composites ──
    multi = [
        ("F_multi", "avg_basis_qvix_stdvol",
         "ts_mean((-1)*if_basis*rank(-ts_std(returns,20)), (-1)*ts_zscore(qvix_300,20)*rank(-ts_std(returns,20)))"),
        ("F_multi", "avg_basis_pcr_stdvol",
         "ts_mean((-1)*if_basis*rank(-ts_std(returns,20)), (-1)*ts_zscore(pcr_50etf,20)*rank(-ts_std(returns,20)))"),
        ("F_multi", "avg_basis_ic_stdvol",
         "ts_mean((-1)*if_basis*rank(-ts_std(returns,20)), (-1)*if_basis_csi500*rank(-ts_std(returns,20)))"),
        ("F_multi", "avg_basis_qvix_pcr_stdvol",
         "ts_mean((-1)*if_basis*rank(-ts_std(returns,20)), (-1)*ts_zscore(qvix_300,20)*rank(-ts_std(returns,20)), (-1)*ts_zscore(pcr_50etf,20)*rank(-ts_std(returns,20)))"),
        ("F_multi", "avg_basis_qvix_amount",
         "ts_mean((-1)*if_basis*rank(amount), (-1)*ts_zscore(qvix_300,20)*rank(amount))"),
        ("F_multi", "avg_all_stdvol",
         "ts_mean((-1)*if_basis*rank(-ts_std(returns,20)), (-1)*if_basis_csi500*rank(-ts_std(returns,20)), (-1)*ts_zscore(qvix_300,20)*rank(-ts_std(returns,20)))"),
    ]
    for cat, name, expr in multi:
        expressions.append((cat, name, expr))

    # ── G: Regime interaction ──
    regime = [
        ("G_regime", "z_basis_x_z_ret", "(-1)*ts_zscore(if_basis,20)*ts_zscore(ts_mean(returns,20),20)"),
        ("G_regime", "z_qvix_x_z_ret", "(-1)*ts_zscore(qvix_300,20)*ts_zscore(ts_mean(returns,20),20)"),
        ("G_regime", "z_pcr_x_z_ret", "(-1)*ts_zscore(pcr_50etf,20)*ts_zscore(ts_mean(returns,20),20)"),
        ("G_regime", "z_basis_x_rank_ret", "(-1)*ts_zscore(if_basis,20)*rank(ts_mean(returns,20))"),
    ]
    for cat, name, expr in regime:
        expressions.append((cat, name, expr))

    # ── H: Window sensitivity ──
    for w in [5, 10, 40]:
        expressions.append(("H_window", f"basis_x_stdvol_w{w}", f"(-1)*if_basis*rank(-ts_std(returns,{w}))"))
        expressions.append(("H_window", f"z_basis_x_stdvol_w{w}", f"(-1)*ts_zscore(if_basis,20)*rank(-ts_std(returns,{w}))"))
        expressions.append(("H_window", f"z_qvix_w{w}_x_stdvol", f"(-1)*ts_zscore(qvix_300,{w})*rank(-ts_std(returns,20))"))
        expressions.append(("H_window", f"z_pcr50_w{w}_x_stdvol", f"(-1)*ts_zscore(pcr_50etf,{w})*rank(-ts_std(returns,20))"))

    # ── I: Trend signals ──
    trend = [
        ("I_trend", "basis_trend_20_60", "(-1)*sign(ts_mean(if_basis,20)-ts_mean(if_basis,60))*rank(-ts_std(returns,20))"),
        ("I_trend", "basis_trend_5_20", "(-1)*sign(ts_mean(if_basis,5)-ts_mean(if_basis,20))*rank(-ts_std(returns,20))"),
        ("I_trend", "z_qvix_trend_20_60", "(-1)*sign(ts_zscore(qvix_300,20)-ts_zscore(qvix_300,60))*rank(-ts_std(returns,20))"),
        ("I_trend", "z_pcr_trend_20_60", "(-1)*sign(ts_zscore(pcr_50etf,20)-ts_zscore(pcr_50etf,60))*rank(-ts_std(returns,20))"),
    ]
    for cat, name, expr in trend:
        expressions.append((cat, name, expr))

    # ── J: Baseline stock-only factors ──
    baselines = [
        ("J_baseline", "rank_ret_20d", "rank(ts_mean(returns,20))"),
        ("J_baseline", "rank_stdvol_20d", "rank(-ts_std(returns,20))"),
        ("J_baseline", "rank_amount", "rank(amount)"),
        ("J_baseline", "rank_ret_5d", "rank(ts_mean(returns,5))"),
        ("J_baseline", "ret_1d", "returns"),
        ("J_baseline", "rank_vwap_dev", "rank(close/vwap-1)"),
    ]
    for cat, name, expr in baselines:
        expressions.append((cat, name, expr))

    # ── K: Cross-asset z × z ──
    cross_zs = [
        ("K_cross_z", "z_basis_x_z_qvix", "ts_zscore(if_basis,20)*ts_zscore(qvix_300,20)"),
        ("K_cross_z", "z_basis_x_z_pcr", "ts_zscore(if_basis,20)*ts_zscore(pcr_50etf,20)"),
        ("K_cross_z", "z_pcr_x_z_qvix", "ts_zscore(pcr_50etf,20)*ts_zscore(qvix_300,20)"),
    ]
    for cat, name, expr in cross_zs:
        expressions.append((cat, name, expr))

    # ── L: Basis spread × stock-level ──
    spreads = [
        ("L_spread", "if_minus_ic_x_stdvol", "(-1)*(if_basis-if_basis_csi500)*rank(-ts_std(returns,20))"),
        ("L_spread", "if_minus_ih_x_stdvol", "(-1)*(if_basis-ih_basis)*rank(-ts_std(returns,20))"),
        ("L_spread", "if_minus_ic_x_amount", "(-1)*(if_basis-if_basis_csi500)*rank(amount)"),
    ]
    for cat, name, expr in spreads:
        expressions.append((cat, name, expr))

    # ── M: Raw QVIX × stock-level ──
    for var in ["qvix_300", "qvix_50"]:
        for suffix, extra in [("stdvol", "rank(-ts_std(returns,20))"), ("amount", "rank(amount)")]:
            expressions.append(("M_qvix_raw", f"raw_{var}_x_{suffix}", f"(-1)*{var}*{extra}"))

    return expressions


# ═══ 4. RESULTS ═══

def print_results(results: list[dict], pool: str, top_n: int = 20, top_overall: int = 30):
    if not results:
        print("  No results.")
        return
    df_r = pd.DataFrame(results)

    # By horizon
    for h in sorted(df_r["horizon"].unique()):
        sub = df_r[df_r["horizon"] == h].sort_values("mean_ic_abs", ascending=False)
        print(f"\n{'='*80}")
        print(f"  {pool.upper()} — {h}d — Top {min(top_n, len(sub))}")
        print(f"{'='*80}")
        print(f"  {'Expression':52s} {'IC':>8s} {'IR':>6s} {'Pos%':>5s} {'t':>7s} {'N':>5s}")
        print(f"  {'-'*52} {'-'*8} {'-'*6} {'-'*5} {'-'*7} {'-'*5}")
        for _, r in sub.head(top_n).iterrows():
            print(f"  {r['expression']:52s} {r['mean_ic']:+8.4f} {r['ic_ir']:6.2f} {r['pos_pct']:4.0%} {r['t_stat']:+7.1f} {r['n_days']:5d}")

    # Overall
    print(f"\n{'='*80}")
    print(f"  OVERALL RANKING (mean |IC|)")
    print(f"{'='*80}")
    print(f"  {'Expression':55s} {'Avg|IC|':>8s}")
    print(f"  {'-'*55} {'-'*8}")
    for name, score in df_r.groupby("expression")["mean_ic_abs"].mean().sort_values(ascending=False).head(top_overall).items():
        print(f"  {name:55s} {score:8.4f}")

    # Best per category
    if "category" in df_r.columns:
        print(f"\n{'='*80}")
        print(f"  BEST PER CATEGORY")
        print(f"{'='*80}")
        for cat in sorted(df_r["category"].unique()):
            cdf = df_r[df_r["category"] == cat]
            best = cdf.loc[cdf["mean_ic_abs"].idxmax()]
            print(f"  {cat:15s}: {best['expression']:52s} IC={best['mean_ic']:+7.4f} IR={best['ic_ir']:5.2f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="hs300")
    parser.add_argument("--start-date", default="2015-01-01")
    parser.add_argument("--end-date", default="2025-12-31")
    parser.add_argument("--horizons", nargs="+", type=int, default=[1, 5, 10, 20])
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument("--top-overall", type=int, default=30)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--output")
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("Cross-Asset Factor Screening")
    logger.info("  Pool:      %s", args.pool)
    logger.info("  Date:      %s ~ %s", args.start_date, args.end_date)
    logger.info("  Horizons:  %s", args.horizons)

    df = load_data(args.pool, args.start_date, args.end_date)
    if len(df) < 100:
        logger.error("Insufficient data loaded")
        return
    df = add_forward_returns(df, args.horizons)

    expressions = build_expression_list()
    if args.quick:
        quick_cats = {"B_basis", "J_baseline", "C_ic_ih", "D_qvix", "E_pcr"}
        expressions = [e for e in expressions if e[0] in quick_cats]

    logger.info("Testing %d expressions...", len(expressions))

    all_results = []
    total = len(expressions)
    for idx, (cat, name, expr) in enumerate(expressions):
        t0 = time.time()
        results = evaluate_expression_all_horizons(expr, df, args.horizons, quiet=True)
        dt = time.time() - t0
        for r in results:
            r["category"] = cat
            r["name"] = name
            all_results.append(r)
        n_ok = len(results)
        if results:
            best_ic = max(results, key=lambda x: abs(x["mean_ic"]))
            logger.info("  [%d/%d] %s: %d horizons OK, best IC=%+.4f IR=%.2f (%.1fs)",
                        idx + 1, total, name, n_ok, best_ic["mean_ic"], best_ic["ic_ir"], dt)
        elif total > 20:
            pass  # silent skip

    print_results(all_results, args.pool, args.top_n, args.top_overall)

    if args.output:
        pd.DataFrame(all_results).to_csv(args.output, index=False)
        logger.info("Saved %d results to %s", len(all_results), args.output)

    n_success = len(set(r["expression"] for r in all_results))
    print(f"\n{'='*80}")
    print(f"  SUMMARY")
    print(f"{'='*80}")
    print(f"  Expressions tested:  {total}")
    print(f"  Successful:          {n_success} ({round(n_success/total*100)}%)")
    print(f"  Total results:       {len(all_results)} (expr × horizon)")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
