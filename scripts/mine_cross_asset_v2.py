#!/usr/bin/env python3
"""
Cross-Asset Factor Mining v2 — Three Strategies in Parallel

Strategy A (Time Series): Cross-asset variables predicting index forward returns
Strategy B (Sensitivity): ts_corr / ts_cov of stock returns vs cross-asset variables
Strategy D (Regime Switching): where(condition, stock_factor_A, stock_factor_B)

All strategies evaluated on multiple pools and horizons.
Output: ranked factors with IC/IR stats and orthogonal notes.
"""
from __future__ import annotations

import argparse, json, logging, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("mine_cross_asset_v2")

from qsearch.lib.expression import compute_factor_values

REPO_ROOT = Path(__file__).resolve().parent.parent

# ═══ 1. DATA LOADING ═══

def load_data(pool: str, start_date: str, end_date: str) -> pd.DataFrame:
    from qsearch.data.provider import DataProvider
    dp = DataProvider(cache_dir=str(REPO_ROOT / "data"))
    df = dp.load_price_data(pool, start_date, end_date)
    logger.info("Loaded %s: %d rows, %d stocks, %d dates",
                pool, len(df), df["stock_code"].nunique(), df["trade_date"].nunique())
    return df

def add_forward_returns(df: pd.DataFrame, horizons: list[int]) -> pd.DataFrame:
    df = df.sort_values(["stock_code", "trade_date"]).copy()
    for h in horizons:
        col = f"ret_{h}d"
        if col not in df.columns:
            df[col] = df.groupby("stock_code")["close"].pct_change(periods=-h).shift(-h)
    return df

# ═══ 2. IC COMPUTATION ═══

def _daily_ic(factor_vals: pd.Series, fwd_ret: pd.Series) -> float | None:
    mask = factor_vals.notna() & fwd_ret.notna()
    if mask.sum() < 10:
        return None
    try:
        ic, _ = spearmanr(factor_vals[mask], fwd_ret[mask])
        return ic if not np.isnan(ic) else None
    except Exception:
        return None

def eval_expression_all_horizons(expr: str, df: pd.DataFrame, horizons: list[int]) -> list[dict]:
    try:
        t0 = time.time()
        factor_vals = compute_factor_values(expr, df)
        if factor_vals is None or not isinstance(factor_vals, pd.Series):
            return []
    except Exception as e:
        logger.debug("Expr failed: %s -> %s", expr[:60], e)
        return []

    if factor_vals.nunique() <= 1:
        return []

    results = []
    for h in horizons:
        fwd_col = f"ret_{h}d"
        if fwd_col not in df.columns:
            continue
        tmp = df[["trade_date"]].copy()
        tmp["f"] = factor_vals
        tmp["r"] = df[fwd_col]
        tmp = tmp.dropna(subset=["f", "r"])
        if len(tmp) < 100:
            continue

        def _ic(g):
            return _daily_ic(g["f"], g["r"])
        ic_by_date = tmp.groupby("trade_date", sort=True).apply(_ic, include_groups=False)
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

# ═══ 3. STRATEGY DEFINITIONS ═══

# Cross-asset variables available in the data
CA_VARS = ["if_basis", "if_basis_csi500", "ih_basis", "if_basis_csi1000",
           "qvix_300", "qvix_500", "qvix_50",
           "pcr_50etf", "pcr_300etf", "pcr_500etf",
           "hv_iv_spread"]
CA_VARS_BASICS = ["if_basis", "if_basis_csi500", "ih_basis",
                  "qvix_300", "qvix_50",
                  "pcr_50etf", "pcr_300etf",
                  "hv_iv_spread"]
CA_VARS_QM = ["qvix_300", "qvix_50"]
CA_VARS_PCR = ["pcr_50etf", "pcr_300etf"]
CA_VARS_BASIS = ["if_basis", "if_basis_csi500", "ih_basis"]

def build_sensitivity_expressions() -> list[tuple[str, str, str]]:
    """Strategy B: Stock sensitivity to cross-asset variables."""
    exprs = []
    # ts_corr(returns, ca_var, window)
    for ca_var in CA_VARS_BASICS:
        for w in [5, 10, 20, 40, 60]:
            name = f"corr_returns_{ca_var}_{w}"
            expr = f"ts_corr(returns, {ca_var}, {w})"
            exprs.append(("B_corr", name, expr))

    # ts_cov(returns, ca_var, window) — raw covariance, captures magnitude
    for ca_var in CA_VARS_BASICS[:6]:  # subset to avoid too many
        for w in [10, 20, 40]:
            name = f"cov_returns_{ca_var}_{w}"
            expr = f"ts_cov(returns, {ca_var}, {w})"
            exprs.append(("B_cov", name, expr))

    # ts_delta sensitivity: 1-period change in cross-asset * returns interaction
    # This captures how stock returns react to CA changes
    for ca_var in CA_VARS_BASICS[:5]:
        name = f"z_corr_{ca_var}_20"
        expr = f"ts_zscore(ts_corr(returns, {ca_var}, 20), 30)"
        exprs.append(("B_zcorr", name, expr))

    # Lead-lag: correlation of returns with lagged CA changes
    for ca_var in CA_VARS_BASICS[:5]:
        for lag in [1, 2, 5]:
            name = f"corr_returns_lag{lag}_{ca_var}_20"
            expr = f"ts_corr(returns, ts_delta({ca_var}, {lag}), 20)"
            exprs.append(("B_lag", name, expr))

    # Cross-asset alpha: ts_corr of stock ret with CA ret direction
    # ts_corr(ts_std(returns,20), ca_var, 20) — vol reacts to macro
    for ca_var in ["if_basis"]:
        for w in [10, 20]:
            name = f"corr_vol_{ca_var}_{w}"
            expr = f"ts_corr(ts_std(returns,5), {ca_var}, {w})"
            exprs.append(("B_vol", name, expr))

    return exprs

def build_where_expressions() -> list[tuple[str, str, str]]:
    """Strategy D: regime-switching where() expressions."""
    exprs = []

    # Regime conditions from cross-asset variables
    regimes = []

    # hv_iv_spread conditions (vol spread regime)
    for var in ["hv_iv_spread"]:
        for comp, neg in [("< 0", 1), ("> 0", -1)]:
            label = f"hv_iv_{'neg' if '<' in comp else 'pos'}"
            regimes.append((f"{var} {comp}", neg, label))

    # qvix conditions (vol level regime)
    for var in ["qvix_300"]:
        for mult in [1.0, 1.5]:
            regimes.append((f"{var} > {mult}*ts_mean({var},20)", 1, f"qvix_high_{mult}x"))
            regimes.append((f"{var} < {mult}*ts_mean({var},20)", -1, f"qvix_low_{mult}x"))

    # if_basis conditions (futures basis regime)
    regimes.append(("if_basis < 0", 1, "basis_neg"))
    regimes.append(("if_basis > 0", -1, "basis_pos"))
    regimes.append(("if_basis < ts_mean(if_basis,20)", 1, "basis_below_ma"))
    regimes.append(("if_basis > ts_mean(if_basis,20)", -1, "basis_above_ma"))

    # pcr conditions (put/call regime)
    regimes.append(("pcr_50etf > ts_mean(pcr_50etf,20)", 1, "pcr_high"))
    regimes.append(("pcr_50etf < ts_mean(pcr_50etf,20)", -1, "pcr_low"))

    # Multi-condition regimes (combining two CA variables)
    # hv_iv_spread < 0 AND qvix_300 high = panic + high IV = strong recovery
    regimes.append(("hv_iv_spread < 0 & qvix_300 > ts_mean(qvix_300,20)", 1, "panic_high_iv"))
    # hv_iv_spread > 0 AND qvix_300 low = complacency + low IV = risk
    regimes.append(("hv_iv_spread > 0 & qvix_300 < ts_mean(qvix_300,20)", -1, "complacent_low_iv"))
    # if_basis negative AND hv_iv_spread negative = stress
    regimes.append(("if_basis < 0 & hv_iv_spread < 0", 1, "stress"))
    # if_basis positive AND hv_iv_spread positive = calm
    regimes.append(("if_basis > 0 & hv_iv_spread > 0", -1, "calm"))

    # Stock-level factors to pair with regimes
    stock_factors = [
        ("stdvol", "rank(-ts_std(returns,20))"),
        ("amount", "rank(amount)"),
        ("mom20", "rank(ts_mean(returns,20))"),
        ("ret1d", "returns"),
        ("vwap_dev", "rank(close/vwap-1)"),
        ("adv20", "rank(adv20)"),
        ("skew", "rank(ts_std(returns,5)/ts_std(returns,20))"),  # vol ratio
    ]

    for (cond, neg, clabel) in regimes:
        for sf_name, sf_expr in stock_factors:
            name = f"where_{clabel}_{sf_name}"
            # where(condition, stock_factor * neg, -stock_factor * neg)
            if neg > 0:
                expr = f"where({cond}, {sf_expr}, (-1)*({sf_expr}))"
            else:
                expr = f"where({cond}, (-1)*({sf_expr}), {sf_expr})"
            exprs.append(("D_where", name, expr))

    return exprs

def build_cross_expression_expressions() -> list[tuple[str, str, str]]:
    """Extended cross-asset expressions — additional interaction patterns."""
    exprs = []

    # Raw cross-asset × stock-level (monotonic transform, but useful as baseline)
    # Using raw CA values (not z-scored) to keep magnitude information
    for ca_var in ["if_basis", "if_basis_csi500", "qvix_300", "hv_iv_spread"]:
        for sf_name, sf_expr in [
            ("stdvol", "rank(-ts_std(returns,20))"),
            ("amount", "rank(amount)"),
        ]:
            name = f"raw_{ca_var}_x_{sf_name}"
            expr = f"(-1)*{ca_var}*{sf_expr}"
            exprs.append(("M_raw", name, expr))

        # z-scored version
        for sf_name, sf_expr in [
            ("stdvol", "rank(-ts_std(returns,20))"),
            ("amount", "rank(amount)"),
        ]:
            name = f"z_{ca_var}_x_{sf_name}"
            expr = f"(-1)*ts_zscore({ca_var},20)*{sf_expr}"
            exprs.append(("M_z", name, expr))

    # Regime interaction with ts_zscore (continuous regime, not binary)
    for ca_var in ["if_basis", "qvix_300", "hv_iv_spread"]:
        for sf_name, sf_expr in [
            ("stdvol", "ts_zscore(rank(-ts_std(returns,20)),20)"),
            ("amount", "ts_zscore(rank(amount),20)"),
        ]:
            name = f"z_{ca_var}_x_z_{sf_name}"
            expr = f"(-1)*ts_zscore({ca_var},20)*{sf_expr}"
            exprs.append(("M_zxz", name, expr))

    # Cross-asset trend direction
    for ca_var in ["if_basis", "qvix_300", "pcr_50etf", "hv_iv_spread"]:
        for sf_name, sf_expr in [
            ("stdvol", "rank(-ts_std(returns,20))"),
        ]:
            # Trend = sign of (short MA - long MA)
            name = f"trend_{ca_var}_20_60_x_{sf_name}"
            expr = f"(-1)*sign(ts_mean({ca_var},20)-ts_mean({ca_var},60))*{sf_expr}"
            exprs.append(("M_trend", name, expr))

    return exprs

def build_ts_momentum_expressions() -> list[tuple[str, str, str]]:
    """Time-series momentum / acceleration of CA variables as stock factors."""
    exprs = []
    # These are pure CA time-series signals that predict stock returns uniformly
    # Since they're market-level, they need a stock-level multiplier
    for ca_var in ["if_basis", "qvix_300", "hv_iv_spread", "pcr_50etf"]:
        # CA momentum: sign of CA change direction
        for sf_name, sf_expr in [("stdvol", "rank(-ts_std(returns,20))")]:
            name = f"ts_mom_{ca_var}_d5_x_{sf_name}"
            expr = f"(-1)*sign(ts_delta({ca_var},5))*{sf_expr}"
            exprs.append(("M_tsmom", name, expr))

    return exprs


# ═══ 4. MAIN ═══

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi500", choices=["hs300", "csi500", "csi1000"])
    parser.add_argument("--start-date", default="2015-01-01")
    parser.add_argument("--end-date", default="2025-12-31")
    parser.add_argument("--horizons", nargs="+", type=int, default=[1, 5, 10, 20])
    parser.add_argument("--strategies", nargs="+", default=["B", "D", "M"],
                        choices=["A", "B", "D", "M"],
                        help="A=time-series, B=sensitivity, D=where(), M=extended")
    parser.add_argument("--top-n", type=int, default=30)
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    # Load data
    logger.info("=" * 60)
    logger.info("Cross-Asset Factor Mining v2")
    logger.info("  Pool:      %s", args.pool)
    logger.info("  Date:      %s ~ %s", args.start_date, args.end_date)
    logger.info("  Horizons:  %s", args.horizons)
    logger.info("  Strategies: %s", args.strategies)

    df = load_data(args.pool, args.start_date, args.end_date)
    if len(df) < 100:
        logger.error("Insufficient data")
        return
    df = add_forward_returns(df, args.horizons)

    # Build expression list
    all_expressions = []
    if "B" in args.strategies:
        all_expressions.extend(build_sensitivity_expressions())
    if "D" in args.strategies:
        all_expressions.extend(build_where_expressions())
    if "M" in args.strategies:
        all_expressions.extend(build_cross_expression_expressions())
        all_expressions.extend(build_ts_momentum_expressions())

    logger.info("Testing %d expressions...", len(all_expressions))

    # Evaluate all
    all_results = []
    total = len(all_expressions)
    for idx, (cat, name, expr) in enumerate(all_expressions):
        t0 = time.time()
        results = eval_expression_all_horizons(expr, df, args.horizons)
        dt = time.time() - t0
        for r in results:
            r["category"] = cat
            r["name"] = name
            all_results.append(r)
        n_ok = len(results)
        if results:
            best_ic = max(results, key=lambda x: abs(x["mean_ic"]))
            logger.info("[%d/%d] %s: %d horizons, best IC=%+.4f IR=%.2f (%.1fs)",
                        idx+1, total, name, n_ok, best_ic["mean_ic"], best_ic["ic_ir"], dt)
        else:
            logger.debug("[%d/%d] %s: skipped (%.1fs)", idx+1, total, name, dt)

    # Print results
    if not all_results:
        logger.error("No valid results!")
        return

    df_r = pd.DataFrame(all_results)
    n_success = df_r["expression"].nunique()

    # Per-horizon top
    for h in sorted(df_r["horizon"].unique()):
        sub = df_r[df_r["horizon"] == h].sort_values("mean_ic_abs", ascending=False)
        print(f"\n{'='*80}")
        print(f"  {args.pool.upper()} — {h}d HORIZON — Top {min(args.top_n, len(sub))}")
        print(f"{'='*80}")
        print(f"  {'Category':12s} {'Expr Name':36s} {'IC':>8s} {'IR':>6s} {'Pos%':>5s} {'t':>7s} {'N':>5s}")
        print(f"  {'-'*12} {'-'*36} {'-'*8} {'-'*6} {'-'*5} {'-'*7} {'-'*5}")
        for _, r in sub.head(args.top_n).iterrows():
            print(f"  {r['category']:12s} {r['name'][:36]:36s} {r['mean_ic']:+8.4f} {r['ic_ir']:6.2f} {r['pos_pct']:4.0%} {r['t_stat']:+7.1f} {r['n_days']:5d}")

    # Overall ranking (mean |IC| across horizons)
    print(f"\n{'='*80}")
    print(f"  OVERALL RANKING (mean |IC| across horizons)")
    print(f"{'='*80}")
    aggr = df_r.groupby(["expression","name","category"]).agg(
        avg_ic=("mean_ic", "mean"),
        avg_abs_ic=("mean_ic_abs", "mean"),
        avg_ir=("ic_ir", "mean"),
        best_ic=("mean_ic", lambda x: max(x, key=abs)),
        best_ir=("ic_ir", lambda x: max(x, key=abs)),
        n_horizons=("horizon", "nunique"),
    ).reset_index()
    aggr = aggr.sort_values("avg_abs_ic", ascending=False)

    print(f"  {'Category':12s} {'Name':36s} {'Avg|IC|':>7s} {'AvgIC':>8s} {'AvgIR':>6s} {'BestIC':>8s} {'BestIR':>6s} {'N_h':>4s}")
    print(f"  {'-'*12} {'-'*36} {'-'*7} {'-'*8} {'-'*6} {'-'*8} {'-'*6} {'-'*4}")
    for _, r in aggr.head(args.top_n * 2).iterrows():
        print(f"  {r['category']:12s} {r['name'][:36]:36s} {r['avg_abs_ic']:7.4f} {r['avg_ic']:+8.4f} {r['avg_ir']:6.2f} {r['best_ic']:+8.4f} {r['best_ir']:6.2f} {r['n_horizons']:4d}")

    # Best per strategy
    print(f"\n{'='*80}")
    print(f"  BEST PER STRATEGY")
    print(f"{'='*80}")
    for cat in sorted(df_r["category"].unique()):
        cdf = df_r[df_r["category"] == cat]
        if cdf.empty:
            continue
        best = cdf.loc[cdf["mean_ic_abs"].idxmax()]
        print(f"  {cat:12s}: {best['name'][:40]:40s} IC={best['mean_ic']:+7.4f} IR={best['ic_ir']:5.2f} h={best['horizon']}d")

    # Save
    output_path = args.output or str(REPO_ROOT / "output" / f"cross_asset_mining_v2_{args.pool}.csv")
    df_r.to_csv(output_path, index=False)
    logger.info("Saved %d results to %s", len(df_r), output_path)

    # Summary
    print(f"\n{'='*80}")
    print(f"  SUMMARY")
    print(f"{'='*80}")
    print(f"  Expressions tested:  {total}")
    print(f"  Successful:          {n_success} ({round(n_success/total*100)}%)")
    print(f"  Total results:       {len(all_results)} (expr × horizon)")
    # Top 10 by mean |IC|
    print(f"\n  TOP 10 FACTORS (by mean |IC|):")
    for _, r in aggr.head(10).iterrows():
        print(f"    {r['avg_abs_ic']:.4f}  {r['avg_ic']:+6.4f}  IR={r['avg_ir']:.2f}  [{r['category']}] {r['name']}")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
