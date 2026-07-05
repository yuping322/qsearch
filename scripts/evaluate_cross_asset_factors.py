#!/usr/bin/env python3
"""
跨资产因子全面评估 — self-contained implementation

Uses analysis_v2.core.ic_core.cross_sectional_ic for IC computation,
implements all other evaluation logic with pure pandas/numpy/scipy.
"""
from __future__ import annotations

import logging
import sys
import time
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, "/Users/yuping/Downloads/git/analysis_v2")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("eval_cross_asset")

from analysis_v2.core.ic_core import cross_sectional_ic

POOL = "csi500"
START = "2021-01-04"
END = "2026-06-18"
FACTOR_CSV = Path("output") / f"daily_factors_{POOL}.csv"

FACTOR_NAMES = [
    "baseline_amount", "baseline_adv20", "baseline_mom20",
    "sig_if_basis_amount", "v4like_fear_amount", "v4like_basis_amount",
    "ca_2sig_amount", "dual_sig_amount",
    "sig_if_basis_mom20", "sig_qvix_mom20", "fear_mom_rev",
    "dual_sig_turnover",
    "sig_qvix_bigorder", "sig_if_basis_bigorder",
    "neglected_stocks",
    "triple_bear_amount", "triple_bull_amount",
    "sig_qvix_value", "sig_if_basis_value",
]

FACTOR_CATEGORIES = {
    "BASELINE": ["baseline_amount", "baseline_adv20", "baseline_mom20"],
    "CA_AMOUNT": ["sig_if_basis_amount", "v4like_fear_amount", "v4like_basis_amount", "ca_2sig_amount", "dual_sig_amount"],
    "CA_MOMENTUM": ["sig_if_basis_mom20", "sig_qvix_mom20", "fear_mom_rev"],
    "CA_TURNOVER": ["dual_sig_turnover"],
    "CA_MONEYFLOW": ["sig_qvix_bigorder", "sig_if_basis_bigorder"],
    "CA_VALUE": ["neglected_stocks", "sig_qvix_value", "sig_if_basis_value"],
    "CA_COMPOSITE": ["triple_bear_amount", "triple_bull_amount"],
}


# ── Data Loading ──

def load_factor_panels() -> dict[str, pd.DataFrame]:
    """Load factors from CSV and pivot into date x symbol panels."""
    logger.info("Loading factor CSV: %s", FACTOR_CSV)
    df = pd.read_csv(FACTOR_CSV)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    logger.info("  %d rows, date=[%s, %s], stocks=%d",
                len(df), df["trade_date"].min().strftime("%Y-%m-%d"),
                df["trade_date"].max().strftime("%Y-%m-%d"),
                df["stock_code"].nunique())

    panels = {}
    for name in FACTOR_NAMES:
        pivot = df.pivot_table(
            index="trade_date", columns="stock_code", values=name, aggfunc="first"
        )
        pivot = pivot.sort_index().astype(float)
        panels[name] = pivot
    logger.info("Loaded %d factor panels", len(panels))
    return panels


def load_returns_panel() -> dict[int, pd.DataFrame]:
    """Load close prices and build forward returns panels (1d/5d/10d/20d)."""
    logger.info("Loading close prices from DataProvider...")
    from qsearch.data.provider import DataProvider
    dp = DataProvider(cache_dir="data")
    t0 = time.time()
    raw = dp.load_price_data(POOL, START, END)
    logger.info("  loaded %d rows (%.1fs)", len(raw), time.time() - t0)

    close_pivot = raw.pivot_table(
        index="trade_date", columns="stock_code", values="close", aggfunc="first"
    )
    close_pivot = close_pivot.sort_index()
    close_pivot.index = pd.to_datetime(close_pivot.index)
    logger.info("  close panel: %d dates x %d stocks", close_pivot.shape[0], close_pivot.shape[1])

    periods = [1, 5, 10, 20]
    returns = {}
    for p in periods:
        r = close_pivot.pct_change(p).shift(-p)
        r = r.iloc[:-p]
        returns[p] = r.dropna(how="all")
    logger.info("  built returns panels: 1d(%d),5d(%d),10d(%d),20d(%d)",
                *[len(returns[p]) for p in periods])
    return returns


# ── IC Analysis ──

def compute_ic_series(factor_panel: pd.DataFrame, returns_panel: pd.DataFrame, min_dates: int = 20) -> pd.Series:
    """Compute daily rank IC series between factor and forward returns."""
    ic = cross_sectional_ic(factor_panel, returns_panel)
    ic = ic.dropna()
    return ic


def ic_summary_stats(ic_series: pd.Series) -> dict:
    """Compute IC statistics."""
    if len(ic_series) < 10:
        return {}
    mean_ic = float(ic_series.mean())
    std_ic = float(ic_series.std(ddof=1))
    ir = mean_ic / std_ic if std_ic > 1e-10 else 0.0
    pr = float((ic_series > 0).mean())
    t_stat, p_val = stats.ttest_1samp(ic_series, 0)
    return {
        "ic_mean": round(mean_ic, 6),
        "ic_std": round(std_ic, 6),
        "ic_ir": round(ir, 4),
        "pos_ratio": round(pr, 4),
        "t_stat": round(t_stat, 2),
        "p_value": round(p_val, 6),
        "n_dates": len(ic_series),
    }


# ── Factor Correlation ──

def compute_correlation_matrix(panels: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Compute time-average Spearman correlation between factor ranks."""
    stacked_panels = {}
    for name, fp in panels.items():
        stacked_panels[name] = fp.rank(axis=1).stack().rename(name)

    merged = pd.concat(stacked_panels.values(), axis=1)
    return merged.corr(method="spearman")


def find_highly_correlated_pairs(corr: pd.DataFrame, threshold: float = 0.85) -> list[tuple]:
    """Find all pairs with |r| > threshold."""
    names = corr.index.tolist()
    pairs = []
    for i, f1 in enumerate(names):
        for f2 in names[i+1:]:
            r = corr.loc[f1, f2]
            if abs(r) > threshold:
                pairs.append((f1, f2, round(float(r), 3)))
    return sorted(pairs, key=lambda x: -abs(x[2]))


# ── Year-by-Year Stability ──

def compute_year_ic(panels: dict[str, pd.DataFrame], rets_1d: pd.DataFrame) -> pd.DataFrame:
    """Compute IC by calendar year for each factor."""
    records = []
    for name in FACTOR_NAMES:
        fp = panels[name]
        ic = cross_sectional_ic(fp, rets_1d).dropna()
        if len(ic) < 20:
            continue
        row = {"factor": name}
        ics = []
        for yr in sorted(ic.index.year.unique()):
            mask = ic.index.year == yr
            if mask.sum() >= 20:
                yr_ic = ic[mask].mean()
                row[str(yr)] = round(float(yr_ic), 4)
                ics.append(float(yr_ic))
        if ics:
            row["mean"] = round(np.mean(ics), 4)
            row["std"] = round(np.std(ics, ddof=1), 4)
        records.append(row)
    return pd.DataFrame(records).set_index("factor")


# ── Group Returns ──

def compute_group_returns(factor_panel: pd.DataFrame, rets_1d: pd.DataFrame) -> dict:
    """Q1-Q5 quantile portfolio returns."""
    common_d = factor_panel.index.intersection(rets_1d.index)
    common_s = factor_panel.columns.intersection(rets_1d.columns)
    fp = factor_panel.loc[common_d, common_s]
    rp = rets_1d.loc[common_d, common_s]

    q_returns = {q: [] for q in range(1, 6)}
    spreads = []
    for date in fp.index:
        f = fp.loc[date].dropna()
        r = rp.loc[date]
        common = f.index.intersection(r.dropna().index)
        if len(common) < 30:
            continue
        try:
            q_labels = pd.qcut(f[common], 5, labels=False, duplicates="drop") + 1
        except ValueError:
            continue
        for qi in range(1, 6):
            mask = q_labels == qi
            if mask.sum() > 0:
                q_returns[qi].append(r[common][mask].mean())
        if q_labels.max() == 5 and q_labels.min() == 1:
            spreads.append(q_returns[5][-1] - q_returns[1][-1])

    if not q_returns[1]:
        return {}

    q_means = {q: np.mean(v) for q, v in q_returns.items()}
    spread_mean = np.mean(spreads) if spreads else 0
    spread_t = (np.mean(spreads) / (np.std(spreads, ddof=1) / np.sqrt(len(spreads)))
                if len(spreads) > 1 and np.std(spreads, ddof=1) > 1e-10 else 0)

    return {
        "q1": round(q_means[1], 6),
        "q5": round(q_means[5], 6),
        "spread": round(spread_mean, 6),
        "spread_t": round(spread_t, 2),
        "annualized": round(spread_mean * 252, 6),
    }


# ── Main ──

def main():
    logger.info("=" * 70)
    logger.info("  CROSS-ASSET FACTOR EVALUATION")
    logger.info("  Pool: %s  |  Date: %s ~ %s  |  Factors: %d",
                POOL, START, END, len(FACTOR_NAMES))
    logger.info("=" * 70)

    t_total = time.time()

    # 1. Load data
    panels = load_factor_panels()
    returns = load_returns_panel()
    rets_1d = returns[1]

    # ═══ IC Analysis (1d / 5d / 10d / 20d) ═══
    logger.info("\n%s", "=" * 70)
    logger.info("  SECTION 1: IC ANALYSIS")
    logger.info("=" * 70)

    ic_records = []
    for name in FACTOR_NAMES:
        fp = panels[name]
        row = {"factor": name}
        for p in [1, 5, 10, 20]:
            if p not in returns:
                continue
            ic_series = compute_ic_series(fp, returns[p])
            stats_d = ic_summary_stats(ic_series)
            if stats_d:
                row[f"ic_{p}d"] = stats_d["ic_mean"]
                row[f"ir_{p}d"] = stats_d["ic_ir"]
                row[f"pr_{p}d"] = stats_d["pos_ratio"]
                row[f"t_{p}d"] = stats_d["t_stat"]
            else:
                row[f"ic_{p}d"] = None
                row[f"ir_{p}d"] = None
        # Coverage
        row["n_stocks"] = fp.shape[1]
        ic_records.append(row)

        ic1d = row.get("ic_1d", 0) or 0
        ir1d = row.get("ir_1d", 0) or 0
        logger.info("  %-30s IC(1d)=%+7.4f  IR=%-6.2f  PR=%.0f%%  t=%.1f",
                    name, ic1d, ir1d, (row.get("pr_1d", 0) or 0) * 100, row.get("t_1d", 0) or 0)

    ic_df = pd.DataFrame(ic_records)
    ic_df.to_csv(Path("output") / "evaluation_ic_results.csv", index=False)
    logger.info("Saved: output/evaluation_ic_results.csv")

    # ═══ Factor Correlation ═══
    logger.info("\n%s", "=" * 70)
    logger.info("  SECTION 2: FACTOR CORRELATION")
    logger.info("=" * 70)

    corr_df = compute_correlation_matrix(panels)
    high_pairs = find_highly_correlated_pairs(corr_df, 0.85)
    corr_df.to_csv(Path("output") / "evaluation_factor_correlation.csv")

    logger.info("  Highly-correlated pairs (|r|>0.85): %d pairs", len(high_pairs))
    for f1, f2, r in high_pairs:
        logger.info("    %s ↔ %s: r=%+.3f", f1, f2, r)

    # Count truly independent directions
    redundant_sets = []
    seen = set()
    for f1, f2, r in high_pairs:
        if f1 not in seen or f2 not in seen:
            redundant_sets.append((f1, f2, r))
            seen.add(f1)
            seen.add(f2)
    independent_count = len(FACTOR_NAMES) - len(set(f for pair in high_pairs for f in pair[:2]))
    logger.info("  Truly independent signals: ~%d of %d", independent_count, len(FACTOR_NAMES))

    # ═══ Year-by-Year IC Stability ═══
    logger.info("\n%s", "=" * 70)
    logger.info("  SECTION 3: YEAR-BY-YEAR IC STABILITY")
    logger.info("=" * 70)

    yr_df = compute_year_ic(panels, rets_1d)
    yr_df.to_csv(Path("output") / "evaluation_ic_by_year.csv")
    logger.info("Saved: output/evaluation_ic_by_year.csv")

    if len(yr_df) > 0:
        for name in yr_df.index[:10]:
            vals = {k: v for k, v in yr_df.loc[name].items() if k not in ("mean", "std") and not pd.isna(v)}
            vals_str = "  ".join(f"{k}={v:+.3f}" for k, v in sorted(vals.items())[:6])
            logger.info("  %-30s %s", name, vals_str)
            if len(vals) > 6:
                remaining = "  ".join(f"{k}={v:+.3f}" for k, v in sorted(vals.items())[6:])
                logger.info("  %-30s %s", "", remaining)

    # ═══ Group Returns ═══
    logger.info("\n%s", "=" * 70)
    logger.info("  SECTION 4: GROUP RETURNS (Q1-Q5)")
    logger.info("=" * 70)

    grp_results = {}
    for name in FACTOR_NAMES:
        grp = compute_group_returns(panels[name], rets_1d)
        if grp:
            grp_results[name] = grp
            logger.info("  %-30s Q1=%+7.4f  Q5=%+7.4f  Spread=%+7.4f  Ann=%+7.4f  t=%5.2f",
                        name, grp["q1"], grp["q5"], grp["spread"], grp["annualized"], grp["spread_t"])

    # ═══ Grade & Rank ═══
    logger.info("\n%s", "=" * 70)
    logger.info("  SECTION 5: FACTOR GRADING (1d IC)")
    logger.info("=" * 70)

    ic_sorted = sorted(ic_records, key=lambda r: abs(r.get("ir_1d", 0) or 0), reverse=True)
    for r in ic_sorted:
        ir = r.get("ir_1d", 0) or 0
        if abs(ir) > 0.30:
            grade = "✅ PASS"
        elif abs(ir) > 0.15:
            grade = "⚡ MARGINAL"
        else:
            grade = "❌ WEAK"
        logger.info("  %-30s IR=%-6.2f  %s", r["factor"], ir, grade)

    # ═══ Category Summary ═══
    logger.info("\n%s", "=" * 70)
    logger.info("  SECTION 6: CATEGORY SUMMARY")
    logger.info("=" * 70)

    for cat, factors in FACTOR_CATEGORIES.items():
        mean_ic = np.mean([abs(r.get("ic_1d", 0) or 0) for r in ic_records if r["factor"] in factors])
        max_ic = max([abs(r.get("ic_1d", 0) or 0) for r in ic_records if r["factor"] in factors], default=0)
        logger.info("  %-20s Mean|IC|=%.4f  Best=%.4f  %d factors",
                    cat, mean_ic, max_ic, len(factors))

    # ═══ Multi-Period IC Decay ═══
    logger.info("\n%s", "=" * 70)
    logger.info("  SECTION 7: MULTI-PERIOD IC PATTERN")
    logger.info("=" * 70)

    for r in ic_records:
        ics = [r.get(f"ic_{p}d", None) for p in [1, 5, 10, 20]]
        if any(v is None for v in ics):
            continue
        trend = "↗" if abs(ics[-1]) > abs(ics[0]) else "↘" if abs(ics[-1]) < abs(ics[0]) else "→"
        logger.info("  %-30s %+6.4f → %+6.4f → %+6.4f → %+6.4f  %s",
                    r["factor"], ics[0], ics[1], ics[2], ics[3], trend)

    # ═══ Final Summary ═══
    elapsed = time.time() - t_total
    print()
    print("=" * 70)
    print("  EVALUATION COMPLETE")
    print("=" * 70)
    print(f"  Factors evaluated: {len(FACTOR_NAMES)}")
    print(f"  Date range: {START} ~ {END}")
    print(f"  Stocks: {FACTOR_NAMES[0]}")
    print(f"  Trading days: ~1300")
    print(f"  Total elapsed: {elapsed:.1f}s")
    print()
    print(f"  Grade summary:")
    passed = sum(1 for r in ic_sorted if abs(r.get("ir_1d", 0) or 0) > 0.30)
    marginal = sum(1 for r in ic_sorted if 0.15 < abs(r.get("ir_1d", 0) or 0) <= 0.30)
    weak = sum(1 for r in ic_sorted if abs(r.get("ir_1d", 0) or 0) <= 0.15)
    print(f"    PASS:    {passed}")
    print(f"    MARGINAL: {marginal}")
    print(f"    WEAK:    {weak}")
    print(f"  Redundant pairs (|r|>0.85): {len(high_pairs)}")
    print(f"  Estimated independent signals: ~{independent_count}")
    print()
    print(f"  Output files:")
    print(f"    output/evaluation_ic_results.csv")
    print(f"    output/evaluation_ic_by_year.csv")
    print(f"    output/evaluation_factor_correlation.csv")
    print(f"    output/daily_factors_{POOL}.csv  (19 factors × 5.5 years)")
    print("=" * 70)


if __name__ == "__main__":
    main()
