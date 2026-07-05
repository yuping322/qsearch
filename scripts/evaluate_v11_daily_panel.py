"""Evaluate V11 daily factor panel using analysis_v2 QualityGate + FactorScorer."""
from __future__ import annotations

import json
import logging
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval_v11")

BASE = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE / "output"
EVAL_DIR = OUTPUT_DIR / "evaluation_v11_report"
EVAL_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE.parent / "analysis_v2"))


def load_factor_panel(csv_path: str, factor_name: str, start_date: str, end_date: str) -> pd.DataFrame:
    cols = ["trade_date", "stock_code", factor_name]
    df = pd.read_csv(csv_path, usecols=cols, parse_dates=["trade_date"], dtype={"stock_code": str})
    mask = (df["trade_date"] >= pd.Timestamp(start_date)) & (df["trade_date"] <= pd.Timestamp(end_date))
    df = df[mask].dropna(subset=[factor_name])
    if df.empty:
        return pd.DataFrame()
    panel = df.pivot(index="trade_date", columns="stock_code", values=factor_name)
    panel = panel.sort_index().ffill(limit=2)
    return panel


def build_returns_panels(pool: str, start_date: str, end_date: str) -> dict[int, pd.DataFrame]:
    """Build forward return panels from precomputed cache."""
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    horizons = [1, 5, 10, 20]
    panels = {}
    cache_root = BASE / "data"
    for h in horizons:
        cache_file = cache_root / f"fwd_ret_{h}d.parquet"
        if not cache_file.exists():
            logger.warning("Cache %s not found, loading raw data...", cache_file)
            from qsearch.data.provider import DataProvider
            dp = DataProvider(cache_dir="data")
            price_df = dp.load_price_data(pool, start_date, end_date)
            if price_df.empty:
                logger.error("No price data loaded.")
                return {}
            price_df = price_df.sort_values(["stock_code", "trade_date"]).copy()
            price_df["trade_date"] = pd.to_datetime(price_df["trade_date"])
            fwd_col = f"fwd_ret_{h}"
            price_df[fwd_col] = price_df.groupby("stock_code")["pct_change"].transform(
                lambda x: x.shift(-1).rolling(h, min_periods=h).sum().shift(-(h-1)))
            rets = price_df[["trade_date", "stock_code", fwd_col]].dropna()
            panel = rets.pivot(index="trade_date", columns="stock_code", values=fwd_col).sort_index()
        else:
            df = pd.read_parquet(cache_file)
            df = df[(df["trade_date"] >= start) & (df["trade_date"] <= end)]
            panel = df.pivot(index="trade_date", columns="stock_code", values="fwd_ret").sort_index()
        panels[h] = panel
        logger.info("  %dd returns: %d dates x %d stocks", h, len(panel), panel.shape[1])
    return panels


def evaluate_factor(factor_name: str, panel: pd.DataFrame, returns_panels: dict) -> dict | None:
    from analysis_v2.evaluation import QualityGate, FactorScorer
    qg = QualityGate()
    scorer = FactorScorer()
    try:
        result = qg.validate_factor(panel, returns_panels, factor_name=factor_name)
    except Exception as e:
        logger.warning("  QualityGate failed: %s", e)
        return None
    score = scorer.score(result, period=5, factor_name=factor_name)
    ic = result.ic_analysis
    grp = result.group_analysis
    stb = result.stability_analysis
    cap = result.capacity_analysis
    return {
        "factor_name": factor_name,
        "total_score": score.total_score,
        "grade": score.grade,
        "ic_mean": round(ic.ic_mean, 6),
        "ic_std": round(ic.ic_std, 6),
        "ic_ir": round(ic.ic_ir, 6),
        "t_stat": round(ic.t_stat, 2),
        "ic_significance": round(ic.ic_significance, 4),
        "ic_half_life": round(ic.ic_half_life, 1),
        "q1_return": round(grp.q1_return, 6),
        "q5_return": round(grp.q5_return, 6),
        "spread_return": round(grp.spread_return, 6),
        "annualized_spread": round(grp.annualized_spread, 6),
        "monotonicity": round(grp.monotonicity, 4),
        "rolling_ic_mean": round(stb.rolling_ic_mean, 6),
        "rolling_ic_std": round(stb.rolling_ic_std, 6),
        "turnover_ratio": round(stb.turnover_ratio, 4),
        "coverage_ratio": round(cap.coverage_ratio, 4),
        "dim_ic": score.dimension_scores.get("ic", 0),
        "dim_ir": score.dimension_scores.get("ir", 0),
        "dim_spread": score.dimension_scores.get("spread", 0),
        "dim_stability": score.dimension_scores.get("stability", 0),
        "dim_capacity": score.dimension_scores.get("capacity", 0),
    }


def generate_report(records: list[dict]):
    if not records:
        print("\n  No evaluable factors found!")
        return
    pdf = pd.DataFrame(records).sort_values("total_score", ascending=False)
    pdf.to_csv(EVAL_DIR / "v11_evaluation.csv", index=False)

    print(f"\n{'='*80}")
    print("  V11 FACTOR EVALUATION — ANALYSIS_V2 QUALITYGATE")
    print(f"{'='*80}")
    print(f"\n  Evaluated: {len(pdf)} factors")

    print(f"\n  GRADE DISTRIBUTION")
    print(f"  {'-'*60}")
    for g in ["A+", "A", "A-", "B+", "B", "B-", "C+", "C", "C-", "D"]:
        cnt = (pdf["grade"] == g).sum()
        if cnt:
            bar = "█" * max(1, int(cnt / len(pdf) * 60))
            print(f"  {g:3s} | {cnt:3d} | {bar}")

    print(f"\n  {'='*70}")
    print(f"  {'Factor':40s} {'Score':>6s} {'Grade':4s} {'IC':>8s} {'IR':>8s} {'Spread':>8s}")
    print(f"  {'-'*70}")
    for _, r in pdf.head(20).iterrows():
        spd = r["annualized_spread"]
        print(f"  {r['factor_name']:40s} {r['total_score']:6.1f} {r['grade']:4s} "
              f"{r['ic_mean']:8.4f} {r['ic_ir']:8.4f} {spd if not pd.isna(spd) else 0:8.4f}")

    best = pdf.iloc[0]
    print(f"\n  BEST FACTOR: {best['factor_name']} ({best['total_score']:.1f}, {best['grade']})")
    print(f"  IC={best['ic_mean']:.4f} IR={best['ic_ir']:.4f} Spread={best['annualized_spread']:.4f}")

    # Compare pure vs CA beta best
    pure_rows = pdf[pdf["factor_name"].str.contains("v11_pure_", na=False)]
    beta_rows = pdf[pdf["factor_name"].str.contains("v11_bc_", na=False)]
    if not pure_rows.empty:
        print(f"\n  BEST PURE STOCK: {pure_rows.iloc[0]['factor_name']} "
              f"({pure_rows.iloc[0]['total_score']:.1f}, {pure_rows.iloc[0]['grade']})")
    if not beta_rows.empty:
        print(f"  BEST CA BETA×CHAR: {beta_rows.iloc[0]['factor_name']} "
              f"({beta_rows.iloc[0]['total_score']:.1f}, {beta_rows.iloc[0]['grade']})")

    # Ensemble results
    ens_rows = pdf[pdf["factor_name"].str.contains("ens", na=False)]
    if not ens_rows.empty:
        print(f"\n  ENSEMBLE RESULTS")
        for _, r in ens_rows.head(5).iterrows():
            print(f"  {r['factor_name']:40s} {r['total_score']:6.1f} {r['grade']:4s} "
                  f"{r['ic_mean']:8.4f} {r['ic_ir']:8.4f}")

    # Score gap analysis
    gap_80 = 80 - best["total_score"]
    gap_90 = 90 - best["total_score"]
    print(f"\n  GAP ANALYSIS")
    print(f"  Gap to A- (80): {gap_80:.1f}")
    print(f"  Gap to A  (90): {gap_90:.1f}")
    print(f"  Need IC={(90 - 0.25*100 - 0.20*100 - 0.15*100 - 0.15*100)/0.25/200:.4f} for A (assuming max IR+spread+stability+capacity)")

    summary = {
        "evaluation_time": datetime.now().isoformat(),
        "n_factors": len(pdf),
        "grade_distribution": pdf["grade"].value_counts().to_dict(),
        "top_10": pdf.head(10).to_dict(orient="records"),
        "best_factor": best["factor_name"],
        "best_score": best["total_score"],
        "a_grade_gap": round(gap_90, 1),
    }
    with open(EVAL_DIR / "v11_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\n  Report: {EVAL_DIR}/")


def main():
    csv_path = str(OUTPUT_DIR / "daily_factors_v11_csi500.csv")
    pool = "csi500"
    start_date = "2021-06-21"
    end_date = "2026-06-18"
    max_factors = 60  # Evaluate 15 ensembles + 45 best base factors

    t0 = time.time()
    logger.info("=== V11 Daily Factor Panel Evaluation ===")

    returns_panels = build_returns_panels(pool, start_date, end_date)
    if not returns_panels:
        logger.error("No returns panels loaded.")
        return

    header = pd.read_csv(csv_path, nrows=0)
    factor_names = [c for c in header.columns if c not in ("trade_date", "stock_code")]

    # Put ensembles first (what we care about most)
    ensemble_names = [c for c in factor_names if 'ens' in c or 'mega' in c or 'strong' in c]
    regular_names = [c for c in factor_names if c not in ensemble_names]
    # Sort regular by IC estimate so we evaluate the best first
    ic_path = Path(csv_path).parent / "v11_ic_estimates_csi500.json"
    if ic_path.exists():
        with open(ic_path) as f:
            ic_data = json.load(f)
        regular_names.sort(key=lambda x: abs(ic_data.get(x, 0)), reverse=True)

    ordered_names = ensemble_names + regular_names
    ordered_names = ordered_names[:max_factors]
    logger.info("Factors to evaluate: %d (ensembles included)", len(ordered_names))

    all_records = []
    for i, fname in enumerate(ordered_names):
        logger.info("[%d/%d] %s ...", i+1, len(ordered_names), fname)
        t1 = time.time()
        panel = load_factor_panel(csv_path, fname, start_date, end_date)
        if panel.empty:
            logger.info("  -> empty panel, skipping")
            continue
        rec = evaluate_factor(fname, panel, returns_panels)
        if rec:
            all_records.append(rec)
            logger.info("  -> Score=%.1f Grade=%s IC=%.4f IR=%.4f (%.1fs)",
                        rec["total_score"], rec["grade"], rec["ic_mean"], rec["ic_ir"], time.time()-t1)

    generate_report(all_records)
    print(f"\nDone ({len(all_records)}/{len(ordered_names)} factors, {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
