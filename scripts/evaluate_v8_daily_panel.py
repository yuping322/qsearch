#!/usr/bin/env python3
"""
Evaluate V8 daily factor panel using analysis_v2 QualityGate + FactorScorer.
"""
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
logger = logging.getLogger("eval_v8")

BASE = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE / "output"
EVAL_DIR = OUTPUT_DIR / "evaluation_v8_report"
EVAL_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE.parent / "analysis_v2"))


def load_factor_panel(csv_path: str, factor_name: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Load single factor from CSV and pivot to date×stock panel."""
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
    """Build forward return panels for multiple horizons."""
    logger.info("Loading price data for forward returns...")
    from qsearch.data.provider import DataProvider
    dp = DataProvider(cache_dir="data")
    price_df = dp.load_price_data(pool, start_date, end_date)
    price_df = price_df.sort_values(["stock_code", "trade_date"]).copy()
    price_df["trade_date"] = pd.to_datetime(price_df["trade_date"])
    
    horizons = [1, 5, 10, 20]
    panels = {}
    for h in horizons:
        fwd_col = f"fwd_ret_{h}"
        price_df[fwd_col] = price_df.groupby("stock_code")["pct_change"].transform(
            lambda x: x.shift(-1).rolling(h, min_periods=h).sum().shift(-(h-1)))
        rets = price_df[["trade_date", "stock_code", fwd_col]].dropna()
        panel = rets.pivot(index="trade_date", columns="stock_code", values=fwd_col).sort_index()
        panels[h] = panel
        logger.info("  %dd returns: %d dates x %d stocks", h, len(panel), panel.shape[1])
    return panels


def evaluate_factor(factor_name: str, panel: pd.DataFrame, returns_panels: dict) -> dict | None:
    """Run QualityGate + FactorScorer on one factor."""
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
    """Generate evaluation report."""
    if not records:
        print("\n  No evaluable factors found!")
        return
    pdf = pd.DataFrame(records).sort_values("total_score", ascending=False)
    pdf.to_csv(EVAL_DIR / "v8_evaluation.csv", index=False)
    
    print(f"\n{'='*80}")
    print("  V8 FACTOR EVALUATION — ANALYSIS_V2 QUALITYGATE")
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
    print(f"  {'Factor':35s} {'Score':>6s} {'Grade':4s} {'IC':>8s} {'IR':>8s} {'Spread':>8s}")
    print(f"  {'-'*70}")
    for _, r in pdf.head(15).iterrows():
        spd = r["annualized_spread"]
        print(f"  {r['factor_name']:35s} {r['total_score']:6.1f} {r['grade']:4s} "
              f"{r['ic_mean']:8.4f} {r['ic_ir']:8.4f} {spd if not pd.isna(spd) else 0:8.4f}")

    best = pdf.iloc[0]
    gap_90 = 90 - best["total_score"]
    gap_95 = 95 - best["total_score"]
    print(f"\n  A/A+ GAP ANALYSIS")
    print(f"  {'='*60}")
    print(f"  Best: {best['factor_name']} ({best['total_score']:.1f}, {best['grade']})")
    print(f"  Gap to A (90): {gap_90:.1f}")
    print(f"  Gap to A+ (95): {gap_95:.1f}")
    
    print(f"\n  DIMENSION BREAKDOWN (Top 5)")
    print(f"  {'='*70}")
    for _, r in pdf.head(5).iterrows():
        weighted = (r["dim_ic"] * 0.25 + r["dim_ir"] * 0.25 + r["dim_spread"] * 0.20 +
                    r["dim_stability"] * 0.15 + r["dim_capacity"] * 0.15)
        print(f"  {r['factor_name']:35s} IC={r['dim_ic']:5.1f} IR={r['dim_ir']:5.1f} "
              f"Spd={r['dim_spread']:5.1f} Stb={r['dim_stability']:5.1f} Cap={r['dim_capacity']:5.1f} "
              f"W={weighted:5.1f}")

    # A/A+ path analysis
    print(f"\n  PATH TO A (SCORE 90+)")
    print(f"  {'='*60}")
    print(f"  Current best: {best['total_score']:.1f}")
    print(f"  Current IC:   {best['ic_mean']:.4f} (needs ~0.30 for A)")
    print(f"  Current IR:   {best['ic_ir']:.4f} (needs ~1.0 for A)")
    print(f"  Current Spread: {best.get('annualized_spread', 0):.4f} (needs ~0.12 for max)")
    print(f"  Current Roll IC Std: {best.get('rolling_ic_std', 0):.4f} (needs <0.05 for max)")

    summary = {
        "evaluation_time": datetime.now().isoformat(),
        "n_factors": len(pdf),
        "grade_distribution": pdf["grade"].value_counts().to_dict(),
        "top_5": pdf.head(5).to_dict(orient="records"),
        "a_grade_gap": round(gap_90, 1),
        "best_factor": best["factor_name"],
        "best_score": best["total_score"],
    }
    with open(EVAL_DIR / "v8_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\n  Report: {EVAL_DIR}/")


def main():
    csv_path = str(OUTPUT_DIR / "daily_factors_v8_csi500.csv")
    pool = "csi500"
    start_date = "2021-06-21"
    end_date = "2026-06-18"
    max_factors = 20

    t0 = time.time()
    logger.info("=== V8 Daily Factor Panel Evaluation ===")
    
    # Load returns panels
    returns_panels = build_returns_panels(pool, start_date, end_date)
    if not returns_panels:
        logger.error("No returns panels loaded.")
        return

    # Load factor names from CSV header
    header = pd.read_csv(csv_path, nrows=0)
    factor_names = [c for c in header.columns if c not in ("trade_date", "stock_code")]
    factor_names = factor_names[:max_factors]
    logger.info("Factors to evaluate: %d (e.g. %s ...)", len(factor_names), factor_names[0])

    all_records = []
    for i, fname in enumerate(factor_names):
        logger.info("[%d/%d] %s ...", i+1, len(factor_names), fname)
        t1 = time.time()
        panel = load_factor_panel(csv_path, fname, start_date, end_date)
        if panel.empty:
            continue
        rec = evaluate_factor(fname, panel, returns_panels)
        if rec:
            all_records.append(rec)
            logger.info("  -> Score=%.1f Grade=%s IC=%.4f IR=%.4f (%.1fs)",
                        rec["total_score"], rec["grade"], rec["ic_mean"], rec["ic_ir"], time.time()-t1)

    generate_report(all_records)
    print(f"\nDone ({len(all_records)}/{len(factor_names)} factors, {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
