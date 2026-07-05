#!/usr/bin/env python3
"""
evaluate_v7_daily_panel.py — 使用 analysis_v2 QualityGate + FactorScorer
对 V7 日频因子面板进行全面评估 & A/A+ 评级分析。

Usage:
    python scripts/evaluate_v7_daily_panel.py \
        --factor-csv output/daily_factors_v7_csi500.csv \
        --pool csi500 \
        --start-date 2021-06-21 --end-date 2026-06-18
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

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("eval_daily_panel")

BASE = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE / "output"
EVAL_DIR = OUTPUT_DIR / "evaluation_v7_report"
EVAL_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE.parent / "analysis_v2"))


def load_factor_panel(
    csv_path: str, factor_name: str, start_date: str, end_date: str
) -> pd.DataFrame:
    """Load a single factor from CSV and pivot to date × stock panel."""
    logger.info("  Loading factor '%s' from CSV ...", factor_name)
    cols = ["trade_date", "stock_code", factor_name]
    df = pd.read_csv(csv_path, usecols=cols, parse_dates=["trade_date"],
                     dtype={"stock_code": str})
    mask = (df["trade_date"] >= pd.Timestamp(start_date)) & (
        df["trade_date"] <= pd.Timestamp(end_date)
    )
    df = df[mask].dropna(subset=[factor_name])
    if df.empty:
        return pd.DataFrame()
    panel = df.pivot(index="trade_date", columns="stock_code", values=factor_name)
    panel = panel.sort_index().ffill(limit=2)
    logger.info("    Panel: %d dates x %d stocks", len(panel), panel.shape[1])
    return panel


def build_returns_panels(pool: str, start_date: str, end_date: str) -> dict[int, pd.DataFrame]:
    """Build forward return panels for multiple horizons."""
    logger.info("Loading price data for forward returns...")
    from qsearch.data.provider import DataProvider
    dp = DataProvider(cache_dir="data")
    price_df = dp.load_price_data(pool, start_date, end_date)
    if len(price_df) < 100:
        logger.error("Insufficient price data loaded")
        return {}
    price_df = price_df.sort_values(["stock_code", "trade_date"]).copy()
    price_df["trade_date"] = pd.to_datetime(price_df["trade_date"])
    horizons = [1, 5, 10, 20]
    returns_panels: dict[int, pd.DataFrame] = {}
    for h in horizons:
        fwd_col = f"fwd_ret_{h}"
        price_df[fwd_col] = price_df.groupby("stock_code")["close"].pct_change(-h)
        rets = price_df[["trade_date", "stock_code", fwd_col]].dropna()
        rets_panel = rets.pivot(index="trade_date", columns="stock_code", values=fwd_col).sort_index()
        returns_panels[h] = rets_panel
        logger.info("  %dd returns: %d dates x %d stocks", h, len(rets_panel), rets_panel.shape[1])
    return returns_panels


def evaluate_single_factor(factor_name: str, factor_panel: pd.DataFrame,
                           returns_panels: dict[int, pd.DataFrame]) -> dict | None:
    """Run QualityGate + FactorScorer."""
    from analysis_v2.evaluation import QualityGate, FactorScorer
    qg = QualityGate()
    scorer = FactorScorer()
    try:
        result = qg.validate_factor(factor_panel, returns_panels, factor_name=factor_name)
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
        "status": result.status,
        "ic_mean": round(ic.ic_mean, 6),
        "ic_std": round(ic.ic_std, 6),
        "ic_ir": round(ic.ic_ir, 6),
        "t_stat": round(ic.t_stat, 2),
        "ic_significance": round(ic.ic_significance, 4),
        "ic_half_life": round(ic.ic_half_life, 1),
        "ic_decay": round(ic.ic_decay, 4),
        "q1_return": round(grp.q1_return, 6),
        "q5_return": round(grp.q5_return, 6),
        "spread_return": round(grp.spread_return, 6),
        "annualized_spread": round(grp.annualized_spread, 6),
        "monotonicity": round(grp.monotonicity, 4),
        "max_drawdown": round(grp.max_drawdown, 4),
        "rolling_ic_mean": round(stb.rolling_ic_mean, 6),
        "rolling_ic_std": round(stb.rolling_ic_std, 6),
        "seasonality_score": round(stb.seasonality_score, 4),
        "turnover_ratio": round(stb.turnover_ratio, 4),
        "coverage_ratio": round(cap.coverage_ratio, 4),
        "avg_effective_stocks": round(cap.avg_effective_stocks, 0),
        "dim_ic": score.dimension_scores.get("ic", 0),
        "dim_ir": score.dimension_scores.get("ir", 0),
        "dim_spread": score.dimension_scores.get("spread", 0),
        "dim_stability": score.dimension_scores.get("stability", 0),
        "dim_capacity": score.dimension_scores.get("capacity", 0),
    }


def generate_report(all_records: list[dict], output_dir: Path):
    """Generate comprehensive evaluation report."""
    if not all_records:
        print("\n  No evaluable factors found!")
        return

    pdf = pd.DataFrame(all_records).sort_values("total_score", ascending=False)
    csv_path = output_dir / "v7_daily_panel_evaluation.csv"
    pdf.to_csv(csv_path, index=False)
    logger.info("Saved: %s", csv_path)

    print(f"\n{'='*80}")
    print("  V7 DAILY FACTOR PANEL — ANALYSIS_V2 EVALUATION")
    print(f"{'='*80}")
    print(f"\n  Evaluated: {len(pdf)} factors")
    print(f"\n  GRADE DISTRIBUTION")
    print(f"  {'-'*60}")
    for g in ["A+", "A", "A-", "B+", "B", "B-", "C+", "C", "C-", "D"]:
        cnt = (pdf["grade"] == g).sum()
        if cnt:
            bar = "█" * max(1, int(cnt / len(pdf) * 40))
            print(f"  {g:3s} | {cnt:3d} | {bar}")

    print(f"\n  TOP FACTORS")
    print(f"  {'='*60}")
    print(f"  {'Factor':30s} {'Score':>6s} {'Grade':4s} {'IC':>8s} {'IR':>8s}")
    print(f"  {'-'*60}")
    for _, r in pdf.head(10).iterrows():
        print(f"  {r['factor_name']:30s} {r['total_score']:6.1f} {r['grade']:4s} "
              f"{r['ic_mean']:8.4f} {r['ic_ir']:8.4f}")

    # A/A+ gap
    best = pdf.iloc[0]
    gap = 90 - best["total_score"]
    print(f"\n  A/A+ GAP ANALYSIS")
    print(f"  {'='*60}")
    print(f"  Best: {best['factor_name']} ({best['total_score']:.1f}, {best['grade']})")
    print(f"  Gap to A (90): {gap:.1f}")
    print(f"  Gap to A+ (95): {95 - best['total_score']:.1f}")

    print(f"\n  To reach A, need:")
    print(f"    IR: {best['ic_ir']:.4f} -> 1.0  (+{(1.0-abs(best['ic_ir']))*25:.1f} pts)")
    print(f"    IC: {best['ic_mean']:.4f} -> 0.30 (+{(0.30-abs(best['ic_mean']))*50:.1f} pts)")
    print(f"    Spread: -> 0.12 annualized")
    print(f"    Stability: rolling IC std < 0.05")

    print(f"\n  DIMENSION CONTRIBUTIONS")
    print(f"  {'='*60}")
    for _, r in pdf.iterrows():
        total = (r["dim_ic"]*0.25 + r["dim_ir"]*0.25 + r["dim_spread"]*0.20 +
                 r["dim_stability"]*0.15 + r["dim_capacity"]*0.15)
        print(f"  {r['factor_name']:30s} IC={r['dim_ic']:5.1f} IR={r['dim_ir']:5.1f} "
              f"Spd={r['dim_spread']:5.1f} Stb={r['dim_stability']:5.1f} Cap={r['dim_capacity']:5.1f} "
              f"Total={total:5.1f}")

    summary = {
        "evaluation_time": datetime.now().isoformat(),
        "n_factors": len(pdf),
        "grade_distribution": pdf["grade"].value_counts().to_dict(),
        "top_5": pdf.head(5).to_dict(orient="records"),
        "a_grade_gap": round(gap, 1),
    }
    with open(output_dir / "v7_daily_panel_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\n  Report: {output_dir}/")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--factor-csv", default=str(OUTPUT_DIR / "daily_factors_v7_csi500.csv"))
    parser.add_argument("--pool", default="csi500")
    parser.add_argument("--start-date", default="2021-06-21")
    parser.add_argument("--end-date", default="2026-06-18")
    parser.add_argument("--max-factors", type=int, default=27)
    args = parser.parse_args()

    t0 = time.time()
    logger.info("=== V7 Daily Factor Panel Evaluation ===")
    returns_panels = build_returns_panels(args.pool, args.start_date, args.end_date)
    if not returns_panels:
        return

    header = pd.read_csv(args.factor_csv, nrows=0)
    factor_names = [c for c in header.columns if c not in ("trade_date", "stock_code")]
    factor_names = factor_names[:args.max_factors]
    logger.info("Factors to evaluate: %d", len(factor_names))

    all_records = []
    for i, fname in enumerate(factor_names):
        logger.info("[%d/%d] %s ...", i+1, len(factor_names), fname)
        t1 = time.time()
        panel = load_factor_panel(args.factor_csv, fname, args.start_date, args.end_date)
        if panel.empty:
            continue
        rec = evaluate_single_factor(fname, panel, returns_panels)
        if rec:
            all_records.append(rec)
            logger.info("  -> Score=%.1f Grade=%s IC=%.4f IR=%.4f (%.1fs)",
                        rec["total_score"], rec["grade"], rec["ic_mean"], rec["ic_ir"], time.time()-t1)

    generate_report(all_records, EVAL_DIR)
    print(f"\nDone ({len(all_records)}/{len(factor_names)} factors, {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
