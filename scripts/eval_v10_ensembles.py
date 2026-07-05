"""Evaluate V10 ensembles specifically."""
from __future__ import annotations

import json
import logging
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval_v10_ens")

BASE = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE / "output"

sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE.parent / "analysis_v2"))

from analysis_v2.evaluation import QualityGate, FactorScorer

csv_path = str(OUTPUT_DIR / "daily_factors_v10_csi500.csv")
pool = "csi500"
start_date = "2021-06-21"
end_date = "2026-06-18"

# Load returns
from qsearch.data.provider import DataProvider
dp = DataProvider(cache_dir="data")
price_df = dp.load_price_data(pool, start_date, end_date)
price_df = price_df.sort_values(["stock_code", "trade_date"]).copy()
price_df["trade_date"] = pd.to_datetime(price_df["trade_date"])

returns_panels = {}
for h in [1, 5, 10, 20]:
    fwd_col = f"fwd_ret_{h}"
    price_df[fwd_col] = price_df.groupby("stock_code")["pct_change"].transform(
        lambda x: x.shift(-1).rolling(h, min_periods=h).sum().shift(-(h-1)))
    rets = price_df[["trade_date", "stock_code", fwd_col]].dropna()
    panel = rets.pivot(index="trade_date", columns="stock_code", values=fwd_col).sort_index()
    returns_panels[h] = panel

# Load factor columns
header = pd.read_csv(csv_path, nrows=0)
factor_names = [c for c in header.columns if c not in ("trade_date", "stock_code")]
# Only evaluate ensembles + a few best regular factors
ensemble_names = [c for c in factor_names if 'ens' in c or 'mega' in c or 'strong' in c]
regular_names = [c for c in factor_names if c not in ensemble_names]

# Load IC estimates to pick best regular factors
ic_path = OUTPUT_DIR / "v10_ic_estimates_csi500.json"
if ic_path.exists():
    ic_data = json.load(open(ic_path))
    regular_names.sort(key=lambda x: abs(ic_data.get(x, 0)), reverse=True)

# Evaluate: top 5 regular + all 5 ensembles
eval_names = regular_names[:5] + ensemble_names
logger.info("Evaluating %d factors: %s", len(eval_names), eval_names)

results = []
for i, fname in enumerate(eval_names):
    t1 = time.time()
    cols = ["trade_date", "stock_code", fname]
    df = pd.read_csv(csv_path, usecols=cols, parse_dates=["trade_date"], dtype={"stock_code": str})
    mask = (df["trade_date"] >= pd.Timestamp(start_date)) & (df["trade_date"] <= pd.Timestamp(end_date))
    df = df[mask].dropna(subset=[fname])
    if df.empty:
        continue
    panel = df.pivot(index="trade_date", columns="stock_code", values=fname).sort_index()
    panel = panel.ffill(limit=2)
    
    try:
        result = QualityGate().validate_factor(panel, returns_panels, factor_name=fname)
        score = FactorScorer().score(result, period=5, factor_name=fname)
        results.append({
            "factor_name": fname,
            "total_score": score.total_score,
            "grade": score.grade,
            "ic_mean": round(result.ic_analysis.ic_mean, 6),
            "ic_ir": round(result.ic_analysis.ic_ir, 6),
            "annualized_spread": round(result.group_analysis.annualized_spread, 4),
            "dim_ic": score.dimension_scores.get("ic", 0),
            "dim_ir": score.dimension_scores.get("ir", 0),
            "dim_spread": score.dimension_scores.get("spread", 0),
            "dim_stability": score.dimension_scores.get("stability", 0),
            "dim_capacity": score.dimension_scores.get("capacity", 0),
        })
        logger.info("[%d/%d] %s Score=%.1f Grade=%s IC=%.4f (%.1fs)",
                    i+1, len(eval_names), fname, score.total_score, score.grade,
                    result.ic_analysis.ic_mean, time.time()-t1)
    except Exception as e:
        logger.warning("  FAILED %s: %s", fname, e)

print(f"\n{'='*80}")
print("  V10 ENSEMBLE EVALUATION")
print(f"{'='*80}")
for r in results:
    ic = r["ic_mean"]
    ir = r["ic_ir"]
    spread = r["annualized_spread"]
    print(f"  {r['factor_name']:30s} Score={r['total_score']:5.1f} {r['grade']:4s}  IC={ic:+.4f}  IR={ir:+.4f}  Spread={spread:+.4f}")

# Detail for ensemble
ens = [r for r in results if 'ens' in r['factor_name'] or 'mega' in r['factor_name'] or 'strong' in r['factor_name']]
if ens:
    print(f"\n{'='*80}")
    print("  ENSEMBLE DIMENSION BREAKDOWN")
    print(f"{'='*80}")
    for r in ens:
        weighted = (r["dim_ic"]*0.25 + r["dim_ir"]*0.25 + r["dim_spread"]*0.20 +
                    r["dim_stability"]*0.15 + r["dim_capacity"]*0.15)
        print(f"  {r['factor_name']:30s} IC={r['dim_ic']:5.1f} IR={r['dim_ir']:5.1f} "
              f"Spd={r['dim_spread']:5.1f} Stb={r['dim_stability']:5.1f} Cap={r['dim_capacity']:5.1f} "
              f"W={weighted:.1f}")

print(f"\nDone ({len(results)} factors)")
