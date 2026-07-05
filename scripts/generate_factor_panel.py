#!/usr/bin/env python3
"""
Generate Daily-Level Factor Panel (5 years)
============================================
Computes and saves daily factor values for all 46 derivative factor expressions
across CSI500 and HS300 pools for the last ~5 years.

Output: output/derivatives_factor_panel_{pool}.parquet
  Columns: trade_date, stock_code, ret_5d, factor_{name1}, factor_{name2}, ...
  
Usage:
    python scripts/generate_factor_panel.py --pool csi500
    python scripts/generate_factor_panel.py --pool hs300
    python scripts/generate_factor_panel.py --pool all    # both
"""

import argparse, gc, logging, sys, time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("gen_factor_panel")
REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT = REPO_ROOT / "output"
OUTPUT.mkdir(exist_ok=True)

# ── Import factor expressions from eval_derivatives_factors.py ──
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import importlib.util
spec = importlib.util.spec_from_file_location("eval_mod", REPO_ROOT / "scripts" / "eval_derivatives_factors.py")
eval_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eval_mod)
DERIVATIVE_EXPRESSIONS = eval_mod.DERIVATIVE_EXPRESSIONS
logger.info(f"Loaded {len(DERIVATIVE_EXPRESSIONS)} derivative factor expressions")

from qsearch.lib.expression import compute_factor_values
from qsearch.data.provider import DataProvider


def load_and_prepare(pool: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Load data and compute forward returns.
    
    Note: 'returns' variable is handled by the expression engine automatically
    via alias: pct_change → returns. No need to add explicitly.
    """
    dp = DataProvider(cache_dir=str(REPO_ROOT / "data"))
    df = dp.load_price_data(pool, start_date, end_date)
    if len(df) == 0:
        logger.error(f"No data for {pool}")
        return pd.DataFrame()

    # Sort for group operations
    df = df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)

    # Forward 5-day return (for IC calculation and analysis)
    df["ret_5d"] = df.groupby("stock_code")["close"].pct_change(periods=-5).shift(-5)

    stocks = df["stock_code"].nunique()
    dates = df["trade_date"].nunique()
    logger.info(f"Loaded {pool}: {stocks} stocks, {dates} dates ({len(df):,} rows)")
    return df


def compute_all_factors(df: pd.DataFrame) -> pd.DataFrame:
    """Compute all 46 factor values for each stock-date row."""
    factor_cols = {}

    total = len(DERIVATIVE_EXPRESSIONS)
    for idx, (expr, name, family, desc) in enumerate(DERIVATIVE_EXPRESSIONS):
        t0 = time.time()
        try:
            vals = compute_factor_values(expr, df)
            if vals is not None and isinstance(vals, pd.Series) and vals.nunique() > 1:
                col_name = f"factor_{name}"
                factor_cols[col_name] = vals
                elapsed = time.time() - t0
                logger.info(f"  [{idx+1:2d}/{total}] {name:25s} ✅  ({elapsed:.1f}s)")
            else:
                logger.warning(f"  [{idx+1:2d}/{total}] {name:25s} ⚠️  failed/constant")
        except Exception as e:
            logger.warning(f"  [{idx+1:2d}/{total}] {name:25s} ❌  {e}")

    if not factor_cols:
        logger.error("No factors computed!")
        return pd.DataFrame()

    # Build result DataFrame with metadata + all factor columns
    result = pd.DataFrame({
        "trade_date": df["trade_date"],
        "stock_code": df["stock_code"],
        "ret_5d": df["ret_5d"],
    })
    for col_name, vals in factor_cols.items():
        result[col_name] = vals

    logger.info(f"Panel built: {result.shape[0]:,} rows × {result.shape[1]} cols ({len(factor_cols)} factors)")
    return result


def save_results(result: pd.DataFrame, pool: str):
    """Save full Parquet + sample CSV."""
    out = OUTPUT / f"derivatives_factor_panel_{pool}.parquet"
    result.to_parquet(out, index=False, compression="zstd")
    size_mb = out.stat().st_size / 1024 / 1024
    logger.info(f"Saved: {out} ({size_mb:.1f} MB)")

    # Sample CSV for quick inspection
    sample = result.head(5000)
    csv_out = OUTPUT / f"derivatives_factor_panel_{pool}_sample.csv"
    sample.to_csv(csv_out, index=False)
    logger.info(f"Sample: {csv_out}")

    # Print summary stats for first few factors
    factor_cols = [c for c in result.columns if c.startswith("factor_")]
    logger.info(f"\nFactor value summary (first 10 of {len(factor_cols)} factors):")
    for c in factor_cols[:10]:
        v = result[c]
        logger.info(f"  {c:30s}: mean={v.mean():+.6f} std={v.std():.6f} null={v.isna().sum()/len(v):.1%}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", choices=["csi500", "hs300", "all"], default="all")
    parser.add_argument("--start-date", default="2021-06-21")
    parser.add_argument("--end-date", default="2026-06-21")
    args = parser.parse_args()

    pools = ["csi500", "hs300"] if args.pool == "all" else [args.pool]

    for pool in pools:
        logger.info(f"\n{'='*70}")
        logger.info(f"Generating factor panel for {pool}")
        logger.info(f"  Period: {args.start_date} ~ {args.end_date}")
        logger.info(f"{'='*70}")
        t_pool = time.time()

        df = load_and_prepare(pool, args.start_date, args.end_date)
        if len(df) == 0:
            continue

        result = compute_all_factors(df)
        if len(result) == 0:
            continue

        save_results(result, pool)
        elapsed = time.time() - t_pool
        logger.info(f"Total for {pool}: {elapsed:.0f}s")

        del df, result
        gc.collect()

    logger.info("\nDone! Files:")
    for pool in pools:
        f = OUTPUT / f"derivatives_factor_panel_{pool}.parquet"
        logger.info(f"  {f}" + (f" ({f.stat().st_size / 1024 / 1024:.1f} MB)" if f.exists() else " (not found)"))


if __name__ == "__main__":
    main()
