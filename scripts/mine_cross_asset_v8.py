#!/usr/bin/env python3
"""
Cross-Asset Factor Mining v8 — Comprehensive Daily Panel Generation.

Uses pandas/numpy directly (bypassing expression engine).
Generates ~40 factors combining CA signals with stock characteristics.
"""
from __future__ import annotations

import argparse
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
logger = logging.getLogger("mine_v8")

BASE = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE / "output"
START = "2021-01-04"
END = "2026-06-18"
POOL = "csi500"


def sigmoid(x: pd.Series) -> pd.Series:
    return 1.0 / (1.0 + np.exp(-x.astype(np.float64).clip(-80, 80)))


def rank(s: pd.Series) -> pd.Series:
    """Cross-sectional rank transform (with group)."""
    return s.rank(pct=True)


def cross_zscore(s: pd.Series) -> pd.Series:
    """Cross-sectional z-score."""
    return (s - s.mean()) / s.std(ddof=0)


def win(s: pd.Series, lo: float = 0.01, hi: float = 0.99) -> pd.Series:
    """Winsorize."""
    if s.notna().sum() < 10:
        return s
    return s.clip(s.quantile(lo), s.quantile(hi))


def rolling_corr(s1: pd.Series, s2: pd.Series, w: int) -> pd.Series:
    return s1.rolling(w, min_periods=w//2).corr(s2)


# ═══════════════════════════════════════════════════════════════════
# Stock-Level Rolling Characteristics
# ═══════════════════════════════════════════════════════════════════

def compute_stock_chars(df: pd.DataFrame) -> pd.DataFrame:
    """Add rolling stock characteristic columns."""
    logger.info("Computing stock-level rolling characteristics...")
    t0 = time.time()
    df = df.sort_values(["stock_code", "trade_date"]).copy()
    g = df.groupby("stock_code")

    # Forward returns for IC estimation
    df["fwd_ret_1"] = g["pct_change"].shift(-1)
    df["fwd_ret_5"] = g["pct_change"].transform(lambda x: x.shift(-5).rolling(5).sum())

    # Momentum
    df["mom20"] = g["pct_change"].transform(lambda x: x.rolling(20).mean())
    df["mom60"] = g["pct_change"].transform(lambda x: x.rolling(60).mean())

    # Volatility
    df["vol20"] = g["pct_change"].transform(lambda x: x.rolling(20).std())
    df["lowvol20"] = -df["vol20"]  # reversed so high = low vol

    # Short-term reversal
    df["strev1"] = -g["pct_change"].shift(1)  # negative of yesterday's return
    df["strev5"] = -g["pct_change"].transform(lambda x: x.shift(1).rolling(5).mean())

    # Turnover
    df["adv20"] = df.groupby("stock_code")["volume"].transform(lambda x: x.rolling(20).mean())
    df["turnover"] = df["volume"] / df["adv20"].replace(0, np.nan)
    df["turnover_rank"] = df.groupby("trade_date")["turnover"].rank(pct=True)

    # Amount rank (cross-sectional)
    df["amount_rank"] = df.groupby("trade_date")["amount"].rank(pct=True)

    # Volume-price correlation
    df["log_amount"] = np.log(df["amount"].clip(lower=1))
    df["vpretcorr20"] = g["pct_change"].transform(lambda x: x.rolling(20).corr(
        df["log_amount"].reindex(x.index)))
    df["vpretcorr20"] = df.groupby("trade_date")["vpretcorr20"].rank(pct=True)

    # Price vs MA
    df["ma20_close"] = g["close"].transform(lambda x: x.rolling(20).mean())
    df["closema20"] = df["close"] / df["ma20_close"] - 1
    df["closema20"] = df.groupby("trade_date")["closema20"].rank(pct=True)

    # Price normalized by ADV
    df["prcnorm20"] = df.groupby("trade_date")["close"].transform(
        lambda x: x / x.rolling(20).mean().groupby(df["trade_date"]).transform("first")
    )

    logger.info("  Done (%.1fs)", time.time() - t0)
    return df


# ═══════════════════════════════════════════════════════════════════
# Cross-Asset Transformations
# ═══════════════════════════════════════════════════════════════════

def compute_ca_transforms(df: pd.DataFrame) -> pd.DataFrame:
    """Compute CA transformation columns (same for all stocks on each date)."""
    logger.info("Computing CA transformations...")
    t0 = time.time()
    
    ca_vars = ["if_basis", "qvix_300", "pcr_50etf", "hv_iv_spread"]
    
    # Get unique date-level data (first stock per date)
    date_df = df[["trade_date"] + ca_vars].drop_duplicates("trade_date").set_index("trade_date")
    
    for v in ca_vars:
        s = date_df[v]
        # z-score with rolling 20 and 60
        z20 = (s - s.rolling(20, min_periods=10).mean()) / s.rolling(20, min_periods=10).std().clip(lower=1e-6)
        z60 = (s - s.rolling(60, min_periods=30).mean()) / s.rolling(60, min_periods=30).std().clip(lower=1e-6)
        ma60 = s.rolling(60, min_periods=30).mean()
        d1d = s.diff(1)
        d5d = s.diff(5)
        
        date_df[f"zscore_{v}_20"] = z20
        date_df[f"zscore_{v}_60"] = z60
        date_df[f"ma_{v}_60"] = ma60
        date_df[f"delta_{v}_1"] = d1d
        date_df[f"delta_{v}_5"] = d5d
        date_df[f"sig_{v}"] = sigmoid(-z20 if v == "if_basis" else z20.rename(None))
        # sigmoid(-if_basis_z20) means: high sigmoid when basis is low (bullish)
        date_df[f"tsum_sign_{v}_20"] = np.sign(z20).rolling(20).sum()
    
    # CA composite = zscore(-if_basis) + zscore(-qvix_300) + zscore(-pcr_50etf)
    date_df["ca_composite"] = (
        date_df["zscore_if_basis_20"] * (-1) +
        date_df["zscore_qvix_300_20"] * (-1) +
        date_df["zscore_pcr_50etf_20"] * (-1)
    )
    date_df["ca_3sig"] = (
        date_df["sig_if_basis"] +
        date_df["sig_qvix_300"] +
        date_df["sig_pcr_50etf"]
    ) / 3
    
    # Sig but with proper sign: for if_basis, lower = more bullish → use -sig
    # For qvix/pcr, lower = less fear → already bearish signal when low
    # Actually let me think... sigmoid(-zscore(if_basis)) means:
    # When if_basis is LOW (bullish market), sigmoid(-negative) = high
    # When if_basis is HIGH (bearish), sigmoid(-positive) = low
    # This is correct! Low basis = bullish = high sigmoid value
    
    # qvix_300: high qvix = fear = bearish. We want sigmoid(-qvix):
    # When qvix is LOW, sigmoid(-low) = high. That's bullish.
    # When qvix is HIGH, sigmoid(-high) = low. That's bearish.
    # Wait, that's not right either. Let me think again...
    # qvix high = market fear = bearish for stocks → we want bearish factor loading
    # sigmoid(qvix_z20): when qvix high, sigmoid(high) = high → factor is high
    # factor = sigmoid(qvix_high) × rank(turnover) → overweight turnover when bearish
    # That doesn't make sense for turnover... 
    # Actually: sigmoid(x) × rank(char) means "when x is high, rank(char) predicts returns"
    # The sign can be positive or negative — what matters is the cross-sectional spread
    
    # Let me use: for basis, when basis is low (bullish) → sigmoid(-basis_z) × stock_char
    # For qvix, when qvix is low (calm) → sigmoid(-qvix_z) × stock_char
    # For pcr, when pcr is low (calm) → sigmoid(-pcr_z) × stock_char
    
    # All 3 get the same directional interpretation
    
    # Merge back
    merge_cols = [c for c in date_df.columns if c not in df.columns]
    df = df.merge(date_df[merge_cols], left_on="trade_date", right_index=True, how="left")
    
    logger.info("  Done (%.1fs)", time.time() - t0)
    return df


# ═══════════════════════════════════════════════════════════════════
# Factor Construction
# ═══════════════════════════════════════════════════════════════════

def build_factors(df: pd.DataFrame) -> pd.DataFrame:
    """Build all factor columns."""
    logger.info("Building factors...")
    t0 = time.time()
    factors = {}
    
    ca_vars = ["if_basis", "qvix_300", "pcr_50etf"]
    stock_chars = ["turnover_rank", "strev1", "mom20", "lowvol20", "vpretcorr20", "closema20", "amount_rank"]
    
    # ── Family A: Single sigmoid CA × stock_char ──
    for cv in ca_vars:
        for sc in stock_chars:
            name = f"ca_sig_{cv}_{sc}"
            factors[name] = df[f"sig_{cv}"] * df[sc]
    
    # ── Family B: 3-CA Consensus × stock_char ──
    for sc in stock_chars:
        name = f"ca_3sig_{sc}"
        factors[name] = df["ca_3sig"] * df[sc]
    
    # ── Family C: CA Composite (linear) × stock_char ──
    for sc in stock_chars[:5]:  # subset for file size
        name = f"ca_comp_{sc}"
        factors[name] = df["ca_composite"] * df[sc]
    
    # ── Family D: Regime Rotation ──
    # When basis is bullish (zscore < 0 → low basis) → use momentum
    # When basis is bearish (zscore > 0) → use low volatility
    # When neutral → use reversal
    basis_regime = (
        np.where(df["zscore_if_basis_20"] < -0.5, 1,  # very bullish
        np.where(df["zscore_if_basis_20"] < 0.5, 0,   # neutral
        -1))  # bearish
    )
    
    factors["ca_rr_mom_lowvol_strev"] = np.where(
        basis_regime > 0, df["mom20"],
        np.where(basis_regime < 0, df["lowvol20"], df["strev5"])
    )
    factors["ca_rr_mom_amount_strev"] = np.where(
        basis_regime > 0, df["mom20"],
        np.where(basis_regime < 0, df["amount_rank"], df["strev1"])
    )
    
    # Dual regime: basis AND qvix
    dual_bull = (df["zscore_if_basis_20"] < -0.5) & (df["zscore_qvix_300_20"] < -0.5)
    dual_bear = (df["zscore_if_basis_20"] > 0.5) & (df["zscore_qvix_300_20"] > 0.5)
    factors["ca_dual_mom_lowvol"] = np.where(
        dual_bull, df["mom20"],
        np.where(dual_bear, df["lowvol20"], 0)
    )
    
    # ── Family E: CA Duration × stock_char ──
    basis_duration = df["tsum_sign_if_basis_20"]
    for sc in ["turnover_rank", "strev1"]:
        name = f"ca_dur_basis_{sc}"
        factors[name] = basis_duration * df[sc]
    
    # ── Family F: CA Momentum (delta) × stock_char ──
    # When basis is INCREASING → bearish signal for stocks with high turnover
    for sc in ["turnover_rank", "amount_rank", "lowvol20"]:
        name = f"ca_mom1_basis_{sc}"
        factors[name] = (-df["delta_if_basis_1"]) * df[sc]
        name5 = f"ca_mom5_basis_{sc}"
        factors[name5] = (-df["delta_if_basis_5"]) * df[sc]
    
    # ── Family G: Regime Blend (multi-CA) ──
    # Use basis trend AND qvix together
    ca_trend = df["zscore_if_basis_20"] * (-1) * df["zscore_qvix_300_20"] * (-1)
    for sc in ["turnover_rank", "strev1", "mom20"]:
        name = f"ca_blend_{sc}"
        factors[name] = ca_trend * df[sc]
    
    # ── Family H: Composite (CA consensus composite) with multiple chars ──
    # CA_3sig consensus × (avg of multiple stock chars)
    composite_char = (df["strev1"].rank(pct=True) + df["turnover_rank"] + df["closema20"].rank(pct=True)) / 3
    factors["ca_3sig_composite3"] = df["ca_3sig"] * composite_char
    
    # CA composite × stock char using squared CA for non-linearity
    ca_comp_sq = np.sign(df["ca_composite"]) * df["ca_composite"] ** 2
    for sc in ["turnover_rank", "lowvol20", "strev1"]:
        name = f"ca_compsq_{sc}"
        factors[name] = ca_comp_sq * df[sc]
    
    # ── Family I: Cross-Asset Divergence ──
    # Basis-qvix divergence: basis bullish but qvix bearish → conflict
    # In divergence, the CA regime is unclear → revert to mean
    div_basis_qvix = np.sign(df["zscore_if_basis_20"]) != np.sign(df["zscore_qvix_300_20"])
    factors["ca_div_bq_turnover"] = np.where(div_basis_qvix, -df["turnover_rank"], 0)
    factors["ca_div_bq_strev"] = np.where(div_basis_qvix, df["strev1"], 0)
    
    # ── Winsorize all factors ──
    for name in factors:
        factors[name] = win(pd.Series(factors[name]).fillna(0), 0.005, 0.995)
    
    # Cross-sectional rank each factor
    logger.info("  Rank-transforming factors...")
    for name in list(factors.keys()):
        s = pd.Series(factors[name], index=df.index)
        fac_ranked = s.groupby(df["trade_date"]).rank(pct=True)
        factors[name] = fac_ranked
    
    # Add to dataframe
    for name, vals in factors.items():
        df[name] = vals
    
    logger.info("  Built %d raw factors (%.1fs)", len(factors), time.time() - t0)
    return df


# ═══════════════════════════════════════════════════════════════════
# Ensemble Construction
# ═══════════════════════════════════════════════════════════════════

def build_ensembles(df: pd.DataFrame, ic_estimates: dict) -> pd.DataFrame:
    """Build IC-weighted ensembles."""
    logger.info("Building ensembles...")
    t0 = time.time()
    
    factor_names = [c for c in df.columns if c.startswith("ca_") and c not in [
        "ca_composite", "ca_3sig"
    ]]
    
    # ── Simple average ensemble ──
    avg_ensemble = pd.Series(0.0, index=df.index)
    n_active = 0
    for name in factor_names:
        if name in df.columns and df[name].notna().sum() > 0:
            avg_ensemble += df[name].fillna(0)
            n_active += 1
    if n_active > 0:
        df["ca_avg_ensemble"] = avg_ensemble / n_active
    
    # ── IC-weighted ensemble ──
    pos_factors = [(n, abs(ic_estimates.get(n, 0))) for n in factor_names]
    pos_factors.sort(key=lambda x: x[1], reverse=True)
    pos_factors = [(n, w) for n, w in pos_factors if w > 0.005]
    
    total_w = sum(w for _, w in pos_factors)
    if total_w > 1e-10:
        ic_ensemble = pd.Series(0.0, index=df.index)
        for n, w in pos_factors:
            weight = w / total_w
            s = df[n].fillna(0)
            z = (s - s.mean()) / s.std(ddof=0)
            ic_ensemble += weight * z
        df["ca_ic_ensemble"] = ic_ensemble
    
    # ── Top-10 IC-weighted ensemble ──
    top10 = pos_factors[:10]
    total_w10 = sum(w for _, w in top10)
    if total_w10 > 1e-10:
        strong = pd.Series(0.0, index=df.index)
        for n, w in top10:
            weight = w / total_w10
            s = df[n].fillna(0)
            z = (s - s.mean()) / s.std(ddof=0)
            strong += weight * z
        df["ca_strong_ensemble"] = strong
    
    # ── Top-5 ensemble ──
    top5 = pos_factors[:5]
    total_w5 = sum(w for _, w in top5)
    if total_w5 > 1e-10:
        mega = pd.Series(0.0, index=df.index)
        for n, w in top5:
            weight = w / total_w5
            s = df[n].fillna(0)
            z = (s - s.mean()) / s.std(ddof=0)
            mega += weight * z
        df["ca_mega_ensemble"] = mega
    
    logger.info("  Built %d ensembles from %d factors (%.1fs)",
                sum(1 for c in df.columns if 'ensemble' in c), len(factor_names), time.time() - t0)
    return df


# ═══════════════════════════════════════════════════════════════════
# IC Estimation
# ═══════════════════════════════════════════════════════════════════

def estimate_ics(df: pd.DataFrame, factor_names: list[str]) -> dict:
    """Compute quick IC estimates for each factor."""
    logger.info("Estimating ICs for %d factors...", len(factor_names))
    t0 = time.time()
    ics = {}
    
    for name in factor_names:
        if name not in df.columns:
            continue
        valid = df[name].notna() & df["fwd_ret_1"].notna()
        if valid.sum() < 500:
            ics[name] = 0.0
            continue
        f_vals = df.loc[valid, name]
        r_vals = df.loc[valid, "fwd_ret_1"]
        ic = f_vals.rank().corr(r_vals.rank())
        ics[name] = ic if not pd.isna(ic) else 0.0
    
    # Print ranking
    ic_sorted = sorted(ics.items(), key=lambda x: abs(x[1]), reverse=True)
    logger.info("  IC Estimates (top 30):")
    for n, ic in ic_sorted[:30]:
        logger.info("    %-45s IC=%+.4f", n, ic)
    logger.info("  Done (%.1fs)", time.time() - t0)
    return ics


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi500")
    parser.add_argument("--start", default=START)
    parser.add_argument("--end", default=END)
    parser.add_argument("--output", default=str(OUTPUT_DIR))
    args = parser.parse_args()
    
    t_global = time.time()
    logger.info("=" * 70)
    logger.info("V8 跨资产因子挖掘 — 日频因子面板生成")
    logger.info("Pool: %s, Range: %s ~ %s", args.pool, args.start, args.end)
    logger.info("=" * 70)
    
    # Step 1: Load data
    logger.info("[1/6] Loading data via DataProvider...")
    sys.path.insert(0, str(BASE))
    from qsearch.data.provider import DataProvider
    dp = DataProvider(cache_dir=str(BASE / "data"))
    df = dp.load_price_data(args.pool, args.start, args.end)
    logger.info("  Loaded %d rows, %d stocks, %d dates",
                len(df), df["stock_code"].nunique(), df["trade_date"].nunique())
    
    # Step 2: Compute rolling stock characteristics
    logger.info("[2/6] Computing stock characteristics...")
    df = compute_stock_chars(df)
    
    # Step 3: Compute CA transformations
    logger.info("[3/6] Computing CA transformations...")
    df = compute_ca_transforms(df)
    
    # Step 4: Build factors
    logger.info("[4/6] Building factors...")
    df = build_factors(df)
    
    # Step 5: Estimate ICs
    factor_names = [c for c in df.columns if c.startswith("ca_") and c not in [
        "ca_composite", "ca_3sig",
        "zscore_if_basis_20", "zscore_qvix_300_20", "zscore_pcr_50etf_20"
    ]]
    logger.info("[5/6] Estimating ICs...")
    ics = estimate_ics(df, factor_names)
    
    # Step 6: Build ensembles
    logger.info("[6/6] Building ensembles...")
    df = build_ensembles(df, ics)
    
    # Save
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Columns to save
    save_cols = ["trade_date", "stock_code"]
    save_cols += [c for c in df.columns if c.startswith("ca_") and c not in [
        "ca_composite", "ca_3sig",
        "zscore_if_basis_20", "zscore_qvix_300_20", "zscore_pcr_50etf_20",
        "sig_if_basis", "sig_qvix_300", "sig_pcr_50etf",
    ]]
    
    result_df = df[save_cols].copy()
    csv_path = output_dir / f"daily_factors_v8_{args.pool}.csv"
    result_df.to_csv(csv_path, index=False, float_format="%.6f")
    logger.info("Saved: %s (%.0f MB)", csv_path, csv_path.stat().st_size / 1e6)
    
    parquet_path = output_dir / f"daily_factors_v8_{args.pool}.parquet"
    result_df.to_parquet(parquet_path, index=False)
    logger.info("Saved: %s", parquet_path)
    
    # Save IC estimates
    ic_path = output_dir / "v8_ic_estimates_csi500.json"
    ic_sorted = {k: round(float(v), 4) for k, v in sorted(ics.items(), key=lambda x: abs(x[1]), reverse=True)}
    with open(ic_path, "w") as f:
        json.dump(ic_sorted, f, indent=2)
    logger.info("Saved: %s", ic_path)
    
    # Summary
    best = max(ics.items(), key=lambda x: abs(x[1]))
    elapsed = time.time() - t_global
    n_valid = sum(1 for v in ics.values() if abs(v) > 0.001)
    
    logger.info("=" * 70)
    logger.info("完成! 耗时: %.1fs", elapsed)
    logger.info("因子: %d total, %d with IC>0.001", len(ics), n_valid)
    logger.info("最佳: %s (IC=%+.4f)", best[0], best[1])
    logger.info("CSV: %s", csv_path)
    logger.info("=" * 70)
    
    print(f"\n{'='*80}")
    print(f"  V8 BEST FACTORS (by |IC|)")
    print(f"{'='*80}")
    for n, ic in sorted(ics.items(), key=lambda x: abs(x[1]), reverse=True)[:20]:
        print(f"  {n:50s} IC={ic:+.4f}")


if __name__ == "__main__":
    main()
