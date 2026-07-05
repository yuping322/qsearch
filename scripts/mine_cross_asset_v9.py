#!/usr/bin/env python3
"""
Cross-Asset Factor Mining v9 — Pure Stock + CA-Modulated Factors + Hybrid Ensembles.

Key innovation: Include pure stock-level factors (stand-alone alpha)
alongside CA-modulated factors. Ensembles combine both for max IC.
"""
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
logger = logging.getLogger("mine_v9")

BASE = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE / "output"
START = "2021-01-04"
END = "2026-06-18"
POOL = "csi500"


def sigmoid(x: pd.Series) -> pd.Series:
    return 1.0 / (1.0 + np.exp(-x.astype(np.float64).clip(-80, 80)))


# ═══════════════════════════════════════════════════════════════════
# Step 1: Load Data
# ═══════════════════════════════════════════════════════════════════

def load_data(pool, start, end):
    logger.info("Loading data...")
    sys.path.insert(0, str(BASE))
    from qsearch.data.provider import DataProvider
    dp = DataProvider(cache_dir=str(BASE / "data"))
    df = dp.load_price_data(pool, start, end)
    df = df.sort_values(["stock_code", "trade_date"]).copy()
    return df


# ═══════════════════════════════════════════════════════════════════
# Step 2: Compute Rolling Characteristics & CA Transforms
# ═══════════════════════════════════════════════════════════════════

def compute_transforms(df):
    """Compute all rolling stock chars and CA transforms."""
    logger.info("Computing transforms...")
    t0 = time.time()
    g = df.groupby("stock_code")

    # ── Forward Returns ──
    for h in [1, 5, 10, 20]:
        if h == 1:
            df[f"fwd_ret_{h}"] = g["pct_change"].shift(-h)
        else:
            df[f"fwd_ret_{h}"] = g["pct_change"].transform(
                lambda x: x.shift(-1).rolling(h, min_periods=h).sum().shift(-(h-1)))

    # ── Stock-Level Characteristics (raw, cross-sectionally ranked) ──
    # 1. Short-term reversal
    df["raw_strev1"] = -g["pct_change"].shift(1)
    # 2. 5d reversal
    df["raw_strev5"] = -g["pct_change"].transform(
        lambda x: x.shift(1).rolling(5).mean())
    # 3. Momentum 20d
    df["raw_mom20"] = g["pct_change"].transform(lambda x: x.rolling(20).mean())
    # 4. Low volatility
    df["raw_vol20"] = g["pct_change"].transform(lambda x: x.rolling(20).std())
    df["raw_lowvol20"] = -df["raw_vol20"]
    # 5. Turnover
    df["raw_adv20"] = g["volume"].transform(lambda x: x.rolling(20).mean())
    df["raw_turnover"] = df["volume"] / df["raw_adv20"].replace(0, np.nan)
    # 6. Amount (dollar volume)
    # 7. Volume-price correlation
    df["raw_logamt"] = np.log(df["amount"].clip(lower=1))
    df["raw_vpretcorr20"] = g["pct_change"].transform(
        lambda x: x.rolling(20).corr(df["raw_logamt"].reindex(x.index)))
    # 8. Close vs MA
    df["raw_ma20"] = g["close"].transform(lambda x: x.rolling(20).mean())
    df["raw_closema20"] = df["close"] / df["raw_ma20"] - 1

    # Cross-sectional rank all stock characteristics
    raw_chars = ["strev1", "strev5", "mom20", "lowvol20", "turnover",
                 "amount", "vpretcorr20", "closema20"]
    for ch in raw_chars:
        col = f"raw_{ch}"
        if col in df.columns:
            df[f"cs_{ch}"] = df.groupby("trade_date")[col].rank(pct=True)
        elif ch == "amount":
            df["cs_amount"] = df.groupby("trade_date")["amount"].rank(pct=True)

    # ── CA Transforms ──
    ca_vars = ["if_basis", "qvix_300", "pcr_50etf"]
    date_df = df[["trade_date"] + ca_vars].drop_duplicates("trade_date").set_index("trade_date")

    for v in ca_vars:
        s = date_df[v]
        z20 = (s - s.rolling(20, min_periods=10).mean()) / s.rolling(20, min_periods=10).std().clip(1e-6)
        z60 = (s - s.rolling(60, min_periods=30).mean()) / s.rolling(60, min_periods=30).std().clip(1e-6)
        # sigmoid(-z20) → high when zscore is low (bullish)
        date_df[f"sig_{v}"] = sigmoid(-z20 if v == "if_basis" else z20.rename(None))
        date_df[f"z_{v}_20"] = z20
        date_df[f"z_{v}_60"] = z60
        date_df[f"ma_{v}_60"] = s.rolling(60, min_periods=30).mean()
        date_df[f"delta_{v}_1"] = s.diff(1)
        date_df[f"delta_{v}_5"] = s.diff(5)

    # CA composite = zscore(-if_basis) + zscore(-qvix_300) + zscore(-pcr_50etf)
    date_df["ca_composite"] = (
        -date_df["z_if_basis_20"] - date_df["z_qvix_300_20"] - date_df["z_pcr_50etf_20"])
    date_df["ca_3sig"] = (date_df["sig_if_basis"] + date_df["sig_qvix_300"] + date_df["sig_pcr_50etf"]) / 3

    merge_cols = [c for c in date_df.columns if c not in df.columns]
    df = df.merge(date_df[merge_cols], left_on="trade_date", right_index=True, how="left")

    logger.info("  Done (%.1fs)", time.time() - t0)
    return df


# ═══════════════════════════════════════════════════════════════════
# Step 3: Build Factors
# ═══════════════════════════════════════════════════════════════════

def build_factors(df):
    """Build all factors and return {name: Series} dict."""
    logger.info("Building factors...")
    t0 = time.time()
    factors = {}
    ft = df.index  # index reference

    stock_chars = ["strev1", "strev5", "mom20", "lowvol20", "turnover",
                   "amount", "vpretcorr20", "closema20"]
    ca_vars = ["if_basis", "qvix_300", "pcr_50etf"]

    # ── A. Pure Stock-Level Factors (Stand-alone, no CA modulation) ──
    for ch in stock_chars:
        name = f"v9_pure_{ch}"
        factors[name] = df[f"cs_{ch}"].copy()

    # ── B. Single sigmoid CA × stock_char ──
    for cv in ca_vars:
        for ch in stock_chars:
            name = f"v9_ca_{cv}_{ch}"
            factors[name] = df[f"sig_{cv}"] * df[f"cs_{ch}"]

    # ── C. 3-CA Consensus × stock_char ──
    for ch in stock_chars:
        name = f"v9_ca3_{ch}"
        factors[name] = df["ca_3sig"] * df[f"cs_{ch}"]

    # ── D. CA Composite × stock_char ──
    for ch in stock_chars[:6]:
        name = f"v9_comp_{ch}"
        factors[name] = df["ca_composite"] * df[f"cs_{ch}"]

    # ── E. Regime Rotation ──
    basis_z = df["z_if_basis_20"]
    regime = np.where(basis_z < -0.5, 1, np.where(basis_z > 0.5, -1, 0))
    factors["v9_rr_mom_lowvol_strev"] = np.where(
        regime > 0, df["cs_mom20"], np.where(regime < 0, df["cs_lowvol20"], df["cs_strev5"]))
    factors["v9_rr_mom_amount_strev"] = np.where(
        regime > 0, df["cs_mom20"], np.where(regime < 0, df["cs_amount"], df["cs_strev1"]))

    # ── F. Non-linear Composite (CA² × stock_char) ──
    ca_sq = np.sign(df["ca_composite"]) * df["ca_composite"]**2
    for ch in ["strev1", "lowvol20", "turnover", "amount"]:
        factors[f"v9_nl_{ch}"] = ca_sq * df[f"cs_{ch}"]

    # ── G. Hybrid: Pure stock factors weighted by CA confidence ──
    # When CA consensus is strong, use CA-modulated; when weak, use pure stock
    ca_conf = np.abs(df["ca_3sig"] - 0.5) * 2  # 0=uncertain, 1=certain
    for ch in ["strev1", "lowvol20", "turnover"]:
        pure = df[f"cs_{ch}"]
        ca_mod = df["ca_3sig"] * pure
        factors[f"v9_hyb_{ch}"] = ca_conf * ca_mod + (1 - ca_conf) * pure

    # ── Winsorize + Rank ──
    logger.info("  Winsorizing and ranking %d factors...", len(factors))
    for name in list(factors.keys()):
        s = pd.Series(factors[name], index=ft).fillna(0)
        lo, hi = s.quantile(0.005), s.quantile(0.995)
        s = s.clip(lo, hi)
        factors[name] = s.groupby(df["trade_date"]).rank(pct=True)

    logger.info("  Built %d raw factors (%.1fs)", len(factors), time.time() - t0)
    return factors


# ═══════════════════════════════════════════════════════════════════
# Step 4: IC Estimation + Ensembles
# ═══════════════════════════════════════════════════════════════════

def estimate_ics(df, factor_names):
    """Quick IC estimate using 1d forward returns."""
    ics = {}
    for name in factor_names:
        if name not in df.columns:
            ics[name] = 0.0
            continue
        valid = df[name].notna() & df["fwd_ret_1"].notna()
        if valid.sum() < 500:
            ics[name] = 0.0
            continue
        ic = df.loc[valid, name].rank().corr(df.loc[valid, "fwd_ret_1"].rank())
        ics[name] = round(ic if not pd.isna(ic) else 0.0, 4)
    return ics


def build_ensembles(df, ics, factor_names):
    """Build IC-weighted ensembles."""
    logger.info("Building ensembles...")
    t0 = time.time()

    # Categorize factors
    pure_names = [n for n in factor_names if n.startswith("v9_pure_")]
    ca_names = [n for n in factor_names if n.startswith("v9_ca_") or n.startswith("v9_ca3_")
                or n.startswith("v9_comp_") or n.startswith("v9_nl_")
                or n.startswith("v9_rr_") or n.startswith("v9_hyb_")]

    def weighted_ensemble(names, label):
        pos = [(n, ics.get(n, 0)) for n in names]
        pos = [(n, w) for n, w in pos if abs(w) > 0.001]
        pos.sort(key=lambda x: abs(x[1]), reverse=True)
        total_abs = sum(abs(w) for _, w in pos)
        if total_abs < 1e-10:
            return None
        result = pd.Series(0.0, index=df.index)
        for n, w in pos:
            s = df[n].fillna(0)
            z = (s - s.mean()) / s.std(ddof=0)
            result += z * (w / total_abs)
        df[label] = result
        return pos

    weighted_ensemble(pure_names, "v9_ensemble_stock")
    weighted_ensemble(ca_names, "v9_ensemble_ca")
    weighted_ensemble(factor_names, "v9_ensemble_all")

    # Top 10 overall
    all_pos = [(n, abs(ics.get(n, 0))) for n in factor_names]
    all_pos.sort(key=lambda x: x[1], reverse=True)
    top10 = [n for n, w in all_pos[:10] if w > 0.001]

    # Strong ensemble: IC-weighted top 10 (signed IC)
    top10_weights = {n: ics.get(n, 0) for n in top10}
    tw = sum(abs(w) for w in top10_weights.values())
    if tw > 1e-10:
        strong = pd.Series(0.0, index=df.index)
        for n in top10:
            s = df[n].fillna(0)
            z = (s - s.mean()) / s.std(ddof=0)
            strong += z * (top10_weights[n] / tw)
        df["v9_strong_ensemble"] = strong

    # Mega ensemble: top 5
    top5 = top10[:5]
    t5w = sum(abs(ics.get(n, 0)) for n in top5)
    if t5w > 1e-10:
        mega = pd.Series(0.0, index=df.index)
        for n in top5:
            s = df[n].fillna(0)
            z = (s - s.mean()) / s.std(ddof=0)
            mega += z * (ics.get(n, 0) / t5w)
        df["v9_mega_ensemble"] = mega

    logger.info("  Built ensembles (%.1fs)", time.time() - t0)


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default=POOL)
    parser.add_argument("--start", default=START)
    parser.add_argument("--end", default=END)
    parser.add_argument("--output", default=str(OUTPUT_DIR))
    args = parser.parse_args()

    t_global = time.time()
    logger.info("=" * 70)
    logger.info("V9 因子挖掘 — 纯股票因子 + 跨资产调制 + 混合集成")
    logger.info("Pool: %s, Range: %s ~ %s", args.pool, args.start, args.end)
    logger.info("=" * 70)

    # 1. Load
    df = load_data(args.pool, args.start, args.end)
    logger.info("  Loaded %d rows, %d stocks, %d dates",
                len(df), df["stock_code"].nunique(), df["trade_date"].nunique())

    # 2. Transforms (stock chars + CA)
    df = compute_transforms(df)

    # 3. Build factors
    factors = build_factors(df)

    # 4. Add factors to df
    for name, vals in factors.items():
        df[name] = vals

    # 5. Estimate ICs
    factor_names = list(factors.keys())
    ics = estimate_ics(df, factor_names)

    # Print IC ranking
    ic_sorted = sorted(ics.items(), key=lambda x: abs(x[1]), reverse=True)
    logger.info("IC Estimates (top 40):")
    for n, ic in ic_sorted[:40]:
        logger.info("  %-50s IC=%+.4f", n, ic)

    # 6. Build ensembles
    build_ensembles(df, ics, factor_names)

    # 7. Save
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    save_cols = ["trade_date", "stock_code"]
    save_cols += [c for c in df.columns if c.startswith("v9_")]
    result_df = df[save_cols].copy()

    csv_path = output_dir / f"daily_factors_v9_{args.pool}.csv"
    result_df.to_csv(csv_path, index=False, float_format="%.6f")
    logger.info("Saved: %s (%.0f MB)", csv_path, csv_path.stat().st_size / 1e6)

    parquet_path = output_dir / f"daily_factors_v9_{args.pool}.parquet"
    result_df.to_parquet(parquet_path, index=False)

    # IC estimates
    ic_path = output_dir / "v9_ic_estimates_csi500.json"
    ic_out = {k: round(float(v), 4) for k, v in sorted(ics.items(), key=lambda x: abs(x[1]), reverse=True)}
    with open(ic_path, "w") as f:
        json.dump(ic_out, f, indent=2)

    # Summary
    best = max(ics.items(), key=lambda x: abs(x[1]))
    n_valid = sum(1 for v in ics.values() if abs(v) > 0.001)
    elapsed = time.time() - t_global
    logger.info("=" * 70)
    logger.info("完成! 耗时: %.1fs | 因子: %d | 有效: %d | 最佳: %s (IC=%.4f)",
                elapsed, len(ics), n_valid, best[0], best[1])
    logger.info("CSV: %s", csv_path)
    logger.info("=" * 70)

    print(f"\n{'='*80}")
    print(f"  V9 BEST FACTORS (by |IC|)")
    print(f"{'='*80}")
    for name, ic in ic_sorted[:25]:
        print(f"  {name:50s} IC={ic:+.4f}")
    print(f"\n  Pure stock avg IC: {np.mean([abs(ics[n]) for n in factor_names if 'v9_pure_' in n]):.4f}")
    print(f"  CA-modulated avg IC: {np.mean([abs(ics[n]) for n in factor_names if 'v9_ca_' in n]):.4f}")


if __name__ == "__main__":
    main()
