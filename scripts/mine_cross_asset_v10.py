#!/usr/bin/env python3
"""
Cross-Asset Factor Mining V10 — Stock-Specific CA Beta Sensitivity.

核心创新: 用 stock-specific CA beta (每只股票对跨资产变量的敏感度) 创造真实横截面差异。

问题: V8/V9 中 CA 信号是标量(同一日期所有股票相同),
  rank(ca_signal × stock_char) = rank(stock_char) → CA 无法提升 IC!

V10 解法: 
  ca_beta[stock,t] = rolling_corr(stock_return[t-60:t], CA_delta[t-60:t])
  → 每只股票有不同敏感度 → rank(ca_beta × char) ≠ rank(char) ✓

因子家族:
  A. Pure Stock (standalone alpha)
  B. Pure CA Beta (stock sensitivity to each CA var)
  C. CA Beta × Stock Char (KEY: genuine cross-sectional variation)
  D. Abs(CA Beta) × Stock Char (sensitivity magnitude, not direction)
  E. CA Beta × CA Signal × Stock Char (directional CA timing)
  F. Multi-CA Beta Avg × Stock Char (combined sensitivity)
  G. CA Beta Divergence (basis−qvix sensitivity spread)
  H. Regime Rotation with CA Beta
  I. Non-linear CA Beta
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
logger = logging.getLogger("mine_v10")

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
# Step 2: Stock-Level Rolling Characteristics
# ═══════════════════════════════════════════════════════════════════

def compute_stock_chars(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("Computing stock characteristics...")
    t0 = time.time()
    g = df.groupby("stock_code")

    # ── Forward Returns ──
    for h in [1, 5, 10, 20]:
        if h == 1:
            df[f"fwd_ret_{h}"] = g["pct_change"].shift(-h)
        else:
            df[f"fwd_ret_{h}"] = g["pct_change"].transform(
                lambda x, hh=h: x.shift(-hh).rolling(hh).sum())

    # ── Raw Characteristics ──
    char_defs = {}
    # 1. Short-term reversal
    char_defs["strev1"] = -g["pct_change"].shift(1)
    # 2. 5d short-term reversal
    char_defs["strev5"] = -g["pct_change"].transform(
        lambda x: x.shift(1).rolling(5).mean())
    # 3. Momentum 20d
    char_defs["mom20"] = g["pct_change"].transform(
        lambda x: x.rolling(20).mean())
    # 4. Momentum 60d
    char_defs["mom60"] = g["pct_change"].transform(
        lambda x: x.rolling(60).mean())
    # 5. Low volatility 20d
    char_defs["lowvol20"] = -g["pct_change"].transform(
        lambda x: x.rolling(20).std())
    # 6. Low volatility 60d
    char_defs["lowvol60"] = -g["pct_change"].transform(
        lambda x: x.rolling(60).std())
    # 7. Turnover (normalized by 20d avg volume)
    adv20 = g["volume"].transform(lambda x: x.rolling(20).mean())
    char_defs["turnover"] = df["volume"] / adv20.replace(0, np.nan)
    # 8. Volume-price correlation
    log_amt = np.log(df["amount"].clip(lower=1))
    char_defs["vpretcorr20"] = g["pct_change"].transform(
        lambda x: x.rolling(20).corr(log_amt.reindex(x.index)))
    # 9. Close vs 20d MA
    ma20 = g["close"].transform(lambda x: x.rolling(20).mean())
    char_defs["closema20"] = df["close"] / ma20 - 1
    # 10. Max drawdown 20d
    max20 = g["close"].transform(lambda x: x.rolling(20).max())
    char_defs["dd20"] = df["close"] / max20 - 1
    # 11. Skewness 20d
    char_defs["skew20"] = g["pct_change"].transform(
        lambda x: x.rolling(20).skew())

    # Write raw columns
    for name, series in char_defs.items():
        df[f"raw_{name}"] = series

    # ── Cross-sectional rank ALL characteristics ──
    all_raw_chars = list(char_defs.keys())
    for ch in all_raw_chars:
        col = f"raw_{ch}"
        if col in df.columns:
            df[f"cs_{ch}"] = df.groupby("trade_date")[col].rank(pct=True)

    # Extra: amount (dollar volume)
    df["cs_amount"] = df.groupby("trade_date")["amount"].rank(pct=True)

    logger.info("  Done (%.1fs)", time.time() - t0)
    return df


# ═══════════════════════════════════════════════════════════════════
# Step 3: CA Transforms + Stock-Specific CA Betas (KEY INNOVATION)
# ═══════════════════════════════════════════════════════════════════

def compute_ca_transforms_and_betas(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("Computing CA transforms and stock-specific betas...")
    t0 = time.time()

    ca_vars = ["if_basis", "qvix_300", "pcr_50etf"]
    window = 60
    min_periods = 30

    # ── Date-level CA Transforms ──
    date_df = df[["trade_date"] + ca_vars].drop_duplicates("trade_date").set_index("trade_date")

    for v in ca_vars:
        s = date_df[v]
        z20 = (s - s.rolling(20, min_periods=10).mean()) / s.rolling(20, min_periods=10).std().clip(1e-6)
        z60 = (s - s.rolling(60, min_periods=30).mean()) / s.rolling(60, min_periods=30).std().clip(1e-6)
        date_df[f"z_{v}_20"] = z20
        date_df[f"z_{v}_60"] = z60
        date_df[f"ma_{v}_60"] = s.rolling(60, min_periods=30).mean()
        date_df[f"delta_{v}_1"] = s.diff(1)
        date_df[f"delta_{v}_5"] = s.diff(5)
        # sigmoid: high when CA is bullish
        date_df[f"sig_{v}"] = sigmoid(-z20 if v == "if_basis" else z20.rename(None))
        # CA daily changes for beta computation
        date_df[f"ca_delta_{v}"] = s.diff(1)

    # CA composite / consensus
    date_df["ca_composite"] = (
        -date_df["z_if_basis_20"] - date_df["z_qvix_300_20"] - date_df["z_pcr_50etf_20"])
    date_df["ca_3sig"] = (
        date_df["sig_if_basis"] + date_df["sig_qvix_300"] + date_df["sig_pcr_50etf"]) / 3

    # Merge CA transforms to stock df
    merge_cols = [c for c in date_df.columns if c not in df.columns]
    df = df.merge(date_df[merge_cols], left_on="trade_date", right_index=True, how="left")

    # ── Stock-Specific CA Betas (KEY INNOVATION) ──
    # For each stock: rolling correlation(stock_return, CA_delta, 60)
    # This creates genuine cross-sectional variation because each stock
    # has a different sensitivity to each CA variable.
    logger.info("  Computing stock-specific CA betas (rolling corr)...")
    t_ca = time.time()
    g = df.groupby("stock_code")

    for v in ca_vars:
        ca_series = f"ca_delta_{v}"

        # Rolling correlation: corr(stock_return[t-59:t], CA_delta[t-59:t])
        beta_col = f"beta_{v}_60"
        # Use transform + reindex pattern (proven in V8 vpretcorr20)
        df[beta_col] = g["pct_change"].transform(
            lambda x: x.rolling(window, min_periods=min_periods).corr(
                df[ca_series].reindex(x.index)))

        # Cross-sectional rank of CA beta (0=low sensitivity, 1=high)
        df[f"cs_beta_{v}"] = df.groupby("trade_date")[beta_col].rank(pct=True)

        # Absolute beta - measures sensitivity magnitude regardless of direction
        df[f"cs_absbeta_{v}"] = df.groupby("trade_date")[beta_col].transform(
            lambda x: x.abs().rank(pct=True))

    logger.info("  CA beta computation: %.1fs", time.time() - t_ca)
    logger.info("  Done (%.1fs)", time.time() - t0)
    return df


# ═══════════════════════════════════════════════════════════════════
# Step 4: Build All Factors
# ═══════════════════════════════════════════════════════════════════

def build_factors(df: pd.DataFrame) -> dict[str, pd.Series]:
    logger.info("Building factors...")
    t0 = time.time()
    factors = {}
    ft = df.index

    stock_chars = ["strev1", "strev5", "mom20", "lowvol20", "turnover",
                   "amount", "vpretcorr20", "closema20", "dd20"]
    ca_vars = ["if_basis", "qvix_300", "pcr_50etf"]

    # ═════════════════════════════════════════════════════════════════
    # Family A: Pure Stock Factors (standalone alpha, same as V9)
    # ═════════════════════════════════════════════════════════════════
    for ch in stock_chars:
        factors[f"v10_pure_{ch}"] = df[f"cs_{ch}"].copy()

    # ═════════════════════════════════════════════════════════════════
    # Family B: Pure CA Beta (stock exposure to each CA variable)
    # ═════════════════════════════════════════════════════════════════
    for v in ca_vars:
        factors[f"v10_beta_{v}"] = df[f"cs_beta_{v}"].copy()
        factors[f"v10_absbeta_{v}"] = df[f"cs_absbeta_{v}"].copy()

    # ═════════════════════════════════════════════════════════════════
    # Family C: CA Beta × Stock Char — THE KEY INNOVATION
    #   rank(beta[stock] × char[stock]) ≠ rank(char[stock]) ✓
    # ═════════════════════════════════════════════════════════════════
    for v in ca_vars:
        beta = df[f"cs_beta_{v}"]
        for ch in stock_chars:
            factors[f"v10_bc_{v}_{ch}"] = beta * df[f"cs_{ch}"]

    # ═════════════════════════════════════════════════════════════════
    # Family D: Abs(CA Beta) × Stock Char (exposure magnitude)
    # ═════════════════════════════════════════════════════════════════
    for v in ca_vars:
        absbeta = df[f"cs_absbeta_{v}"]
        for ch in ["strev1", "turnover", "lowvol20", "closema20"]:
            factors[f"v10_abc_{v}_{ch}"] = absbeta * df[f"cs_{ch}"]

    # ═════════════════════════════════════════════════════════════════
    # Family E: CA Beta × CA Signal × Stock Char (directional timing)
    # ═════════════════════════════════════════════════════════════════
    for v in ca_vars:
        sig = df[f"sig_{v}"]
        beta = df[f"cs_beta_{v}"]
        for ch in stock_chars[:5]:
            factors[f"v10_bsc_{v}_{ch}"] = sig * beta * df[f"cs_{ch}"]

    # ═════════════════════════════════════════════════════════════════
    # Family F: Multi-CA Beta Average × Stock Char
    # ═════════════════════════════════════════════════════════════════
    avg_beta = (df["cs_beta_if_basis"] + df["cs_beta_qvix_300"] + df["cs_beta_pcr_50etf"]) / 3
    for ch in ["strev1", "lowvol20", "turnover", "mom20", "closema20"]:
        factors[f"v10_avgbeta_{ch}"] = avg_beta * df[f"cs_{ch}"]

    # ═════════════════════════════════════════════════════════════════
    # Family G: CA Beta Divergence (basis sensitivity − qvix sensitivity)
    # ═════════════════════════════════════════════════════════════════
    beta_div = df["cs_beta_if_basis"] - df["cs_beta_qvix_300"]
    factors["v10_div_bq_pure"] = beta_div
    for ch in ["strev1", "turnover", "amount"]:
        factors[f"v10_div_{ch}"] = beta_div * df[f"cs_{ch}"]

    # ═════════════════════════════════════════════════════════════════
    # Family H: Regime Rotation with CA Beta
    # ═════════════════════════════════════════════════════════════════
    z_basis = df["z_if_basis_20"]
    regime = np.where(z_basis < -0.5, 1, np.where(z_basis > 0.5, -1, 0))
    factors["v10_rr_beta_mom"] = np.where(
        regime > 0, df["cs_beta_if_basis"] * df["cs_mom20"],
        np.where(regime < 0, df["cs_beta_if_basis"] * df["cs_lowvol20"],
                 df["cs_beta_if_basis"] * df["cs_strev5"]))

    # ═════════════════════════════════════════════════════════════════
    # Family I: Non-linear CA Beta × CA²
    # ═════════════════════════════════════════════════════════════════
    ca_sq = np.sign(df["ca_composite"]) * df["ca_composite"] ** 2
    for ch in ["strev1", "lowvol20", "turnover"]:
        factors[f"v10_nl_{ch}"] = avg_beta * ca_sq * df[f"cs_{ch}"]

    # ═════════════════════════════════════════════════════════════════
    # Winsorize + Cross-sectional Rank all factors
    # ═════════════════════════════════════════════════════════════════
    logger.info("  Winsorizing and ranking %d factors...", len(factors))
    for name in list(factors.keys()):
        s = pd.Series(factors[name], index=ft).fillna(0)
        lo, hi = s.quantile(0.005), s.quantile(0.995)
        s = s.clip(lo, hi)
        factors[name] = s.groupby(df["trade_date"]).rank(pct=True)

    logger.info("  Built %d factors (%.1fs)", len(factors), time.time() - t0)
    return factors


# ═══════════════════════════════════════════════════════════════════
# Step 5: IC Estimation + Ensembles
# ═══════════════════════════════════════════════════════════════════

def estimate_ics(df: pd.DataFrame, factor_names: list) -> dict[str, float]:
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


def build_ensembles(df: pd.DataFrame, ics: dict, factor_names: list):
    logger.info("Building ensembles...")
    t0 = time.time()

    def weighted_ensemble(names, label):
        pos = [(n, abs(ics.get(n, 0))) for n in names if n in df.columns]
        pos.sort(key=lambda x: x[1], reverse=True)
        pos = [(n, w) for n, w in pos if w > 0.001]
        total_w = sum(w for _, w in pos)
        if total_w < 1e-10:
            return
        result = pd.Series(0.0, index=df.index)
        for n, w in pos:
            s = df[n].fillna(0)
            z = (s - s.mean()) / s.std(ddof=0)
            result += z * (w / total_w)
        df[label] = result

    # Categorize factors
    pure_list = [n for n in factor_names if "v10_pure_" in n]
    beta_list = [n for n in factor_names if n.startswith("v10_") and "v10_pure_" not in n]

    weighted_ensemble(pure_list, "v10_ens_pure")
    weighted_ensemble(beta_list, "v10_ens_beta")
    weighted_ensemble(factor_names, "v10_ens_all")

    # Top 10 IC-weighted
    all_pos = [(n, abs(ics.get(n, 0))) for n in factor_names]
    all_pos.sort(key=lambda x: x[1], reverse=True)
    top10 = [n for n, w in all_pos[:10] if w > 0.001]

    weights = {n: abs(ics.get(n, 0)) for n in top10}
    tw = sum(weights.values())
    if tw > 1e-10:
        strong = pd.Series(0.0, index=df.index)
        for n in top10:
            vals = df[n].fillna(0)
            z = (vals - vals.mean()) / vals.std(ddof=0)
            strong += z * (weights[n] / tw)
        df["v10_strong_ens"] = strong

    top5 = top10[:5]
    w5 = {n: abs(ics.get(n, 0)) for n in top5}
    t5w = sum(w5.values())
    if t5w > 1e-10:
        mega = pd.Series(0.0, index=df.index)
        for n in top5:
            vals = df[n].fillna(0)
            z = (vals - vals.mean()) / vals.std(ddof=0)
            mega += z * (w5[n] / t5w)
        df["v10_mega_ens"] = mega

    logger.info("  Built %d ensembles (%.1fs)",
                sum(1 for c in df.columns if "v10_ens" in c or "v10_strong" in c or "v10_mega" in c),
                time.time() - t0)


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
    logger.info("V10 因子挖掘 — 股票特异性跨资产 Beta 因子")
    logger.info("核心创新: 用 stock-specific CA beta 创造真实横截面差异")
    logger.info("Pool: %s, Range: %s ~ %s", args.pool, args.start, args.end)
    logger.info("=" * 70)

    # 1. Load data
    df = load_data(args.pool, args.start, args.end)
    logger.info("  %d rows, %d stocks, %d dates",
                len(df), df["stock_code"].nunique(), df["trade_date"].nunique())

    # 2. Compute stock characteristics
    df = compute_stock_chars(df)

    # 3. Compute CA transforms + stock-specific CA betas
    df = compute_ca_transforms_and_betas(df)

    # 4. Build factors
    factors = build_factors(df)
    for name, vals in factors.items():
        df[name] = vals

    # 5. Estimate ICs
    factor_names = list(factors.keys())
    ics = estimate_ics(df, factor_names)

    ic_sorted = sorted(ics.items(), key=lambda x: abs(x[1]), reverse=True)
    logger.info("IC Estimates (top 40):")
    for n, ic_val in ic_sorted[:40]:
        logger.info("  %-45s IC=%+.4f", n, ic_val)

    # 6. Build ensembles
    build_ensembles(df, ics, factor_names)

    # 7. Save
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    save_cols = ["trade_date", "stock_code"]
    save_cols += [c for c in df.columns if c.startswith("v10_")]
    result_df = df[save_cols].copy()

    csv_path = output_dir / f"daily_factors_v10_{args.pool}.csv"
    result_df.to_csv(csv_path, index=False, float_format="%.6f")
    logger.info("Saved: %s (%.0f MB)", csv_path, csv_path.stat().st_size / 1e6)

    # IC estimates JSON
    ic_path = output_dir / "v10_ic_estimates_csi500.json"
    ic_out = {k: round(float(v), 4) for k, v in sorted(ics.items(),
                                                       key=lambda x: abs(x[1]), reverse=True)}
    with open(ic_path, "w") as f:
        json.dump(ic_out, f, indent=2)

    # Summary
    best = max(ics.items(), key=lambda x: abs(x[1]))
    n_valid = sum(1 for v in ics.values() if abs(v) > 0.001)
    elapsed = time.time() - t_global
    logger.info("=" * 70)
    logger.info("完成! %.1fs | %d factors | %d valid | 最佳: %s (IC=%.4f)",
                elapsed, len(ics), n_valid, best[0], best[1])
    logger.info("CSV: %s", csv_path)
    logger.info("=" * 70)

    print(f"\n{'='*80}")
    print(f"  V10 BEST FACTORS (by |IC|)")
    print(f"{'='*80}")
    for name, ic_val in ic_sorted[:30]:
        print(f"  {name:45s} IC={ic_val:+.4f}")

    # Category comparison
    print(f"\n{'='*80}")
    print(f"  V10 CATEGORY COMPARISON (avg |IC|)")
    print(f"{'='*80}")
    cats = [("Pure Stock", "v10_pure_"),
            ("CA Beta×Char", "v10_bc_"),
            ("Abs Beta×Char", "v10_abc_"),
            ("CA Beta×Sig×Char", "v10_bsc_"),
            ("Avg Beta×Char", "v10_avgbeta_"),
            ("Divergence", "v10_div_"),
            ("Non-linear", "v10_nl_")]
    for label, prefix in cats:
        vals = [abs(ics[n]) for n in factor_names if n.startswith(prefix)]
        if vals:
            print(f"  {label:25s} avg|IC|={np.mean(vals):.4f}  max|IC|={max(vals):.4f}")

    # Compare pure vs CA beta categories
    pure_vals = [abs(ics[n]) for n in factor_names if n.startswith("v10_pure_")]
    beta_vals = [abs(ics[n]) for n in factor_names if n.startswith("v10_bc_")]
    print(f"\n  {('CA Beta×Char IC DIFFERENT from Pure Stock? Check:').strip()}")
    if pure_vals and beta_vals:
        pure_max = max(pure_vals)
        beta_max = max(beta_vals)
        print(f"    Pure Stock max |IC|: {pure_max:.4f}")
        print(f"    CA Beta×Char max |IC|: {beta_max:.4f}")
        print(f"    DIFFERENT = BREAKTHROUGH! ✓" if abs(pure_max - beta_max) > 0.005
              else "    SAME as Pure Stock — need to debug ✗")


if __name__ == "__main__":
    main()
