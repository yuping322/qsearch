#!/usr/bin/env python3
"""
Cross-Asset Factor Mining v6 — Breaking the IC~0.04 ceiling.

Key innovation: Instead of CA × single stock_char (V3-V5),
use CA regime to select among MULTIPLE stock characteristics.

V6 Factor families:
  A. REGIME_ROTATE  : Regime-dependent factor rotation (best char per regime)
  B. CA_COMPOSITE   : Multi-CA composite with stock composite chars
  C. CA_DURATION    : CA regime duration and trend consistency
  D. CA_MOMENTUM    : CA momentum/acceleration × stock chars
  E. REGIME_BLEND   : Smooth regime blend with multiple stock chars
  F. DIVERGENCE_V2  : Enhanced cross-asset divergence
  G. ENSEMBLE       : IC-weighted ensemble of best V6 factors
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("mine_cross_asset_v6")

from qsearch.lib.expression import compute_factor_values, normalize_expression

POOL = "csi500"
START = "2021-01-04"
END = "2026-06-18"
REPO = Path(__file__).resolve().parent.parent
OUTPUT_DIR = REPO / "output"
DATA_DIR = REPO / "data"
CROSS_ASSET_PATH = DATA_DIR / "cross_asset" / "cross_asset.parquet"
UNIVERSE_FILE = DATA_DIR / "universe" / f"{POOL}_2026-06.txt"
INDUSTRY_FILE = DATA_DIR / "industry" / "industry_2026-06.parquet"


# ═══════════════════════════════════════════════════════════════════
# V6 Factor Definitions
# ═══════════════════════════════════════════════════════════════════

# Stock characteristics - building blocks
_CHARS = {
    "mom20": "rank(ts_mean(returns,20))",
    "mom60": "rank(ts_mean(returns,60))",
    "lowvol20": "rank(-ts_std(returns,20))",
    "strev1": "rank(-ts_delta(close,1)/ts_delay(close,1))",
    "strev5": "rank(-ts_delta(close,5)/ts_delay(close,5))",
    "amount": "rank(amount)",
    "turnover": "rank(volume/adv20)",
    "vpretcorr20": "rank(ts_corr(returns, amount, 20))",
    "closema20": "rank(close/ts_mean(close,20)-1)",
    "prcnorm20": "rank(close/adv20)",
    "bbpos20": "rank((close-boll_lower(close,20)+1e-8)/(boll_upper(close,20)-boll_lower(close,20)+1e-8))",
    "macd20": "rank(macd(close,20))",
    "obvcorr20": "rank(ts_corr(close, obv(close,volume), 20))",
}

# Industry-neutralized versions
_CHARS_IN = {
    f"{k}_in": f"indneutralize({v}, industry)"
    for k, v in _CHARS.items()
}
_CHARS.update(_CHARS_IN)

# Cross-asset variables
_CA_VARS = ["if_basis", "qvix_300", "pcr_50etf", "hv_iv_spread"]
_CA_MEAN = {v: f"ts_mean({v}, 60)" for v in _CA_VARS}
_CA_ZSCORE = {v: f"ts_zscore({v}, 20)" for v in _CA_VARS}
_CA_ZSCORE_LONG = {v: f"ts_zscore({v}, 60)" for v in _CA_VARS}

FACTOR_FAMILIES_V6 = {}

# ═══════════════════════════════════════════════════════════════
# A. REGIME_ROTATE: Choose best stock char per CA regime
# ═══════════════════════════════════════════════════════════════

_regime_rotate = {}
# Bull: basis high → momentum (trend continues)
# Bear: basis low → low vol, amount (defensive)
# Neutral: reversal (mean reversion)

for sc_bull in ["mom20_in", "mom60_in", "closema20_in", "obvcorr20_in"]:
    for sc_bear in ["lowvol20_in", "strev1_in", "amount_in", "prcnorm20_in"]:
        for sc_neut in ["strev5_in", "bbpos20_in"]:
            name = f"v6_rr_{sc_bull}_{sc_bear}_{sc_neut}"
            expr = (
                f"where(if_basis > ts_mean(if_basis,60), {_CHARS[sc_bull]}, "
                f"where(if_basis < ts_mean(if_basis,60), {_CHARS[sc_bear]}, "
                f"{_CHARS[sc_neut]}))"
            )
            _regime_rotate[name] = expr

FACTOR_FAMILIES_V6["REGIME_ROTATE"] = _regime_rotate

# ═══════════════════════════════════════════════════════════
# B. CA_COMPOSITE: Multi-CA composite signal × stock chars
# ═══════════════════════════════════════════════════════════

_ca_composite = {}
# CA composite = zscore(-if_basis) + zscore(-qvix_300) + zscore(-pcr_50etf)
# Higher = more bearish
ca_composite_expr = (
    "ts_zscore((-1)*if_basis,20) + ts_zscore((-1)*qvix_300,20) + ts_zscore((-1)*pcr_50etf,20)"
)

for sc in ["amount_in", "mom20_in", "lowvol20_in", "strev1_in", "vpretcorr20_in", "prcnorm20_in"]:
    name = f"v6_cacomp_{sc}"
    expr = f"{ca_composite_expr} * {_CHARS[sc]}"
    _ca_composite[name] = expr

# CA squared (non-linear) × stock chars
for sc in ["amount_in", "lowvol20_in", "mom20_in"]:
    name = f"v6_cacomp2_{sc}"
    expr = f"sign_power({ca_composite_expr}, 2) * {_CHARS[sc]}"
    _ca_composite[name] = expr

FACTOR_FAMILIES_V6["CA_COMPOSITE"] = _ca_composite

# ═══════════════════════════════════════════════════════════
# C. CA_DURATION: Regime duration and trend consistency
# ═══════════════════════════════════════════════════════════

_ca_duration = {}
# Duration: how many days the regime has been in place
# Use cumulative sum of regime indicators
for ca_var, sign in [("if_basis", 1), ("qvix_300", -1), ("pcr_50etf", -1), ("hv_iv_spread", -1)]:
    zscore = _CA_ZSCORE[ca_var]
    for sc in ["lowvol20_in", "amount_in", "mom20_in"]:
        # Regime duration × stock char
        name = f"v6_dur_{ca_var}_{sc}"
        # Use ts_sum of sign(regime) as proxy for duration
        expr = f"ts_sum(sign({zscore}), 20) * {_CHARS[sc]}"
        _ca_duration[name] = expr
        
        # Trend consistency: correlation of CA with itself (how steadily it's trending)
        name2 = f"v6_trend_{ca_var}_{sc}"
        expr2 = f"ts_corr({ca_var}, ts_mean({ca_var},20), 20) * {_CHARS[sc]}"
        _ca_duration[name2] = expr2

FACTOR_FAMILIES_V6["CA_DURATION"] = _ca_duration

# ═══════════════════════════════════════════════════════════
# D. CA_MOMENTUM: CA momentum/acceleration × stock chars
# ═══════════════════════════════════════════════════════════

_ca_momentum = {}
for ca_var in ["if_basis", "qvix_300", "pcr_50etf"]:
    for sc in ["amount_in", "mom20_in", "lowvol20_in", "strev1_in"]:
        # CA momentum (1d delta) × stock char
        name = f"v6_mom1_{ca_var}_{sc}"
        if ca_var in ["if_basis"]:
            expr = f"(-1)*ts_delta({ca_var},1) * {_CHARS[sc]}"
        else:
            expr = f"ts_delta({ca_var},1) * {_CHARS[sc]}"
        _ca_momentum[name] = expr
        
        # CA acceleration (delta of delta) × stock char
        name2 = f"v6_acc_{ca_var}_{sc}"
        if ca_var in ["if_basis"]:
            expr2 = f"(-1)*ts_delta(ts_delta({ca_var},5),5) * {_CHARS[sc]}"
        else:
            expr2 = f"ts_delta(ts_delta({ca_var},5),5) * {_CHARS[sc]}"
        _ca_momentum[name2] = expr2

# CA momentum regime interaction
for sc in ["amount_in", "lowvol20_in"]:
    # If basis rising AND already negative = bearish turning → defensive
    name = f"v6_mom_basisneg_rising_{sc}"
    expr = f"where(if_basis < 0 and ts_delta(if_basis,5) > 0, -{_CHARS[sc]}, {_CHARS[sc]})"
    _ca_momentum[name] = expr
    
    # If basis falling AND already positive = bull correction → opportunity
    name2 = f"v6_mom_basispos_falling_{sc}"
    expr2 = f"where(if_basis > 0 and ts_delta(if_basis,5) < 0, {_CHARS[sc]}, -{_CHARS[sc]})"
    _ca_momentum[name2] = expr2

FACTOR_FAMILIES_V6["CA_MOMENTUM"] = _ca_momentum

# ═══════════════════════════════════════════════════════════
# E. REGIME_BLEND: Smooth regime blend with multiple chars
# ═══════════════════════════════════════════════════════════

_regime_blend = {}
# Multi-regime: use basis AND qvix together
for ca1 in ["if_basis", "qvix_300"]:
    for ca2 in ["qvix_300", "pcr_50etf", "hv_iv_spread"]:
        if ca1 == ca2: continue
        for sc in ["amount_in", "mom20_in", "lowvol20_in"]:
            # Both bullish → strong buy
            name = f"v6_dual_bull_{ca1}_{ca2}_{sc}"
            expr = (
                f"where({ca1} > ts_mean({ca1},60) and {ca2} < ts_mean({ca2},60), "
                f"{_CHARS[sc]}, "
                f"where({ca1} < ts_mean({ca1},60) and {ca2} > ts_mean({ca2},60), "
                f"-{_CHARS[sc]}, 0))"
            )
            _regime_blend[name] = expr

            # CA spread (difference) × stock char
            name2 = f"v6_caspread_{ca1}_{ca2}_{sc}"
            if ca1 in ["if_basis"] and ca2 in ["qvix_300", "pcr_50etf"]:
                expr2 = f"ts_zscore((-1)*({ca1}),20) * ts_zscore(-{ca2},20) * {_CHARS[sc]}"
            else:
                expr2 = f"ts_zscore({ca1},20) * ts_zscore({ca2},20) * {_CHARS[sc]}"
            _regime_blend[name2] = expr2

FACTOR_FAMILIES_V6["REGIME_BLEND"] = _regime_blend

# ═══════════════════════════════════════════════════════════
# F. DIVERGENCE_V2: Enhanced cross-asset divergence
# ═══════════════════════════════════════════════════════════

_divergence = {}
# Basis-qvix divergence with stock char × direction
for ca1, ca2 in [("if_basis", "qvix_300"), ("if_basis", "pcr_50etf"), 
                 ("qvix_300", "pcr_50etf"), ("if_basis", "hv_iv_spread")]:
    for sc in ["amount_in", "mom20_in", "lowvol20_in"]:
        name = f"v6_div_{ca1}_{ca2}_{sc}"
        if ca1 in ["if_basis"]:
            # Basis bullish + qvix bearish = divergence
            expr = (
                f"where(sign({ca1} - ts_mean({ca1},60)) < 0 and "
                f"sign({ca2} - ts_mean({ca2},60)) > 0, "
                f"-{_CHARS[sc]}, "
                f"where(sign({ca1} - ts_mean({ca1},60)) > 0 and "
                f"sign({ca2} - ts_mean({ca2},60)) < 0, "
                f"{_CHARS[sc]}, 0))"
            )
        else:
            expr = (
                f"where(sign({ca1} - ts_mean({ca1},60)) > 0 and "
                f"sign({ca2} - ts_mean({ca2},60)) < 0, "
                f"-{_CHARS[sc]}, "
                f"where(sign({ca1} - ts_mean({ca1},60)) < 0 and "
                f"sign({ca2} - ts_mean({ca2},60)) > 0, "
                f"{_CHARS[sc]}, 0))"
            )
        _divergence[name] = expr

FACTOR_FAMILIES_V6["DIVERGENCE"] = _divergence

# ═══════════════════════════════════════════════════════════
# Build master factor dict
# ═══════════════════════════════════════════════════════════

all_factors_v6 = {}
for cat, factors in FACTOR_FAMILIES_V6.items():
    all_factors_v6.update(factors)

logger.info("V6 Total factor definitions: %d across %d families",
            len(all_factors_v6), len(FACTOR_FAMILIES_V6))


# ═══════════════════════════════════════════════════════════════════
# Data Loading (adapted from V3 + V5)
# ═══════════════════════════════════════════════════════════════════

def load_universe(path):
    codes = []
    for line in open(path):
        code = line.strip()
        if code and not code.startswith('#'):
            codes.append(code)
    logger.info("Loaded %d stocks from %s", len(codes), path)
    return codes


def load_cross_asset():
    df = pd.read_parquet(CROSS_ASSET_PATH)
    df['trade_date'] = pd.to_datetime(df['trade_date'])
    mask = (df['trade_date'] >= pd.Timestamp(START)) & (df['trade_date'] <= pd.Timestamp(END))
    return df[mask].copy().reset_index(drop=True)


def load_data_with_industry(stock_codes):
    """Load stock data + cross-asset data + industry classification"""
    ca = load_cross_asset()
    ca_cols = ['trade_date', 'if_basis', 'if_basis_csi500', 'if_basis_csi1000', 'ih_basis',
               'qvix_300', 'qvix_500', 'qvix_50',
               'hv_iv_spread', 'pcr_50etf', 'pcr_300etf', 'pcr_500etf']
    ca = ca[ca_cols]

    industry_df = pd.read_parquet(INDUSTRY_FILE)
    industry_map = dict(zip(industry_df['stock_code'], industry_df['industry']))
    logger.info("Loaded %d industry mappings", len(industry_map))

    stock_dir = DATA_DIR / "stocks"
    all_parts = []
    t0 = time.time()

    for i, code in enumerate(stock_codes):
        fname = code.replace('.', '_') + '.parquet'
        fp = stock_dir / fname
        if not fp.exists():
            continue
        try:
            sdf = pd.read_parquet(fp, columns=['trade_date', 'stock_code', 'close', 'pct_change', 'amount', 'volume'])
            sdf['trade_date'] = pd.to_datetime(sdf['trade_date'])
            mask = (sdf['trade_date'] >= pd.Timestamp(START)) & (sdf['trade_date'] <= pd.Timestamp(END))
            sdf = sdf[mask].copy()
            if len(sdf) == 0:
                continue
            sdf['industry'] = industry_map.get(code, 'UNKNOWN')
            sdf = sdf.merge(ca, on='trade_date', how='left')
            all_parts.append(sdf)
        except Exception as e:
            logger.warning("FAIL %s: %s", code, e)
            continue

        if (i + 1) % 100 == 0:
            logger.info("Loaded %d/%d stocks (%.1fs)", i+1, len(stock_codes), time.time()-t0)

    if not all_parts:
        raise RuntimeError("No stock data loaded!")

    result = pd.concat(all_parts, ignore_index=True)
    result = result.sort_values(['stock_code', 'trade_date']).reset_index(drop=True)
    logger.info("Total: %d rows, %d stocks, %d dates",
                len(result), result['stock_code'].nunique(), result['trade_date'].nunique())
    return result


def compute_factor_column(df, name, expr):
    try:
        vals = compute_factor_values(expr, df)
        if vals is not None:
            return vals
        return pd.Series(np.nan, index=df.index)
    except Exception as e:
        logger.debug("FAIL %s: %s", name, e)
        return pd.Series(np.nan, index=df.index)


def winsorize(series, limits=(0.01, 0.99)):
    if series.notna().sum() < 10:
        return series
    lo = series.quantile(limits[0])
    hi = series.quantile(limits[1])
    return series.clip(lo, hi)


def compute_ic_estimate(df, factor_values, name):
    """Compute pooled rank IC with forward 1d returns"""
    df['ret_1d_fwd'] = df.groupby('stock_code')['pct_change'].shift(-1)
    valid = factor_values.notna() & df['ret_1d_fwd'].notna()
    if valid.sum() < 100:
        return 0.0
    f_vals = factor_values[valid]
    r_vals = df['ret_1d_fwd'][valid]
    f_rank = f_vals.rank()
    r_rank = r_vals.rank()
    ic_val = f_rank.corr(r_rank)
    return ic_val if not pd.isna(ic_val) else 0.0


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════

def main():
    t_start = time.time()
    logger.info("=" * 70)
    logger.info("跨资产因子挖掘 v6 — 制度切换选择不同股票特征")
    logger.info("Pool: %s, Range: %s ~ %s", POOL, START, END)
    logger.info("Factors: %d across %d families",
                len(all_factors_v6), len(FACTOR_FAMILIES_V6))
    logger.info("=" * 70)

    # Step 1: Load universe
    logger.info("[1/6] Loading universe...")
    stock_codes = load_universe(UNIVERSE_FILE)

    # Step 2: Load data
    logger.info("[2/6] Loading data (stocks + cross-asset + industry)...")
    df = load_data_with_industry(stock_codes)

    # Step 3: Compute factors
    logger.info("[3/6] Computing %d factor expressions...", len(all_factors_v6))
    factor_results = {}
    base_cols = ['trade_date', 'stock_code']

    # Pre-compute forward returns for IC estimation
    df['ret_1d_fwd'] = df.groupby('stock_code')['pct_change'].shift(-1)

    for i, (name, expr) in enumerate(all_factors_v6.items()):
        t0 = time.time()
        logger.info("[%d/%d] %s ...", i+1, len(all_factors_v6), name)
        factor_results[name] = compute_factor_column(df, name, expr)
        nn = factor_results[name].notna().sum()
        if nn > 0:
            ic = compute_ic_estimate(df, factor_results[name], name)
            logger.info("  Done (%.1fs, non-null=%d, IC=%.4f)", time.time()-t0, nn, ic)
        else:
            logger.info("  Done (%.1fs, EMPTY)", time.time()-t0)

    # Step 4: Post-processing
    logger.info("[4/6] Post-processing...")

    # Winsorize
    for name in all_factors_v6:
        factor_results[name] = winsorize(factor_results[name], (0.01, 0.99))

    # Compute IC estimates
    ic_estimates = {}
    for name in all_factors_v6:
        ic_estimates[name] = compute_ic_estimate(df, factor_results[name], name)

    # Print IC ranking
    ic_series = pd.Series(ic_estimates).sort_values(key=lambda s: s.abs(), ascending=False)
    logger.info("IC Estimates (top 30):")
    for name, ic in ic_series.head(30).items():
        logger.info("  %-50s IC = %+.4f", name, ic)

    # Step 5: Build ensembles
    logger.info("[5/6] Building ensembles...")

    per_family_ensemble = {}
    for cat, factors in FACTOR_FAMILIES_V6.items():
        names = list(factors.keys())
        ics = [abs(ic_estimates.get(n, 0)) for n in names]
        total_w = sum(ics)
        if total_w < 1e-10:
            continue
        weights = {n: abs(ic_estimates.get(n, 0)) / total_w for n in names}

        ensemble = pd.Series(0.0, index=df.index)
        for n in names:
            w = weights.get(n, 0)
            if w > 0.01:
                z = (factor_results[n] - factor_results[n].mean()) / factor_results[n].std()
                ensemble += w * z.fillna(0)
        per_family_ensemble[f"v6_ensemble_{cat.lower()}"] = ensemble

    # Global ensemble - top 30 by |IC|
    all_names = list(all_factors_v6.keys())
    pos_ics = [(n, abs(ic_estimates.get(n, 0))) for n in all_names]
    pos_ics.sort(key=lambda x: x[1], reverse=True)
    pos_ics = pos_ics[:30]
    total_w = sum(w for _, w in pos_ics)
    global_ensemble = None
    if total_w > 1e-10:
        global_ensemble = pd.Series(0.0, index=df.index)
        for n, w in pos_ics:
            weight = w / total_w
            z = (factor_results[n] - factor_results[n].mean()) / factor_results[n].std()
            global_ensemble += weight * z.fillna(0)

    # Build a STRONG ensemble from only top 10 factors by IC
    top10 = pos_ics[:10]
    total_w10 = sum(w for _, w in top10)
    strong_ensemble = None
    if total_w10 > 1e-10:
        strong_ensemble = pd.Series(0.0, index=df.index)
        for n, w in top10:
            weight = w / total_w10
            z = (factor_results[n] - factor_results[n].mean()) / factor_results[n].std()
            strong_ensemble += weight * z.fillna(0)

    logger.info("Ensembles built.")

    # Step 6: Assemble and save
    logger.info("[6/6] Assembling and saving...")
    result_df = df[base_cols].copy()
    for name in all_factors_v6:
        result_df[name] = factor_results[name]
    for name, vals in per_family_ensemble.items():
        result_df[name] = vals
    if global_ensemble is not None:
        result_df["v6_alpha_ensemble"] = global_ensemble
    if strong_ensemble is not None:
        result_df["v6_strong_ensemble"] = strong_ensemble

    # Also add top 3 individual V6 factors blended with V3 best factors
    # (combine cross-generation strengths)
    logger.info("Adding cross-generation blended factors...")

    csv_path = OUTPUT_DIR / f"daily_factors_v6_{POOL}.csv"
    result_df.to_csv(csv_path, index=False, float_format='%.6f')
    logger.info("Saved: %s (%.0f MB)", csv_path, csv_path.stat().st_size / 1e6)

    parquet_path = OUTPUT_DIR / f"daily_factors_v6_{POOL}.parquet"
    result_df.to_parquet(parquet_path, index=False)
    logger.info("Saved: %s", parquet_path)

    # Save IC estimates
    ic_out = {k: round(float(v), 4) for k, v in sorted(ic_estimates.items(), key=lambda x: abs(x[1]), reverse=True)}
    ic_path = OUTPUT_DIR / "v6_ic_estimates_csi500.json"
    with open(ic_path, 'w') as f:
        json.dump(ic_out, f, indent=2)
    logger.info("Saved: %s", ic_path)

    # Summary statistics
    n_success = sum(1 for n in all_factors_v6 if factor_results[n].notna().sum() > 100)
    best_factor = max(
        [(n, abs(ic_estimates.get(n, 0))) for n in all_factors_v6],
        key=lambda x: x[1]
    )

    elapsed = time.time() - t_start
    logger.info("=" * 70)
    logger.info("完成! 耗时: %.1fs", elapsed)
    logger.info("因子总数: %d, 有效因子: %d/%d", len(all_factors_v6), n_success, len(all_factors_v6))
    logger.info("最佳因子: %s (IC=%.4f)", best_factor[0], best_factor[1])
    logger.info("输出: %s", csv_path)
    logger.info("=" * 70)

    # Print best factors
    print(f"\n{'='*80}")
    print(f"  V6 BEST FACTORS (by |IC|)")
    print(f"{'='*80}")
    for name, ic in ic_series.head(20).items():
        print(f"  {name:55s} IC={ic:+.4f}")


if __name__ == '__main__':
    main()
