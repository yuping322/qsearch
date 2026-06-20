#!/usr/bin/env python3
"""
Cross-Asset Factor Mining v3 — Deep expansion with 10 new strategy categories.

Builds on v2 results: the best signals came from raw cross-asset × stock-level
interactions (M_qvix_raw ~0.050 |IC|, L_spread ~0.036 |IC|).

v3 explores:
  CA_NEW_RAW     : More raw cross-asset × stock characteristic interactions
  CA_NEW_SPREAD  : Cross-asset spreads and divergences
  CA_NEW_COND    : Conditional / gated cross-asset where(cond, long, short)
  CA_NEW_ACCEL   : Changes in cross-asset variables × stock characteristics
  CA_NEW_SENS    : Cross-asset sensitivity (z-scored corr/cov)
  CA_NEW_REGIME  : Multi-variable regime interactions
  CA_NEW_VOLRP   : Volatility risk premium (hv_iv spread) interactions
  CA_NEW_TAIL    : Tail risk / extreme cross-asset signals
  CA_NEW_MULTI   : Composite multi-cross-asset signals
  CA_NEW_HIDDEN  : Cross-asset modulated traditional factor weights

Usage:
    .venv/bin/python scripts/mine_cross_asset_v3.py --pool csi500 --output output/mine_v3_csi500.csv
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("mine_cross_asset_v3")

from qsearch.lib.expression import compute_factor_values


# ═══ 1. DATA LOADING ═══

def load_data(pool: str, start_date: str, end_date: str) -> pd.DataFrame:
    from qsearch.data.provider import DataProvider

    dp = DataProvider(cache_dir="data")
    logger.info("Loading %s %s~%s ...", pool, start_date, end_date)
    t0 = time.time()
    df = dp.load_price_data(pool, start_date, end_date)
    logger.info(
        "Loaded: %d rows, %d stocks, %d dates (%.1fs)",
        len(df),
        df["stock_code"].nunique(),
        df["trade_date"].nunique(),
        time.time() - t0,
    )
    return df


def add_forward_returns(df: pd.DataFrame, horizons: list[int]) -> pd.DataFrame:
    df = df.sort_values(["stock_code", "trade_date"]).copy()
    for h in horizons:
        col = f"ret_{h}d"
        if col not in df.columns:
            df[col] = df.groupby("stock_code")["close"].pct_change(periods=-h).shift(-h)
    return df


# ═══ 2. IC COMPUTATION ═══

def _daily_ic(factor_vals: pd.Series, fwd_ret: pd.Series) -> float | None:
    mask = factor_vals.notna() & fwd_ret.notna()
    if mask.sum() < 10:
        return None
    try:
        ic, _ = spearmanr(factor_vals[mask], fwd_ret[mask])
        return ic if not np.isnan(ic) else None
    except Exception:
        return None


def eval_expression_all_horizons(
    expr: str, df: pd.DataFrame, horizons: list[int]
) -> list[dict]:
    try:
        t0 = time.time()
        factor_vals = compute_factor_values(expr, df)
        if factor_vals is None or not isinstance(factor_vals, pd.Series):
            return []
    except Exception as e:
        logger.debug("Expr failed: %s -> %s", expr[:80], e)
        return []

    if factor_vals.nunique() <= 1:
        return []

    results = []
    for h in horizons:
        fwd_col = f"ret_{h}d"
        if fwd_col not in df.columns:
            continue
        tmp = df[["trade_date"]].copy()
        tmp["f"] = factor_vals
        tmp["r"] = df[fwd_col]
        tmp = tmp.dropna(subset=["f", "r"])
        if len(tmp) < 100:
            continue

        def _ic(g):
            return _daily_ic(g["f"], g["r"])

        ic_by_date = tmp.groupby("trade_date", sort=True).apply(
            _ic, include_groups=False
        )
        ic_by_date = ic_by_date.dropna()
        if len(ic_by_date) < 20:
            continue

        ic_vals = ic_by_date.values
        mean_ic = float(np.mean(ic_vals))
        std_ic = float(np.std(ic_vals))
        ic_ir = mean_ic / max(std_ic, 1e-8)
        pos_pct = float(np.mean(ic_vals > 0))
        t_stat = mean_ic / max(std_ic / np.sqrt(len(ic_vals)), 1e-8)

        results.append(
            {
                "expression": expr,
                "horizon": h,
                "n_days": len(ic_by_date),
                "mean_ic": round(mean_ic, 5),
                "std_ic": round(std_ic, 5),
                "ic_ir": round(ic_ir, 3),
                "pos_pct": round(pos_pct, 3),
                "t_stat": round(t_stat, 3),
                "mean_ic_abs": round(abs(mean_ic), 5),
            }
        )
    return results


# ═══ 3. EXPRESSION DEFINITIONS ═══

def build_expressions() -> list[tuple[str, str, str]]:
    """Returns list of (category, name, expression)."""
    exprs = []

    # ──────────────────────────────────────────────
    # 1. CA_NEW_RAW: More raw cross-asset × stock-level
    #    Based on the insight that M_qvix_raw gave best avg |IC|
    # ──────────────────────────────────────────────
    raw_stock_factors = [
        # QVIX × stock characteristics (beyond amount and stdvol)
        ("qvix_300", "rank(market_cap)", "(-1)*qvix_300*rank(market_cap)"),
        ("qvix_300", "rank(close/vwap-1)", "(-1)*qvix_300*rank(close/vwap-1)"),
        ("qvix_300", "rank(turnover_rate)", "(-1)*qvix_300*rank(turnover_rate)"),
        ("qvix_300", "rank(ts_mean(returns,20))", "(-1)*qvix_300*rank(ts_mean(returns,20))"),
        ("qvix_300", "rank(ts_std(returns,5))", "(-1)*qvix_300*rank(ts_std(returns,5))"),
        # qvix_50 × more stock characteristics
        ("qvix_50", "rank(market_cap)", "(-1)*qvix_50*rank(market_cap)"),
        ("qvix_50", "rank(close/vwap-1)", "(-1)*qvix_50*rank(close/vwap-1)"),
        ("qvix_50", "rank(adv20)", "(-1)*qvix_50*rank(adv20)"),
        ("qvix_50", "rank(turnover_rate)", "(-1)*qvix_50*rank(turnover_rate)"),
        # hv_iv_spread × stock characteristics
        ("hv_iv", "rank(amount)", "hv_iv_spread*rank(amount)"),
        ("hv_iv", "rank(market_cap)", "hv_iv_spread*rank(market_cap)"),
        ("hv_iv", "rank(-ts_std(returns,20))", "hv_iv_spread*rank(-ts_std(returns,20))"),
        ("hv_iv", "rank(ts_mean(returns,20))", "hv_iv_spread*rank(ts_mean(returns,20))"),
        # if_basis × more stock characteristics
        ("if_basis", "rank(turnover_rate)", "if_basis*rank(turnover_rate)"),
        ("if_basis", "rank(market_cap)", "if_basis*rank(market_cap)"),
        # PCR × more stock characteristics
        ("pcr50", "rank(amount)", "pcr_50etf*rank(amount)"),
        ("pcr50", "rank(market_cap)", "pcr_50etf*rank(market_cap)"),
        ("pcr50", "rank(-ts_std(returns,20))", "pcr_50etf*rank(-ts_std(returns,20))"),
        ("pcr50", "rank(turnover_rate)", "pcr_50etf*rank(turnover_rate)"),
        # rv_300_20d (realized vol) × stock characteristics
        ("rv300", "rank(amount)", "rv_300_20d*rank(amount)"),
        ("rv300", "rank(market_cap)", "rv_300_20d*rank(market_cap)"),
        ("rv300", "rank(-ts_std(returns,20))", "rv_300_20d*rank(-ts_std(returns,20))"),
    ]
    for ca_var, stock_var, expr in raw_stock_factors:
        exprs.append(("CA_NEW_RAW", f"{ca_var}_x_{stock_var}", expr))

    # ──────────────────────────────────────────────
    # 2. Independent cross-asset variables as standalone (non-z-scored)
    # ──────────────────────────────────────────────
    standalone = [
        ("CA_RAW", "raw_if_basis_neg", "(-1)*if_basis"),
        ("CA_RAW", "raw_ih_basis_neg", "(-1)*ih_basis"),
        ("CA_RAW", "raw_qvix_300_neg", "(-1)*qvix_300"),
        ("CA_RAW", "raw_qvix_50_neg", "(-1)*qvix_50"),
        ("CA_RAW", "raw_hv_iv_spread", "hv_iv_spread"),
        ("CA_RAW", "raw_pcr_50etf", "pcr_50etf"),
        ("CA_RAW", "raw_rv_300_20d", "(-1)*rv_300_20d"),
    ]
    for cat, name, expr in standalone:
        exprs.append((cat, name, expr))

    # ──────────────────────────────────────────────
    # 3. CA_NEW_SPREAD: Cross-asset divergences
    # ──────────────────────────────────────────────
    spreads = [
        # Basis spreads
        ("CA_NEW_SPREAD", "if_minus_ih_abs", "(-1)*abs(if_basis-ih_basis)*rank(amount)"),
        ("CA_NEW_SPREAD", "if_minus_ic_abs", "(-1)*abs(if_basis-if_basis_csi500)*rank(amount)"),
        ("CA_NEW_SPREAD", "ic_minus_ih", "(-1)*(if_basis_csi500-ih_basis)*rank(amount)"),
        ("CA_NEW_SPREAD", "ic_minus_ih_abs", "(-1)*abs(if_basis_csi500-ih_basis)*rank(amount)"),
        # PCR spreads
        ("CA_NEW_SPREAD", "pcr50_minus_300", "(pcr_50etf-pcr_300etf)*rank(amount)"),
        ("CA_NEW_SPREAD", "pcr50_minus_500", "(pcr_50etf-pcr_500etf)*rank(amount)"),
        # QVIX spreads
        ("CA_NEW_SPREAD", "qvix300_minus_50", "(-1)*(qvix_300-qvix_50)*rank(amount)"),
        # More combos
        ("CA_NEW_SPREAD", "pcr300_minus_500", "(pcr_300etf-pcr_500etf)*rank(amount)"),
        ("CA_NEW_SPREAD", "if_minus_ic_stdvol", "(-1)*(if_basis-if_basis_csi500)*rank(-ts_std(returns,20))"),
        ("CA_NEW_SPREAD", "ic_minus_ih_stdvol", "(-1)*(if_basis_csi500-ih_basis)*rank(-ts_std(returns,20))"),
        # Average basis (composite sentiment)
        ("CA_NEW_SPREAD", "avg_basis_neg_amount", "(-1)*ts_mean(if_basis, if_basis_csi500)*rank(amount)"),
        ("CA_NEW_SPREAD", "avg_basis_neg_stdvol", "(-1)*ts_mean(if_basis, if_basis_csi500)*rank(-ts_std(returns,20))"),
        # Sign of basis divergence
        ("CA_NEW_SPREAD", "divergence_basis_dir_amount", "sign(if_basis-if_basis_csi500)*rank(amount)"),
        ("CA_NEW_SPREAD", "divergence_pcr_dir_amount", "sign(pcr_50etf-pcr_300etf)*rank(amount)"),
    ]
    for cat, name, expr in spreads:
        exprs.append((cat, name, expr))

    # ──────────────────────────────────────────────
    # 4. CA_NEW_COND: Conditional / gated cross-asset
    # ──────────────────────────────────────────────
    cond = [
        # Basis positive vs negative × stock char
        ("CA_NEW_COND", "basis_pos_ret", "where(if_basis>0, rank(ts_mean(returns,20)), rank(-ts_mean(returns,20)))"),
        ("CA_NEW_COND", "basis_pos_amount", "where(if_basis>0, rank(amount), rank(-amount))"),
        ("CA_NEW_COND", "basis_pos_stdvol", "where(if_basis>0, rank(-ts_std(returns,20)), rank(ts_std(returns,20)))"),
        # QVIX high/low regime
        ("CA_NEW_COND", "qvix_high_lowvol", "where(qvix_300>ts_mean(qvix_300,20), rank(-ts_std(returns,20)), rank(ts_mean(returns,20)))"),
        ("CA_NEW_COND", "qvix_high_amount", "where(qvix_300>ts_mean(qvix_300,20), rank(amount), -rank(amount))"),
        # PCR high/low = put/call skew
        ("CA_NEW_COND", "pcr_high_lowvol", "where(pcr_50etf>ts_mean(pcr_50etf,20), rank(-ts_std(returns,20)), rank(ts_mean(returns,20)))"),
        # hv_iv spread positive/negative
        ("CA_NEW_COND", "hviv_pos_amount", "where(hv_iv_spread>0, rank(amount), rank(-amount))"),
        ("CA_NEW_COND", "hviv_pos_stdvol", "where(hv_iv_spread>0, rank(-ts_std(returns,20)), rank(ts_std(returns,20)))"),
        # Joint condition: basis AND qvix
        ("CA_NEW_COND", "basis_neg_qvix_high_amount", "where(if_basis<0 and qvix_300>ts_mean(qvix_300,20), rank(-amount), rank(amount))"),
        ("CA_NEW_COND", "basis_neg_qvix_high_lowvol", "where(if_basis<0 and qvix_300>ts_mean(qvix_300,20), rank(-ts_std(returns,20)), rank(ts_std(returns,20)))"),
        # Basis extreme negative
        ("CA_NEW_COND", "basis_extreme_neg_amount", "where(if_basis < ts_mean(if_basis,20)-1.5*ts_std(if_basis,20), rank(amount), rank(-amount))"),
        ("CA_NEW_COND", "basis_extreme_neg_stdvol", "where(if_basis < ts_mean(if_basis,20)-1.5*ts_std(if_basis,20), rank(-ts_std(returns,20)), rank(ts_std(returns,20)))"),
        # Multiple conditions: PCR and basis agreeing
        ("CA_NEW_COND", "basis_neg_pcr_high_stdvol", "where(if_basis<0 and pcr_50etf>ts_mean(pcr_50etf,20), rank(-ts_std(returns,20)), rank(ts_std(returns,20)))"),
    ]
    for cat, name, expr in cond:
        exprs.append((cat, name, expr))

    # ──────────────────────────────────────────────
    # 5. CA_NEW_ACCEL: Cross-asset acceleration/momentum
    # ──────────────────────────────────────────────
    accel = [
        # Delta of cross-asset × stock characteristic
        ("CA_NEW_ACCEL", "d_basis_5_amount", "ts_delta(if_basis,5)*rank(amount)"),
        ("CA_NEW_ACCEL", "d_basis_5_stdvol", "(-1)*ts_delta(if_basis,5)*rank(-ts_std(returns,20))"),
        ("CA_NEW_ACCEL", "d_basis_20_amount", "ts_delta(if_basis,20)*rank(amount)"),
        ("CA_NEW_ACCEL", "d_qvix_5_stdvol", "(-1)*ts_delta(qvix_300,5)*rank(-ts_std(returns,20))"),
        ("CA_NEW_ACCEL", "d_qvix_5_amount", "ts_delta(qvix_300,5)*rank(amount)"),
        ("CA_NEW_ACCEL", "d_qvix_1_amount", "ts_delta(qvix_300,1)*rank(amount)"),
        ("CA_NEW_ACCEL", "d_hviv_5_amount", "ts_delta(hv_iv_spread,5)*rank(amount)"),
        ("CA_NEW_ACCEL", "d_hviv_5_stdvol", "ts_delta(hv_iv_spread,5)*rank(-ts_std(returns,20))"),
        ("CA_NEW_ACCEL", "d_pcr50_5_amount", "(-1)*ts_delta(pcr_50etf,5)*rank(amount)"),
        ("CA_NEW_ACCEL", "d_pcr50_5_stdvol", "(-1)*ts_delta(pcr_50etf,5)*rank(-ts_std(returns,20))"),
        # Cross-asset velocity squared / acceleration
        ("CA_NEW_ACCEL", "dd_qvix_5_10_amount", "ts_delta(ts_delta(qvix_300,5),10)*rank(amount)"),
        ("CA_NEW_ACCEL", "dd_basis_5_10_stdvol", "ts_delta(ts_delta(if_basis,5),10)*rank(-ts_std(returns,20))"),
        # Rate of change
        ("CA_NEW_ACCEL", "roc_basis_20_amount", "(if_basis/ts_mean(abs(if_basis),20)-1)*rank(amount)"),
        ("CA_NEW_ACCEL", "roc_qvix_20_stdvol", "(-1)*(qvix_300/ts_mean(qvix_300,20)-1)*rank(-ts_std(returns,20))"),
        # Basis momentum interaction with stock momentum
        ("CA_NEW_ACCEL", "d_basis_x_ret_20", "sign(ts_delta(if_basis,5))*rank(ts_mean(returns,20))"),
        ("CA_NEW_ACCEL", "d_qvix_x_ret_20", "(-1)*sign(ts_delta(qvix_300,5))*rank(ts_mean(returns,20))"),
        # Joint delta
        ("CA_NEW_ACCEL", "d_basis_d_qvix_amount", "ts_delta(if_basis,5)*ts_delta(qvix_300,5)*rank(amount)"),
    ]
    for cat, name, expr in accel:
        exprs.append((cat, name, expr))

    # ──────────────────────────────────────────────
    # 6. CA_NEW_SENS: Cross-asset sensitivity enhancements
    # ──────────────────────────────────────────────
    sens = [
        # Z-scored corr/cov
        ("CA_NEW_SENS", "z_basis_corr_40", "ts_zscore(ts_corr(returns,if_basis,40), 30)"),
        ("CA_NEW_SENS", "z_basis_cov_40", "ts_zscore(ts_cov(returns,if_basis,40), 30)"),
        ("CA_NEW_SENS", "z_qvix_corr_20", "ts_zscore(ts_corr(returns,qvix_300,20), 30)"),
        ("CA_NEW_SENS", "z_hviv_corr_20", "ts_zscore(ts_corr(returns,hv_iv_spread,20), 30)"),
        ("CA_NEW_SENS", "z_pcr_corr_20", "ts_zscore(ts_corr(returns,pcr_50etf,20), 30)"),
        # Corr vs cov interaction
        ("CA_NEW_SENS", "basis_corr_minus_cov", "ts_corr(returns,if_basis,40)-ts_cov(returns,if_basis,40)"),
        # Multi-window sensitivity
        ("CA_NEW_SENS", "multi_basis_20_40_60", "ts_mean(ts_corr(returns,if_basis,20),ts_corr(returns,if_basis,40),ts_corr(returns,if_basis,60))"),
        ("CA_NEW_SENS", "multi_qvix_10_20_40", "ts_mean(ts_corr(returns,qvix_300,10),ts_corr(returns,qvix_300,20),ts_corr(returns,qvix_300,40))"),
        # Rank-based sensitivity (non-parametric)
        ("CA_NEW_SENS", "rank_basis_corr_40", "rank(ts_corr(rank(returns),rank(if_basis),40))"),
        ("CA_NEW_SENS", "rank_qvix_corr_20", "rank(ts_corr(rank(returns),rank(qvix_300),20))"),
        # Sensitivity conditioned on vol
        ("CA_NEW_SENS", "basis_corr_x_stdvol", "ts_corr(returns,if_basis,40)*rank(-ts_std(returns,20))"),
        ("CA_NEW_SENS", "qvix_corr_x_stdvol", "ts_corr(returns,qvix_300,20)*rank(-ts_std(returns,20))"),
    ]
    for cat, name, expr in sens:
        exprs.append((cat, name, expr))

    # ──────────────────────────────────────────────
    # 7. CA_NEW_REGIME: Multi-variable regime
    # ──────────────────────────────────────────────
    regime = [
        # Joint regime classification
        ("CA_NEW_REGIME", "bear_panic_amount", "where(if_basis<0 and qvix_300>1.5*ts_mean(qvix_300,20), rank(-amount), rank(amount))"),
        ("CA_NEW_REGIME", "bull_euphoria_amount", "where(if_basis>0 and qvix_300<0.8*ts_mean(qvix_300,20), rank(amount), rank(-amount))"),
        ("CA_NEW_REGIME", "basis_down_vol_up_stdvol", "where(ts_delta(if_basis,5) and ts_delta(qvix_300,5)>0, rank(-ts_std(returns,20)), rank(ts_std(returns,20)))"),
        # Regime with 3 states
        ("CA_NEW_REGIME", "three_regime_amount",
         "where(if_basis>0.5*ts_std(if_basis,20), rank(amount), "
         "where(if_basis<-0.5*ts_std(if_basis,20), rank(-amount), 0))"),
        # Regime using cross-asset as stock selector
        ("CA_NEW_REGIME", "regime_rotation", "where(if_basis - ih_basis > 0, rank(market_cap), rank(-market_cap))"),
        # Basis regime with size rotation
        ("CA_NEW_REGIME", "basis_size_rotation", "where(if_basis_csi500 - if_basis > 0, rank(-market_cap), rank(market_cap))"),
        # Confirmation: both basis and PCR bearish
        ("CA_NEW_REGIME", "dual_bear_amount", "where(if_basis<0 and pcr_50etf>1.1*ts_mean(pcr_50etf,20), rank(-amount), rank(amount))"),
        ("CA_NEW_REGIME", "dual_bear_stdvol", "where(if_basis<0 and pcr_50etf>1.1*ts_mean(pcr_50etf,20), rank(-ts_std(returns,20)), rank(ts_std(returns,20)))"),
    ]
    for cat, name, expr in regime:
        exprs.append((cat, name, expr))

    # ──────────────────────────────────────────────
    # 8. CA_NEW_VOLRP: Volatility Risk Premium
    # ──────────────────────────────────────────────
    volrp = [
        # hv_iv interactions
        ("CA_NEW_VOLRP", "hv_iv_z_amount", "ts_zscore(hv_iv_spread,20)*rank(amount)"),
        ("CA_NEW_VOLRP", "hv_iv_z_stdvol", "ts_zscore(hv_iv_spread,20)*rank(-ts_std(returns,20))"),
        ("CA_NEW_VOLRP", "hv_iv_z_ret_20", "ts_zscore(hv_iv_spread,20)*rank(ts_mean(returns,20))"),
        # QVIX vol of vol
        ("CA_NEW_VOLRP", "qvix_vol_stdvol", "(-1)*ts_std(qvix_300,20)*rank(-ts_std(returns,20))"),
        ("CA_NEW_VOLRP", "qvix_vol_amount", "(-1)*ts_std(qvix_300,20)*rank(amount)"),
        # QVIX z-score × stock factors
        ("CA_NEW_VOLRP", "z_qvix_20_amount", "(-1)*ts_zscore(qvix_300,20)*rank(amount)"),
        ("CA_NEW_VOLRP", "z_qvix_20_stdvol", "(-1)*ts_zscore(qvix_300,20)*rank(-ts_std(returns,20))"),
        ("CA_NEW_VOLRP", "z_qvix_60_amount", "(-1)*ts_zscore(qvix_300,60)*rank(amount)"),
        ("CA_NEW_VOLRP", "z_qvix_60_stdvol", "(-1)*ts_zscore(qvix_300,60)*rank(-ts_std(returns,20))"),
        # QVIX / RV ratio (vol risk premium proxy)
        ("CA_NEW_VOLRP", "qvix_rv_ratio", "(-1)*max(qvix_300-rv_300_20d,0)*rank(amount)"),
        ("CA_NEW_VOLRP", "qvix_rv_ratio_stdvol", "(-1)*max(qvix_300-rv_300_20d,0)*rank(-ts_std(returns,20))"),
        # QVIX acceleration
        ("CA_NEW_VOLRP", "accel_qvix_5_amount", "(-1)*ts_delta(ts_delta(qvix_300,5),5)*rank(amount)"),
    ]
    for cat, name, expr in volrp:
        exprs.append((cat, name, expr))

    # ──────────────────────────────────────────────
    # 9. CA_NEW_MULTI: Composite multi-cross-asset
    # ──────────────────────────────────────────────
    multi = [
        # Simple sum/average of cross-asset signals
        ("CA_NEW_MULTI", "sum_basis_pcr_stdvol", "((-1)*if_basis + (-1)*ts_zscore(pcr_50etf,20))*rank(-ts_std(returns,20))"),
        ("CA_NEW_MULTI", "sum_basis_qvix_stdvol", "((-1)*if_basis + (-1)*ts_zscore(qvix_300,20))*rank(-ts_std(returns,20))"),
        ("CA_NEW_MULTI", "sum_all_stdvol", "((-1)*if_basis + (-1)*if_basis_csi500 + (-1)*qvix_300 + (-1)*ts_zscore(pcr_50etf,20))*rank(-ts_std(returns,20))/4"),
        # Cross-asset agreement (all signals same direction)
        ("CA_NEW_MULTI", "agree_basis_qvix_amount", "where(sign(if_basis)==sign(1-ts_zscore(qvix_300,20)), rank(amount), 0)"),
        # Best single cross-asset factor weighted by cross-asset confidence
        ("CA_NEW_MULTI", "basis_hviv_conf_stdvol", "(-1)*if_basis*(1+abs(hv_iv_spread)/ts_mean(abs(hv_iv_spread),20))*rank(-ts_std(returns,20))"),
        # Cross-asset factor with momentum confirmation
        ("CA_NEW_MULTI", "basis_trend_stdvol", "(-1)*ts_mean(if_basis,5)*rank(-ts_std(returns,20))"),
        ("CA_NEW_MULTI", "basis_trend_20_amount", "(-1)*ts_mean(if_basis,20)*rank(amount)"),
        # Mean reversion in cross-asset space
        ("CA_NEW_MULTI", "basis_deviation_20_amount", "(ts_mean(if_basis,5)-ts_mean(if_basis,20))*rank(amount)"),
    ]
    for cat, name, expr in multi:
        exprs.append((cat, name, expr))

    # ──────────────────────────────────────────────
    # 10. CA_NEW_TAIL: Tail risk / extreme cross-asset
    # ──────────────────────────────────────────────
    tail = [
        # Extreme QVIX
        ("CA_NEW_TAIL", "qvix_extreme_high", "where(qvix_300 > ts_mean(qvix_300,60)+2*ts_std(qvix_300,60), rank(-ts_std(returns,20)), 0)"),
        # Extreme basis
        ("CA_NEW_TAIL", "basis_extreme_neg", "where(if_basis < ts_mean(if_basis,60)-2*ts_std(if_basis,60), rank(amount), 0)"),
        ("CA_NEW_TAIL", "basis_extreme_pos", "where(if_basis > ts_mean(if_basis,60)+2*ts_std(if_basis,60), rank(-amount), 0)"),
        # Large change in any cross-asset variable
        ("CA_NEW_TAIL", "large_basis_jump", "where(abs(ts_delta(if_basis,1)) > ts_std(if_basis,20), sign(ts_delta(if_basis,1))*rank(-ts_std(returns,20)), 0)"),
        ("CA_NEW_TAIL", "large_qvix_jump", "where(abs(ts_delta(qvix_300,1)) > ts_std(qvix_300,20), sign(ts_delta(qvix_300,1))*rank(amount), 0)"),
        # Cross-asset volatility regime change
        ("CA_NEW_TAIL", "vol_regime_change", "where(ts_delta(qvix_300,5)>2*ts_std(ts_delta(qvix_300,5),20), rank(-ts_std(returns,20)), rank(ts_mean(returns,20)))"),
        # PCR extreme
        ("CA_NEW_TAIL", "pcr_extreme_amount", "where(pcr_50etf > ts_mean(pcr_50etf,20)+2*ts_std(pcr_50etf,20), rank(-amount), rank(amount))"),
        # Basis floor / ceiling
        ("CA_NEW_TAIL", "basis_floor_amount", "max(if_basis, ts_mean(if_basis,20)-1.5*ts_std(if_basis,20))*rank(amount)"),
    ]
    for cat, name, expr in tail:
        exprs.append((cat, name, expr))

    # ──────────────────────────────────────────────
    # 11. CA_NEW_HIDDEN: Cross-asset modulated factors
    #   Using cross-asset to modulate traditional factor weights
    # ──────────────────────────────────────────────
    hidden = [
        # Cross-asset weighted value factor
        ("CA_NEW_HIDDEN", "ca_weighted_pe", "rank(-pe)*(1+abs(ts_zscore(if_basis,20)))"),
        ("CA_NEW_HIDDEN", "ca_weighted_momentum", "rank(ts_mean(returns,20))*abs(ts_zscore(qvix_300,20))"),
        ("CA_NEW_HIDDEN", "ca_weighted_stdvol", "rank(-ts_std(returns,20))*abs(ts_zscore(if_basis,20))"),
        # Cross-asset modulated low-vol
        ("CA_NEW_HIDDEN", "ca_mod_lowvol", "rank(-ts_std(returns,10))*max(ts_zscore(qvix_300,20),0)+rank(ts_mean(returns,10))*min(ts_zscore(qvix_300,20),0)"),
        # Cross-asset modulated amount
        ("CA_NEW_HIDDEN", "ca_mod_amount", "rank(amount)*(-ts_zscore(qvix_300,20))"),
        # Trend following with cross-asset acceleration
        ("CA_NEW_HIDDEN", "ca_trend_accel", "rank(ts_mean(returns,20))*sign(ts_delta(if_basis,5))"),
        # Cross-asset x reversal
        ("CA_NEW_HIDDEN", "ca_reversal", "rank(-1*ts_delta(close,5))*sign(ts_delta(if_basis,5))"),
    ]
    for cat, name, expr in hidden:
        exprs.append((cat, name, expr))

    return exprs


# ═══ 4. OUTPUT ═══

def print_results(
    results: list[dict],
    pool: str,
    top_n: int = 20,
    top_overall: int = 30,
):
    if not results:
        print("  No results.")
        return
    df_r = pd.DataFrame(results)

    # Overall ranking
    print(f"\n{'='*80}")
    print(f"  OVERALL RANKING (mean |IC|) — {pool}")
    print(f"{'='*80}")
    agg = df_r.groupby("expression")["mean_ic_abs"].mean().sort_values(ascending=False).head(top_overall)
    print("  {:70s} {:>7s} {:>8s}".format("Expression", "Avg|IC|", "Horizons"))
    print(f"  {'-'*70} {'-'*7} {'-'*8}")
    for expr in agg.index:
        sub = df_r[df_r["expression"] == expr]
        horizons = ",".join(str(h) for h in sorted(sub["horizon"].values))
        ics = ",".join(f"{r['mean_ic']:+.4f}" for _, r in sub.iterrows())
        print(f"  {expr[:68]:70s} {agg[expr]:.4f}   [{horizons}] {ics}")

    # Best per category
    print(f"\n{'='*80}")
    print(f"  BEST PER CATEGORY")
    print(f"{'='*80}")
    for cat in sorted(df_r["category"].unique()):
        cdf = df_r[df_r["category"] == cat]
        best = cdf.loc[cdf["mean_ic_abs"].idxmax()]
        print(f"  {cat:20s}: IC={best['mean_ic']:+7.4f} IR={best['ic_ir']:5.2f} h={best['horizon']}d | {best['expression'][:60]}")

    # Top by IC_IR (risk-adjusted)
    print(f"\n{'='*80}")
    print(f"  TOP BY IC_IR (risk-adjusted)")
    print(f"{'='*80}")
    top_ir = df_r.sort_values("ic_ir", ascending=False).head(20)
    print(f"  {'Expression':65s} {'IC_IR':>6s} {'IC':>8s} {'Hor':>4s}")
    for _, r in top_ir.iterrows():
        print(f"  {r['expression'][:62]:65s} {r['ic_ir']:6.2f} {r['mean_ic']:+8.4f} {r['horizon']:3d}d")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi500")
    parser.add_argument("--start-date", default="2015-01-01")
    parser.add_argument("--end-date", default="2025-12-31")
    parser.add_argument("--horizons", nargs="+", type=int, default=[5, 10, 20])
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument("--top-overall", type=int, default=50)
    parser.add_argument("--output", default="output/mine_v3_results.csv")
    parser.add_argument("--category", default=None, help="Filter: only run specific category")
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("Cross-Asset Factor Mining v3")
    logger.info("  Pool:      %s", args.pool)
    logger.info("  Date:      %s ~ %s", args.start_date, args.end_date)
    logger.info("  Horizons:  %s", args.horizons)

    df = load_data(args.pool, args.start_date, args.end_date)
    if len(df) < 100:
        logger.error("Insufficient data loaded")
        return
    df = add_forward_returns(df, args.horizons)

    all_exprs = build_expressions()
    if args.category:
        all_exprs = [e for e in all_exprs if e[0] == args.category]
        logger.info("Filtered to category: %s (%d expressions)", args.category, len(all_exprs))

    logger.info("Testing %d expressions...", len(all_exprs))

    all_results = []
    total = len(all_exprs)
    for idx, (cat, name, expr) in enumerate(all_exprs):
        t0 = time.time()
        results = eval_expression_all_horizons(expr, df, args.horizons)
        dt = time.time() - t0
        for r in results:
            r["category"] = cat
            r["name"] = name
            all_results.append(r)
        if results:
            best_ic = max(results, key=lambda x: abs(x["mean_ic"]))
            logger.info(
                "  [%d/%d] %s: %d horizons OK, best IC=%+.4f IR=%.2f (%.1fs)",
                idx + 1, total, name, len(results),
                best_ic["mean_ic"], best_ic["ic_ir"], dt,
            )
        elif (idx + 1) % 20 == 0:
            logger.info("  [%d/%d] %s: no valid results", idx + 1, total, name)

    print_results(all_results, args.pool, args.top_n, args.top_overall)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(all_results).to_csv(out_path, index=False)
        logger.info("Saved %d results to %s", len(all_results), out_path)

    n_success = len(set(r["expression"] for r in all_results))
    print(f"\n{'='*80}")
    print(f"  SUMMARY")
    print(f"{'='*80}")
    print(f"  Expressions tested:  {total}")
    print(f"  Successful:          {n_success} ({round(n_success / total * 100) if total else 0}%)")
    print(f"  Total results:       {len(all_results)} (expr × horizon)")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
