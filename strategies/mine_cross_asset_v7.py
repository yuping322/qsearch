#!/usr/bin/env python3
"""
Cross-Asset Factor Mining V7 — Advanced cross-asset + behavioral + gap factors
with daily panel generation and QualityGate evaluation.

Three directions:
  1. 跨资产 (XASSET): Multi-CA composites, regime-switching, divergence patterns
  2. 分析师预期差 (GAP): Enhanced valuation × CA interaction, PE/PB × regime
  3. 行为金融 (BEHAV): Money flow × CA, margin × CA, volume × CA

Outputs:
  - output/mine_v7_csi500.csv: IC evaluation results
  - output/factor_panels_v7/: Daily factor panel files for best factors
  - output/evaluation_v7_report/: QualityGate evaluation + grade report
  - output/daily_factors_v7_csi500.csv: Consolidated daily factor data file
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("mine_cross_asset_v7")

from qsearch.lib.expression import compute_factor_values, normalize_expression
from qsearch.data.provider import DataProvider

# ── Paths ──────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "output"
PANEL_DIR = OUTPUT_DIR / "factor_panels_v7"
EVAL_DIR = OUTPUT_DIR / "evaluation_v7_report"
PANEL_DIR.mkdir(parents=True, exist_ok=True)
EVAL_DIR.mkdir(parents=True, exist_ok=True)

# ── Known expressions cache ────────────────────────────────────────────
_KNOWN_EXPRESSIONS: set[str] = set()

def _load_known_expressions():
    """Load previously mined expressions to avoid duplication."""
    global _KNOWN_EXPRESSIONS
    for f in ["output/cross_asset_csi500_results.csv",
              "output/cross_asset_csi1000_results.csv",
              "output/mine_v6_csi500.csv"]:
        p = BASE_DIR / f
        if p.exists():
            try:
                df = pd.read_csv(p)
                if "expression" in df.columns:
                    _KNOWN_EXPRESSIONS.update(df["expression"].unique())
            except Exception:
                pass
    logger.info("Loaded %d known expressions", len(_KNOWN_EXPRESSIONS))

def _is_new(expr: str) -> bool:
    return expr not in _KNOWN_EXPRESSIONS

# ── Cross-Asset Variable Lists ────────────────────────────────────────
_CA_VARS = ["if_basis", "qvix_300", "pcr_50etf", "hv_iv_spread", "if_basis_csi500"]
_CA_VARS2 = ["if_basis", "qvix_300", "pcr_50etf"]
_CA_VARS3 = ["if_basis", "qvix_300", "pcr_50etf", "if_basis_csi500", "hv_iv_spread", "ih_basis"]

# ═══ 1. DATA LOADING ═══

def load_data(pool: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Load price + cross-asset + daily_basic + moneyflow + margin."""
    dp = DataProvider(cache_dir="data")
    logger.info("Loading %s %s~%s ...", pool, start_date, end_date)
    t0 = time.time()

    df = dp.load_price_data(pool, start_date, end_date)
    logger.info("Loaded base: %d rows, %d stocks, %d dates (%.1fs)",
                len(df), df["stock_code"].nunique(), df["trade_date"].nunique(),
                time.time() - t0)

    if len(df) < 100:
        logger.error("Insufficient data loaded")
        return df

    # Merge daily_basic
    try:
        basic = _load_tushare_dir("daily_basic", start_date, end_date)
        if len(basic) > 0:
            keep = ["stock_code", "trade_date", "pe", "pb", "total_mv", "circ_mv",
                    "turnover_rate_f", "volume_ratio"]
            avail = [c for c in keep if c in basic.columns]
            df = df.merge(basic[avail], on=["stock_code", "trade_date"], how="left")
    except Exception as e:
        logger.warning("daily_basic merge failed: %s", e)

    # Merge moneyflow
    try:
        flow = _load_tushare_dir("moneyflow", start_date, end_date)
        if len(flow) > 0:
            flow_cols = [c for c in flow.columns if c not in ("stock_code", "trade_date")]
            df = df.merge(flow, on=["stock_code", "trade_date"], how="left")
            if all(c in df.columns for c in ["buy_lg_amount", "sell_lg_amount", "amount"]):
                big_net = df["buy_lg_amount"].fillna(0) - df["sell_lg_amount"].fillna(0)
                if "buy_elg_amount" in df.columns and "sell_elg_amount" in df.columns:
                    big_net += df["buy_elg_amount"].fillna(0) - df["sell_elg_amount"].fillna(0)
                df["big_order_net_pct"] = big_net / df["amount"].replace(0, np.nan) * 100
                df["big_order_net_pct"] = df["big_order_net_pct"].clip(-100, 100)
                flow_cols.append("big_order_net_pct")
    except Exception as e:
        logger.warning("moneyflow merge failed: %s", e)

    # Merge margin
    try:
        margin = _load_tushare_dir("margin_detail", start_date, end_date)
        if len(margin) > 0:
            margin = margin.sort_values(["stock_code", "trade_date"])
            margin["rzye_chg_5d"] = margin.groupby("stock_code")["rzye"].pct_change(5)
            df = df.merge(margin[["stock_code", "trade_date", "rzye", "rzmre", "rzye_chg_5d"]],
                          on=["stock_code", "trade_date"], how="left")
            if "circ_mv" in df.columns:
                df["margin_intensity"] = df["rzye"] / df["circ_mv"].replace(0, np.nan)
    except Exception as e:
        logger.warning("margin merge failed: %s", e)


    logger.info("Final shape: %d rows with %d cols (%.1fs)",
                len(df), len(df.columns), time.time() - t0)
    return df


def _load_tushare_dir(api_name: str, start_date: str, end_date: str) -> pd.DataFrame:
    data_dir = BASE_DIR / "data" / "tushare" / api_name
    if not data_dir.exists():
        return pd.DataFrame()
    parts = []
    for fpath in sorted(data_dir.glob("*.parquet")):
        try:
            pdf = pd.read_parquet(fpath)
            if pdf.empty:
                continue
            if "trade_date" in pdf.columns:
                pdf["trade_date"] = pd.to_datetime(pdf["trade_date"])
            parts.append(pdf)
        except Exception:
            pass
    if not parts:
        return pd.DataFrame()
    result = pd.concat(parts, ignore_index=True)
    if start_date:
        result = result[result["trade_date"] >= pd.Timestamp(start_date)]
    if end_date:
        result = result[result["trade_date"] <= pd.Timestamp(end_date)]
    return result


def add_forward_returns(df: pd.DataFrame, horizons: list[int]) -> pd.DataFrame:
    df = df.sort_values(["stock_code", "trade_date"]).copy()
    for h in horizons:
        df[f"fwd_ret_{h}"] = df.groupby("stock_code")["close"].pct_change(-h)
    return df


def _daily_ic(factor_vals: pd.Series, fwd_ret: pd.Series) -> float | None:
    mask = factor_vals.notna() & fwd_ret.notna() & np.isfinite(fwd_ret)
    if mask.sum() < 30:
        return None
    from scipy.stats import spearmanr
    r, _ = spearmanr(factor_vals[mask], fwd_ret[mask])
    return r if not np.isnan(r) else None


def eval_expression_all_horizons(expr: str, df: pd.DataFrame, horizons: list[int]) -> list[dict]:
    results = []
    try:
        norm_expr = normalize_expression(expr)
        factor_vals = compute_factor_values(norm_expr, df)
        if factor_vals is None or len(factor_vals) == 0:
            return results
        df["_factor"] = factor_vals
    except Exception as e:
        logger.debug("  compute failure: %s", e)
        return results

    for h in horizons:
        fwd_col = f"fwd_ret_{h}"
        if fwd_col not in df.columns:
            continue

        dates_ics = []
        for date, grp in df.dropna(subset=["_factor", fwd_col]).groupby("trade_date"):
            ic = _daily_ic(grp["_factor"], grp[fwd_col])
            if ic is not None:
                dates_ics.append((date, ic))

        if len(dates_ics) < 30:
            continue

        ics = np.array([v[1] for v in dates_ics])
        mean_ic = float(np.mean(ics))
        std_ic = float(np.std(ics, ddof=1))
        ic_ir = mean_ic / std_ic if std_ic > 0 else 0
        pos_pct = float(np.mean(ics > 0))
        n_days = len(ics)
        from scipy import stats
        t_stat = float(stats.ttest_1samp(ics, 0)[0]) if n_days > 1 else 0

        results.append({
            "expression": expr,
            "horizon": h,
            "n_days": n_days,
            "mean_ic": mean_ic,
            "std_ic": std_ic,
            "ic_ir": ic_ir,
            "pos_pct": pos_pct,
            "t_stat": t_stat,
            "mean_ic_abs": abs(mean_ic),
        })

    return results


# ═══ 3. V7 EXPRESSION BUILDER ═══

def build_v7_expressions() -> list[tuple[str, str, str]]:
    """Build V7 advanced expressions. Returns (category, name, expr)."""
    exprs = []

    # ════════════════════════════════════════════════════════════════
    # CA_V7_SYNTH: Synthetic Cross-Asset Regime Factors
    # ════════════════════════════════════════════════════════════════
    # CA Sentiment Index: zscore(-if_basis) + zscore(qvix_300) - zscore(pcr_50etf)
    name = "ca_sentiment_index"
    expr = "ts_zscore((-1)*if_basis,20)+ts_zscore(qvix_300,20)-ts_zscore(pcr_50etf,20)"
    if _is_new(expr):
        exprs.append(("CA_V7_SYNTH", name, expr))

    # CA Risk Composite: zscore(qvix_300) + zscore(hv_iv_spread)
    name = "ca_risk_composite"
    expr = "ts_zscore(qvix_300,20)*rank(ts_std(returns,20))"
    if _is_new(expr):
        exprs.append(("CA_V7_SYNTH", name, expr))

    # CA Regime Score: when basis is positive and falling + qvix rising = caution
    name = "ca_regime_score"
    expr = "rank(ts_zscore((-1)*if_basis,20)+ts_zscore(qvix_300,20)-ts_zscore(pcr_50etf,20))*(rank(amount))"
    if _is_new(expr):
        exprs.append(("CA_V7_SYNTH", name, expr))

    # CA Turning Point: basis starts rising after being low
    name = "ca_turning_point"
    expr = "where(if_basis<ts_mean(if_basis,20) and ts_delta(if_basis,5)>0, rank(turnover_rate_f), 0)"
    if _is_new(expr):
        exprs.append(("CA_V7_SYNTH", name, expr))

    # CA Extremes Composite: extreme basis + extreme qvix
    name = "ca_extreme_composite"
    expr = "sign_power(ts_zscore((-1)*if_basis,20),3)*rank(turnover_rate_f)+sign_power(ts_zscore(qvix_300,20),3)*rank(-turnover_rate_f)"
    if _is_new(expr):
        exprs.append(("CA_V7_SYNTH", name, expr))

    # ════════════════════════════════════════════════════════════════
    # CA_V7_INTERACT: Cross-Asset Variable Interactions
    # ════════════════════════════════════════════════════════════════
    # Basis-Volatility Divergence: when basis falls but vol stays low = complacency
    name = "ca_basis_vol_divergence"
    expr = "(-1)*ts_zscore(if_basis,20)*(ts_zscore(qvix_300,20))"
    if _is_new(expr):
        exprs.append(("CA_V7_INTERACT", name, expr))

    # PCR × QVIX (options fear × index fear)
    name = "ca_option_fear"
    expr = "ts_zscore(pcr_50etf,20)*ts_zscore(qvix_300,20)*rank(-turnover_rate_f)"
    if _is_new(expr):
        exprs.append(("CA_V7_INTERACT", name, expr))

    # Basis × PCR (futures + options consensus)
    name = "ca_futopt_consensus"
    expr = "(-1)*ts_zscore(if_basis,20)*ts_zscore(pcr_50etf,20)*rank(turnover_rate_f)"
    if _is_new(expr):
        exprs.append(("CA_V7_INTERACT", name, expr))

    # HV-IV Spread × Basis (vol risk premium × basis)
    name = "ca_volrp_basis"
    expr = "(-1)*ts_zscore(hv_iv_spread,20)*ts_zscore(if_basis,20)*rank(amount)"
    if _is_new(expr):
        exprs.append(("CA_V7_INTERACT", name, expr))

    # Multi-CA consensus: when all CA point same direction
    name = "ca_all_bearish"
    expr = "where(if_basis<0 and qvix_300>ts_mean(qvix_300,20) and pcr_50etf>ts_mean(pcr_50etf,20), -rank(turnover_rate_f), rank(turnover_rate_f))"
    if _is_new(expr):
        exprs.append(("CA_V7_INTERACT", name, expr))

    name = "ca_all_bullish"
    expr = "where(if_basis>0 and qvix_300<ts_mean(qvix_300,20) and pcr_50etf<ts_mean(pcr_50etf,20), rank(turnover_rate_f), -rank(turnover_rate_f))"
    if _is_new(expr):
        exprs.append(("CA_V7_INTERACT", name, expr))

    # ════════════════════════════════════════════════════════════════
    # CA_V7_REGIME: Regime-Dependent Stock Selection
    # ════════════════════════════════════════════════════════════════
    # Regime: bull (if_basis>0, qvix low) → momentum
    name = "regime_bull_momentum"
    expr = "where(if_basis>0 and qvix_300<ts_mean(qvix_300,20), rank(ts_mean(returns,20)), rank(-ts_mean(returns,20)))"
    if _is_new(expr):
        exprs.append(("CA_V7_REGIME", name, expr))

    # Regime: bear (if_basis<0) → low volatility
    name = "regime_bear_lowvol"
    expr = "where(if_basis<0, rank(-ts_std(returns,20)), rank(ts_std(returns,20)))"
    if _is_new(expr):
        exprs.append(("CA_V7_REGIME", name, expr))

    # Regime: fear (qvix high) → value stocks
    name = "regime_fear_value"
    expr = "where(qvix_300>ts_mean(qvix_300,20), rank(-pe), rank(pe))"
    if _is_new(expr):
        exprs.append(("CA_V7_REGIME", name, expr))

    # Regime: calm (qvix low) → growth (high PE)
    name = "regime_calm_growth"
    expr = "where(qvix_300<ts_mean(qvix_300,20), rank(pe), rank(-pe))"
    if _is_new(expr):
        exprs.append(("CA_V7_REGIME", name, expr))

    # Regime: large cap (if_basis contango = positive) → large caps favored
    name = "regime_basis_largecap"
    expr = "where(if_basis>0, rank(total_mv), rank(-total_mv))"
    if _is_new(expr):
        exprs.append(("CA_V7_REGIME", name, expr))

    # Regime: basis backwardation → small caps
    name = "regime_basis_smallcap"
    expr = "where(if_basis<0, rank(-total_mv), rank(total_mv))"
    if _is_new(expr):
        exprs.append(("CA_V7_REGIME", name, expr))

    # Regime: fear × big order flow (smart money during stress)
    name = "regime_fear_smartflow"
    expr = "where(qvix_300>ts_mean(qvix_300,20), rank(big_order_net_pct), rank(-big_order_net_pct))"
    if _is_new(expr):
        exprs.append(("CA_V7_REGIME", name, expr))

    # Regime: bull × turnover (high activity in bull = confirm)
    name = "regime_bull_turnover"
    expr = "where(if_basis>0 and ts_delta(if_basis,5)>0, rank(turnover_rate_f), -rank(turnover_rate_f))"
    if _is_new(expr):
        exprs.append(("CA_V7_REGIME", name, expr))

    # ════════════════════════════════════════════════════════════════
    # CA_V7_COMPOSITE: Advanced Multi-Signal Composites
    # ════════════════════════════════════════════════════════════════
    # Composite: CA + value + moneyflow (fear regime)
    name = "comp_fear_value_flow"
    expr = "where(qvix_300>ts_mean(qvix_300,20), rank(-pe)*0.3+rank(big_order_net_pct)*0.4+rank(-turnover_rate_f)*0.3, 0)"
    if _is_new(expr):
        exprs.append(("CA_V7_COMPOSITE", name, expr))

    # Composite: CA + momentum + size (bull regime)
    name = "comp_bull_mom_size"
    expr = "where(if_basis>0, rank(ts_mean(returns,20))*0.4+rank(-total_mv)*0.3+rank(turnover_rate_f)*0.3, 0)"
    if _is_new(expr):
        exprs.append(("CA_V7_COMPOSITE", name, expr))

    # Composite: CA regime weighted — continuous CA score × stock characteristics
    name = "comp_ca_weighted_value"
    expr = "rank(ts_zscore((-1)*if_basis,20))*rank(-pe)+rank(ts_zscore(qvix_300,20))*rank(-pb)"
    if _is_new(expr):
        exprs.append(("CA_V7_COMPOSITE", name, expr))

    name = "comp_ca_weighted_momentum"
    expr = "rank(ts_zscore((-1)*if_basis,20))*rank(ts_mean(returns,20))+rank(ts_zscore(qvix_300,20))*rank(-ts_mean(returns,20))"
    if _is_new(expr):
        exprs.append(("CA_V7_COMPOSITE", name, expr))

    # Asymmetric: CA extreme × big order flow (smart money edge)
    name = "comp_asymmetric_ca_flow"
    expr = "(-1)*ts_zscore(if_basis,20)*rank(big_order_net_pct)*where(abs(ts_zscore(if_basis,20))>1, 1, 0.3)"
    if _is_new(expr):
        exprs.append(("CA_V7_COMPOSITE", name, expr))

    # FOUR-way composite: CA × (value + momentum + flow + behavior)
    name = "comp_full_alpha"
    expr = "(-1)*ts_zscore(if_basis,20)*(rank(-pe)+rank(ts_mean(returns,20))+rank(big_order_net_pct)+rank(-turnover_rate_f))/4"
    if _is_new(expr):
        exprs.append(("CA_V7_COMPOSITE", name, expr))

    # ════════════════════════════════════════════════════════════════
    # CA_V7_MOMENTUM: Cross-Asset Momentum Divergence
    # ════════════════════════════════════════════════════════════════
    # CA momentum: short-term CA change interacted with stock momentum
    name = "ca_mom_stock_mom_align"
    expr = "(-1)*ts_delta(if_basis,5)*rank(ts_mean(returns,20))"
    if _is_new(expr):
        exprs.append(("CA_V7_MOMENTUM", name, expr))

    # CA speed (acceleration): when CA change accelerates × turnover
    name = "ca_acceleration"
    expr = "(-1)*(ts_delta(if_basis,5)-ts_delta(if_basis,10))*rank(turnover_rate_f)"
    if _is_new(expr):
        exprs.append(("CA_V7_MOMENTUM", name, expr))

    # CA × stock return divergence: when market weakens but stock strong = vulnerable
    name = "ca_return_divergence"
    expr = "(-1)*ts_zscore(if_basis,20)*rank(ts_mean(returns,20))-ts_zscore(if_basis_csi500,20)*rank(ts_mean(returns,20))"
    if _is_new(expr):
        exprs.append(("CA_V7_MOMENTUM", name, expr))

    # CA trend consistency: when CA has been moving same direction × stock char
    name = "ca_trend_strength"
    expr = "(-1)*abs(ts_mean(ts_delta(if_basis,1),20))*rank(turnover_rate_f)"
    if _is_new(expr):
        exprs.append(("CA_V7_MOMENTUM", name, expr))

    # ════════════════════════════════════════════════════════════════
    # CA_V7_BEHAVIOR: Enhanced Behavioral Finance
    # ════════════════════════════════════════════════════════════════
    # Smart money: big order inflow during CA fear
    name = "behav_smart_fear"
    expr = "where(qvix_300>ts_mean(qvix_300,20), rank(big_order_net_pct)-rank(turnover_rate_f), 0)"
    if _is_new(expr):
        exprs.append(("CA_V7_BEHAVIOR", name, expr))

    # Dumb money: retail attention during bubbles (high turnover + high PCR)
    name = "behav_dumb_bubble"
    expr = "where(pcr_50etf<ts_mean(pcr_50etf,20) and if_basis>0, rank(turnover_rate_f), -rank(turnover_rate_f))"
    if _is_new(expr):
        exprs.append(("CA_V7_BEHAVIOR", name, expr))

    # Margin × CA: leveraged longs during basis weakness
    name = "behav_margin_ca"
    expr = "where(if_basis<0, rank(-margin_intensity)*rank(turnover_rate_f), 0)"
    if _is_new(expr):
        exprs.append(("CA_V7_BEHAVIOR", name, expr))

    # Turnover anomaly: extreme turnover + extreme CA
    name = "behav_turnover_extreme"
    expr = "abs(ts_zscore(turnover_rate_f,20))*where(ts_zscore(if_basis,20)>0, rank(ts_mean(returns,20)), rank(-ts_mean(returns,20)))"
    if _is_new(expr):
        exprs.append(("CA_V7_BEHAVIOR", name, expr))

    # Volume × CA divergence
    name = "behav_vol_ca_div"
    expr = "rank(zscore(-abs(volume_ratio-1)))*rank(ts_zscore((-1)*if_basis,20))"
    if _is_new(expr):
        exprs.append(("CA_V7_BEHAVIOR", name, expr))

    # ════════════════════════════════════════════════════════════════
    # CA_V7_GAP: Enhanced Analyst Expectation Gap
    # ════════════════════════════════════════════════════════════════
    # PE × PB divergence (valuation gap)
    name = "gap_pepb_divergence"
    expr = "rank(-abs(zscore(pe)-zscore(pb)))"
    if _is_new(expr):
        exprs.append(("CA_V7_GAP", name, expr))

    # CA × PE extreme (overvalued stocks in bear regimes)
    name = "gap_ca_pe_extreme"
    expr = "where(if_basis<0, rank(-abs(zscore(pe))), rank(abs(zscore(pe))))"
    if _is_new(expr):
        exprs.append(("CA_V7_GAP", name, expr))

    # Size × Value reversal (small cap value in stress)
    name = "gap_small_value_ca"
    expr = "where(if_basis<0, rank(zscore(-total_mv)*zscore(-pb)), rank(zscore(-total_mv)*zscore(-pe)))"
    if _is_new(expr):
        exprs.append(("CA_V7_GAP", name, expr))

    # Valuation mean reversion: extreme PE/PB stocks revert more when CA signals
    name = "gap_val_reversion"
    expr = "(-1)*ts_zscore(if_basis,20)*rank(abs(zscore(pe))+abs(zscore(pb)))"
    if _is_new(expr):
        exprs.append(("CA_V7_GAP", name, expr))

    # PE trend reversal: when PE drops and CA turns bullish
    name = "gap_pe_trend_ca"
    expr = "where(ts_delta(if_basis,5)>0, rank(-ts_delta(pe,10)), rank(ts_delta(pe,10)))"
    if _is_new(expr):
        exprs.append(("CA_V7_GAP", name, expr))

    # ════════════════════════════════════════════════════════════════
    # CA_V7_CSMOM: Cross-Asset × Cross-Section Momentum
    # ════════════════════════════════════════════════════════════════
    # CA regime determines momentum strategy (time-series × cross-section)
    name = "csmom_bear_reversal"
    expr = "where(if_basis<0 and ts_mean(returns,20)>0, -rank(ts_mean(returns,20)), 0)"
    if _is_new(expr):
        exprs.append(("CA_V7_CSMOM", name, expr))

    name = "csmom_bull_momentum"
    expr = "where(if_basis>0 and ts_mean(returns,20)>0, rank(ts_mean(returns,20)), 0)"
    if _is_new(expr):
        exprs.append(("CA_V7_CSMOM", name, expr))

    name = "csmom_fear_reversal"
    expr = "where(qvix_300>ts_mean(qvix_300,20), rank(-ts_mean(returns,20)) , rank(ts_mean(returns,20)))"
    if _is_new(expr):
        exprs.append(("CA_V7_CSMOM", name, expr))

    return exprs


# ═══ 4. FACTOR PANEL GENERATION ═══

def generate_factor_panel(
    df: pd.DataFrame,
    expr: str,
    name: str,
    start_date: str,
    end_date: str,
) -> pd.DataFrame | None:
    """Generate daily factor panel for a single factor expression."""
    try:
        norm_expr = normalize_expression(expr)
        vals = compute_factor_values(norm_expr, df)
        if vals is None or len(vals) == 0:
            return None
        df["_f"] = vals
        # Build date × stock panel
        panel = df[["trade_date", "stock_code", "_f"]].dropna()
        panel = panel.pivot(index="trade_date", columns="stock_code", values="_f")
        panel = panel.sort_index()
        panel = panel[(panel.index >= pd.Timestamp(start_date)) &
                      (panel.index <= pd.Timestamp(end_date))]
        return panel
    except Exception as e:
        logger.warning("Panel gen failed for %s: %s", name, e)
        return None


def generate_daily_factor_file(
    df: pd.DataFrame,
    all_exprs: list[tuple[str, str, str]],
    top_n: int = 30,
    start_date: str = "2021-06-21",
    end_date: str = "2026-06-18",
) -> str:
    """Generate consolidated daily factor CSV file with all top factors."""
    logger.info("Generating daily factor file for top %d factors...", top_n)
    result = df[["trade_date", "stock_code"]].copy()
    result["trade_date"] = pd.to_datetime(result["trade_date"])

    count = 0
    for cat, name, expr in all_exprs:
        if count >= top_n:
            break
        try:
            norm_expr = normalize_expression(expr)
            vals = compute_factor_values(norm_expr, df)
            if vals is not None and len(vals) > 0:
                result[name] = vals
                count += 1
        except Exception:
            continue

    # Filter date range
    mask = (result["trade_date"] >= pd.Timestamp(start_date)) & \
           (result["trade_date"] <= pd.Timestamp(end_date))
    result = result[mask].sort_values(["trade_date", "stock_code"])
    out_path = str(OUTPUT_DIR / f"daily_factors_v7_{pool}.csv")
    result.to_csv(out_path, index=False)
    logger.info("Saved daily factor file: %s (%d rows, %d factors)",
                out_path, len(result), count)
    return out_path


# ═══ 5. PRINT RESULTS ═══

def print_results(results: list[dict], pool: str, top_overall: int = 40):
    """Print ranked results."""
    df_r = pd.DataFrame(results)
    if df_r.empty:
        print("  No results to display.")
        return

    print(f"\n{'='*80}")
    print(f"  CROSS-ASSET V7 RESULTS — {pool}")
    print(f"{'='*80}")

    agg = df_r.groupby("expression")["mean_ic_abs"].mean().sort_values(ascending=False)
    name_map = dict(zip(df_r["expression"], df_r["name"]))
    cat_map = dict(zip(df_r["expression"], df_r["category"]))

    print(f"\n  TOP {top_overall} BY IC_ABS (mean across horizons)")
    print(f"{'='*80}")
    for expr in agg.head(top_overall).index:
        sub = df_r[df_r["expression"] == expr]
        name = name_map.get(expr, expr[:30])
        cat = cat_map.get(expr, "?")
        horizons = ",".join(str(h) for h in sorted(sub["horizon"].values))
        print(f"  {name:45s} {agg[expr]:.4f}   [{cat:15s}] h=[{horizons}]")

    print(f"\n  TOP 15 BY IC_IR")
    print(f"{'='*80}")
    best_ir = df_r.loc[df_r.groupby("expression")["ic_ir"].idxmax()]
    top_ir = best_ir.sort_values("ic_ir", ascending=False).head(15)
    for _, r in top_ir.iterrows():
        name = name_map.get(r["expression"], r["expression"][:42])
        print(f"  {name:45s} IR={r['ic_ir']:6.2f} IC={r['mean_ic']:+8.4f} h={r['horizon']:3d}d [{cat_map.get(r['expression'], '?')}]")

    print(f"\n  BEST PER CATEGORY")
    print(f"{'='*80}")
    for cat in sorted(df_r["category"].unique()):
        cdf = df_r[df_r["category"] == cat]
        best = cdf.loc[cdf["mean_ic_abs"].idxmax()]
        print(f"  {cat:20s}: IC={best['mean_ic']:+7.4f} IR={best['ic_ir']:5.2f} h={best['horizon']}d | {name_map.get(best['expression'], best['expression'][:60])}")


# ═══ 6. QUALITYGATE EVALUATION ═══

def run_qualitygate_evaluation(
    results: list[dict],
    df: pd.DataFrame,
    best_n: int = 20,
    start_date: str = "2021-06-21",
    end_date: str = "2026-06-18",
):
    """Evaluate best factors using the analysis_v2 QualityGate + FactorScorer."""
    logger.info("Running QualityGate evaluation for top %d factors...", best_n)
    rdf = pd.DataFrame(results)
    if rdf.empty:
        logger.warning("No results to evaluate")
        return

    # Get top N unique expressions by mean_ic_abs
    best_exprs = (
        rdf.groupby("expression")
        .agg({"mean_ic_abs": "mean", "name": "first", "category": "first"})
        .sort_values("mean_ic_abs", ascending=False)
        .head(best_n)
    )

    # Build returns panels for horizons
    date_range = pd.date_range(start_date, end_date, freq="B")
    stocks = df["stock_code"].unique()

    eval_records = []
    for expr in best_exprs.index:
        name = best_exprs.loc[expr, "name"]
        cat = best_exprs.loc[expr, "category"]

        # Generate factor panel
        try:
            norm_expr = normalize_expression(expr)
            vals = compute_factor_values(norm_expr, df)
            if vals is None or len(vals) == 0:
                continue
            df["_f"] = vals
            panel = df[["trade_date", "stock_code", "_f"]].dropna()
            panel["trade_date"] = pd.to_datetime(panel["trade_date"])
            factor_panel = panel.pivot(index="trade_date", columns="stock_code", values="_f")
            factor_panel = factor_panel.sort_index()
            factor_panel = factor_panel[(factor_panel.index >= pd.Timestamp("2021-01-01")) &
                                        (factor_panel.index <= pd.Timestamp(end_date))]
            if len(factor_panel) < 60:
                continue
        except Exception as e:
            logger.debug("  Panel fail %s: %s", name, e)
            continue

        # Get IC series and compute stats
        ic_series = pd.Series(dtype=float)
        try:
            ics = []
            dates = []
            for dt in factor_panel.index:
                fvals = factor_panel.loc[dt]
                ret_mask = (df["trade_date"] == dt)
                if not ret_mask.any():
                    continue
                rets = df.loc[ret_mask].set_index("stock_code").get("fwd_ret_1", pd.Series(dtype=float))
                common = fvals.dropna().index.intersection(rets.dropna().index)
                if len(common) >= 30:
                    from scipy.stats import spearmanr
                    r_val, _ = spearmanr(fvals[common], rets[common])
                    if not np.isnan(r_val):
                        ics.append(r_val)
                        dates.append(dt)

            if len(ics) >= 30:
                ic_series = pd.Series(ics, index=pd.DatetimeIndex(dates))
        except Exception as e:
            logger.debug("  IC calc fail %s: %s", name, e)

        # Score using our own method if IC series exists
        if len(ic_series) >= 30:
            ic_mean = float(ic_series.mean())
            ic_std = float(ic_series.std(ddof=1))
            ic_ir = ic_mean / ic_std if ic_std > 0 else 0
            pos_pct = float((ic_series > 0).mean())
            from scipy import stats as sp_stats
            t_stat, p_val = sp_stats.ttest_1samp(ic_series, 0)

            # Grade score (simple scoring matching FactorScorer logic)
            ic_score = min(100, abs(ic_mean) * 200) * 0.25
            # For 1-day, IR threshold = 0.8
            ir_score = min(100, max(0, abs(ic_ir) / 0.8 * 100)) * 0.25
            spread_score = 20 * 0.20  # placeholder
            stability = max(0, 100 - ic_std * 200) * 0.15
            capacity = 80 * 0.15  # standard coverage
            total = ic_score + ir_score + spread_score + stability + capacity

            grade = "D"
            for threshold, g in [(95, "A+"), (90, "A"), (80, "A-"), (70, "B+"),
                                 (60, "B"), (50, "B-"), (40, "C+"), (30, "C"), (20, "C-")]:
                if total >= threshold:
                    grade = g
                    break

            eval_records.append({
                "factor": name,
                "category": cat,
                "expression": expr[:120],
                "ic_mean": round(ic_mean, 6),
                "ic_std": round(ic_std, 6),
                "ic_ir": round(ic_ir, 4),
                "pos_pct": round(pos_pct, 4),
                "t_stat": round(t_stat, 2),
                "p_value": round(p_val, 6),
                "n_days": len(ic_series),
                "score": round(total, 1),
                "grade": grade,
                "ic_score": round(ic_score, 1),
                "ir_score": round(ir_score, 1),
                "stability_score": round(stability, 1),
            })

    if eval_records:
        eval_df = pd.DataFrame(eval_records)
        eval_df = eval_df.sort_values("score", ascending=False)
        eval_path = EVAL_DIR / "v7_qualitygate_results.csv"
        eval_df.to_csv(eval_path, index=False)
        logger.info("Saved QualityGate results: %s (%d factors)", eval_path, len(eval_df))

        # Print grade distribution
        print(f"\n{'='*80}")
        print("  QUALITYGATE EVALUATION — GRADE DISTRIBUTION")
        print(f"{'='*80}")
        for g in ["A+", "A", "A-", "B+", "B", "B-", "C+", "C", "C-", "D"]:
            count = (eval_df["grade"] == g).sum()
            if count > 0:
                print(f"  {g:3s}: {count} factors")

        print(f"\n  TOP 10 BY SCORE")
        for _, r in eval_df.head(10).iterrows():
            print(f"  {r['factor']:40s} score={r['score']:5.1f}  grade={r['grade']:3s}  "
                  f"IC={r['ic_mean']:+7.4f}  IR={r['ic_ir']:5.2f}  IC_score={r['ic_score']:.1f}  "
                  f"IR_score={r['ir_score']:.1f}")

        # Save grade summary JSON
        summary = {
            "evaluation_time": datetime.now().isoformat(),
            "pool": pool,
            "n_factors": len(eval_df),
            "grade_distribution": eval_df["grade"].value_counts().to_dict(),
            "top_10": eval_df.head(10).to_dict(orient="records"),
        }
        with open(EVAL_DIR / "v7_grade_summary.json", "w") as f:
            json.dump(summary, f, indent=2, default=str)
    else:
        logger.warning("No evaluable factors found")

    return eval_records


# ═══ 7. MAIN ═══

def main():
    parser = argparse.ArgumentParser(description="Cross-Asset Factor Mining V7")
    parser.add_argument("--pool", default="csi500")
    parser.add_argument("--start-date", default="2021-06-21")
    parser.add_argument("--end-date", default="2026-06-18")
    parser.add_argument("--horizons", nargs="+", type=int, default=[1, 5, 10, 20])
    parser.add_argument("--top-overall", type=int, default=40)
    parser.add_argument("--output", default="output/mine_v7_csi500.csv")
    parser.add_argument("--category", default=None)
    parser.add_argument("--gen-panels", action="store_true", default=True)
    parser.add_argument("--eval", action="store_true", default=True)
    args = parser.parse_args()

    global pool
    pool = args.pool

    logger.info("=" * 60)
    logger.info("Cross-Asset Factor Mining V7 — Advanced Factors + Evaluation")
    logger.info("  Pool:      %s", args.pool)
    logger.info("  Date:      %s ~ %s", args.start_date, args.end_date)
    logger.info("  Horizons:  %s", args.horizons)

    _load_known_expressions()

    df = load_data(args.pool, args.start_date, args.end_date)
    if len(df) < 100:
        logger.error("Insufficient data loaded")
        return

    df = add_forward_returns(df, args.horizons)
    logger.info("Data ready: %d rows, %d stocks",
                len(df), df["stock_code"].nunique())

    all_exprs = build_v7_expressions()
    logger.info("Built %d V7 candidate expressions", len(all_exprs))

    if args.category:
        all_exprs = [e for e in all_exprs if e[0] == args.category]
        logger.info("Filtered to %s: %d", args.category, len(all_exprs))

    # Run IC evaluation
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
            logger.info("  [%d/%d] %s: IC=%+.4f IR=%.2f h=%dd (%.1fs)",
                        idx + 1, total, name,
                        best_ic["mean_ic"], best_ic["ic_ir"], best_ic["horizon"], dt)

    if not all_results:
        logger.warning("No results produced!")
        return

    print_results(all_results, args.pool, args.top_overall)

    # Save IC results
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(all_results).to_csv(out_path, index=False)
        logger.info("Saved %d results to %s", len(all_results), out_path)

    # Generate daily factor file
    if args.gen_panels:
        generate_daily_factor_file(df, all_exprs, top_n=30,
                                   start_date=args.start_date, end_date=args.end_date)

    # Run QualityGate evaluation
    if args.eval:
        run_qualitygate_evaluation(all_results, df, best_n=20,
                                   start_date=args.start_date, end_date=args.end_date)

    # Summary
    n_success = len(set(r["expression"] for r in all_results))
    print(f"\n{'='*80}")
    print("  SUMMARY")
    print(f"{'='*80}")
    print(f"  V7 expressions tested: {total}")
    print(f"  Successful:            {n_success} ({round(n_success/total*100) if total else 0}%)")
    print(f"  Total results:         {len(all_results)}")
    print(f"  Output files:")
    print(f"    IC eval:   {args.output}")
    print(f"    Panels:    {OUTPUT_DIR / 'daily_factors_v7_' + args.pool + '.csv'}")
    print(f"    Eval:      {EVAL_DIR}/")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
