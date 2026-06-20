#!/usr/bin/env python3
"""
Cross-Asset Factor Mining v4 — Beyond binary regime × amount.

v3 dominated by `where(cond, rank(amount), rank(-amount))` — binary sign-flip on a
single stock characteristic. v4 explores genuinely new territory:

  CA_V4_CONT      : Continuous z-score modulation instead of binary regime-switching
  CA_V4_FROT      : Factor rotation — regime-dependent switching between STOCK factors
  CA_V4_NONLINEAR : Non-linear cross-asset transforms (tanh, sigmoid, sign_power)
  CA_V4_SENH      : Enhanced stock-level cross-asset sensitivity (better ts_corr)
  CA_V4_TECH      : Technical indicator × cross-asset modulation
  CA_V4_COMP      : Composite multi-CA * multi-stock signals
  CA_V4_MACRO     : Advanced cross-asset structural signals
  CA_V4_MULTI_H   : Multi-horizon cross-asset interactions
  CA_V4_DERIV     : Cross-asset derived interaction features

Usage:
    .venv/bin/python scripts/mine_cross_asset_v4.py --pool csi500 --output output/mine_v4_csi500.csv
    .venv/bin/python scripts/mine_cross_asset_v4.py --pool csi500 --output output/mine_v4_csi500.csv --category CA_V4_CONT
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
logger = logging.getLogger("mine_cross_asset_v4")

from qsearch.lib.expression import compute_factor_values, normalize_expression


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


# ═══ 3. ALL V3 EXPRESSIONS (for dedup) ═══

V3_EXPRESSIONS = set()
def _load_v3_expressions():
    global V3_EXPRESSIONS
    v3_path = Path(__file__).resolve().parent.parent / "output" / "mine_v3_csi500.csv"
    if v3_path.exists():
        v3_df = pd.read_csv(v3_path)
        for expr in v3_df["expression"].unique():
            V3_EXPRESSIONS.add(normalize_expression(str(expr)))
        logger.info("Loaded %d v3 expressions for dedup", len(V3_EXPRESSIONS))

def _is_new(expr: str) -> bool:
    """Check if expression is genuinely new (not in v3)."""
    norm = normalize_expression(expr)
    return norm not in V3_EXPRESSIONS


# ═══ 4. EXPRESSION DEFINITIONS ═══

_ca_vars = ['if_basis', 'if_basis_csi500', 'ih_basis', 'qvix_300', 'qvix_50',
            'pcr_50etf', 'pcr_300etf', 'hv_iv_spread']

_stock_chars = [
    ('amount', 'rank(amount)'),
    ('lowvol20', 'rank(-ts_std(returns,20))'),
    ('mom20', 'rank(ts_mean(returns,20))'),
    ('strev1', 'rank(-ts_delta(close,1)/ts_delay(close,1))'),
    ('prcma20', 'rank(close/ts_mean(close,20)-1)'),
]


def _zsign(ca_var: str) -> str:
    """Return the sign for a z-score modulated expression based on CA variable semantics."""
    return "-1"  # All CA variables: higher = more bearish in A-share context


def build_expressions() -> list[tuple[str, str, str]]:
    """Returns list of (category, name, expression) — all new."""
    exprs = []

    # ──────────────────────────────────────────────
    # 1. CA_V4_CONT: Continuous z-score modulation
    # ──────────────────────────────────────────────
    for ca_var in _ca_vars:
        for stock_name, stock_expr in _stock_chars:
            expr = f"(-1)*ts_zscore({ca_var},20)*{stock_expr}"
            if _is_new(expr):
                exprs.append(("CA_V4_CONT", f"{ca_var}_z_{stock_name}", expr))

    # Short-horizon z-score (5d)
    for ca_var in ['if_basis', 'qvix_300', 'pcr_50etf', 'hv_iv_spread']:
        for stock_name, stock_expr in [('amount', 'rank(amount)'), ('lowvol20', 'rank(-ts_std(returns,20))')]:
            expr = f"(-1)*ts_zscore({ca_var},5)*{stock_expr}"
            if _is_new(expr):
                exprs.append(("CA_V4_CONT", f"{ca_var}_z5_{stock_name}", expr))

    # Squared z-score to emphasize extreme regimes
    for ca_var in ['if_basis', 'qvix_300', 'pcr_50etf']:
        for stock_name, stock_expr in [('amount', 'rank(amount)')]:
            expr = f"sign_power(ts_zscore({ca_var},20),2)*{stock_expr}"
            if _is_new(expr):
                exprs.append(("CA_V4_CONT", f"{ca_var}_z2_{stock_name}", expr))

    # ──────────────────────────────────────────────
    # 2. CA_V4_FROT: Factor Rotation
    # ──────────────────────────────────────────────
    regimes = [
        ("qvix_high_lowvol_vs_mom",
         "qvix_300 > ts_mean(qvix_300,20)",
         "rank(-ts_std(returns,20))", "rank(ts_mean(returns,20))"),
        ("qvix_high_lowvol_vs_amount",
         "qvix_300 > ts_mean(qvix_300,20)",
         "rank(-ts_std(returns,20))", "rank(amount)"),
        ("qvix_low_mom_vs_strev",
         "qvix_300 < ts_mean(qvix_300,20)",
         "rank(ts_mean(returns,20))", "rank(-ts_delta(close,1)/ts_delay(close,1))"),
        ("basis_pos_mom_vs_lowvol",
         "if_basis > 0",
         "rank(ts_mean(returns,20))", "rank(-ts_std(returns,20))"),
        ("basis_pos_amount_vs_lowvol",
         "if_basis > 0",
         "rank(amount)", "rank(-ts_std(returns,20))"),
        ("basis_pos_strev_vs_mom",
         "if_basis > 0",
         "rank(-ts_delta(close,1)/ts_delay(close,1))", "rank(ts_mean(returns,20))"),
        ("hviv_fear_lowvol_vs_mom",
         "hv_iv_spread > 0",
         "rank(-ts_std(returns,20))", "rank(ts_mean(returns,20))"),
        ("hviv_fear_lowvol_vs_amount",
         "hv_iv_spread > 0",
         "rank(-ts_std(returns,20))", "rank(amount)"),
        ("pcr_high_lowvol_vs_mom",
         "pcr_50etf > ts_mean(pcr_50etf,20)",
         "rank(-ts_std(returns,20))", "rank(ts_mean(returns,20))"),
        ("pcr_high_amount_vs_lowvol",
         "pcr_50etf > ts_mean(pcr_50etf,20)",
         "rank(amount)", "rank(ts_mean(returns,20))"),
        ("basis_div_small_amt_vs_lowvol",
         "if_basis_csi500 - if_basis > 0",
         "rank(-ts_std(returns,20))", "rank(amount)"),
        ("basis_div_small_mom_vs_amt",
         "if_basis_csi500 - if_basis > 0",
         "rank(ts_mean(returns,20))", "rank(amount)"),
    ]
    for name, cond, true_val, false_val in regimes:
        expr = f"where({cond}, {true_val}, {false_val})"
        if _is_new(expr):
            exprs.append(("CA_V4_FROT", name, expr))

    # 3-tier regimes
    multi_regimes = [
        ("qvix_3tier_lv_mom_strev",
         "where(qvix_300 > ts_mean(qvix_300,20) + ts_std(qvix_300,20), rank(-ts_std(returns,20)), "
         "where(qvix_300 < ts_mean(qvix_300,20) - ts_std(qvix_300,20), rank(-ts_delta(close,1)/ts_delay(close,1)), "
         "rank(ts_mean(returns,20))))"),
        ("basis_3tier_mom_lv_amt",
         "where(if_basis > ts_std(if_basis,20), rank(ts_mean(returns,20)), "
         "where(if_basis < -ts_std(if_basis,20), rank(-ts_std(returns,20)), "
         "rank(amount)))"),
        ("csi500_div_3tier",
         "where(if_basis_csi500-if_basis > ts_std(if_basis_csi500-if_basis,20), rank(amount), "
         "where(if_basis_csi500-if_basis < -ts_std(if_basis_csi500-if_basis,20), rank(-ts_std(returns,20)), "
         "rank(ts_mean(returns,20))))"),
    ]
    for name, expr in multi_regimes:
        if _is_new(expr):
            exprs.append(("CA_V4_FROT", name, expr))

    # ──────────────────────────────────────────────
    # 3. CA_V4_NONLINEAR: Non-linear cross-asset transforms
    # ──────────────────────────────────────────────
    nonlinear = [
        ("tanh_basis_amount", "tanh(ts_zscore(if_basis,20))*rank(amount)"),
        ("tanh_basis_lowvol", "tanh(ts_zscore(if_basis,20))*rank(-ts_std(returns,20))"),
        ("tanh_basis_mom", "tanh(ts_zscore(if_basis,20))*rank(ts_mean(returns,20))"),
        ("tanh_qvix_amount", "(-1)*tanh(ts_zscore(qvix_300,20))*rank(amount)"),
        ("tanh_qvix_lowvol", "(-1)*tanh(ts_zscore(qvix_300,20))*rank(-ts_std(returns,20))"),
        ("tanh_pcr_amount", "(-1)*tanh(ts_zscore(pcr_50etf,20))*rank(amount)"),
        ("tanh_hviv_amount", "(-1)*tanh(ts_zscore(hv_iv_spread,20))*rank(amount)"),
        ("sigmoid_basis_amount", "(sigmoid(ts_zscore(if_basis,20))-0.5)*2*rank(amount)"),
        ("sigmoid_qvix_amount", "(sigmoid(-ts_zscore(qvix_300,20))-0.5)*2*rank(amount)"),
        ("sqrt_basis_amount", "sign_power(ts_zscore(if_basis,20),0.5)*rank(amount)"),
        ("sqrt_qvix_amount", "(-1)*sign_power(ts_zscore(qvix_300,20),0.5)*rank(amount)"),
        ("cube_basis_amount", "sign_power(ts_zscore(if_basis,20),3)*rank(amount)"),
        ("cube_qvix_amount", "(-1)*sign_power(ts_zscore(qvix_300,20),3)*rank(amount)"),
        ("tanh_basis_tanh_qvix_amount", "tanh(ts_zscore(if_basis,20))*tanh(-ts_zscore(qvix_300,20))*rank(amount)"),
        ("tanh_basis_tanh_pcr_amount", "tanh(ts_zscore(if_basis,20))*tanh(-ts_zscore(pcr_50etf,20))*rank(amount)"),
        ("tanh_basis_tanh_hviv_amount", "tanh(ts_zscore(if_basis,20))*tanh(-ts_zscore(hv_iv_spread,20))*rank(amount)"),
        ("tanh_basis_amount_tanh_qvix_lowvol",
         "tanh(ts_zscore(if_basis,20))*rank(amount) + (-1)*tanh(ts_zscore(qvix_300,20))*rank(-ts_std(returns,20))"),
        ("sigmoid_gate_basis_qvix_amount",
         "sigmoid(ts_zscore(if_basis,20))*(-1)*ts_zscore(qvix_300,20)*rank(amount)"),
    ]
    for name, expr in nonlinear:
        if _is_new(expr):
            exprs.append(("CA_V4_NONLINEAR", name, expr))

    # ──────────────────────────────────────────────
    # 4. CA_V4_SENH: Enhanced cross-asset sensitivity
    # ──────────────────────────────────────────────
    senh = [
        ("rank_corr_ret_dbasis_40", "rank(ts_corr(returns, ts_delta(if_basis,1), 40))"),
        ("rank_corr_ret_dqvix_20", "rank(ts_corr(returns, ts_delta(qvix_300,1), 20))"),
        ("rank_corr_ret_dpcr_20", "rank(ts_corr(returns, ts_delta(pcr_50etf,1), 20))"),
        ("rank_corr_ret_dhviv_20", "rank(ts_corr(returns, ts_delta(hv_iv_spread,1), 20))"),
        ("rank_corr_ret_dih_40", "rank(ts_corr(returns, ts_delta(ih_basis,1), 40))"),
        ("z_corr_ret_dbasis_40", "ts_zscore(ts_corr(returns, ts_delta(if_basis,1), 40), 30)"),
        ("z_corr_ret_dqvix_20", "ts_zscore(ts_corr(returns, ts_delta(qvix_300,1), 20), 30)"),
        ("z_corr_ret_dpcr_20", "ts_zscore(ts_corr(returns, ts_delta(pcr_50etf,1), 20), 30)"),
        ("z_corr_ret_dbasis_60", "ts_zscore(ts_corr(returns, ts_delta(if_basis,1), 60), 30)"),
        ("z_corr_ret_dqvix_40", "ts_zscore(ts_corr(returns, ts_delta(qvix_300,1), 40), 30)"),
        ("z_cov_ret_dbasis_40", "ts_zscore(ts_cov(returns, ts_delta(if_basis,1), 40), 30)"),
        ("z_cov_ret_dqvix_20", "ts_zscore(ts_cov(returns, ts_delta(qvix_300,1), 20), 30)"),
        ("corr_basis_amount", "ts_corr(returns, ts_delta(if_basis,1), 40)*rank(amount)"),
        ("corr_qvix_lowvol", "(-1)*ts_corr(returns, ts_delta(qvix_300,1), 20)*rank(-ts_std(returns,20))"),
        ("corr_basis_lowvol", "ts_corr(returns, ts_delta(if_basis,1), 40)*rank(-ts_std(returns,20))"),
        ("z_corr_basis_lowvol", "ts_zscore(ts_corr(returns, ts_delta(if_basis,1), 40), 30)*rank(-ts_std(returns,20))"),
        ("z_corr_qvix_amount", "(-1)*ts_zscore(ts_corr(returns, ts_delta(qvix_300,1), 20), 30)*rank(amount)"),
        ("multi_corr_basis_20_40_60",
         "ts_mean(ts_corr(returns, ts_delta(if_basis,1), 20), ts_corr(returns, ts_delta(if_basis,1), 40), ts_corr(returns, ts_delta(if_basis,1), 60))"),
        ("rank_corr_ret_dbasis_40_up", "rank(where(ts_delta(if_basis,1)>0, ts_corr(returns, ts_delta(if_basis,1), 40), 0))"),
        ("rank_corr_ret_dbasis_40_down", "rank(where(ts_delta(if_basis,1)<0, ts_corr(returns, ts_delta(if_basis,1), 40), 0))"),
        ("corr_ret_log_basis_40", "ts_corr(returns, sign_power(if_basis,0.5), 40)"),
        ("corr_ret_log_qvix_20", "ts_corr(returns, sign_power(qvix_300,0.5), 20)"),
    ]
    for name, expr in senh:
        if _is_new(expr):
            exprs.append(("CA_V4_SENH", name, expr))

    # ──────────────────────────────────────────────
    # 5. CA_V4_TECH: Technical indicator × cross-asset
    # ──────────────────────────────────────────────
    tech = [
        ("ifbasis_z_rsi", "(-1)*ts_zscore(if_basis,20)*rank(rsi(close,14)-50)"),
        ("qvix_z_rsi", "(-1)*ts_zscore(qvix_300,20)*rank(rsi(close,14)-50)"),
        ("pcr_z_rsi", "(-1)*ts_zscore(pcr_50etf,20)*rank(rsi(close,14)-50)"),
        ("ifbasis_z_bbp", "(-1)*ts_zscore(if_basis,20)*rank((close-boll_mid(close,20))/(boll_upper(close,20)-boll_lower(close,20)+1e-8))"),
        ("qvix_z_bbp", "(-1)*ts_zscore(qvix_300,20)*rank((close-boll_mid(close,20))/(boll_upper(close,20)-boll_lower(close,20)+1e-8))"),
        ("ifbasis_z_macd", "(-1)*ts_zscore(if_basis,20)*rank(macd(close,20))"),
        ("qvix_z_macd", "(-1)*ts_zscore(qvix_300,20)*rank(macd(close,20))"),
        ("ifbasis_z_vpd20", "(-1)*ts_zscore(if_basis,20)*rank(vpd(close,volume,20))"),
        ("qvix_z_vpd20", "(-1)*ts_zscore(qvix_300,20)*rank(vpd(close,volume,20))"),
        ("pcr_z_vpd20", "(-1)*ts_zscore(pcr_50etf,20)*rank(vpd(close,volume,20))"),
        ("ifbasis_z_volratio", "(-1)*ts_zscore(if_basis,20)*rank(volume/adv20)"),
        ("qvix_z_volratio", "(-1)*ts_zscore(qvix_300,20)*rank(volume/adv20)"),
        ("ifbasis_z_prcma20", "(-1)*ts_zscore(if_basis,20)*rank(close/ts_mean(close,20)-1)"),
        ("qvix_z_prcma20", "(-1)*ts_zscore(qvix_300,20)*rank(close/ts_mean(close,20)-1)"),
        ("qvix_z_rsi_lowvol", "ts_zscore(qvix_300,20)*rank(-rsi(close,14)+50)"),
        ("ifbasis_z_obv", "(-1)*ts_zscore(if_basis,20)*rank(obv(close,volume))"),
        ("qvix_z_obv", "(-1)*ts_zscore(qvix_300,20)*rank(obv(close,volume))"),
        ("ifbasis_z_multi_tech",
         "(-1)*ts_zscore(if_basis,20)*(rank(macd(close,20)) + rank(rsi(close,14)-50) + rank(volume/adv20))/3"),
    ]
    for name, expr in tech:
        if _is_new(expr):
            exprs.append(("CA_V4_TECH", name, expr))

    # ──────────────────────────────────────────────
    # 6. CA_V4_COMP: Composite multi-CA × multi-stock
    # ──────────────────────────────────────────────
    comp = [
        ("agree_basis_qvix_pcr_amount",
         "((-1)*if_basis + (-1)*qvix_300 + (-1)*ts_zscore(pcr_50etf,20))*rank(amount)/3"),
        ("basis_amount_qvix_lowvol_pcr_mom",
         "((-1)*if_basis*rank(amount) + (-1)*qvix_300*rank(-ts_std(returns,20)) + (-1)*ts_zscore(pcr_50etf,20)*rank(ts_mean(returns,20)))/3"),
        ("z_agree_basis_qvix_amount",
         "(ts_zscore((-1)*if_basis,20) + ts_zscore((-1)*qvix_300,20))*rank(amount)/2"),
        ("basis_trend_multi_amount",
         "(ts_delta(if_basis,1) + ts_delta(if_basis,5) + ts_delta(if_basis,20))*rank(amount)/3"),
        ("qvix_trend_multi_lowvol",
         "(-1)*(ts_delta(qvix_300,1) + ts_delta(qvix_300,5) + ts_delta(qvix_300,20))*rank(-ts_std(returns,20))/3"),
        ("all_bear_amount",
         "where(if_basis<0 and qvix_300>ts_mean(qvix_300,20) and pcr_50etf>ts_mean(pcr_50etf,20), rank(-amount), rank(amount))"),
        ("all_bull_amount",
         "where(if_basis>0 and qvix_300<ts_mean(qvix_300,20) and pcr_50etf<ts_mean(pcr_50etf,20), rank(amount), rank(-amount))"),
        ("fear_amount",
         "where(qvix_300>1.5*ts_mean(qvix_300,20) and hv_iv_spread>0, rank(-amount), rank(amount))"),
        ("complacent_amount",
         "where(qvix_300<0.8*ts_mean(qvix_300,20) and hv_iv_spread<0, rank(amount), rank(-amount))"),
        ("fear_index_amount",
         "rank((-1)*ts_zscore(qvix_300,20) + ts_zscore(pcr_50etf,20) + ts_zscore(hv_iv_spread,20))*rank(amount)"),
        ("fear_index_lowvol",
         "rank((-1)*ts_zscore(qvix_300,20) + ts_zscore(pcr_50etf,20) + ts_zscore(hv_iv_spread,20))*rank(-ts_std(returns,20))"),
        ("basis_x_qvix_amount",
         "ts_zscore((-1)*if_basis,20)*ts_zscore((-1)*qvix_300,20)*rank(amount)"),
        ("basis_x_qvix_x_pcr_amount",
         "ts_zscore((-1)*if_basis,20)*ts_zscore((-1)*qvix_300,20)*ts_zscore((-1)*pcr_50etf,20)*rank(amount)"),
    ]
    for name, expr in comp:
        if _is_new(expr):
            exprs.append(("CA_V4_COMP", name, expr))

    # ──────────────────────────────────────────────
    # 7. CA_V4_MACRO: Advanced structural signals
    # ──────────────────────────────────────────────
    macro = [
        ("basis_term_z_amount", "(-1)*ts_zscore(if_basis-if_basis_csi500,20)*rank(amount)"),
        ("basis_div_velocity_amount", "(-1)*ts_delta(if_basis-if_basis_csi500,5)*rank(amount)"),
        ("basis_div_accel_amount", "(-1)*ts_delta(ts_delta(if_basis-if_basis_csi500,5),5)*rank(amount)"),
        ("if_ih_div_z_amount", "(-1)*ts_zscore(if_basis-ih_basis,20)*rank(amount)"),
        ("pcr_div_z_amount", "(-1)*ts_zscore(pcr_50etf-pcr_300etf,20)*rank(amount)"),
        ("pcr_div_z_lowvol", "(-1)*ts_zscore(pcr_50etf-pcr_300etf,20)*rank(-ts_std(returns,20))"),
        ("hviv_x_qvix_amount", "(-1)*ts_zscore(hv_iv_spread,20)*ts_zscore(qvix_300,20)*rank(amount)"),
        ("vol_comp_amount", "(-1)*(ts_zscore(qvix_300,20) + ts_zscore(rv_300_20d,20))*rank(amount)"),
        ("vol_comp_lowvol", "(-1)*(ts_zscore(qvix_300,20) + ts_zscore(rv_300_20d,20))*rank(-ts_std(returns,20))"),
        ("qvix_volvol_amount", "(-1)*ts_std(ts_zscore(qvix_300,5),20)*rank(amount)"),
        ("pcr_velocity_amount", "(-1)*ts_delta(pcr_50etf,5)*rank(amount)"),
        ("basis_pcr_joint_accel_amount", "(-1)*(ts_delta(if_basis,5) + ts_delta(pcr_50etf,5))*rank(amount)"),
        ("qvix_minus_rv_amount", "(-1)*max(qvix_300-rv_300_20d,0)*rank(amount)"),
        ("qvix_minus_rv_lowvol", "(-1)*max(qvix_300-rv_300_20d,0)*rank(-ts_std(returns,20))"),
    ]
    for name, expr in macro:
        if _is_new(expr):
            exprs.append(("CA_V4_MACRO", name, expr))

    # ──────────────────────────────────────────────
    # 8. CA_V4_MULTI_H: Multi-horizon interactions
    # ──────────────────────────────────────────────
    multi_h = [
        ("basis_d1_strev", "ts_delta(if_basis,1)*rank(-ts_delta(close,1)/ts_delay(close,1))"),
        ("basis_d5_strev", "ts_delta(if_basis,5)*rank(-ts_delta(close,1)/ts_delay(close,1))"),
        ("basis_d20_mom20", "(-1)*ts_delta(if_basis,20)*rank(ts_mean(returns,20))"),
        ("basis_d1_lowvol", "ts_delta(if_basis,1)*rank(-ts_std(returns,20))"),
        ("qvix_d1_amount", "ts_delta(qvix_300,1)*rank(amount)"),
        ("qvix_d5_lowvol", "(-1)*ts_delta(qvix_300,5)*rank(-ts_std(returns,20))"),
        ("basis_ma5_rsi", "(-1)*ts_mean(if_basis,5)*rank(rsi(close,14)-50)"),
        ("qvix_ma5_rsi", "(-1)*ts_mean(qvix_300,5)*rank(rsi(close,14)-50)"),
        ("basis_mem_1_5_20_amount", "(-1)*(ts_delta(if_basis,1) + 0.5*ts_delta(if_basis,5) + 0.25*ts_delta(if_basis,20))*rank(amount)"),
        ("qvix_mem_1_5_20_lowvol", "(-1)*(ts_delta(qvix_300,1) + 0.5*ts_delta(qvix_300,5) + 0.25*ts_delta(qvix_300,20))*rank(-ts_std(returns,20))"),
        ("z_thresh_basis_1_amount", "where(abs(ts_zscore(if_basis,20))>1, ts_zscore(if_basis,20)*rank(amount), rank(amount))"),
        ("z_thresh_qvix_1_amount", "where(abs(ts_zscore(qvix_300,20))>1, (-1)*ts_zscore(qvix_300,20)*rank(amount), rank(amount))"),
        ("basis_z5_z20_diff_amount", "(-1)*(ts_zscore(if_basis,5)-ts_zscore(if_basis,20))*rank(amount)"),
        ("qvix_z5_z20_diff_amount", "(-1)*(ts_zscore(qvix_300,5)-ts_zscore(qvix_300,20))*rank(amount)"),
        ("decay_basis_10_amount", "(-1)*decay_linear(if_basis,10)*rank(amount)"),
        ("decay_qvix_10_lowvol", "(-1)*decay_linear(qvix_300,10)*rank(-ts_std(returns,20))"),
        ("basis_av_diff_amount", "(-1)*ts_av_diff(if_basis,20)*rank(amount)"),
    ]
    for name, expr in multi_h:
        if _is_new(expr):
            exprs.append(("CA_V4_MULTI_H", name, expr))

    # ──────────────────────────────────────────────
    # 9. CA_V4_DERIV: Derived interaction features
    # ──────────────────────────────────────────────
    deriv = [
        ("basis_div_qvix_amount", "(-1)*(if_basis/(qvix_300+1e-8))*rank(amount)"),
        ("pcr_div_qvix_amount", "(-1)*ts_zscore(pcr_50etf/(qvix_300+1e-8),20)*rank(amount)"),
        ("basis_x_pcr_amount", "(-1)*if_basis*ts_zscore(pcr_50etf,20)*rank(amount)"),
        ("avg_basis_all_amount", "(-1)*ts_mean(if_basis, if_basis_csi500, ih_basis)*rank(amount)"),
        ("basis_x_hviv_amount", "(-1)*if_basis*hv_iv_spread*rank(amount)"),
        ("qvix_x_hviv_amount", "(-1)*qvix_300*hv_iv_spread*rank(amount)"),
        ("rank_basis_20_amount", "(-1)*ts_rank(if_basis,20)*rank(amount)"),
        ("rank_qvix_20_lowvol", "(-1)*ts_rank(qvix_300,20)*rank(-ts_std(returns,20))"),
        ("basis_drawdown_amount", "where(if_basis < ts_min(if_basis,20), rank(amount), rank(-amount))"),
        ("qvix_decile_amount", "(-1)*ts_rank(qvix_300,20)*rank(amount)"),
        ("basis_z5_z20_z60_amount", "(-1)*(ts_zscore(if_basis,5) + ts_zscore(if_basis,20) + ts_zscore(if_basis,60))*rank(amount)/3"),
        ("qvix_z5_z20_z60_lowvol", "(-1)*(ts_zscore(qvix_300,5) + ts_zscore(qvix_300,20) + ts_zscore(qvix_300,60))*rank(-ts_std(returns,20))/3"),
        ("where_continuous_basis_amount",
         "where(if_basis<0, rank(amount)*(1+ts_zscore((-1)*if_basis,20)), rank(amount)*(1-ts_zscore(if_basis,20)))"),
        ("pcr_z_prcma20_lowvol", "(-1)*ts_zscore(pcr_50etf,20)*rank(close/ts_mean(close,20)-1)*rank(-ts_std(returns,20))"),
    ]
    for name, expr in deriv:
        if _is_new(expr):
            exprs.append(("CA_V4_DERIV", name, expr))

    return exprs


# ═══ 5. OUTPUT ═══

def print_results(results: list[dict], pool: str, top_overall: int = 40):
    if not results:
        print("  No results.")
        return
    df_r = pd.DataFrame(results)

    print(f"\n{'='*80}")
    print(f"  OVERALL RANKING (mean |IC|) — {pool}")
    print(f"{'='*80}")
    agg = df_r.groupby("expression")["mean_ic_abs"].mean().sort_values(ascending=False).head(top_overall)
    print("  {:60s} {:>7s} {:>8s}".format("Name", "Avg|IC|", "Horizons"))
    print(f"  {'-'*60} {'-'*7} {'-'*8}")
    for expr in agg.index:
        sub = df_r[df_r["expression"] == expr]
        name = sub["name"].iloc[0] if "name" in sub.columns else expr[:30]
        horizons = ",".join(str(h) for h in sorted(sub["horizon"].values))
        ics = ",".join(f"{r['mean_ic']:+.4f}" for _, r in sub.iterrows())
        print(f"  {name:60s} {agg[expr]:.4f}   [{horizons}] {ics}")

    print(f"\n{'='*80}")
    print(f"  BEST PER CATEGORY")
    print(f"{'='*80}")
    for cat in sorted(df_r["category"].unique()):
        cdf = df_r[df_r["category"] == cat]
        best = cdf.loc[cdf["mean_ic_abs"].idxmax()]
        print(f"  {cat:20s}: IC={best['mean_ic']:+7.4f} IR={best['ic_ir']:5.2f} h={best['horizon']}d | {best.get('name', best['expression'][:60])}")

    print(f"\n{'='*80}")
    print(f"  TOP BY IC_IR (risk-adjusted)")
    print(f"{'='*80}")
    top_ir = df_r.sort_values("ic_ir", ascending=False).head(20)
    print(f"  {'Name':45s} {'IC_IR':>6s} {'IC':>8s} {'Hor':>4s}")
    for _, r in top_ir.iterrows():
        print(f"  {r.get('name', r['expression'][:42]):45s} {r['ic_ir']:6.2f} {r['mean_ic']:+8.4f} {r['horizon']:3d}d")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi500")
    parser.add_argument("--start-date", default="2015-01-01")
    parser.add_argument("--end-date", default="2025-12-31")
    parser.add_argument("--horizons", nargs="+", type=int, default=[5, 10, 20])
    parser.add_argument("--top-overall", type=int, default=50)
    parser.add_argument("--output", default="output/mine_v4_csi500.csv")
    parser.add_argument("--category", default=None, help="Filter: only run specific category")
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("Cross-Asset Factor Mining v4 — Beyond amount modulation")
    logger.info("  Pool:      %s", args.pool)
    logger.info("  Date:      %s ~ %s", args.start_date, args.end_date)
    logger.info("  Horizons:  %s", args.horizons)

    _load_v3_expressions()

    df = load_data(args.pool, args.start_date, args.end_date)
    if len(df) < 100:
        logger.error("Insufficient data loaded")
        return
    df = add_forward_returns(df, args.horizons)

    all_exprs = build_expressions()
    logger.info("Built %d candidate expressions", len(all_exprs))

    if args.category:
        all_exprs = [e for e in all_exprs if e[0] == args.category]
        logger.info("Filtered to category: %s (%d expressions)", args.category, len(all_exprs))

    logger.info("Testing %d new expressions...", len(all_exprs))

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

    if not all_results:
        logger.warning("No results produced!")
        return

    print_results(all_results, args.pool, args.top_overall)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(all_results).to_csv(out_path, index=False)
        logger.info("Saved %d results to %s", len(all_results), out_path)

    n_success = len(set(r["expression"] for r in all_results))
    print(f"\n{'='*80}")
    print(f"  SUMMARY")
    print(f"{'='*80}")
    print(f"  New expressions tested:  {total}")
    print(f"  Successful:              {n_success} ({round(n_success / total * 100) if total else 0}%)")
    print(f"  Total results:           {len(all_results)} (expr × horizon)")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
