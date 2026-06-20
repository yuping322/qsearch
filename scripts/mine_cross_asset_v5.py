#!/usr/bin/env python3
"""
Cross-Asset Factor Mining v5 — Break the IC~0.07 ceiling.

v3 and v4 both converged on IC~0.07 using rank(amount) as the sole stock
characteristic modulated by CA regimes.  v5 introduces genuinely new
stock-level characteristics and interaction forms:

  CA_V5_PURI  : Industry-neutralized / better stock chars × CA
  CA_V5_MULTI : Multi-CA composite signals (non-linear)
  CA_V5_SMOO  : Smooth (non-binary) regime modulation
  CA_V5_DEEP  : CA × (volume-price / correlation stock patterns)
  CA_V5_HYBR  : Hybrid of best v3/v4 patterns with new chars

Usage:
    .venv/bin/python scripts/mine_cross_asset_v5.py --pool csi500 --output output/mine_v5_csi500.csv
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
logger = logging.getLogger("mine_cross_asset_v5")

from qsearch.lib.expression import compute_factor_values, normalize_expression


# ═══ 1. DATA LOADING (same as v4) ═══

def load_data(pool: str, start_date: str, end_date: str) -> pd.DataFrame:
    from qsearch.data.provider import DataProvider
    dp = DataProvider(cache_dir="data")
    logger.info("Loading %s %s~%s ...", pool, start_date, end_date)
    t0 = time.time()
    df = dp.load_price_data(pool, start_date, end_date)
    logger.info("Loaded: %d rows, %d stocks, %d dates (%.1fs)",
                len(df), df["stock_code"].nunique(), df["trade_date"].nunique(), time.time() - t0)
    return df


def merge_industry(df: pd.DataFrame) -> pd.DataFrame:
    """Merge industry data into the DataFrame if available."""
    industry_dir = Path(__file__).resolve().parent.parent / "data" / "industry"
    if not industry_dir.exists():
        logger.info("No industry data directory found")
        return df

    parquet_files = list(industry_dir.glob("industry_*.parquet"))
    if not parquet_files:
        logger.info("No industry parquet files found")
        return df

    latest = max(parquet_files, key=lambda p: p.stat().st_mtime)
    try:
        ind_df = pd.read_parquet(latest)
        required_cols = ["stock_code", "industry"]
        if not all(c in ind_df.columns for c in required_cols):
            logger.info("Industry file %s missing required columns", latest.name)
            return df

        ind_df = ind_df.drop_duplicates(subset="stock_code", keep="first")
        merged = df.merge(ind_df[["stock_code", "industry"]], on="stock_code", how="left")
        merged["industry"] = merged["industry"].fillna("Unknown")
        n_with_industry = (merged["industry"] != "Unknown").sum()
        logger.info(
            "Merged industry: %d/%d rows have industry (from %s)",
            n_with_industry, len(merged), latest.name
        )
        return merged
    except Exception as e:
        logger.warning("Failed to merge industry data: %s", e)
        return df


def add_forward_returns(df: pd.DataFrame, horizons: list[int]) -> pd.DataFrame:
    df = df.sort_values(["stock_code", "trade_date"]).copy()
    for h in horizons:
        col = f"ret_{h}d"
        if col not in df.columns:
            df[col] = df.groupby("stock_code")["close"].pct_change(periods=-h).shift(-h)
    return df


# ═══ 2. IC COMPUTATION (same as v4) ═══

def _daily_ic(factor_vals: pd.Series, fwd_ret: pd.Series) -> float | None:
    mask = factor_vals.notna() & fwd_ret.notna()
    if mask.sum() < 10:
        return None
    try:
        ic, _ = spearmanr(factor_vals[mask], fwd_ret[mask])
        return ic if not np.isnan(ic) else None
    except Exception:
        return None


def eval_expression_all_horizons(expr: str, df: pd.DataFrame, horizons: list[int]) -> list[dict]:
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

        ic_by_date = tmp.groupby("trade_date", sort=True).apply(_ic, include_groups=False)
        ic_by_date = ic_by_date.dropna()
        if len(ic_by_date) < 20:
            continue

        ic_vals = ic_by_date.values
        mean_ic = float(np.mean(ic_vals))
        std_ic = float(np.std(ic_vals))
        ic_ir = mean_ic / max(std_ic, 1e-8)
        pos_pct = float(np.mean(ic_vals > 0))
        t_stat = mean_ic / max(std_ic / np.sqrt(len(ic_vals)), 1e-8)

        results.append({
            "expression": expr, "horizon": h, "n_days": len(ic_by_date),
            "mean_ic": round(mean_ic, 5), "std_ic": round(std_ic, 5),
            "ic_ir": round(ic_ir, 3), "pos_pct": round(pos_pct, 3),
            "t_stat": round(t_stat, 3), "mean_ic_abs": round(abs(mean_ic), 5),
        })
    return results


# ═══ 3. V3 DEDUP ═══

V3_EXPRESSIONS = set()
def _load_v3_expressions():
    global V3_EXPRESSIONS
    for suffix in ['v3', 'v4']:
        v_path = Path(__file__).resolve().parent.parent / "output" / f"mine_{suffix}_csi500.csv"
        if v_path.exists():
            v_df = pd.read_csv(v_path)
            for expr in v_df["expression"].unique():
                V3_EXPRESSIONS.add(normalize_expression(str(expr)))
    logger.info("Loaded %d existing expressions for dedup", len(V3_EXPRESSIONS))

def _is_new(expr: str) -> bool:
    norm = normalize_expression(expr)
    return norm not in V3_EXPRESSIONS


# ═══ 4. EXPRESSION DEFINITIONS ═══

# Stock characteristics — new ones added in v5
# Format: (short_name, expression_string, description)
_stock_chars_v5 = [
    # Core chars from v4 (keep for comparison)
    ("amount", "rank(amount)", "Trading volume rank"),
    ("lowvol20", "rank(-ts_std(returns,20))", "Low volatility"),
    ("mom20", "rank(ts_mean(returns,20))", "Momentum"),
    ("strev1", "rank(-ts_delta(close,1)/ts_delay(close,1))", "Short-term reversal"),
    ("prcma20", "rank(close/ts_mean(close,20)-1)", "Price to MA"),

    # --- NEW: Industry-neutralized versions ---
    ("indamt", "indneutralize(rank(amount), industry)", "Amount, industry-neutral"),
    ("indlowvol", "indneutralize(rank(-ts_std(returns,20)), industry)", "Low vol, industry-neutral"),
    ("indmom", "indneutralize(rank(ts_mean(returns,20)), industry)", "Momentum, industry-neutral"),
    ("indstrev", "indneutralize(rank(-ts_delta(close,1)/ts_delay(close,1)), industry)", "ST reversal, ind-neutral"),

    # --- NEW: Volume-price interaction chars ---
    ("vpretcorr20", "rank(ts_corr(returns, amount, 20))", "Return-amount correlation"),
    ("vpvolcorr20", "rank(ts_corr(returns, volume, 20))", "Return-volume correlation"),
    ("vpamtvol20", "rank(ts_corr(close, amount, 20))", "Close-amount correlation"),
    ("vp_vol_ret_corr10", "rank(-ts_corr(returns, ts_std(returns,5), 10))", "Ret-vol-of-ret anti-correlation"),

    # --- NEW: Price pattern chars ---
    ("prcnorm20", "rank(close/adv20)", "Close / 20d avg volume (price normalization)"),
    ("prchigh10", "rank(close/ts_max(high,10))", "Close relative to 10d high"),
    ("prclow10", "rank(close/ts_min(low,10))", "Close relative to 10d low"),
    ("vwapdev5", "rank(vwap/close-1)", "VWAP deviation (5d)"),
    ("bbwidth20", "rank((boll_upper(close,20)-boll_lower(close,20))/boll_mid(close,20))", "Bollinger Band width"),
    ("bbpos20", "rank((close-boll_lower(close,20)+1e-8)/(boll_upper(close,20)-boll_lower(close,20)+1e-8))", "BB % position"),

    # --- NEW: Volume pattern chars ---
    ("volsurge5", "rank(volume/ema(volume,5))", "Volume surge (5d)"),
    ("volsurge20", "rank(volume/adv20)", "Volume surge (20d)"),
    ("voldev5", "rank(abs(volume/ema(volume,5)-1))", "Volume deviation"),
    ("ema520", "rank(ema(close,5)/ema(close,20)-1)", "EMA 5/20 cross"),
    ("ema1020", "rank(ema(close,10)/ema(close,20)-1)", "EMA 10/20 cross"),

    # --- NEW: OBV-based chars ---
    ("obvdev20", "rank(obv(close,volume)/ema(obv(close,volume),20)-1)", "OBV deviation"),
    ("obvcorr20", "rank(ts_corr(close, obv(close,volume), 20))", "Close-OBV correlation"),

    # --- NEW: RSI extreme ---
    ("rsiext14", "rank(-abs(rsi(close,14)-50))", "RSI neutral zone"),
    ("rsibull14", "rank(rsi(close,14)-50)", "RSI bullish (high=oversold)"),

    # --- NEW: MACD-derived ---
    ("macd20", "rank(macd(close,20))", "MACD histogram"),
]


def build_expressions() -> list[tuple[str, str, str]]:
    """Returns list of (category, name, expression)."""
    exprs = []

    _CA_VARS = ['if_basis', 'qvix_300', 'pcr_50etf', 'hv_iv_spread']

    # ══════════════════════════════════════════════════
    # 1. CA_V5_PURI: Purified stock chars × CA
    # ══════════════════════════════════════════════════

    # 1a. industry-neutralized amount × CA
    for ca_var in _CA_VARS:
        name = f"{ca_var}_indamt"
        expr = f"(-1)*ts_zscore({ca_var},20)*indneutralize(rank(amount), industry)"
        if _is_new(expr):
            exprs.append(("CA_V5_PURI", name, expr))

    # 1b. Industry-neutralized lowvol × CA
    for ca_var in _CA_VARS[:3]:  # skip hv_iv
        name = f"{ca_var}_indlowvol"
        expr = f"(-1)*ts_zscore({ca_var},20)*indneutralize(rank(-ts_std(returns,20)), industry)"
        if _is_new(expr):
            exprs.append(("CA_V5_PURI", name, expr))

    # 1c. Industry-neutralized mom × CA
    for ca_var in _CA_VARS[:3]:
        name = f"{ca_var}_indmom"
        expr = f"(-1)*ts_zscore({ca_var},20)*indneutralize(rank(ts_mean(returns,20)), industry)"
        if _is_new(expr):
            exprs.append(("CA_V5_PURI", name, expr))

    # 1d. Industry-neutralized strev × CA
    for ca_var in _CA_VARS[:3]:
        name = f"{ca_var}_indstrev"
        expr = f"(-1)*ts_zscore({ca_var},20)*indneutralize(rank(-ts_delta(close,1)/ts_delay(close,1)), industry)"
        if _is_new(expr):
            exprs.append(("CA_V5_PURI", name, expr))

    # 1e. Close-norm × CA (price normalized by 20d avg volume)
    for ca_var in _CA_VARS:
        name = f"{ca_var}_prcnorm"
        expr = f"(-1)*ts_zscore({ca_var},20)*rank(close/adv20)"
        if _is_new(expr):
            exprs.append(("CA_V5_PURI", name, expr))

    # 1f. Vol surge × CA
    for ca_var in _CA_VARS[:2]:  # basis, qvix
        name = f"{ca_var}_volsurge"
        expr = f"(-1)*ts_zscore({ca_var},20)*rank(volume/adv20)"
        if _is_new(expr):
            exprs.append(("CA_V5_PURI", name, expr))

    # ══════════════════════════════════════════════════
    # 2. CA_V5_MULTI: Multi-CA composite
    # ══════════════════════════════════════════════════

    # 2a. Coincidence of extremes — product of z-scores
    multis = [
        ("z_basis_z_qvix_indamt",
         "ts_zscore((-1)*if_basis,20)*ts_zscore((-1)*qvix_300,20)*indneutralize(rank(amount), industry)"),
        ("z_basis_z_pcr_indamt",
         "ts_zscore((-1)*if_basis,20)*ts_zscore((-1)*pcr_50etf,20)*indneutralize(rank(amount), industry)"),
        ("z_qvix_z_pcr_indamt",
         "ts_zscore((-1)*qvix_300,20)*ts_zscore((-1)*pcr_50etf,20)*indneutralize(rank(amount), industry)"),
        ("z_basis_z_hviv_indamt",
         "ts_zscore((-1)*if_basis,20)*ts_zscore((-1)*hv_iv_spread,20)*indneutralize(rank(amount), industry)"),
    ]
    for name, expr in multis:
        if _is_new(expr):
            exprs.append(("CA_V5_MULTI", name, expr))

    # 2b. 3-CA composite (agreement of 3 CA variables)
    for stock_char_expr, sc_name in [
        ("indneutralize(rank(amount), industry)", "indamt"),
        ("rank(amount)", "amount"),
    ]:
        # All bear: basis<0, qvix>mean, pcr>mean
        name = f"allbear3_{sc_name}"
        expr = f"where(if_basis<0 and qvix_300>ts_mean(qvix_300,20) and pcr_50etf>ts_mean(pcr_50etf,20), {stock_char_expr}, -{stock_char_expr})"
        if _is_new(expr):
            exprs.append(("CA_V5_MULTI", name, expr))

        # All bull: basis>0, qvix<mean, pcr<mean
        name = f"allbull3_{sc_name}"
        expr = f"where(if_basis>0 and qvix_300<ts_mean(qvix_300,20) and pcr_50etf<ts_mean(pcr_50etf,20), {stock_char_expr}, -{stock_char_expr})"
        if _is_new(expr):
            exprs.append(("CA_V5_MULTI", name, expr))

    # 2c. Max-extreme CA signal
    for stock_char_expr, sc_name in [
        ("indneutralize(rank(amount), industry)", "indamt"),
        ("rank(close/adv20)", "prcnorm"),
    ]:
        for ca_vars_spec, cv_name in [
            ("if_basis, pcr_50etf, qvix_300", "baspcrqv"),
            ("if_basis, qvix_300, hv_iv_spread", "basqvhv"),
        ]:
            name = f"maxext_{cv_name}_{sc_name}"
            expr = f"(-1)*max(ts_zscore({ca_vars_spec},20), ts_zscore({ca_vars_spec},20), ts_zscore({ca_vars_spec},20))*{stock_char_expr}"
            if _is_new(expr):
                exprs.append(("CA_V5_MULTI", name, expr))

    # 2d. Soft OR — any CA extreme signals bearish or bullish
    for stock_char_expr, sc_name in [
        ("indneutralize(rank(amount), industry)", "indamt"),
    ]:
        name = f"anybear_{sc_name}"
        expr = f"where(if_basis<0 or qvix_300>ts_mean(qvix_300,20) or pcr_50etf>ts_mean(pcr_50etf,20), {stock_char_expr}, -{stock_char_expr})"
        if _is_new(expr):
            exprs.append(("CA_V5_MULTI", name, expr))

        name = f"anybull_{sc_name}"
        expr = f"where(if_basis>0 or qvix_300<ts_mean(qvix_300,20) or pcr_50etf<ts_mean(pcr_50etf,20), {stock_char_expr}, -{stock_char_expr})"
        if _is_new(expr):
            exprs.append(("CA_V5_MULTI", name, expr))

    # ══════════════════════════════════════════════════
    # 3. CA_V5_SMOO: Smooth (non-binary) regime modulation
    # ══════════════════════════════════════════════════

    # 3a. Sigmoid-gated continuous regime blend
    sig_exprs = [
        ("sigmoid_basis_indamt",
         "sigmoid((-1)*ts_zscore(if_basis,20))*indneutralize(rank(amount), industry)"),
        ("sigmoid_qvix_indamt",
         "sigmoid((-1)*ts_zscore(qvix_300,20))*indneutralize(rank(amount), industry)"),
        ("sigmoid_pcr_indamt",
         "sigmoid((-1)*ts_zscore(pcr_50etf,20))*indneutralize(rank(amount), industry)"),
        ("sigmoid_hviv_indamt",
         "sigmoid((-1)*ts_zscore(hv_iv_spread,20))*indneutralize(rank(amount), industry)"),

        # Double sigmoid — average of two regimes
        ("sigmoid_basis_qvix_indamt",
         "(sigmoid((-1)*ts_zscore(if_basis,20)) + sigmoid((-1)*ts_zscore(qvix_300,20)))*indneutralize(rank(amount), industry)/2"),
        ("sigmoid_basis_pcr_indamt",
         "(sigmoid((-1)*ts_zscore(if_basis,20)) + sigmoid((-1)*ts_zscore(pcr_50etf,20)))*indneutralize(rank(amount), industry)/2"),
    ]
    for name, expr in sig_exprs:
        if _is_new(expr):
            exprs.append(("CA_V5_SMOO", name, expr))

    # 3b. 3-way regime (fear / neutral / complacent) with smooth transitions
    # Use sigmoid blend: fear * -amount + neutral * 0 + complacent * amount
    # But expression system doesn't support 3-way natively, so use nested where
    smooth_3way = [
        ("fear_neutral_complacent_indamt",
         "where(ts_zscore(qvix_300,20)>1.5, sigmoid((-1)*ts_zscore(qvix_300,20))*indneutralize(rank(amount), industry), "
         "where(ts_zscore(qvix_300,20)<-1.5, sigmoid(ts_zscore(qvix_300,20))*indneutralize(rank(amount), industry), "
         "0))"),
        ("extreme_only_basis_indamt",
         "where(abs(ts_zscore(if_basis,20))>1.5, ts_zscore((-1)*if_basis,20)*indneutralize(rank(amount), industry), 0)"),
        ("extreme_only_qvix_indamt",
         "where(abs(ts_zscore(qvix_300,20))>1.5, (-1)*ts_zscore(qvix_300,20)*indneutralize(rank(amount), industry), 0)"),
        ("extreme_only_pcr_indamt",
         "where(abs(ts_zscore(pcr_50etf,20))>1.5, (-1)*ts_zscore(pcr_50etf,20)*indneutralize(rank(amount), industry), 0)"),
        ("extreme_only_hviv_indamt",
         "where(abs(ts_zscore(hv_iv_spread,20))>1.5, (-1)*ts_zscore(hv_iv_spread,20)*indneutralize(rank(amount), industry), 0)"),
    ]
    for name, expr in smooth_3way:
        if _is_new(expr):
            exprs.append(("CA_V5_SMOO", name, expr))

    # 3c. Power-transformed CA (compress mild, amplify extreme)
    power_exprs = [
        ("p3_basis_indamt", "sign_power(ts_zscore((-1)*if_basis,20),3)*indneutralize(rank(amount), industry)"),
        ("p3_qvix_indamt", "sign_power(ts_zscore((-1)*qvix_300,20),3)*indneutralize(rank(amount), industry)"),
        ("p3_pcr_indamt", "sign_power(ts_zscore((-1)*pcr_50etf,20),3)*indneutralize(rank(amount), industry)"),
        ("p3_hviv_indamt", "sign_power(ts_zscore((-1)*hv_iv_spread,20),3)*indneutralize(rank(amount), industry)"),
        # P3 with amount (original)
        ("p3_basis_amount", "sign_power(ts_zscore((-1)*if_basis,20),3)*rank(amount)"),
        ("p3_qvix_amount", "sign_power(ts_zscore((-1)*qvix_300,20),3)*rank(amount)"),
    ]
    for name, expr in power_exprs:
        if _is_new(expr):
            exprs.append(("CA_V5_SMOO", name, expr))

    # ══════════════════════════════════════════════════
    # 4. CA_V5_DEEP: CA × stock-level volume-price patterns
    # ══════════════════════════════════════════════════

    # 4a. CA × return-amount correlation
    for ca_var in _CA_VARS:
        name = f"{ca_var}_vpretcorr"
        expr = f"(-1)*ts_zscore({ca_var},20)*rank(ts_corr(returns, amount, 20))"
        if _is_new(expr):
            exprs.append(("CA_V5_DEEP", name, expr))

    # 4b. CA × return-volume correlation
    for ca_var in _CA_VARS[:2]:
        name = f"{ca_var}_vpvolcorr"
        expr = f"(-1)*ts_zscore({ca_var},20)*rank(ts_corr(returns, volume, 20))"
        if _is_new(expr):
            exprs.append(("CA_V5_DEEP", name, expr))

    # 4c. CA × close-amount correlation
    for ca_var in _CA_VARS[:2]:
        name = f"{ca_var}_vpamtcorr"
        expr = f"(-1)*ts_zscore({ca_var},20)*rank(ts_corr(close, amount, 20))"
        if _is_new(expr):
            exprs.append(("CA_V5_DEEP", name, expr))

    # 4d. CA × Bollinger band position
    for ca_var in _CA_VARS:
        name = f"{ca_var}_bbpos"
        expr = f"(-1)*ts_zscore({ca_var},20)*rank((close-boll_lower(close,20)+1e-8)/(boll_upper(close,20)-boll_lower(close,20)+1e-8))"
        if _is_new(expr):
            exprs.append(("CA_V5_DEEP", name, expr))

    # 4e. CA × EMA cross
    for ca_var in _CA_VARS[:2]:
        name = f"{ca_var}_ema520"
        expr = f"(-1)*ts_zscore({ca_var},20)*rank(ema(close,5)/ema(close,20)-1)"
        if _is_new(expr):
            exprs.append(("CA_V5_DEEP", name, expr))

    # 4f. CA × OBV correlation
    for ca_var in _CA_VARS[:2]:
        name = f"{ca_var}_obvcorr"
        expr = f"(-1)*ts_zscore({ca_var},20)*rank(ts_corr(close, obv(close,volume), 20))"
        if _is_new(expr):
            exprs.append(("CA_V5_DEEP", name, expr))

    # 4g. CA × RSI extreme
    for ca_var in _CA_VARS[:2]:
        name = f"{ca_var}_rsibull"
        expr = f"(-1)*ts_zscore({ca_var},20)*rank(rsi(close,14)-50)"
        if _is_new(expr):
            exprs.append(("CA_V5_DEEP", name, expr))

    # ══════════════════════════════════════════════════
    # 5. CA_V5_HYBR: Hybrid best patterns × new chars + refinements
    # ══════════════════════════════════════════════════

    # 5a. v4 top patterns with indneutralized stock chars
    # fear_amount: where(qvix>1.5*mean AND hv_iv>0, rank(-amount), rank(amount))
    hybrid_patterns = [
        # fear with indamt
        ("fear_indamt",
         "where(qvix_300>1.5*ts_mean(qvix_300,20) and hv_iv_spread>0, -indneutralize(rank(amount), industry), indneutralize(rank(amount), industry))"),
        # complacent with indamt
        ("complacent_indamt",
         "where(qvix_300<0.8*ts_mean(qvix_300,20) and hv_iv_spread<0, indneutralize(rank(amount), industry), -indneutralize(rank(amount), industry))"),
        # drawdown with indamt
        ("drawdown_indamt",
         "where(if_basis < ts_min(if_basis,20), indneutralize(rank(amount), industry), -indneutralize(rank(amount), industry))"),
        # rank_basis with indamt
        ("rankbasis_indamt", "(-1)*ts_rank(if_basis,20)*indneutralize(rank(amount), industry)"),
        # rank_qvix with indamt
        ("rankqvix_indamt", "(-1)*ts_rank(qvix_300,20)*indneutralize(rank(amount), industry)"),
    ]
    for name, expr in hybrid_patterns:
        if _is_new(expr):
            exprs.append(("CA_V5_HYBR", name, expr))

    # 5b. v4 top patterns with prcnorm (close/adv20) instead of amount
    hybrid_patterns2 = [
        ("fear_prcnorm",
         "where(qvix_300>1.5*ts_mean(qvix_300,20) and hv_iv_spread>0, -rank(close/adv20), rank(close/adv20))"),
        ("complacent_prcnorm",
         "where(qvix_300<0.8*ts_mean(qvix_300,20) and hv_iv_spread<0, rank(close/adv20), -rank(close/adv20))"),
        ("drawdown_prcnorm",
         "where(if_basis < ts_min(if_basis,20), rank(close/adv20), -rank(close/adv20))"),
        ("rankbasis_prcnorm", "(-1)*ts_rank(if_basis,20)*rank(close/adv20)"),
        ("bearpanic_prcnorm",
         "where(if_basis<0 and qvix_300>1.5*ts_mean(qvix_300,20), -rank(close/adv20), rank(close/adv20))"),
    ]
    for name, expr in hybrid_patterns2:
        if _is_new(expr):
            exprs.append(("CA_V5_HYBR", name, expr))

    # 5c. v4 top patterns with return-amount correlation
    hybrid_patterns3 = [
        ("fear_vpretcorr",
         "where(qvix_300>1.5*ts_mean(qvix_300,20) and hv_iv_spread>0, -rank(ts_corr(returns, amount, 20)), rank(ts_corr(returns, amount, 20)))"),
        ("complacent_vpretcorr",
         "where(qvix_300<0.8*ts_mean(qvix_300,20) and hv_iv_spread<0, rank(ts_corr(returns, amount, 20)), -rank(ts_corr(returns, amount, 20)))"),
        ("drawdown_vpretcorr",
         "where(if_basis < ts_min(if_basis,20), rank(ts_corr(returns, amount, 20)), -rank(ts_corr(returns, amount, 20)))"),
    ]
    for name, expr in hybrid_patterns3:
        if _is_new(expr):
            exprs.append(("CA_V5_HYBR", name, expr))

    # 5d. v3 top patterns with new stock chars
    # bear_panic_amount: where(basis<0 AND qvix>1.5*mean, rank(-amount), rank(amount))
    # bull_euphoria_amount: where(basis>0 AND qvix<0.8*mean, rank(amount), rank(-amount))
    hybrid_v3 = [
        ("bearpanic_indamt",
         "where(if_basis<0 and qvix_300>1.5*ts_mean(qvix_300,20), -indneutralize(rank(amount), industry), indneutralize(rank(amount), industry))"),
        ("bulleuphoria_indamt",
         "where(if_basis>0 and qvix_300<0.8*ts_mean(qvix_300,20), indneutralize(rank(amount), industry), -indneutralize(rank(amount), industry))"),
        ("pcr50_x_indamt", "pcr_50etf*indneutralize(rank(amount), industry)"),
        ("if_minus_ih_indamt", "(-1)*abs(if_basis-ih_basis)*indneutralize(rank(amount), industry)"),
        ("if_minus_ic_indamt", "(-1)*abs(if_basis-if_basis_csi500)*indneutralize(rank(amount), industry)"),
        ("basis_neg_qvix_high_indamt",
         "where(if_basis<0 and qvix_300>ts_mean(qvix_300,20), -indneutralize(rank(amount), industry), indneutralize(rank(amount), industry))"),
        # v3 pcr_extreme with indamt
        ("pcr_extreme_indamt",
         "where(pcr_50etf > ts_mean(pcr_50etf,20)+2*ts_std(pcr_50etf,20), -indneutralize(rank(amount), industry), indneutralize(rank(amount), industry))"),
    ]
    for name, expr in hybrid_v3:
        if _is_new(expr):
            exprs.append(("CA_V5_HYBR", name, expr))

    # 5e. Multi-characteristic the best regime patterns (stack multiple stock chars)
    # Instead of single char, blend indamt + indlowvol based on CA regime confidence
    hybrid_multichar = [
        # fear regime → short amount + high quality (low vol)
        ("fear_amt_lv",
         "where(qvix_300>1.5*ts_mean(qvix_300,20) and hv_iv_spread>0, "
         "(-indneutralize(rank(amount), industry)-indneutralize(rank(-ts_std(returns,20)), industry))/2, "
         "(indneutralize(rank(amount), industry)+indneutralize(rank(-ts_std(returns,20)), industry))/2)"),
        # bull regime → long amount + momentum
        ("bull_amt_mom",
         "where(if_basis>0 and qvix_300<0.8*ts_mean(qvix_300,20), "
         "(indneutralize(rank(amount), industry)+indneutralize(rank(ts_mean(returns,20)), industry))/2, "
         "(-indneutralize(rank(amount), industry)-indneutralize(rank(ts_mean(returns,20)), industry))/2)"),
        # drawdown → only care about low vol (safe haven)
        ("drawdown_lv",
         "where(if_basis < ts_min(if_basis,20), indneutralize(rank(-ts_std(returns,20)), industry), -indneutralize(rank(-ts_std(returns,20)), industry))"),
    ]
    for name, expr in hybrid_multichar:
        if _is_new(expr):
            exprs.append(("CA_V5_HYBR", name, expr))

    # 5f. CA momentum × stock char (not just level)
    ca_momentum = [
        # basis momentum (1d change) → direction matters
        ("basis_d1_indamt", "ts_delta(if_basis,1)*indneutralize(rank(amount), industry)"),
        ("basis_d5_indamt", "ts_delta(if_basis,5)*indneutralize(rank(amount), industry)"),
        ("qvix_d1_indamt", "(-1)*ts_delta(qvix_300,1)*indneutralize(rank(amount), industry)"),
        ("qvix_d5_indamt", "(-1)*ts_delta(qvix_300,5)*indneutralize(rank(amount), industry)"),
        ("pcr_d1_indamt", "(-1)*ts_delta(pcr_50etf,1)*indneutralize(rank(amount), industry)"),
        # Basis acceleration (2nd derivative)
        ("basis_accel_indamt", "(-1)*ts_delta(ts_delta(if_basis,5),5)*indneutralize(rank(amount), industry)"),
        ("qvix_accel_indamt", "(-1)*ts_delta(ts_delta(qvix_300,5),5)*indneutralize(rank(amount), industry)"),
        # CA momentum and level combo
        ("basis_d1pos_and_negz_indamt",
         "where(ts_delta(if_basis,1)>0 and if_basis<0, -indneutralize(rank(amount), industry), "
         "where(ts_delta(if_basis,1)<0 and if_basis>0, indneutralize(rank(amount), industry), 0))"),
    ]
    for name, expr in ca_momentum:
        if _is_new(expr):
            exprs.append(("CA_V5_HYBR", name, expr))

    # 5g. TS rank of CA var × new stock chars (beyond amount)
    tsrank_newchars = [
        ("rankbasis_vpretcorr", "(-1)*ts_rank(if_basis,20)*rank(ts_corr(returns, amount, 20))"),
        ("rankbasis_bbpos", "(-1)*ts_rank(if_basis,20)*rank((close-boll_lower(close,20)+1e-8)/(boll_upper(close,20)-boll_lower(close,20)+1e-8))"),
        ("rankbasis_ema520", "(-1)*ts_rank(if_basis,20)*rank(ema(close,5)/ema(close,20)-1)"),
        ("rankqvix_vpretcorr", "(-1)*ts_rank(qvix_300,20)*rank(ts_corr(returns, amount, 20))"),
        ("rankqvix_bbpos", "(-1)*ts_rank(qvix_300,20)*rank((close-boll_lower(close,20)+1e-8)/(boll_upper(close,20)-boll_lower(close,20)+1e-8))"),
        ("rankpcr_vpretcorr", "(-1)*ts_rank(pcr_50etf,20)*rank(ts_corr(returns, amount, 20))"),
        ("rankpcr_bbpos", "(-1)*ts_rank(pcr_50etf,20)*rank((close-boll_lower(close,20)+1e-8)/(boll_upper(close,20)-boll_lower(close,20)+1e-8))"),
    ]
    for name, expr in tsrank_newchars:
        if _is_new(expr):
            exprs.append(("CA_V5_HYBR", name, expr))

    # 5h. Pure new: CA × ema/obv etc.
    pure_new = [
        ("basis_obvcorr", "(-1)*ts_zscore(if_basis,20)*rank(ts_corr(close, obv(close,volume), 20))"),
        ("qvix_obvcorr", "(-1)*ts_zscore(qvix_300,20)*rank(ts_corr(close, obv(close,volume), 20))"),
        ("basis_volsurge", "(-1)*ts_zscore(if_basis,20)*rank(volume/adv20)"),
        ("qvix_volsurge", "(-1)*ts_zscore(qvix_300,20)*rank(volume/adv20)"),
    ]
    for name, expr in pure_new:
        if _is_new(expr):
            exprs.append(("CA_V5_HYBR", name, expr))

    # 5i. Opposite-regime char combo: switch stock chars based on CA
    opp_regime = [
        ("regime_amt_vs_lv",
         "where(if_basis<0 and qvix_300>ts_mean(qvix_300,20), indneutralize(rank(-ts_std(returns,20)), industry), indneutralize(rank(amount), industry))"),
        ("regime_mom_vs_strev",
         "where(if_basis>0, indneutralize(rank(ts_mean(returns,20)), industry), indneutralize(rank(-ts_delta(close,1)/ts_delay(close,1)), industry))"),
    ]
    for name, expr in opp_regime:
        if _is_new(expr):
            exprs.append(("CA_V5_HYBR", name, expr))

    return exprs


# ═══ 5. OUTPUT (similar to v4) ═══

def print_results(results: list[dict], pool: str, top_overall: int = 40):
    if not results:
        return
    df_r = pd.DataFrame(results)

    print(f"\n{'='*80}")
    print(f"  OVERALL (avg |IC|) — {pool}")
    print(f"{'='*80}")
    agg = df_r.groupby("expression")["mean_ic_abs"].mean().sort_values(ascending=False).head(top_overall)
    for expr in agg.index:
        sub = df_r[df_r["expression"] == expr]
        name = sub["name"].iloc[0] if "name" in sub.columns else expr[:30]
        horizons = ",".join(str(h) for h in sorted(sub["horizon"].values))
        print(f"  {name:50s} {agg[expr]:.4f}   [{horizons}]")

    print(f"\n{'='*80}")
    print(f"  BEST PER CATEGORY")
    print(f"{'='*80}")
    for cat in sorted(df_r["category"].unique()):
        cdf = df_r[df_r["category"] == cat]
        best = cdf.loc[cdf["mean_ic_abs"].idxmax()]
        print(f"  {cat:20s}: IC={best['mean_ic']:+7.4f} IR={best['ic_ir']:5.2f} h={best['horizon']}d | {best.get('name', best['expression'][:60])}")

    print(f"\n{'='*80}")
    print(f"  TOP BY IC_IR")
    print(f"{'='*80}")
    top_ir = df_r.sort_values("ic_ir", ascending=False).head(20)
    for _, r in top_ir.iterrows():
        print(f"  {r.get('name', r['expression'][:42]):45s} {r['ic_ir']:6.2f} {r['mean_ic']:+8.4f} {r['horizon']:3d}d")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi500")
    parser.add_argument("--start-date", default="2015-01-01")
    parser.add_argument("--end-date", default="2025-12-31")
    parser.add_argument("--horizons", nargs="+", type=int, default=[5, 10, 20])
    parser.add_argument("--top-overall", type=int, default=50)
    parser.add_argument("--output", default="output/mine_v5_csi500.csv")
    parser.add_argument("--category", default=None)
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("Cross-Asset Factor Mining v5 — Break the IC~0.07 ceiling")
    logger.info("  Pool:      %s", args.pool)
    logger.info("  Date:      %s ~ %s", args.start_date, args.end_date)
    logger.info("  Horizons:  %s", args.horizons)

    _load_v3_expressions()

    df = load_data(args.pool, args.start_date, args.end_date)
    df = merge_industry(df)
    if len(df) < 100:
        logger.error("Insufficient data loaded")
        return
    df = add_forward_returns(df, args.horizons)

    all_exprs = build_expressions()
    logger.info("Built %d candidate expressions", len(all_exprs))

    if args.category:
        all_exprs = [e for e in all_exprs if e[0] == args.category]
        logger.info("Filtered to category: %s (%d)", args.category, len(all_exprs))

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
            logger.info("  [%d/%d] %s: %d horizons OK, best IC=%+.4f IR=%.2f (%.1fs)",
                        idx + 1, total, name, len(results),
                        best_ic["mean_ic"], best_ic["ic_ir"], dt)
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
