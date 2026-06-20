#!/usr/bin/env python3
"""
Cross-Asset Factor Mining v6 — 跨资产 + 分析师预期差 + 行为金融

v4 ceiling: IC~0.07 using cross-asset × amount patterns
v6 strategy: NEW data dimensions to break through

Three research directions:
  1. 跨资产 (CA_V6_XASSET): Refined cross-asset patterns — continuous weights,
     multi-CA composites, CA momentum, non-linear transforms
  2. 分析师预期差 (CA_V6_GAP): Valuation-based expectation gap proxies
     PE×CA, PB deviation, turnover×valuation mismatches
  3. 行为金融 (CA_V6_BEHAV): Investor behavior — big order flow, margin trading,
     turnover anomalies, price-volume divergence

Plus composites combining all three directions (CA_V6_COMP)

Data dimensions added:
  - daily_basic: pe, pb, total_mv, circ_mv, turnover_rate_f, volume_ratio, limit_status
  - moneyflow: buy_lg_amount, sell_lg_amount, net_mf_amount, net_mf_vol
  - margin_detail: rzye (margin balance), rzmre (margin buy)

Usage:
    .venv/bin/python scripts/mine_cross_asset_v6.py --pool csi500 --output output/mine_v6_csi500.csv
    .venv/bin/python scripts/mine_cross_asset_v6.py --pool csi500 --output output/mine_v6_csi500.csv --category CA_V6_XASSET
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
logger = logging.getLogger("mine_cross_asset_v6")

from qsearch.lib.expression import compute_factor_values, normalize_expression
from qsearch.data.provider import DataProvider


# ═══ 1. DATA LOADING ═══

def load_data(pool: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Load price + cross-asset + daily_basic + moneyflow + margin_detail."""
    dp = DataProvider(cache_dir="data")

    logger.info("Loading %s %s~%s ...", pool, start_date, end_date)
    t0 = time.time()

    # Step 1: Basic price data + cross-asset (as in v4/v5)
    df = dp.load_price_data(pool, start_date, end_date)
    logger.info("Loaded base: %d rows, %d stocks, %d dates (%.1fs)",
                len(df), df["stock_code"].nunique(), df["trade_date"].nunique(),
                time.time() - t0)

    if len(df) < 100:
        logger.error("Insufficient data loaded")
        return df

    # Step 2: Merge daily_basic (pe, pb, total_mv, circ_mv, turnover_rate_f, volume_ratio)
    t1 = time.time()
    try:
        basic_df = _load_tushare_parquet_dir("daily_basic", start_date, end_date)
        if len(basic_df) > 0:
            keep_cols = ["stock_code", "trade_date", "pe", "pb", "total_mv", "circ_mv",
                         "turnover_rate_f", "volume_ratio"]
            available = [c for c in keep_cols if c in basic_df.columns]
            df = df.merge(basic_df[available], on=["stock_code", "trade_date"], how="left")
            logger.info("  Merged daily_basic: %d cols (%.1fs)", len(available), time.time() - t1)
    except Exception as e:
        logger.warning("  daily_basic merge failed: %s", e)

    # Step 3: Merge moneyflow
    t2 = time.time()
    try:
        flow_df = _load_tushare_parquet_dir("moneyflow", start_date, end_date)
        if len(flow_df) > 0:
            flow_cols = [c for c in flow_df.columns if c not in ("stock_code", "trade_date")]
            df = df.merge(flow_df, on=["stock_code", "trade_date"], how="left")
            # Compute big_order_net_pct
            if all(c in df.columns for c in ["buy_lg_amount", "sell_lg_amount", "amount"]):
                big_net = (df["buy_lg_amount"].fillna(0) - df["sell_lg_amount"].fillna(0))
                # Add extra large order
                if "buy_elg_amount" in df.columns and "sell_elg_amount" in df.columns:
                    big_net += df["buy_elg_amount"].fillna(0) - df["sell_elg_amount"].fillna(0)
                df["big_order_net_pct"] = big_net / df["amount"].replace(0, np.nan) * 100
                df["big_order_net_pct"] = df["big_order_net_pct"].clip(-100, 100)
                flow_cols.append("big_order_net_pct")
            logger.info("  Merged moneyflow: %d cols (%.1fs)", len(flow_cols), time.time() - t2)
    except Exception as e:
        logger.warning("  moneyflow merge failed: %s", e)

    # Step 4: Merge margin_detail
    t3 = time.time()
    try:
        margin_df = _load_tushare_parquet_dir("margin_detail", start_date, end_date)
        if len(margin_df) > 0:
            margin_cols = [c for c in margin_df.columns if c not in ("stock_code", "trade_date")]
            df = df.merge(margin_df, on=["stock_code", "trade_date"], how="left")
            # Compute margin intensity (rzye / total_mv)
            if "rzye" in df.columns and "total_mv" in df.columns:
                df["margin_intensity"] = df["rzye"] / df["total_mv"].replace(0, np.nan) * 100
                df["margin_intensity"] = df["margin_intensity"].clip(0, 100)
                margin_cols.append("margin_intensity")
            # Compute margin change
            if "rzye" in df.columns and "stock_code" in df.columns:
                df = df.sort_values(["stock_code", "trade_date"])
                df["rzye_chg_5d"] = df.groupby("stock_code")["rzye"].transform(
                    lambda x: x.pct_change(periods=5)
                )
                margin_cols.append("rzye_chg_5d")
            logger.info("  Merged margin_detail: %d cols (%.1fs)", len(margin_cols), time.time() - t3)
    except Exception as e:
        logger.warning("  margin_detail merge failed: %s", e)

    logger.info("Final DataFrame: %d rows, %d columns", len(df), len(df.columns))
    return df


def _load_tushare_parquet_dir(api_name: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Load all stock parquet files from a tushare API directory and concatenate."""
    data_dir = Path("data") / "tushare" / api_name
    if not data_dir.exists():
        logger.warning("Tushare dir %s not found", data_dir)
        return pd.DataFrame()

    parts = []
    for fpath in sorted(data_dir.glob("*.parquet")):
        try:
            pdf = pd.read_parquet(fpath)
            if pdf.empty:
                continue
            if "trade_date" in pdf.columns:
                pdf["trade_date"] = pd.to_datetime(pdf["trade_date"])
                if start_date:
                    pdf = pdf[pdf["trade_date"] >= pd.Timestamp(start_date)]
                if end_date:
                    pdf = pdf[pdf["trade_date"] <= pd.Timestamp(end_date)]
            if len(pdf) > 0:
                parts.append(pdf)
        except Exception as e:
            logger.debug("  Failed to load %s: %s", fpath.name, e)

    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def add_forward_returns(df: pd.DataFrame, horizons: list[int]) -> pd.DataFrame:
    df = df.sort_values(["stock_code", "trade_date"]).copy()
    for h in horizons:
        col = f"ret_{h}d"
        if col not in df.columns:
            df[col] = df.groupby("stock_code")["close"].pct_change(periods=-h).shift(-h)
    return df


# ═══ 2. IC COMPUTATION (same as v4/v5) ═══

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

        results.append({
            "expression": expr, "horizon": h, "n_days": len(ic_by_date),
            "mean_ic": round(mean_ic, 5), "std_ic": round(std_ic, 5),
            "ic_ir": round(ic_ir, 3), "pos_pct": round(pos_pct, 3),
            "t_stat": round(t_stat, 3), "mean_ic_abs": round(abs(mean_ic), 5),
        })
    return results


# ═══ 3. DEDUP against v3/v4/v5 ═══

KNOWN_EXPRESSIONS = set()
def _load_known_expressions():
    global KNOWN_EXPRESSIONS
    for suffix in ['v3', 'v4', 'v5']:
        v_path = Path(__file__).resolve().parent.parent / "output" / f"mine_{suffix}_csi500.csv"
        if v_path.exists():
            v_df = pd.read_csv(v_path)
            for expr in v_df["expression"].unique():
                KNOWN_EXPRESSIONS.add(normalize_expression(str(expr)))
    logger.info("Loaded %d known expressions for dedup", len(KNOWN_EXPRESSIONS))

def _is_new(expr: str) -> bool:
    norm = normalize_expression(expr)
    return norm not in KNOWN_EXPRESSIONS


# ═══ 4. EXPRESSION DEFINITIONS ═══

# Cross-asset variables (shorthand)
_CA_VARS = ['if_basis', 'qvix_300', 'pcr_50etf', 'hv_iv_spread']
# CA vars without hv_iv (for markets where hv_iv is limited)
_CA_VARS2 = ['if_basis', 'qvix_300', 'pcr_50etf']

# Helper: CA z-score with bearish sign
def _zca(ca_var: str, window: int = 20) -> str:
    return f"ts_zscore((-1)*{ca_var},{window})"


def build_expressions() -> list[tuple[str, str, str]]:
    """Returns list of (category, name, expression)."""
    exprs = []

    # ════════════════════════════════════════════════════════════
    # CA_V6_XASSET: 跨资产 — Refined cross-asset patterns
    # ════════════════════════════════════════════════════════════

    # 1a. CA × turnover_rate_f (换手率 as sentiment proxy)
    for ca_var in _CA_VARS:
        name = f"{ca_var}_turnover"
        expr = f"(-1)*ts_zscore({ca_var},20)*rank(turnover_rate_f)"
        if _is_new(expr):
            exprs.append(("CA_V6_XASSET", name, expr))

    # 1b. Continuous sigmoid-gated turnover (instead of binary switch)
    for ca_var in _CA_VARS2:
        name = f"sigmoid_{ca_var}_turnover"
        expr = f"sigmoid((-1)*ts_zscore({ca_var},20))*rank(turnover_rate_f)"
        if _is_new(expr):
            exprs.append(("CA_V6_XASSET", name, expr))

    # 1c. CA momentum × price momentum
    for ca_var in _CA_VARS2:
        name = f"{ca_var}_mom20"
        expr = f"(-1)*ts_delta({ca_var},5)*rank(ts_mean(returns,20))"
        if _is_new(expr):
            exprs.append(("CA_V6_XASSET", name, expr))

    # 1d. CA z-score sign_power (amplify extreme, compress mild)
    for ca_var in _CA_VARS2:
        for stock_char, sc_name in [("turnover_rate_f", "turnover"), ("volume/adv20", "volsurge")]:
            name = f"p3_{ca_var}_{sc_name}"
            expr = f"sign_power(ts_zscore((-1)*{ca_var},20),3)*rank({stock_char})"
            if _is_new(expr):
                exprs.append(("CA_V6_XASSET", name, expr))

    # 1e. CA relative value (divergence between CA variables × turnover)
    ca_pairs = [("if_basis", "qvix_300"), ("if_basis", "pcr_50etf"), ("qvix_300", "pcr_50etf")]
    for ca1, ca2 in ca_pairs:
        name = f"div_{ca1}_{ca2}_turnover"
        expr = f"(-1)*ts_zscore({ca1}-{ca2},20)*rank(turnover_rate_f)"
        if _is_new(expr):
            exprs.append(("CA_V6_XASSET", name, expr))

    # 1f. Multi-horizon CA (short + long CA signal)
    for ca_var in _CA_VARS2[:2]:
        name = f"mh_{ca_var}_turnover"
        expr = f"(ts_zscore((-1)*{ca_var},5)+ts_zscore((-1)*{ca_var},20))*rank(turnover_rate_f)/2"
        if _is_new(expr):
            exprs.append(("CA_V6_XASSET", name, expr))

    # ════════════════════════════════════════════════════════════
    # CA_V6_VALU: 跨资产 × 估值 — Cross-asset × Valuation
    # ════════════════════════════════════════════════════════════

    # 2a. PE × CA regime: high-PE stocks more sensitive to bearish CA
    for ca_var in _CA_VARS:
        name = f"{ca_var}_pe"
        expr = f"(-1)*ts_zscore({ca_var},20)*rank(pe)"
        if _is_new(expr):
            exprs.append(("CA_V6_VALU", name, expr))

    # 2b. PB × CA regime
    for ca_var in _CA_VARS:
        name = f"{ca_var}_pb"
        expr = f"(-1)*ts_zscore({ca_var},20)*rank(pb)"
        if _is_new(expr):
            exprs.append(("CA_V6_VALU", name, expr))

    # 2c. Binary regime switch: in fear × high PE is bad
    name = "fear_highest_pe"
    expr = "where(qvix_300>1.5*ts_mean(qvix_300,20), rank(-pe), rank(pe))"
    if _is_new(expr):
        exprs.append(("CA_V6_VALU", name, expr))

    # 2d. Bear market × value stocks (low PE) are safer
    name = "bear_value_pe"
    expr = "where(if_basis<0, rank(-pe), rank(pe))"
    if _is_new(expr):
        exprs.append(("CA_V6_VALU", name, expr))

    # 2e. Bull × growth (high PE)
    name = "bull_growth_pe"
    expr = "where(if_basis>0, rank(pe), rank(-pe))"
    if _is_new(expr):
        exprs.append(("CA_V6_VALU", name, expr))

    # 2f. CA × (PE - pb) spread — valuation mismatch
    for ca_var in _CA_VARS2:
        name = f"{ca_var}_pepb_spread"
        expr = f"(-1)*ts_zscore({ca_var},20)*rank(zscore(pe)-zscore(pb))"
        if _is_new(expr):
            exprs.append(("CA_V6_VALU", name, expr))

    # 2g. CA × circ_mv (流通市值 as size factor)
    for ca_var in _CA_VARS:
        name = f"{ca_var}_circmv"
        expr = f"(-1)*ts_zscore({ca_var},20)*rank(-circ_mv)"
        if _is_new(expr):
            exprs.append(("CA_V6_VALU", name, expr))

    # 2h. CA × PE/turnover (valuation-heated stocks)
    for ca_var in _CA_VARS2:
        name = f"{ca_var}_pe_turnover"
        expr = f"(-1)*ts_zscore({ca_var},20)*rank(pe*zscore(turnover_rate_f))"
        if _is_new(expr):
            exprs.append(("CA_V6_VALU", name, expr))

    # ════════════════════════════════════════════════════════════
    # CA_V6_MFLO: 跨资产 × 资金流 — Cross-asset × Money Flow
    # ════════════════════════════════════════════════════════════

    # 3a. CA × big_order_net_pct — smart money during CA regimes
    for ca_var in _CA_VARS:
        name = f"{ca_var}_bigorder"
        expr = f"(-1)*ts_zscore({ca_var},20)*rank(big_order_net_pct)"
        if _is_new(expr):
            exprs.append(("CA_V6_MFLO", name, expr))

    # 3b. CA × net_mf_amount
    for ca_var in _CA_VARS:
        name = f"{ca_var}_netmf"
        expr = f"(-1)*ts_zscore({ca_var},20)*rank(net_mf_amount)"
        if _is_new(expr):
            exprs.append(("CA_V6_MFLO", name, expr))

    # 3c. Binary: fear + big order outflow = worst
    name = "fear_outflow"
    expr = "where(qvix_300>1.5*ts_mean(qvix_300,20) and big_order_net_pct<0, -rank(turnover_rate_f), rank(turnover_rate_f))"
    if _is_new(expr):
        exprs.append(("CA_V6_MFLO", name, expr))

    # 3d. Binary: bull + big order inflow = best
    name = "bull_inflow"
    expr = "where(if_basis>0 and big_order_net_pct>0, rank(turnover_rate_f), -rank(turnover_rate_f))"
    if _is_new(expr):
        exprs.append(("CA_V6_MFLO", name, expr))

    # 3e. Net money flow momentum × CA
    for ca_var in _CA_VARS2:
        name = f"{ca_var}_netmf_mom"
        expr = f"(-1)*ts_zscore({ca_var},20)*rank(ts_delta(net_mf_amount,5))"
        if _is_new(expr):
            exprs.append(("CA_V6_MFLO", name, expr))

    # 3f. Big order × turnover (consensus indicator)
    name = "bigorder_turnover"
    expr = "rank(big_order_net_pct * zscore(turnover_rate_f))"
    if _is_new(expr):
        exprs.append(("CA_V6_MFLO", name, expr))

    # ════════════════════════════════════════════════════════════
    # CA_V6_MARG: 跨资产 × 融资融券 — Cross-asset × Margin Trading
    # ════════════════════════════════════════════════════════════

    # 4a. CA × margin_intensity (rzye/circ_mv)
    for ca_var in _CA_VARS:
        name = f"{ca_var}_margin_intensity"
        expr = f"(-1)*ts_zscore({ca_var},20)*rank(margin_intensity)"
        if _is_new(expr):
            exprs.append(("CA_V6_MARG", name, expr))

    # 4b. CA × rzye_chg_5d (margin balance momentum)
    for ca_var in _CA_VARS2:
        name = f"{ca_var}_rzye_chg"
        expr = f"(-1)*ts_zscore({ca_var},20)*rank(rzye_chg_5d)"
        if _is_new(expr):
            exprs.append(("CA_V6_MARG", name, expr))

    # 4c. Pure: margin intensity × turnover (leverage + activity)
    name = "margin_turnover"
    expr = "rank(zscore(margin_intensity) * zscore(turnover_rate_f))"
    if _is_new(expr):
        exprs.append(("CA_V6_MARG", name, expr))

    # 4d. Binary: fear + high margin = forced selling risk
    name = "fear_high_margin"
    expr = "where(qvix_300>1.5*ts_mean(qvix_300,20) and margin_intensity>ts_mean(margin_intensity,20), -rank(turnover_rate_f), rank(turnover_rate_f))"
    if _is_new(expr):
        exprs.append(("CA_V6_MARG", name, expr))

    # 4e. Margin deleveraging signal
    name = "margin_delever"
    expr = "where(rzye_chg_5d<-0.05 and if_basis<0, -rank(turnover_rate_f), rank(turnover_rate_f))"
    if _is_new(expr):
        exprs.append(("CA_V6_MARG", name, expr))

    # ════════════════════════════════════════════════════════════
    # CA_V6_BEHAV: 行为金融 — Behavioral Finance (Pure)
    # ════════════════════════════════════════════════════════════

    # 5a. Volume ratio anomaly (volume_ratio >> 1 = abnormal volume)
    name = "vol_ratio_anomaly"
    expr = "rank(-abs(volume_ratio-1))"
    if _is_new(expr):
        exprs.append(("CA_V6_BEHAV", name, expr))

    # 5b. Turnover × volume_ratio (attention × volume anomaly)
    name = "turnover_volratio"
    expr = "rank(zscore(turnover_rate_f) * zscore(-abs(volume_ratio-1)))"
    if _is_new(expr):
        exprs.append(("CA_V6_BEHAV", name, expr))

    # 5c. Price-volume divergence (vpd function)
    name = "vpd_divergence"
    expr = "rank(-vpd(close, volume, 10))"
    if _is_new(expr):
        exprs.append(("CA_V6_BEHAV", name, expr))

    # 5d. Big order × margin (smart money + leverage)
    name = "smart_leverage"
    expr = "rank(zscore(big_order_net_pct) * zscore(-margin_intensity))"
    if _is_new(expr):
        exprs.append(("CA_V6_BEHAV", name, expr))

    # 5e. Turnover mean reversion (high turnover → revert)
    name = "turnover_rev_20"
    expr = "rank(-ts_delta(turnover_rate_f, 20))"
    if _is_new(expr):
        exprs.append(("CA_V6_BEHAV", name, expr))

    # 5f. Big order net flow × vol ratio (smart money during volume spikes)
    name = "smart_money_volspike"
    expr = "rank(zscore(big_order_net_pct) * zscore(volume_ratio))"
    if _is_new(expr):
        exprs.append(("CA_V6_BEHAV", name, expr))

    # 5g. CA × attention (volume_ratio as attention proxy)
    for ca_var in _CA_VARS2:
        name = f"{ca_var}_volratio"
        expr = f"(-1)*ts_zscore({ca_var},20)*rank(volume_ratio)"
        if _is_new(expr):
            exprs.append(("CA_V6_BEHAV", name, expr))

    # ════════════════════════════════════════════════════════════
    # CA_V6_GAP: 分析师预期差 — Analyst Expectation Gap Proxies
    # ════════════════════════════════════════════════════════════

    # 6a. PE deviation from industry (high PE relative to industry = overvalued)
    # Using rank(pe) as simple proxy since we don't have fine industry classification
    name = "pe_overextended"
    expr = "rank(-abs(zscore(pe)))"  # Extreme PE stocks → revert
    if _is_new(expr):
        exprs.append(("CA_V6_GAP", name, expr))

    # 6b. PB extreme (value trap or bubble)
    name = "pb_extreme"
    expr = "rank(-ts_rank(pb, 60))"  # Low PB relative to 60d history = value
    if _is_new(expr):
        exprs.append(("CA_V6_GAP", name, expr))

    # 6c. PE decline + high turnover = expectation downgrade
    name = "pe_drop_turnover"
    expr = "rank(ts_delta(pe, 10) * zscore(turnover_rate_f))"
    if _is_new(expr):
        exprs.append(("CA_V6_GAP", name, expr))

    # 6d. PB × turnover (valuation + attention)
    name = "pb_turnover_signal"
    expr = "rank(zscore(-pb) * zscore(turnover_rate_f))"
    if _is_new(expr):
        exprs.append(("CA_V6_GAP", name, expr))

    # 6e. CA × PE drop (gap between price and valuation expectations)
    for ca_var in _CA_VARS2:
        name = f"{ca_var}_pe_drop"
        expr = f"(-1)*ts_zscore({ca_var},20)*rank(-ts_delta(pe, 10))"
        if _is_new(expr):
            exprs.append(("CA_V6_GAP", name, expr))

    # 6f. Size × value (small cap value)
    name = "small_value"
    expr = "rank(zscore(-total_mv) * zscore(-pb))"
    if _is_new(expr):
        exprs.append(("CA_V6_GAP", name, expr))

    # 6g. Turnover / size ratio (liquidity-adjusted attention)
    name = "turnover_per_size"
    expr = "rank(zscore(turnover_rate_f) / zscore(total_mv))"
    if _is_new(expr):
        exprs.append(("CA_V6_GAP", name, expr))

    # 6h. PE surge (earnings expectation revision)
    name = "pe_surge"
    expr = "rank(ts_delta(ts_rank(pe, 20), 5))"
    if _is_new(expr):
        exprs.append(("CA_V6_GAP", name, expr))

    # ════════════════════════════════════════════════════════════
    # CA_V6_COMP: 复合因子 — Multi-dimensional Composites
    # ════════════════════════════════════════════════════════════

    # 7a. Fear × big_order_outflow × high_turnover
    name = "fear_outflow_turnover"
    expr = "where(qvix_300>ts_mean(qvix_300,20) and big_order_net_pct<0, -rank(turnover_rate_f), rank(turnover_rate_f))"
    if _is_new(expr):
        exprs.append(("CA_V6_COMP", name, expr))

    # 7b. Bull × inflow × high PE (growth momentum)
    name = "bull_inflow_pe"
    expr = "where(if_basis>0 and big_order_net_pct>0, rank(pe*zscore(turnover_rate_f)), -rank(pe*zscore(turnover_rate_f)))"
    if _is_new(expr):
        exprs.append(("CA_V6_COMP", name, expr))

    # 7c. CA × (margin + turnover + flow) composite score
    for ca_var in _CA_VARS2:
        name = f"{ca_var}_composite"
        expr = f"(-1)*ts_zscore({ca_var},20)*(rank(turnover_rate_f)+rank(big_order_net_pct)+rank(-pe))/3"
        if _is_new(expr):
            exprs.append(("CA_V6_COMP", name, expr))

    # 7d. Multi-CA composite × multi-stock char
    for stock_char, sc_name in [("turnover_rate_f", "turnover"), ("pe", "pe")]:
        name = f"multica_{sc_name}"
        expr = f"(ts_zscore((-1)*if_basis,20)+ts_zscore((-1)*qvix_300,20))*rank({stock_char})/2"
        if _is_new(expr):
            exprs.append(("CA_V6_COMP", name, expr))

    # 7e. 3-way: if_basis>0 + qvix<mean + big_order>0 → bullish signal
    name = "triple_bull_turnover"
    expr = "where(if_basis>0 and qvix_300<ts_mean(qvix_300,20) and big_order_net_pct>0, rank(turnover_rate_f), -rank(turnover_rate_f))"
    if _is_new(expr):
        exprs.append(("CA_V6_COMP", name, expr))

    # 7f. 3-way: if_basis<0 + qvix>mean + big_order<0 → bearish signal
    name = "triple_bear_turnover"
    expr = "where(if_basis<0 and qvix_300>ts_mean(qvix_300,20) and big_order_net_pct<0, -rank(turnover_rate_f), rank(turnover_rate_f))"
    if _is_new(expr):
        exprs.append(("CA_V6_COMP", name, expr))

    # 7g. CA × (PE / circ_mv) — valuation adjusted for size
    for ca_var in _CA_VARS2:
        name = f"{ca_var}_pe_per_size"
        expr = f"(-1)*ts_zscore({ca_var},20)*rank(pe/(circ_mv+1e-8))"
        if _is_new(expr):
            exprs.append(("CA_V6_COMP", name, expr))

    # 7h. Margin × big_order × turnover (triple behavioral)
    name = "triple_behavioral"
    expr = "rank(zscore(-margin_intensity) + zscore(big_order_net_pct) + zscore(-turnover_rate_f))"
    if _is_new(expr):
        exprs.append(("CA_V6_COMP", name, expr))

    # 7i. CA z-score × (bottom PE + top turnover)
    for ca_var in _CA_VARS2:
        name = f"{ca_var}_pe_tn_synergy"
        expr = f"(-1)*ts_zscore({ca_var},20)*(rank(-pe)*rank(turnover_rate_f))"
        if _is_new(expr):
            exprs.append(("CA_V6_COMP", name, expr))

    # 7j. Full composite: CA + value + behavior
    for ca_var in _CA_VARS2:
        name = f"{ca_var}_full"
        expr = f"(-1)*ts_zscore({ca_var},20)*(rank(-pe) + rank(big_order_net_pct) + rank(-turnover_rate_f))/3"
        if _is_new(expr):
            exprs.append(("CA_V6_COMP", name, expr))

    # 7k. Z-score by CA regime × market state interaction
    # When IF basis falling → value stocks, when rising → growth stocks
    name = "regime_value_growth"
    expr = "where(if_basis>ts_mean(if_basis,20), rank(pe), rank(-pe))"
    if _is_new(expr):
        exprs.append(("CA_V6_COMP", name, expr))

    return exprs


# ═══ 5. OUTPUT ═══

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
    parser.add_argument("--output", default="output/mine_v6_csi500.csv")
    parser.add_argument("--category", default=None)
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("Cross-Asset Factor Mining v6 — Multi-Dimension Breakthrough")
    logger.info("  Pool:      %s", args.pool)
    logger.info("  Date:      %s ~ %s", args.start_date, args.end_date)
    logger.info("  Horizons:  %s", args.horizons)

    _load_known_expressions()

    df = load_data(args.pool, args.start_date, args.end_date)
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
