#!/usr/bin/env python3
"""
Cross-Asset Factor Mining v6.1 — 复合因子突破

v6 ceiling: IC~0.05 across all categories (CA × turnover, money flow, behavioral)
v6.1 strategy: Multi-signal composites to break through

Core hypotheses to break through IC~0.05:
  1. Cross-category rank-mean composites (IC hypothesis: 0.06+)
  2. Sigmoid-gated money flow (applying best transform to new variables)
  3. Dual-CA sigmoid gating (regime consensus)
  4. Shifted sigmoid thresholds (regime sensitivity tuning)
  5. Amount-based patterns (v4 replicated)
  6. Value × flow composites

Usage:
    .venv/bin/python scripts/mine_cross_asset_v6_1.py --pool csi500 --output output/mine_v6_1_csi500.csv
    .venv/bin/python scripts/mine_cross_asset_v6_1.py --pool csi500 --output output/mine_v6_1_csi500.csv --category CA_V61_CONSENSUS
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
logger = logging.getLogger("mine_cross_asset_v6_1")

from qsearch.lib.expression import compute_factor_values, normalize_expression
from qsearch.data.provider import DataProvider


# ═══ 1. DATA LOADING — same as v6 ═══

def load_data(pool: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Load price + cross-asset + daily_basic + moneyflow + margin_detail."""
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

    # Merge moneyflow
    t2 = time.time()
    try:
        flow_df = _load_tushare_parquet_dir("moneyflow", start_date, end_date)
        if len(flow_df) > 0:
            flow_cols = [c for c in flow_df.columns if c not in ("stock_code", "trade_date")]
            df = df.merge(flow_df, on=["stock_code", "trade_date"], how="left")
            if all(c in df.columns for c in ["buy_lg_amount", "sell_lg_amount", "amount"]):
                big_net = (df["buy_lg_amount"].fillna(0) - df["sell_lg_amount"].fillna(0))
                if "buy_elg_amount" in df.columns and "sell_elg_amount" in df.columns:
                    big_net += df["buy_elg_amount"].fillna(0) - df["sell_elg_amount"].fillna(0)
                df["big_order_net_pct"] = big_net / df["amount"].replace(0, np.nan) * 100
                df["big_order_net_pct"] = df["big_order_net_pct"].clip(-100, 100)
                flow_cols.append("big_order_net_pct")
            logger.info("  Merged moneyflow: %d cols (%.1fs)", len(flow_cols), time.time() - t2)
    except Exception as e:
        logger.warning("  moneyflow merge failed: %s", e)

    # Merge margin_detail
    t3 = time.time()
    try:
        margin_df = _load_tushare_parquet_dir("margin_detail", start_date, end_date)
        if len(margin_df) > 0:
            margin_cols = [c for c in margin_df.columns if c not in ("stock_code", "trade_date")]
            df = df.merge(margin_df, on=["stock_code", "trade_date"], how="left")
            if "rzye" in df.columns and "total_mv" in df.columns:
                df["margin_intensity"] = df["rzye"] / df["total_mv"].replace(0, np.nan) * 100
                df["margin_intensity"] = df["margin_intensity"].clip(0, 100)
                margin_cols.append("margin_intensity")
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


# ═══ 3. DEDUP against v6 ═══

KNOWN_EXPRESSIONS = set()
def _load_known_expressions():
    global KNOWN_EXPRESSIONS
    for suffix in ['v3', 'v4', 'v5', 'v6']:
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

# CA variables
_CA_VARS = ['if_basis', 'qvix_300', 'pcr_50etf', 'hv_iv_spread']
_CA_VARS2 = ['if_basis', 'qvix_300', 'pcr_50etf']
_CA_VARS_BEST = ['if_basis', 'qvix_300']

# Shorthand: sigmoid(-ts_zscore(CA,20)) — the best v6 performer
def _sig_ca(ca_var: str) -> str:
    return f"sigmoid((-1)*ts_zscore({ca_var},20))"


def build_expressions() -> list[tuple[str, str, str]]:
    """Returns list of (category, name, expression)."""
    exprs = []

    # ════════════════════════════════════════════════════════════
    # CA_V61_CONSENSUS: 多信号复合 — Multi-signal rank-mean composites
    # Hypothesis: blending orthogonal signals beats any single one
    # ════════════════════════════════════════════════════════════

    # 1a. 3-way sigmoid CA × turnover consensus (mean of best 3)
    name = "ca_3sig_turn"
    expr = ("(" + 
        "sigmoid((-1)*ts_zscore(if_basis,20))*rank(turnover_rate_f) + " +
        "sigmoid((-1)*ts_zscore(qvix_300,20))*rank(turnover_rate_f) + " +
        "sigmoid((-1)*ts_zscore(pcr_50etf,20))*rank(turnover_rate_f)" +
        ")/3")
    if _is_new(expr):
        exprs.append(("CA_V61_CONSENSUS", name, expr))

    # 1b. 2-way sigmoid CA × turnover (if_basis + qvix — the two strongest)
    name = "ca_2sig_turn"
    expr = ("(" + 
        "sigmoid((-1)*ts_zscore(if_basis,20))*rank(turnover_rate_f) + " +
        "sigmoid((-1)*ts_zscore(qvix_300,20))*rank(turnover_rate_f)" +
        ")/2")
    if _is_new(expr):
        exprs.append(("CA_V61_CONSENSUS", name, expr))

    # 1c. CA consensus × money flow consensus
    name = "ca_flow_consensus"
    expr = ("(" +
        "sigmoid((-1)*ts_zscore(if_basis,20))*rank(turnover_rate_f) + " +
        "sigmoid((-1)*ts_zscore(qvix_300,20))*rank(turnover_rate_f) + " +
        "sigmoid((-1)*ts_zscore(pcr_50etf,20))*rank(turnover_rate_f)" +
        " + 3*where(qvix_300>1.5*ts_mean(qvix_300,20) and big_order_net_pct<0, -rank(turnover_rate_f), rank(turnover_rate_f))" +
        ")/6")
    if _is_new(expr):
        exprs.append(("CA_V61_CONSENSUS", name, expr))

    # 1d. Full 4-way: CA + flow + behavior + value
    name = "full_4way"
    # fear_outflow = where(qvix>1.5*ts_mean... and big_order<0, -rank(turn), rank(turn))
    # triple_bear = where(if_basis<0 and qvix>ts_mean qvix and big_order<0, -rank(turn), rank(turn))
    # small_value = rank(zscore(-total_mv)*zscore(-pb))
    expr = ("(" +
        "sigmoid((-1)*ts_zscore(if_basis,20))*rank(turnover_rate_f) + " +
        "sigmoid((-1)*ts_zscore(qvix_300,20))*rank(turnover_rate_f) + " +
        "sigmoid((-1)*ts_zscore(pcr_50etf,20))*rank(turnover_rate_f)" +
        " + 3*where(qvix_300>1.5*ts_mean(qvix_300,20) and big_order_net_pct<0, -rank(turnover_rate_f), rank(turnover_rate_f))" +
        " + 3*where(if_basis<0 and qvix_300>ts_mean(qvix_300,20) and big_order_net_pct<0, -rank(turnover_rate_f), rank(turnover_rate_f))" +
        " + 3*rank(zscore(-total_mv)*zscore(-pb))" +
        ")/12")
    if _is_new(expr):
        exprs.append(("CA_V61_CONSENSUS", name, expr))

    # 1e. CA × amount consensus (simpler: 2-way)
    name = "ca_2sig_amount"
    expr = ("(" + 
        "sigmoid((-1)*ts_zscore(if_basis,20))*rank(amount) + " +
        "sigmoid((-1)*ts_zscore(qvix_300,20))*rank(amount)" +
        ")/2")
    if _is_new(expr):
        exprs.append(("CA_V61_CONSENSUS", name, expr))

    # 1f. CA × big_order consensus
    name = "ca_2sig_bigorder"
    expr = ("(" +
        "sigmoid((-1)*ts_zscore(if_basis,20))*rank(big_order_net_pct) + " +
        "sigmoid((-1)*ts_zscore(qvix_300,20))*rank(big_order_net_pct)" +
        ")/2")
    if _is_new(expr):
        exprs.append(("CA_V61_CONSENSUS", name, expr))

    # 1g. Fear + bear composite (negative sentiment consensus)
    name = "fear_bear_mean"
    expr = ("(" +
        "where(qvix_300>1.5*ts_mean(qvix_300,20) and big_order_net_pct<0, -rank(turnover_rate_f), rank(turnover_rate_f)) + " +
        "where(if_basis<0 and qvix_300>ts_mean(qvix_300,20) and big_order_net_pct<0, -rank(turnover_rate_f), rank(turnover_rate_f))" +
        ")/2")
    if _is_new(expr):
        exprs.append(("CA_V61_CONSENSUS", name, expr))

    # 1h. Multi-factor rank sum: CA + flow + value (top-down and bottom-up)
    name = "multifactor_topbot"
    expr = ("(" +
        "sigmoid((-1)*ts_zscore(if_basis,20))*rank(turnover_rate_f) + " +
        "where(qvix_300>1.5*ts_mean(qvix_300,20) and big_order_net_pct<0, -rank(turnover_rate_f), rank(turnover_rate_f)) + " +
        "rank(zscore(-total_mv)*zscore(-pb))" +
        ")/3")
    if _is_new(expr):
        exprs.append(("CA_V61_CONSENSUS", name, expr))

    # ════════════════════════════════════════════════════════════
    # CA_V61_MFLO_SIG: 跨资产 × 资金流 (sigmoid-gated)
    # Hypothesis: sigmoid gating is the best CA transform — apply it to money flow vars
    # ════════════════════════════════════════════════════════════

    # 2a. Sigmoid × big_order_net_pct
    for ca_var in _CA_VARS2:
        name = f"sig_{ca_var}_bigorder"
        expr = f"{_sig_ca(ca_var)}*rank(big_order_net_pct)"
        if _is_new(expr):
            exprs.append(("CA_V61_MFLO_SIG", name, expr))

    # 2b. Sigmoid × net_mf_amount
    for ca_var in _CA_VARS2:
        name = f"sig_{ca_var}_netmf"
        expr = f"{_sig_ca(ca_var)}*rank(net_mf_amount)"
        if _is_new(expr):
            exprs.append(("CA_V61_MFLO_SIG", name, expr))

    # 2c. Sigmoid × (turnover + big_order) — multi-aspect gating
    for ca_var in _CA_VARS_BEST:
        name = f"sig_{ca_var}_turn_bigord"
        expr = f"{_sig_ca(ca_var)}*(rank(turnover_rate_f)+rank(big_order_net_pct))/2"
        if _is_new(expr):
            exprs.append(("CA_V61_MFLO_SIG", name, expr))

    # 2d. Sigmoid × (turnover + netmf) 
    for ca_var in _CA_VARS_BEST:
        name = f"sig_{ca_var}_turn_netmf"
        expr = f"{_sig_ca(ca_var)}*(rank(turnover_rate_f)+rank(net_mf_amount))/2"
        if _is_new(expr):
            exprs.append(("CA_V61_MFLO_SIG", name, expr))

    # 2e. Sigmoid × netmf × turnover (3-way CA × flow × attention)
    for ca_var in _CA_VARS_BEST:
        name = f"sig_{ca_var}_netmf_turn"
        expr = f"{_sig_ca(ca_var)}*rank(net_mf_amount)*rank(turnover_rate_f)"
        if _is_new(expr):
            exprs.append(("CA_V61_MFLO_SIG", name, expr))

    # 2f. Fear regime: big_order_net_pct as pure predictor (no CA gating, binary)
    name = "fear_dip_buying"
    expr = "where(qvix_300>ts_mean(qvix_300,20) and big_order_net_pct>0, rank(big_order_net_pct), rank(-big_order_net_pct))"
    if _is_new(expr):
        exprs.append(("CA_V61_MFLO_SIG", name, expr))

    # 2g. Bull regime: big_order_net_pct (smart money during bull)
    name = "bull_smart_money"
    expr = "where(if_basis>0, rank(big_order_net_pct), rank(-big_order_net_pct))"
    if _is_new(expr):
        exprs.append(("CA_V61_MFLO_SIG", name, expr))

    # ════════════════════════════════════════════════════════════
    # CA_V61_DUAL: 双跨资产门控 — Dual-CA gating
    # Hypothesis: when multiple CA variables agree, the signal is stronger
    # ════════════════════════════════════════════════════════════

    # 3a. Dual sigmoid (if_basis × qvix) × turnover
    name = "dual_sig_turnover"
    expr = f"{_sig_ca('if_basis')}*{_sig_ca('qvix_300')}*rank(turnover_rate_f)"
    if _is_new(expr):
        exprs.append(("CA_V61_DUAL", name, expr))

    # 3b. Dual sigmoid × amount
    name = "dual_sig_amount"
    expr = f"{_sig_ca('if_basis')}*{_sig_ca('qvix_300')}*rank(amount)"
    if _is_new(expr):
        exprs.append(("CA_V61_DUAL", name, expr))

    # 3c. Dual sigmoid × big_order_net_pct
    name = "dual_sig_bigorder"
    expr = f"{_sig_ca('if_basis')}*{_sig_ca('qvix_300')}*rank(big_order_net_pct)"
    if _is_new(expr):
        exprs.append(("CA_V61_DUAL", name, expr))

    # 3d. Dual sigmoid × (turnover + big_order)/2
    name = "dual_sig_turn_bigord"
    expr = f"{_sig_ca('if_basis')}*{_sig_ca('qvix_300')}*(rank(turnover_rate_f)+rank(big_order_net_pct))/2"
    if _is_new(expr):
        exprs.append(("CA_V61_DUAL", name, expr))

    # 3e. Dual sigmoid × -pe (value during CA regime consensus)
    name = "dual_sig_value"
    expr = f"{_sig_ca('if_basis')}*{_sig_ca('qvix_300')}*rank(-pe)"
    if _is_new(expr):
        exprs.append(("CA_V61_DUAL", name, expr))

    # ════════════════════════════════════════════════════════════
    # CA_V61_SIGMOID2: 改进的 Sigmoid — Shifted thresholds
    # Hypothesis: sigmoid sensitivity matters — try different centers
    # ════════════════════════════════════════════════════════════

    # Shifted sigmoid: sigmoid(z - 0.5) → more selective (only extreme CA)
    # sigmoid(z + 0.5) → more sensitive (mild CA triggers)
    for ca_var in _CA_VARS_BEST:
        for shift, label in [(-0.5, 'sel'), (0.5, 'sen')]:
            for stock_char, sc_name in [("turnover_rate_f", "turnover"), ("big_order_net_pct", "bigorder")]:
                name = f"sig{label}_{ca_var}_{sc_name}"
                # sigmoid(ts_zscore(-CA,20) - shift) * rank(char)
                expr = f"sigmoid(ts_zscore((-1)*{ca_var},20)-{shift:.1f})*rank({stock_char})"
                if _is_new(expr):
                    exprs.append(("CA_V61_SIGMOID2", name, expr))

    # ════════════════════════════════════════════════════════════
    # CA_V61_VALUE: 跨资产 × 估值复合 — Cross-asset × Value composites
    # ════════════════════════════════════════════════════════════

    # 5a. Sigmoid × -pe (value during fear)
    for ca_var in _CA_VARS_BEST:
        name = f"sig_{ca_var}_value"
        expr = f"{_sig_ca(ca_var)}*rank(-pe)"
        if _is_new(expr):
            exprs.append(("CA_V61_VALUE", name, expr))

    # 5b. Sigmoid × (value + turnover) — fear × value × attention
    for ca_var in _CA_VARS_BEST:
        name = f"sig_{ca_var}_val_turn"
        expr = f"{_sig_ca(ca_var)}*(rank(-pe)+rank(turnover_rate_f))/2"
        if _is_new(expr):
            exprs.append(("CA_V61_VALUE", name, expr))

    # 5c. Sigmoid × -pb (book value during fear)
    for ca_var in _CA_VARS_BEST:
        name = f"sig_{ca_var}_pb"
        expr = f"{_sig_ca(ca_var)}*rank(-pb)"
        if _is_new(expr):
            exprs.append(("CA_V61_VALUE", name, expr))

    # 5d. Binary: bear market × value
    name = "bear_smallvalue"
    expr = "where(if_basis<0, rank(zscore(-total_mv)*zscore(-pb)), rank(zscore(total_mv)*zscore(pb)))"
    if _is_new(expr):
        exprs.append(("CA_V61_VALUE", name, expr))

    # 5e. Binary: bull market × small cap growth
    name = "bull_smallgrowth"
    expr = "where(if_basis>0, rank(zscore(-total_mv)*zscore(pe)), rank(zscore(total_mv)*zscore(-pe)))"
    if _is_new(expr):
        exprs.append(("CA_V61_VALUE", name, expr))

    # ════════════════════════════════════════════════════════════
    # CA_V61_V4LIKE: v4-style amount patterns
    # v4 achieved IC~0.07 using binary CA × rank(amount)
    # ════════════════════════════════════════════════════════════

    # 6a. Binary: qvix > mean → -amount, else +amount (v4 core pattern)
    for ca_var in ['qvix_300', 'hv_iv_spread']:
        name = f"v4like_{ca_var}_amount"
        expr = f"where({ca_var}>ts_mean({ca_var},20), -rank(amount), rank(amount))"
        if _is_new(expr):
            exprs.append(("CA_V61_V4LIKE", name, expr))

    # 6b. Same with if_basis
    name = "v4like_if_basis_amount"
    expr = "where(if_basis<0, -rank(amount), rank(amount))"
    if _is_new(expr):
        exprs.append(("CA_V61_V4LIKE", name, expr))

    # 6c. Sigmoid × amount (continuous version of 6a)
    for ca_var in _CA_VARS_BEST[:1]:
        name = f"v4like_sig_{ca_var}_amount"
        expr = f"{_sig_ca(ca_var)}*rank(amount)"
        if _is_new(expr):
            exprs.append(("CA_V61_V4LIKE", name, expr))

    # 6d. Binary: turnover surge during fear (amount as proxy)
    name = "v4like_fear_amount"
    expr = "where(qvix_300>1.5*ts_mean(qvix_300,20), -rank(amount), rank(amount))"
    if _is_new(expr):
        exprs.append(("CA_V61_V4LIKE", name, expr))

    # 6e. 2-way mean: if_basis + qvix amount
    name = "v4like_basis_qvix_amount"
    expr = ("(" +
        "where(if_basis<0, -rank(amount), rank(amount)) + " +
        "where(qvix_300>ts_mean(qvix_300,20), -rank(amount), rank(amount))" +
        ")/2")
    if _is_new(expr):
        exprs.append(("CA_V61_V4LIKE", name, expr))

    # ════════════════════════════════════════════════════════════
    # CA_V61_MOMENTUM: 动量 × 跨资产 — Momentum × CA
    # ════════════════════════════════════════════════════════════

    # 7a. Sigmoid × price momentum (buy when CA confirms momentum)
    for ca_var in _CA_VARS_BEST:
        name = f"sig_{ca_var}_mom"
        expr = f"{_sig_ca(ca_var)}*rank(ts_mean(returns,20))"
        if _is_new(expr):
            exprs.append(("CA_V61_MOMENTUM", name, expr))

    # 7b. Sigmoid × short-term momentum (10d)
    for ca_var in _CA_VARS_BEST:
        name = f"sig_{ca_var}_mom10"
        expr = f"{_sig_ca(ca_var)}*rank(ts_mean(returns,10))"
        if _is_new(expr):
            exprs.append(("CA_V61_MOMENTUM", name, expr))

    # 7c. Regime × momentum: bear regime × momentum reversal
    name = "bear_mom_rev"
    expr = "where(if_basis<0, rank(-ts_mean(returns,20)), rank(ts_mean(returns,20)))"
    if _is_new(expr):
        exprs.append(("CA_V61_MOMENTUM", name, expr))

    # 7d. Fear × momentum reversal
    name = "fear_mom_rev"
    expr = "where(qvix_300>ts_mean(qvix_300,20), rank(-ts_mean(returns,20)), rank(ts_mean(returns,20)))"
    if _is_new(expr):
        exprs.append(("CA_V61_MOMENTUM", name, expr))

    # ════════════════════════════════════════════════════════════
    # CA_V61_FLOWVALUE: 资金流 × 估值 — Flow × Value
    # Hypothesis: value stocks with smart money buying → strong signal
    # ════════════════════════════════════════════════════════════

    # 8a. Value + smart money (value being accumulated)
    name = "value_accumulation"
    expr = "rank(zscore(-pe)*zscore(big_order_net_pct))"
    if _is_new(expr):
        exprs.append(("CA_V61_FLOWVALUE", name, expr))

    # 8b. Small value + smart money (small cap value being accumulated)
    name = "smallvalue_accumulation"
    expr = "rank(zscore(-total_mv)*zscore(-pb)*zscore(big_order_net_pct))"
    if _is_new(expr):
        exprs.append(("CA_V61_FLOWVALUE", name, expr))

    # 8c. Value + high margin (value stocks with leverage activity)
    name = "value_margin"
    expr = "rank(zscore(-pe)*zscore(margin_intensity))"
    if _is_new(expr):
        exprs.append(("CA_V61_FLOWVALUE", name, expr))

    # 8d. Margin increase + big order inflow
    name = "smart_leverage_inflow"
    expr = "rank(zscore(rzye_chg_5d)*zscore(big_order_net_pct))"
    if _is_new(expr):
        exprs.append(("CA_V61_FLOWVALUE", name, expr))

    # 8e. Pure: turnover mean reversion × value (overheated value → revert)
    name = "value_turnover_rev"
    expr = "rank(zscore(-pe)*zscore(-ts_delta(turnover_rate_f,5)))"
    if _is_new(expr):
        exprs.append(("CA_V61_FLOWVALUE", name, expr))

    # 8f. Big order net pct momentum (smart money trend)
    name = "smart_money_trend"
    expr = "rank(ts_mean(big_order_net_pct,20))"
    if _is_new(expr):
        exprs.append(("CA_V61_FLOWVALUE", name, expr))

    # 8g. Value + momentum (growth at reasonable price)
    name = "garp"
    expr = "rank(zscore(-pe)*zscore(ts_mean(returns,20)))"
    if _is_new(expr):
        exprs.append(("CA_V61_FLOWVALUE", name, expr))

    # ════════════════════════════════════════════════════════════
    # CA_V61_AMOUNT: 成交额新形态 — Amount-based patterns
    # amount = price * volume, different properties from turnover_rate_f
    # ════════════════════════════════════════════════════════════

    # 9a. Sigmoid × amount (sigmoid transform on amount)
    for ca_var in _CA_VARS_BEST:
        name = f"sig_{ca_var}_amount"
        expr = f"{_sig_ca(ca_var)}*rank(amount)"
        if _is_new(expr):
            exprs.append(("CA_V61_AMOUNT", name, expr))

    # 9b. sigmoid × (amount/total_mv) — turnover rate in amount terms
    for ca_var in _CA_VARS_BEST:
        name = f"sig_{ca_var}_amtmv"
        expr = f"{_sig_ca(ca_var)}*rank(amount/(total_mv+1e-8))"
        if _is_new(expr):
            exprs.append(("CA_V61_AMOUNT", name, expr))

    # 9c. Amount momentum (5d change in amount)
    name = "amount_surge"
    expr = "rank(ts_delta(rank(amount),5))"
    if _is_new(expr):
        exprs.append(("CA_V61_AMOUNT", name, expr))

    # 9d. Amount mean reversion
    name = "amount_rev"
    expr = "rank(-ts_delta(rank(amount),20))"
    if _is_new(expr):
        exprs.append(("CA_V61_AMOUNT", name, expr))

    # ════════════════════════════════════════════════════════════
    # CA_V61_BEHAV2: 行为金融增强 — Enhanced Behavioral
    # ════════════════════════════════════════════════════════════

    # 10a. Big order inflow + low turnover = stealth accumulation
    name = "stealth_accumulation"
    expr = "rank(zscore(big_order_net_pct)*zscore(-ts_delta(turnover_rate_f,5)))"
    if _is_new(expr):
        exprs.append(("CA_V61_BEHAV2", name, expr))

    # 10b. Big order outflow + high turnover = panic selling
    name = "panic_selling"
    expr = "rank(zscore(-big_order_net_pct)*zscore(ts_delta(turnover_rate_f,5)))"
    if _is_new(expr):
        exprs.append(("CA_V61_BEHAV2", name, expr))

    # 10c. Volume ratio × big order (abnormal volume + smart money)
    name = "volratio_smartmoney"
    expr = "rank(zscore(volume_ratio)*zscore(big_order_net_pct))"
    if _is_new(expr):
        exprs.append(("CA_V61_BEHAV2", name, expr))

    # 10d. Volume ratio spike mean reversion
    name = "volratio_rev"
    expr = "rank(-ts_delta(volume_ratio,5))"
    if _is_new(expr):
        exprs.append(("CA_V61_BEHAV2", name, expr))

    # 10e. Turnover rate z-score (cross-sectional extreme)
    name = "turnover_extreme"
    expr = "rank(-abs(zscore(turnover_rate_f)))"
    if _is_new(expr):
        exprs.append(("CA_V61_BEHAV2", name, expr))

    # ════════════════════════════════════════════════════════════
    # CA_V61_GAP2: 预期差增强 — Enhanced Expectation Gap
    # ════════════════════════════════════════════════════════════

    # 11a. PB × PE composite (HML-style value)
    name = "hml_value"
    expr = "rank(zscore(-pb)*zscore(-pe))"
    if _is_new(expr):
        exprs.append(("CA_V61_GAP2", name, expr))

    # 11b. Size × PB × PE (Fama-French composite)
    name = "ff_value"
    expr = "rank(zscore(-total_mv)*zscore(-pb)*zscore(-pe))"
    if _is_new(expr):
        exprs.append(("CA_V61_GAP2", name, expr))

    # 11c. PE decline + PB low (value trap detection)
    name = "value_trap"
    expr = "rank(zscore(ts_delta(pe,20))*zscore(pb))"
    if _is_new(expr):
        exprs.append(("CA_V61_GAP2", name, expr))

    # 11d. PE × turnover (growth stocks with high attention → revert)
    name = "pe_turnover_rev"
    expr = "rank(zscore(pe)*zscore(turnover_rate_f))"
    if _is_new(expr):
        exprs.append(("CA_V61_GAP2", name, expr))

    # 11e. Small + low turnover (neglected stocks)
    name = "neglected_stocks"
    expr = "rank(zscore(-total_mv)*zscore(-turnover_rate_f))"
    if _is_new(expr):
        exprs.append(("CA_V61_GAP2", name, expr))

    # ════════════════════════════════════════════════════════════
    # CA_V61_TRIPLE: 三重条件复合 — 3-way conditional blends
    # Based on triple_bull/triple_bear success, extend to more combos
    # ════════════════════════════════════════════════════════════

    # 12a. Triple bear + amount (instead of turnover)
    name = "triple_bear_amount"
    expr = "where(if_basis<0 and qvix_300>ts_mean(qvix_300,20) and big_order_net_pct<0, -rank(amount), rank(amount))"
    if _is_new(expr):
        exprs.append(("CA_V61_TRIPLE", name, expr))

    # 12b. Triple bull + amount
    name = "triple_bull_amount"
    expr = "where(if_basis>0 and qvix_300<ts_mean(qvix_300,20) and big_order_net_pct>0, rank(amount), -rank(amount))"
    if _is_new(expr):
        exprs.append(("CA_V61_TRIPLE", name, expr))

    # 12c. Triple bear + value (during bear: prefer low PE)
    name = "triple_bear_value"
    expr = "where(if_basis<0 and qvix_300>ts_mean(qvix_300,20) and big_order_net_pct<0, rank(-pe), rank(pe))"
    if _is_new(expr):
        exprs.append(("CA_V61_TRIPLE", name, expr))

    # 12d. Triple bull + value (during bull: prefer growth)
    name = "triple_bull_growth"
    expr = "where(if_basis>0 and qvix_300<ts_mean(qvix_300,20) and big_order_net_pct>0, rank(pe), rank(-pe))"
    if _is_new(expr):
        exprs.append(("CA_V61_TRIPLE", name, expr))

    # 12e. Fear + margin delever (forced selling)
    name = "fear_margin_crash"
    expr = "where(qvix_300>1.5*ts_mean(qvix_300,20) and rzye_chg_5d<-0.05, -rank(turnover_rate_f), rank(turnover_rate_f))"
    if _is_new(expr):
        exprs.append(("CA_V61_TRIPLE", name, expr))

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
        if len(cdf) == 0:
            continue
        best = cdf.loc[cdf["mean_ic_abs"].idxmax()]
        print(f"  {cat:20s}: IC={best['mean_ic']:+7.4f} IR={best['ic_ir']:5.2f} h={best['horizon']}d | {best.get('name', best['expression'][:60])}")

    print(f"\n{'='*80}")
    print(f"  TOP BY IC_IR")
    print(f"{'='*80}")
    top_ir = df_r.sort_values("ic_ir", ascending=False).head(20)
    for _, r in top_ir.iterrows():
        print(f"  {r.get('name', r['expression'][:42]):45s} {r['ic_ir']:6.2f} {r['mean_ic']:+8.4f} {r['horizon']:3d}d")

    print(f"\n{'='*80}")
    print(f"  TOP BY |IC| (IC abs)")
    print(f"{'='*80}")
    top_ic = df_r.sort_values("mean_ic_abs", ascending=False).head(20)
    for _, r in top_ic.iterrows():
        print(f"  {r.get('name', r['expression'][:42]):45s} {r['mean_ic']:+8.4f} IR={r['ic_ir']:6.2f} {r['horizon']:3d}d  n={r['n_days']:5d}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="csi500")
    parser.add_argument("--start-date", default="2015-01-01")
    parser.add_argument("--end-date", default="2025-12-31")
    parser.add_argument("--horizons", nargs="+", type=int, default=[5, 10, 20])
    parser.add_argument("--top-overall", type=int, default=50)
    parser.add_argument("--output", default="output/mine_v6_1_csi500.csv")
    parser.add_argument("--category", default=None)
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("Cross-Asset Factor Mining v6.1 — 复合因子突破")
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
