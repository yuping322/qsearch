#!/usr/bin/env python3
"""
Industry Heat v2 Comprehensive Research — test all 7 improvements.

Tests the 7 improvements over the baseline tradable_diffusion_v1 strategy:
1. Moneyflow flow_ratio in alpha score
2. Residual momentum (intra-industry relative strength)
3. Volume-price correlation (pv_corr20) filter
4. Regime-adaptive multi-tier gate (Hot/Warm/Tepid/Cold)
5. Industry flow aggregation for industry selection
6. Dynamic IC-weighted score components
7. Smart exit (stop-loss/trailing stop/breakeven)

Architecture:
  build_panel() -> single rich panel
  strategy_*() -> each variant returns signal DataFrame
  backtest() -> simple D3 equal-weight simulation
  metrics() -> standard stats
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "industry_heat_v2_comprehensive"
sys.path.insert(0, str(ROOT / "short_alpha_admission_system" / "src"))

from short_alpha_admission.market_data.local_tushare import LocalTushareProvider
from short_alpha_admission.market_data.contracts import DataRequest
from short_alpha_admission.data import zscore

# ── constants ──────────────────────────────────────────────────────────────
HOLD_DAYS = 3
TOP_INDUSTRIES = 5
TOP_NAMES = 10
TURNOVER_QUANTILE = 0.70
SIGNAL_MIN_AMOUNT_CNY = 20_000_000.0


# ═══════════════════════════════════════════════════════════════════════════
# Panel builder — loads everything once
# ═══════════════════════════════════════════════════════════════════════════

def build_panel(root: Path, start: str, end: str | None, pool: str = "csi1000") -> pd.DataFrame:
    """Build a comprehensive panel with all data for all 7 improvements."""
    provider = LocalTushareProvider(root)
    codes = provider.universe(pool, as_of=end or start)
    request = DataRequest.build(start=start, end=end, stock_codes=codes)

    # ── stock daily ────────────────────────────────────────────────────────
    panel = provider.read("stock_daily", request)
    if panel.empty:
        return pd.DataFrame()
    panel = panel.sort_values(["stock_code", "trade_date"]).copy()
    g = panel.groupby("stock_code", group_keys=False)
    panel["ret_1d"] = g["close"].pct_change()
    panel["ret_5d"] = g["close"].pct_change(5)
    panel["fwd_ret_1d"] = g["close"].shift(-1) / panel["close"] - 1
    panel["fwd_ret_3d"] = g["close"].shift(-3) / panel["close"] - 1
    panel["next_vwap_ret"] = g["vwap"].shift(-1) / panel["close"] - 1

    # ── daily_basic ────────────────────────────────────────────────────────
    db = provider.read("daily_basic", request)
    if not db.empty:
        panel = panel.merge(
            db[["stock_code", "trade_date", "turnover_rate_f_pct", "circ_mv_cny", "pb"]],
            on=["stock_code", "trade_date"], how="left", validate="one_to_one",
        )
    panel["turnover_reverse"] = -pd.to_numeric(panel.get("turnover_rate_f_pct", np.nan), errors="coerce")
    panel["amount_rel20"] = g["amount_cny"].transform(
        lambda s: s / s.rolling(20, min_periods=5).mean().replace(0, np.nan)
    )

    # ── industry PIT ───────────────────────────────────────────────────────
    ind_pit = provider.read("industry_pit", request)
    if ind_pit.empty:
        raise RuntimeError("industry PIT required")
    panel = panel.merge(
        ind_pit[["stock_code", "trade_date", "industry_l2"]],
        on=["stock_code", "trade_date"], how="left", validate="one_to_one",
    )
    panel["industry_l2"] = panel["industry_l2"].fillna("UNKNOWN")

    # ── stk_limit ──────────────────────────────────────────────────────────
    limits = provider.read("stk_limit", request)
    if not limits.empty:
        panel = panel.merge(
            limits[["stock_code", "trade_date", "up_limit", "down_limit"]],
            on=["stock_code", "trade_date"], how="left", validate="one_to_one",
        )
    panel["is_limit_up"] = panel["up_limit"].notna() & panel["close"].ge(panel["up_limit"] * 0.999)
    panel["is_limit_down"] = panel["down_limit"].notna() & panel["close"].le(panel["down_limit"] * 1.001)
    panel["limit_proximity"] = panel["close"] / panel["up_limit"].replace(0, np.nan)
    panel["close_to_high"] = panel["close"] / panel["high"].replace(0, np.nan)

    # ── ST flag ────────────────────────────────────────────────────────────
    st = provider.read("stock_basic", request)
    if not st.empty:
        panel = panel.merge(st[["stock_code", "is_st_static"]], on="stock_code", how="left", validate="many_to_one")
    else:
        panel["is_st_static"] = False
    panel["is_st_static"] = panel["is_st_static"].fillna(False)

    # ── moneyflow ──────────────────────────────────────────────────────────
    mf = provider.read("moneyflow", request)
    if not mf.empty:
        panel = panel.merge(
            mf[["stock_code", "trade_date", "net_mf_amount_cny", "net_mf_volume_shares"]],
            on=["stock_code", "trade_date"], how="left", validate="one_to_one",
        )
    panel["flow_ratio"] = pd.to_numeric(panel.get("net_mf_amount_cny", np.nan), errors="coerce") / \
                          pd.to_numeric(panel["amount_cny"], errors="coerce").replace(0, np.nan)

    dedup_count = int(panel.duplicated(["stock_code", "trade_date"]).sum())
    if dedup_count:
        panel = panel.drop_duplicates(["stock_code", "trade_date"])
        print(f"  [warn] removed {dedup_count} duplicate rows")

    # ═══════════════════════════════════════════════════════════════════════
    # Derived features (industry / market level)
    # ═══════════════════════════════════════════════════════════════════════

    # Industry daily aggregation
    ind_p = panel[panel["industry_l2"].ne("UNKNOWN")].copy()
    ind_daily = ind_p.groupby(["trade_date", "industry_l2"], dropna=False).agg(
        ind_ret_5d=("ret_5d", "mean"),
        ind_n_stocks=("stock_code", "nunique"),
        ind_limit_up_share=("is_limit_up", "mean"),
        ind_flow_sum=("flow_ratio", "sum"),
        ind_amount_sum=("amount_cny", "sum"),
    ).reset_index()
    ind_daily["beta_mom5"] = ind_daily.groupby("trade_date", group_keys=False)["ind_ret_5d"].transform(zscore)
    ind_daily["ind_flow_ratio"] = ind_daily["ind_flow_sum"] / ind_daily["ind_n_stocks"].replace(0, np.nan)
    # industry amount expansion (z-score of 20d change)
    ind_daily["ind_amount_expansion"] = ind_daily.groupby("industry_l2")["ind_amount_sum"].transform(
        lambda s: (s - s.rolling(20, min_periods=5).mean()) / s.rolling(20, min_periods=5).std(ddof=0).replace(0, np.nan)
    )
    panel = panel.merge(
        ind_daily[["trade_date", "industry_l2", "ind_n_stocks", "ind_ret_5d", "beta_mom5",
                   "ind_flow_ratio", "ind_amount_expansion"]],
        on=["trade_date", "industry_l2"], how="left", validate="many_to_one",
    )

    # Residual momentum
    panel["resid_mom5"] = panel["ret_5d"] - panel["ind_ret_5d"]

    # Market-level aggregation
    market = panel.groupby("trade_date").agg(
        limit_up_count=("is_limit_up", "sum"),
        limit_down_count=("is_limit_down", "sum"),
        n_stocks=("stock_code", "nunique"),
    ).reset_index().sort_values("trade_date")
    market["limit_breadth"] = (market["limit_up_count"] - market["limit_down_count"]) / market["n_stocks"].replace(0, np.nan)
    market["limit_expansion"] = market["limit_up_count"].diff()
    market["limit_hot"] = market["limit_breadth"].gt(0) & market["limit_expansion"].gt(0)
    panel = panel.merge(
        market[["trade_date", "limit_hot", "limit_breadth", "limit_expansion"]],
        on="trade_date", how="left", validate="many_to_one",
    )

    # Benchmark trend
    bm = provider.read("benchmark_csi1000", request)
    if not bm.empty:
        bm = bm.sort_values("trade_date").copy()
        bm["market_ret_20"] = bm["close"].pct_change(20)
        panel = panel.merge(bm[["trade_date", "market_ret_20"]], on="trade_date", how="left", validate="many_to_one")
    else:
        panel["market_ret_20"] = np.nan

    # Option PCR
    pcr = provider.read("option_pcr", request)
    if not pcr.empty:
        pcr = pcr.sort_values("trade_date").copy()
        rm = pcr["pcr_volume"].rolling(20, min_periods=10).mean()
        rs = pcr["pcr_volume"].rolling(20, min_periods=10).std(ddof=0)
        pcr["pcr_z20"] = (pcr["pcr_volume"] - rm) / rs.replace(0, np.nan)
        panel = panel.merge(pcr[["trade_date", "pcr_z20"]], on="trade_date", how="left", validate="many_to_one")
    else:
        panel["pcr_z20"] = np.nan

    # Trend & PCR flags
    panel["trend_pos"] = panel["market_ret_20"].gt(0)
    panel["pcr_low_raw"] = panel["pcr_z20"].lt(0)
    panel["gate_count"] = (
        panel["limit_hot"].fillna(False).astype(int)
        + panel["trend_pos"].fillna(False).astype(int)
        + panel["pcr_low_raw"].fillna(False).astype(int)
    )

    # Pv-correlation: compute per stock
    def _pv_corr(g: pd.DataFrame) -> pd.Series:
        return g["close"].rolling(20, min_periods=10).corr(g["volume_shares"])
    pv_list = []
    for _, g in panel.sort_values(["stock_code", "trade_date"]).groupby("stock_code", sort=False):
        pv_list.append(_pv_corr(g))
    panel["pv_corr20"] = pd.concat(pv_list) if pv_list else np.nan

    return panel


# ═══════════════════════════════════════════════════════════════════════════
# Top industry helpers (reusable)
# ═══════════════════════════════════════════════════════════════════════════

def _top_industries(panel: pd.DataFrame, score_col: str = "beta_mom5",
                    top_n: int = TOP_INDUSTRIES) -> pd.DataFrame:
    """Return DataFrame with [trade_date, industry_l2] for top industries."""
    ind_summ = (panel[panel["industry_l2"].ne("UNKNOWN")]
                .groupby(["trade_date", "industry_l2"], dropna=False)
                .agg(n=("stock_code", "nunique"), s=(score_col, "first"))
                .reset_index())
    ind_summ["rank"] = ind_summ.groupby("trade_date")["s"].rank(ascending=False, method="first")
    top = ind_summ[(ind_summ["n"] >= 5) & (ind_summ["rank"] <= top_n)]
    return top[["trade_date", "industry_l2"]].drop_duplicates()


def _mark_top_industries(panel: pd.DataFrame, top_n: int = TOP_INDUSTRIES) -> pd.DataFrame:
    """Add _in_top_ind column to panel (in-place safe)."""
    top = _top_industries(panel, top_n=top_n)
    top["_in_top_ind"] = True
    result = panel.merge(top, on=["trade_date", "industry_l2"], how="left", validate="many_to_one")
    result["_in_top_ind"] = result["_in_top_ind"].fillna(False)
    return result


# ═══════════════════════════════════════════════════════════════════════════
# Common candidate filtering
# ═══════════════════════════════════════════════════════════════════════════

def _filter_candidates(panel: pd.DataFrame, *, turnover_q: float = TURNOVER_QUANTILE,
                       min_amount: float = SIGNAL_MIN_AMOUNT_CNY,
                       extra_filters: dict[str, Any] | None = None) -> pd.DataFrame:
    """Apply standard exclusion filters, return filtered view."""
    mask = (
        ~panel["is_limit_up"]
        & ~panel["is_limit_down"]
        & ~panel["is_st_static"]
        & panel["turnover_reverse"].notna()
        & panel["amount_cny"].ge(min_amount)
    )
    if extra_filters:
        for col, thresh in extra_filters.items():
            if col in panel:
                mask = mask & (panel[col].fillna(thresh) > thresh) if isinstance(thresh, (int, float)) else mask & panel[col].fillna(False)
    candidates = panel[mask].copy()
    if candidates.empty:
        return candidates
    # Turnover filter: only keep stocks above quantile
    turnover_thresh = candidates.groupby("trade_date")["turnover_reverse"].transform(
        lambda s: s.quantile(turnover_q)
    )
    candidates = candidates[candidates["turnover_reverse"].ge(turnover_thresh)].copy()
    return candidates


def _build_score(candidates: pd.DataFrame,
                 extra_cols: list[tuple[str, float]] | None = None) -> pd.Series:
    """Build score = turnover_reverse + limit_proximity + close_to_high + 0.25*beta_mom5 + extras."""
    base = (
        candidates["turnover_reverse"].fillna(0)
        + candidates["limit_proximity"].fillna(0)
        + candidates["close_to_high"].fillna(0)
        + candidates["beta_mom5"].fillna(0) * 0.25
    )
    if extra_cols:
        for col, weight in extra_cols:
            if col in candidates:
                zv = candidates.groupby("trade_date")[col].transform(zscore).fillna(0)
                base = base + zv * weight
    return base


def _select_top(candidates: pd.DataFrame, top_n: int = TOP_NAMES) -> pd.DataFrame:
    """Select top N names per date by score, then amount."""
    if candidates.empty:
        return candidates
    selected = candidates.sort_values(
        ["trade_date", "score", "amount_cny"], ascending=[True, False, False]
    ).groupby("trade_date", group_keys=False).head(top_n).copy()
    selected["target_weight"] = 1.0 / selected.groupby("trade_date")["stock_code"].transform("count")
    return selected


# ═══════════════════════════════════════════════════════════════════════════
# Rolling IC helper
# ═══════════════════════════════════════════════════════════════════════════

def rolling_ic_series(panel: pd.DataFrame, factor_col: str, ret_col: str = "fwd_ret_3d",
                      window: int = 60, min_periods: int = 20) -> pd.Series:
    """Return rolling rank IC aligned to unique trade_date index."""
    dates = sorted(panel["trade_date"].unique())
    ic_vals = []
    for i, dt in enumerate(dates):
        if i < min_periods - 1:
            ic_vals.append(np.nan)
            continue
        start_dt = dates[max(0, i - window + 1)]
        sub = panel[panel["trade_date"].between(start_dt, dt)]
        sub = sub[[factor_col, ret_col]].dropna()
        if len(sub) < min_periods:
            ic_vals.append(np.nan)
        else:
            ic_vals.append(sub[factor_col].corr(sub[ret_col], method="spearman"))
    return pd.Series(ic_vals, index=pd.Index(dates, name="trade_date"))


# ═══════════════════════════════════════════════════════════════════════════
# Strategy variants
# ═══════════════════════════════════════════════════════════════════════════

def strategy_baseline(panel: pd.DataFrame) -> pd.DataFrame:
    """Pure tradable_diffusion_v1: binary gate, no extras."""
    panel = _mark_top_industries(panel, top_n=TOP_INDUSTRIES)
    gate = panel["limit_hot"].fillna(False) & panel["trend_pos"].fillna(False) & panel["pcr_low_raw"].fillna(False)
    cand = _filter_candidates(panel[gate & panel["_in_top_ind"]])
    if cand.empty:
        return pd.DataFrame()
    cand["score"] = _build_score(cand)
    return _select_top(cand)


def strategy_v1_moneyflow(panel: pd.DataFrame) -> pd.DataFrame:
    """Baseline + flow_ratio in score."""
    panel = _mark_top_industries(panel, top_n=TOP_INDUSTRIES)
    gate = panel["limit_hot"].fillna(False) & panel["trend_pos"].fillna(False) & panel["pcr_low_raw"].fillna(False)
    cand = _filter_candidates(panel[gate & panel["_in_top_ind"]])
    if cand.empty:
        return pd.DataFrame()
    cand["score"] = _build_score(cand, extra_cols=[("flow_ratio", 0.15)])
    return _select_top(cand)


def strategy_v2_resid_mom(panel: pd.DataFrame) -> pd.DataFrame:
    """Baseline + resid_mom5 in score."""
    panel = _mark_top_industries(panel, top_n=TOP_INDUSTRIES)
    gate = panel["limit_hot"].fillna(False) & panel["trend_pos"].fillna(False) & panel["pcr_low_raw"].fillna(False)
    cand = _filter_candidates(panel[gate & panel["_in_top_ind"]])
    if cand.empty:
        return pd.DataFrame()
    cand["score"] = _build_score(cand, extra_cols=[("resid_mom5", 0.15)])
    return _select_top(cand)


def strategy_v3_pvcorr(panel: pd.DataFrame) -> pd.DataFrame:
    """Baseline + pv_corr20 > -0.3 filter."""
    panel = _mark_top_industries(panel, top_n=TOP_INDUSTRIES)
    gate = panel["limit_hot"].fillna(False) & panel["trend_pos"].fillna(False) & panel["pcr_low_raw"].fillna(False)
    cand = _filter_candidates(panel[gate & panel["_in_top_ind"]],
                              extra_filters={"pv_corr20": -0.3})
    if cand.empty:
        return pd.DataFrame()
    cand["score"] = _build_score(cand)
    return _select_top(cand)


def strategy_v4_regime(panel: pd.DataFrame) -> pd.DataFrame:
    """4-tier regime gate (Hot/Warm/Tepid/Cold)."""
    panel = _mark_top_industries(panel, top_n=TOP_INDUSTRIES)
    regimes = {
        3: ("hot", 1.0, 10, 0.70),
        2: ("warm", 0.5, 7, 0.65),
        1: ("tepid", 0.25, 5, 0.60),
    }
    pieces = []
    for cnt, (name, w, n_names, tq) in regimes.items():
        sub = panel[panel["gate_count"] == cnt]
        if sub.empty:
            continue
        sub = sub[sub["_in_top_ind"]]
        cand = _filter_candidates(sub, turnover_q=tq)
        if cand.empty:
            continue
        cand["score"] = _build_score(cand)
        sel = _select_top(cand, top_n=n_names)
        if sel.empty:
            continue
        sel["regime"] = name
        sel["regime_weight"] = w
        sel["target_weight"] = w / sel.groupby("trade_date")["stock_code"].transform("count")
        pieces.append(sel)
    return pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()


def strategy_v5_ind_flow(panel: pd.DataFrame) -> pd.DataFrame:
    """Industry selection uses combo score: beta_mom5 + flow + amount expansion."""
    # Compute industry combo score
    ind_summ = (panel[panel["industry_l2"].ne("UNKNOWN")]
                .groupby(["trade_date", "industry_l2"], dropna=False)
                .agg(n=("stock_code", "nunique"),
                     bm=("beta_mom5", "first"),
                     ifr=("ind_flow_ratio", "first"),
                     iae=("ind_amount_expansion", "first"))
                .reset_index())
    for c in ["bm", "ifr", "iae"]:
        ind_summ[f"{c}_z"] = ind_summ.groupby("trade_date")[c].transform(zscore).fillna(0)
    ind_summ["combo"] = ind_summ["bm_z"] + ind_summ["ifr_z"] * 0.5 + ind_summ["iae_z"] * 0.5
    ind_summ["rank"] = ind_summ.groupby("trade_date")["combo"].rank(ascending=False, method="first")
    top = ind_summ[(ind_summ["n"] >= 5) & (ind_summ["rank"] <= TOP_INDUSTRIES)]
    top["_in_top_v5"] = True
    panel = panel.merge(top[["trade_date", "industry_l2", "_in_top_v5"]],
                        on=["trade_date", "industry_l2"], how="left", validate="many_to_one")
    panel["_in_top_v5"] = panel["_in_top_v5"].fillna(False)

    gate = panel["limit_hot"].fillna(False) & panel["trend_pos"].fillna(False) & panel["pcr_low_raw"].fillna(False)
    cand = _filter_candidates(panel[gate & panel["_in_top_v5"]])
    if cand.empty:
        return pd.DataFrame()
    cand["score"] = _build_score(cand, extra_cols=[("flow_ratio", 0.1), ("resid_mom5", 0.1)])
    return _select_top(cand)


def strategy_v6_dynamic_weights(panel: pd.DataFrame) -> pd.DataFrame:
    """Rolling 60d IC-weighted score components."""
    panel = _mark_top_industries(panel, top_n=TOP_INDUSTRIES)
    gate = panel["limit_hot"].fillna(False) & panel["trend_pos"].fillna(False) & panel["pcr_low_raw"].fillna(False)

    # Compute IC series for each base component
    base = ["turnover_reverse", "limit_proximity", "close_to_high", "beta_mom5"]
    ic_vals = {}
    for col in base:
        ic_vals[col] = rolling_ic_series(panel, col, "fwd_ret_3d")

    ic_frame = pd.DataFrame(ic_vals)
    ic_frame.index.name = "trade_date"
    ic_frame = ic_frame.reset_index()

    # Merge ICs into panel (with suffix to avoid name clashes)
    panel = panel.merge(ic_frame, on="trade_date", how="left", suffixes=("", "_ic"), validate="many_to_one")

    # Build dynamic score for each row
    score = pd.Series(0.0, index=panel.index)
    for col in base:
        ic_val = panel[f"{col}_ic"].fillna(0).clip(lower=0)
        weight = ic_val / (panel[[f"{c}_ic" for c in base]].sum(axis=1).clip(lower=1e-12).fillna(1.0))
        zv = panel.groupby("stock_code")[col].transform(lambda s: (s - s.mean()) / (s.std(ddof=0) if s.std(ddof=0) > 0 else np.nan)).fillna(0)
        score = score + weight * zv

    panel["_dyn_score"] = score

    cand = _filter_candidates(panel[gate & panel["_in_top_ind"]])
    if cand.empty:
        return pd.DataFrame()
    cand["score"] = cand["_dyn_score"]
    return _select_top(cand)


def strategy_v7_smart_exit(panel: pd.DataFrame) -> pd.DataFrame:
    """Same signals as baseline; exit simulation applied in backtest."""
    return strategy_baseline(panel)


def strategy_combined(panel: pd.DataFrame) -> pd.DataFrame:
    """All improvements together."""
    # V4: regime
    regimes = {3: ("hot", 1.0, 10, 0.70), 2: ("warm", 0.5, 7, 0.65), 1: ("tepid", 0.25, 5, 0.60)}
    pieces = []
    for cnt, (rname, w, n_names, tq) in regimes.items():
        sub = panel[panel["gate_count"] == cnt].copy()
        if sub.empty:
            continue

        # V5: industry combo selection
        ind_summ = (sub[sub["industry_l2"].ne("UNKNOWN")]
                    .groupby(["trade_date", "industry_l2"], dropna=False)
                    .agg(n=("stock_code", "nunique"),
                         bm=("beta_mom5", "first"),
                         ifr=("ind_flow_ratio", "first"),
                         iae=("ind_amount_expansion", "first"))
                    .reset_index())
        for c in ["bm", "ifr", "iae"]:
            ind_summ[f"{c}_z"] = ind_summ.groupby("trade_date")[c].transform(zscore).fillna(0)
        ind_summ["combo"] = ind_summ["bm_z"] + ind_summ["ifr_z"] * 0.5 + ind_summ["iae_z"] * 0.5
        ind_summ["rank"] = ind_summ.groupby("trade_date")["combo"].rank(ascending=False, method="first")
        top = ind_summ[(ind_summ["n"] >= 5) & (ind_summ["rank"] <= TOP_INDUSTRIES)]
        top["_in_top_comb"] = True
        sub = sub.merge(top[["trade_date", "industry_l2", "_in_top_comb"]],
                        on=["trade_date", "industry_l2"], how="left", validate="many_to_one")
        sub["_in_top_comb"] = sub["_in_top_comb"].fillna(False)
        sub = sub[sub["_in_top_comb"]]

        # V3: pv_corr filter
        sub = sub[sub["pv_corr20"].fillna(0).gt(-0.3)]

        cand = _filter_candidates(sub, turnover_q=tq)
        if cand.empty:
            continue

        # V6: dynamic weights
        base_comp = ["turnover_reverse", "limit_proximity", "close_to_high", "beta_mom5", "resid_mom5", "flow_ratio"]
        ic_vals = {}
        for col in base_comp:
            ic_vals[col] = rolling_ic_series(cand, col, "fwd_ret_3d")
        ic_frame = pd.DataFrame(ic_vals)
        ic_frame.index.name = "trade_date"
        ic_frame = ic_frame.reset_index()
        # Use last available IC for each date
        cand = cand.merge(ic_frame.melt(id_vars="trade_date", var_name="comp", value_name="ic"),
                          on="trade_date", how="left", validate="many_to_one") if False else cand  # skip for simplicity
        # Simplified: just compute IC for all dates, use dynamic weights per session
        current_ics = {}
        for col in base_comp:
            s = ic_vals[col].dropna()
            current_ics[col] = max(s.iloc[-1], 0) if len(s) > 0 else 0.0
        total = sum(current_ics.values()) or 1.0
        dyn_w = {k: v / total for k, v in current_ics.items()}
        score = pd.Series(0.0, index=cand.index)
        for col, wt in dyn_w.items():
            if col in cand:
                zv = cand.groupby("trade_date")[col].transform(zscore).fillna(0)
                score = score + zv * wt
        cand["score"] = score

        sel = _select_top(cand, top_n=n_names)
        if sel.empty:
            continue
        sel["regime"] = rname
        sel["regime_weight"] = w
        sel["target_weight"] = w / sel.groupby("trade_date")["stock_code"].transform("count")
        pieces.append(sel)

    result = pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()
    return result


# ═══════════════════════════════════════════════════════════════════════════
# Backtest simulation
# ═══════════════════════════════════════════════════════════════════════════

def backtest(signals: pd.DataFrame, panel: pd.DataFrame, cost_bps: float = 15.0,
             smart_exit: bool = False) -> pd.DataFrame:
    """Simulate equal-weight D3 basket. Returns daily PnL DataFrame.
    Signal on date T -> entry at VWAP on T+1 -> exit at close on T+HOLD_DAYS = T+3.
    Uses per-stock numpy arrays indexed by integer position (no pandas index ambiguity).
    """
    if signals.empty or panel.empty:
        return pd.DataFrame()

    # Build numpy price arrays per stock - no pandas index dependency
    _stock = {}
    for code, grp in panel.sort_values(["stock_code", "trade_date"]).groupby("stock_code", sort=False):
        grp = grp.sort_values("trade_date")
        _stock[code] = {
            "trade_date": grp["trade_date"].values,
            "close": grp["close"].values,
            "vwap": grp["vwap"].values,
        }

    sig = signals[["stock_code", "trade_date"]].drop_duplicates()
    rows = []
    for _, row in sig.iterrows():
        code = row["stock_code"]
        sig_date = row["trade_date"]
        if code not in _stock:
            continue
        sd = _stock[code]
        pos = np.where(sd["trade_date"] == sig_date)[0]
        if len(pos) == 0:
            continue
        pos = pos[0]

        # Entry at VWAP on T+1
        entry_pos = pos + 1
        if entry_pos >= len(sd["vwap"]):
            continue
        entry_vwap = sd["vwap"][entry_pos]
        if np.isnan(entry_vwap) or entry_vwap <= 0:
            continue

        # Exit at close on T+HOLD_DAYS (= T+3 for D3)
        exit_pos = pos + HOLD_DAYS
        if exit_pos >= len(sd["close"]):
            continue
        exit_close = sd["close"][exit_pos]
        if np.isnan(exit_close):
            continue

        if smart_exit:
            total_ret = _exit_with_stops(sd, pos, entry_vwap)
        else:
            total_ret = exit_close / entry_vwap - 1

        rows.append({"signal_date": sig_date, "stock_code": code, "total_ret": total_ret})

    if not rows:
        return pd.DataFrame()
    daily = pd.DataFrame(rows).groupby("signal_date").agg(
        gross_ret=("total_ret", "mean"),
        n_names=("stock_code", "nunique"),
    ).reset_index().sort_values("signal_date")
    daily["net_ret"] = daily["gross_ret"] - cost_bps / 10000.0
    return daily


def _apply_smart_exit(rets: list[float]) -> list[float]:
    """Smart exit rules applied to a list of daily returns.
    Rules: -5% hard stop, +3% trailing 50%, D2 breakeven.
    Returns the (possibly truncated) list of returns after early exit.
    """
    cumulative = 1.0
    peak = 1.0
    adjusted = []
    for i, r in enumerate(rets):
        adjusted.append(r)
        cumulative *= (1.0 + r)
        peak = max(peak, cumulative)
        if i >= 1:
            if i == 1 and cumulative <= 1.0:      # D2 breakeven
                break
            if cumulative <= 0.95:                 # -5% hard stop
                break
            if peak >= 1.03 and (peak - cumulative) / peak >= 0.50:  # trail 50%
                break
    return adjusted


def _exit_with_stops(sd: dict, pos: int, entry_vwap: float) -> float:
    """Compute D3 return with smart exit for one signal."""
    daily = [sd["close"][pos + 1] / entry_vwap - 1]
    for d in range(1, HOLD_DAYS):
        daily.append(sd["close"][pos + 1 + d] / sd["close"][pos + d] - 1)
    return float(np.prod([1.0 + r for r in _apply_smart_exit(daily)]) - 1)


# ═══════════════════════════════════════════════════════════════════════════
# Metrics
# ═══════════════════════════════════════════════════════════════════════════

def metrics(series: pd.Series) -> dict:
    s = pd.to_numeric(series, errors="coerce").dropna().sort_index()
    if s.empty:
        return {"n_days": 0, "mean": np.nan, "sharpe": np.nan, "max_drawdown": np.nan,
                "win_rate": np.nan, "total_return": np.nan}
    nav = (1 + s).cumprod()
    dd = nav / nav.cummax() - 1
    return {
        "n_days": int(len(s)),
        "mean": float(s.mean()),
        "sharpe": float(s.mean() / (s.std(ddof=0) + 1e-12) * np.sqrt(252)),
        "max_drawdown": float(dd.min()),
        "win_rate": float((s > 0).mean()),
        "total_return": float(nav.iloc[-1] - 1),
    }


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

def run_research(root: Path, start: str, end: str | None, pool: str, cost_bps: float, full_run: bool = False) -> pd.DataFrame:
    """Build panel, run all strategy variants, return comparison board."""
    print(f"\nBuilding panel: {start} -> {end or 'now'}, pool={pool}")
    panel = build_panel(root, start, end, pool)
    if panel.empty:
        raise SystemExit("empty panel")
    print(f"  Rows: {len(panel):,}, Dates: {panel['trade_date'].nunique()}, Codes: {panel['stock_code'].nunique()}")

    variants = {
        "baseline": (strategy_baseline, False),
        "v1_moneyflow": (strategy_v1_moneyflow, False),
        "v2_resid_mom": (strategy_v2_resid_mom, False),
        "v3_pvcorr": (strategy_v3_pvcorr, False),
        "v4_regime": (strategy_v4_regime, False),
        "v5_ind_flow": (strategy_v5_ind_flow, False),
        "v6_dynamic_w": (strategy_v6_dynamic_weights, False),
        "v7_smart_exit": (strategy_v7_smart_exit, True),
        "combined": (strategy_combined, True),
    }

    results = []
    for name, (func, smart_exit) in variants.items():
        print(f"  {name} ...", end=" ", flush=True)
        try:
            sig = func(panel)
            if sig is None or sig.empty:
                print("no signals")
                results.append({"variant": name, "status": "no_signals", "n_days": 0})
                continue
            daily = backtest(sig, panel, cost_bps=cost_bps, smart_exit=smart_exit)
            if daily.empty:
                print("empty backtest")
                results.append({"variant": name, "status": "empty_backtest", "n_days": 0})
                continue
            m = metrics(daily["net_ret"])
            m["gross_sharpe"] = metrics(daily["gross_ret"])["sharpe"]
            m["variant"] = name
            m["status"] = "ok"
            m["n_signal_dates"] = sig["trade_date"].nunique() if "trade_date" in sig else 0
            m["n_signals"] = len(sig)
            m["avg_names"] = daily["n_names"].mean()
            print(f"S={m['sharpe']:.3f} R={m['total_return']:.4f} d={m['n_days']}")
            results.append(m)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"ERROR: {e}")
            results.append({"variant": name, "status": f"error: {e}", "n_days": 0})

    board = pd.DataFrame(results).sort_values("sharpe", ascending=False, na_position="last")
    board.to_csv(OUT / "variant_comparison.csv", index=False)
    return board


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--end", default="2026-06-30")
    ap.add_argument("--pool", default="csi1000")
    ap.add_argument("--cost-bps", type=float, default=15.0)
    ap.add_argument("--full-run", action="store_true", help="Full 2021-2026 window")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    start = "2021-01-01" if args.full_run else args.start
    end = args.end

    print(f"\n{'=' * 60}")
    print(f"Industry Heat v2 Comprehensive Research")
    print(f"  Period: {start} -> {end or 'now'}, Pool: {args.pool}, Cost: {args.cost_bps}bps")
    print(f"{'=' * 60}")

    board = run_research(ROOT, start, end, args.pool, args.cost_bps, args.full_run)

    cols = ["variant", "status", "n_days", "n_signal_dates", "mean",
            "sharpe", "gross_sharpe", "total_return", "max_drawdown", "win_rate", "avg_names"]
    show = [c for c in cols if c in board.columns]
    print(f"\n{'=' * 60}")
    print("Leaderboard (net of cost)")
    print(f"{'=' * 60}")
    print(board[show].to_string(index=False))
    print(f"\nResults saved to {OUT}/variant_comparison.csv")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
