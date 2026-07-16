#!/usr/bin/env python3
"""
Industry Heat v3 Research — corrected backtest + all 7 variants.

Tests the 7 improvements over the baseline tradable_diffusion_v1 strategy.
All variants are evaluated with a correct D3 rolling-tranche backtest that
does NOT use "pos + HOLD_DAYS" numpy index arithmetic.

Architecture:
  build_panel() -> single rich panel (no fwd_ret_3d look-ahead)
  strategy_*() -> each variant returns signal DataFrame
  backtest_v3() -> date-based D3 simulation, round-trip cost, signal_date PnL attribution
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
OUT = ROOT / "output" / "industry_heat_v3_comprehensive"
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
# Panel builder — loads everything once (no fwd_ret_3d look-ahead)
# ═══════════════════════════════════════════════════════════════════════════

def build_panel(root: Path, start: str, end: str | None, pool: str = "csi1000") -> pd.DataFrame:
    """Build a comprehensive panel with all data for all 7 improvements.

    The data request extends 30 calendar days before start so
    rolling/pct_change features (ret_5d, amount_rel20, etc.) have valid
    lookback.  Rows before start are discarded after feature computation.

    No forward-looking computation (fwd_ret_3d removed).
    """
    from datetime import datetime, timedelta
    buffer_start = (datetime.strptime(start, "%Y-%m-%d") - timedelta(days=30)).strftime("%Y-%m-%d")
    _orig_start_ts = pd.Timestamp(start)
    # Use buffer_start for data request; keep _orig_start_ts for filtering
    provider = LocalTushareProvider(root)
    codes = provider.universe(pool, as_of=end or start)
    request = DataRequest.build(start=buffer_start, end=end, stock_codes=codes)

    # ── stock daily ────────────────────────────────────────────────────────
    panel = provider.read("stock_daily", request)
    if panel.empty:
        return pd.DataFrame()
    panel = panel.sort_values(["stock_code", "trade_date"]).copy()
    g = panel.groupby("stock_code", group_keys=False)
    panel["ret_1d"] = g["close"].pct_change()
    panel["ret_5d"] = g["close"].pct_change(5)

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

    # ═══ Drop buffer rows before the original start date ═══
    _before = len(panel)
    panel = panel[panel["trade_date"] >= _orig_start_ts].copy()
    _dropped = _before - len(panel)
    print(f"  [build_panel] lookback buffer: {_dropped} rows dropped")

    # Trend & PCR flags
    panel["trend_pos"] = panel["market_ret_20"].gt(0)
    panel["pcr_low_raw"] = panel["pcr_z20"].lt(0)
    panel["gate_count"] = (
        panel["limit_hot"].fillna(False).astype(int)
        + panel["trend_pos"].fillna(False).astype(int)
        + panel["pcr_low_raw"].fillna(False).astype(int)
    )

    # Pv-correlation: compute per stock (no look-ahead)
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
    """Rolling 60d rank IC-weighted score (using ret_5d, no look-ahead)."""
    panel = _mark_top_industries(panel, top_n=TOP_INDUSTRIES)
    gate = panel["limit_hot"].fillna(False) & panel["trend_pos"].fillna(False) & panel["pcr_low_raw"].fillna(False)
    
    base = ["turnover_reverse", "limit_proximity", "close_to_high", "beta_mom5"]
    
    # Compute IC for each component per date using trailing 60d rank IC with ret_5d
    all_dates = sorted(panel["trade_date"].unique())
    ic_series = {}
    for col in base:
        vals = []
        for i, dt in enumerate(all_dates):
            window_start = all_dates[max(0, i - 59)]
            sub = panel[(panel["trade_date"] >= window_start) & (panel["trade_date"] <= dt)][[col, "ret_5d"]].dropna()
            if len(sub) < 20:
                vals.append(0.0)
            else:
                vals.append(sub[col].corr(sub["ret_5d"], method="spearman"))
        ic_series[col] = pd.Series(vals, index=pd.Index(all_dates, name="trade_date"))
    
    ic_frame = pd.DataFrame(ic_series).reset_index()
    
    # Merge IC into panel
    panel = panel.merge(ic_frame, on="trade_date", how="left", suffixes=("", "_ic"), validate="many_to_one")
    
    # Build dynamic score
    score = pd.Series(0.0, index=panel.index)
    for col in base:
        ic_raw = panel[f"{col}_ic"].fillna(0).clip(lower=0)
        total_ic = panel[[f"{c}_ic" for c in base]].sum(axis=1).clip(lower=1e-12)
        w = ic_raw / total_ic
        zv = panel.groupby("trade_date")[col].transform(
            lambda s: (s - s.mean()) / (s.std(ddof=0) if s.std(ddof=0) > 0 else 1.0)
        ).fillna(0)
        score = score + w * zv
    
    panel["_dyn_score"] = score
    
    cand = _filter_candidates(panel[gate & panel["_in_top_ind"]])
    if cand.empty:
        return pd.DataFrame()
    cand["score"] = cand["_dyn_score"]
    return _select_top(cand)


def strategy_v7_smart_exit(panel: pd.DataFrame) -> pd.DataFrame:
    """Same signals as baseline; exit simulation applied in backtest."""
    return strategy_baseline(panel)



def strategy_v8_v4_v1_v2(panel: pd.DataFrame) -> pd.DataFrame:
    """V4 regime gate + V1 moneyflow alpha + V2 resid_mom alpha.
    
    Multi-tier gate (hot/warm/tepid) as beta layer.
    Score includes flow_ratio (V1) and resid_mom5 (V2) on top of baseline.
    Regime weights applied for position sizing.
    """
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
        cand["score"] = _build_score(cand, extra_cols=[("flow_ratio", 0.15), ("resid_mom5", 0.15)])
        sel = _select_top(cand, top_n=n_names)
        if sel.empty:
            continue
        sel["regime"] = name
        sel["regime_weight"] = w
        sel["target_weight"] = w / sel.groupby("trade_date")["stock_code"].transform("count")
        pieces.append(sel)
    return pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()


def strategy_combined(panel: pd.DataFrame) -> pd.DataFrame:
    """All improvements together — regime + industry flow + pv_corr + dynamic IC.
    
    WARNING: This combines many modifications on the same data and is
    extremely prone to overfitting. Included for completeness only.
    """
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
        
        # V6: dynamic weights (using only ret_5d — no look-ahead)
        base_comp = ["turnover_reverse", "limit_proximity", "close_to_high", "beta_mom5"]
        ic_vals = {}
        for col in base_comp:
            dates = sorted(cand["trade_date"].unique())
            vals = []
            for dt in dates:
                di = sorted(cand["trade_date"].unique()).index(dt)
                sub = cand[cand["trade_date"].between(dates[max(0, di - 59)], dt)][[col, "ret_5d"]].dropna()
                if len(sub) < 20:
                    vals.append(np.nan)
                else:
                    vals.append(sub[col].corr(sub["ret_5d"], method="spearman"))
            ic_vals[col] = pd.Series(vals, index=pd.Index(dates))
        
        ic_df = pd.DataFrame(ic_vals)
        ic_df.index.name = "trade_date"
        ic_df = ic_df.reset_index()
        cand = cand.merge(ic_df, on="trade_date", how="left", suffixes=("", "_ic"), validate="many_to_one")
        
        score = pd.Series(0.0, index=cand.index)
        for col in base_comp:
            ic_v = cand[f"{col}_ic"].fillna(0).clip(lower=0)
            total_ic = cand[[f"{c}_ic" for c in base_comp]].sum(axis=1).clip(lower=1e-12)
            weight = ic_v / total_ic
            zv = cand.groupby("trade_date")[col].transform(lambda s: (s - s.mean()) / (s.std(ddof=0) if s.std(ddof=0) > 0 else 1.0)).fillna(0)
            score = score + weight * zv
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
# Corrected Backtest — D3 rolling-tranche, date-based, no "pos + d"
# ═══════════════════════════════════════════════════════════════════════════

def backtest_v3(signals: pd.DataFrame, panel: pd.DataFrame, cost_bps: float = 15.0,
                smart_exit: bool = False) -> pd.DataFrame:
    """Correct D3 rolling-tranche simulation — pure date-based, no position arithmetic.
    
    For each signal on date T:
      - Entry at next VWAP (T+1 trading day)
      - Exit at close T+1+HOLD_DAYS trading days after T (D3 = 3 days exposure)
      - Total return = close[exit_date] / vwap[entry_date] - 1
      - Round-trip cost = 2 * cost_bps
    
    Uses a MARKET-WIDE trading calendar (all dates observed in panel) to
    determine entry/exit dates consistently across stocks. This avoids the
    per-stock position-array gaps caused by suspensions or sparse data.
    
    PnL is attributed to signal_date for fair variant comparison.
    """
    if signals.empty or panel.empty:
        return pd.DataFrame()

    # ── Build market-wide trading calendar (sorted, deduplicated) ──
    all_dates = sorted(panel["trade_date"].unique())
    date_to_pos = {d: i for i, d in enumerate(all_dates)}

    # ── Build per-stock price lookup (date-keyed dictionaries) ──
    stock_close = {}
    stock_vwap = {}
    for code, grp in panel.groupby("stock_code", sort=False):
        grp = grp.sort_values("trade_date")
        stock_close[code] = dict(zip(grp["trade_date"], grp["close"]))
        stock_vwap[code] = dict(zip(grp["trade_date"], grp["vwap"]))

    one_way_cost = cost_bps / 10000.0
    round_trip_cost = 2.0 * one_way_cost

    # Merge regime_weight from signals if present
    if "regime_weight" in signals.columns:
        sig_weights = signals[["stock_code", "trade_date", "regime_weight"]].drop_duplicates()
    else:
        sig_weights = None

    rows = []
    sig = signals[["stock_code", "trade_date"]].drop_duplicates()

    for _, row in sig.iterrows():
        code = row["stock_code"]
        sig_date = row["trade_date"]

        # Look up signal date position in MARKET calendar
        sig_cal_pos = date_to_pos.get(sig_date)
        if sig_cal_pos is None:
            continue

        # Entry date = next trading day in market calendar
        entry_cal_pos = sig_cal_pos + 1
        if entry_cal_pos >= len(all_dates):
            continue
        entry_date = all_dates[entry_cal_pos]

        # Exit date = HOLD_DAYS trading days after signal in market calendar
        exit_cal_pos = sig_cal_pos + 1 + HOLD_DAYS  # exit = entry_date + HOLD_DAYS, matching admission convention
        if exit_cal_pos >= len(all_dates):
            continue
        exit_date = all_dates[exit_cal_pos]

        # Look up prices for this stock
        entry_vwap = stock_vwap.get(code, {}).get(entry_date, np.nan)
        if not (np.isfinite(entry_vwap) and entry_vwap > 0):
            continue

        exit_close = stock_close.get(code, {}).get(exit_date, np.nan)
        if not (np.isfinite(exit_close) and exit_close > 0):
            continue

        total_ret = exit_close / entry_vwap - 1

        if smart_exit:
            # Re-compute daily returns for stop/trail logic
            daily_rets = []
            prev = entry_vwap
            for cp in range(entry_cal_pos, exit_cal_pos + 1):
                cd = all_dates[cp]
                c = stock_close.get(code, {}).get(cd, np.nan)
                if not np.isfinite(c):
                    daily_rets = []
                    break
                daily_rets.append(c / prev - 1)
                prev = c
            if daily_rets:
                total_ret = float(np.prod([1.0 + r for r in _apply_smart_exit(daily_rets)]) - 1)

        rows.append({
            "signal_date": sig_date,
            "stock_code": code,
            "total_ret": total_ret,
            "net_ret": total_ret - round_trip_cost,
            "entry_date": entry_date,
            "exit_date": exit_date,
        })

    if not rows:
        return pd.DataFrame()

    daily = pd.DataFrame(rows)

    # Apply regime_weight scaling if available
    if sig_weights is not None:
        daily = daily.merge(
            sig_weights.rename(columns={"trade_date": "signal_date"}),
            on=["stock_code", "signal_date"], how="left", validate="one_to_one")
        w = daily.get("regime_weight", pd.Series(1.0, index=daily.index)).fillna(1.0)
        daily["gross_ret"] = daily["total_ret"] * w
        daily["net_ret_scaled"] = daily["net_ret"] * w
        daily = daily.groupby("signal_date").agg(
            gross_ret=("gross_ret", "mean"),
            net_ret=("net_ret_scaled", "mean"),
            n_names=("stock_code", "nunique"),
        ).reset_index()
    else:
        daily = daily.groupby("signal_date").agg(
            gross_ret=("total_ret", "mean"),
            net_ret=("net_ret", "mean"),
            n_names=("stock_code", "nunique"),
        ).reset_index()

    return daily.sort_values("signal_date")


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

def run_research(root: Path, start: str, end: str | None, pool: str, cost_bps: float) -> pd.DataFrame:
    """Build panel, run all strategy variants, return comparison board."""
    print(f"\nBuilding panel: {start} -> {end or 'now'}, pool={pool}")
    panel = build_panel(root, start, end, pool)
    if panel.empty:
        raise SystemExit("empty panel")
    print(f"  Rows: {len(panel):,}, Dates: {panel['trade_date'].nunique()}, Codes: {panel['stock_code'].nunique()}")

    variants = {
        "v8_v4_v1_v2": (strategy_v8_v4_v1_v2, False),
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
            if sig is None or (isinstance(sig, pd.DataFrame) and sig.empty):
                print("no signals")
                results.append({"variant": name, "status": "no_signals", "n_days": 0})
                continue
            daily = backtest_v3(sig, panel, cost_bps=cost_bps, smart_exit=smart_exit)
            if daily is None or daily.empty:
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
    board.to_csv(OUT / "variant_comparison_v3.csv", index=False)
    return board


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--end", default="2026-06-30")
    ap.add_argument("--pool", default="csi1000")
    ap.add_argument("--cost-bps", type=float, default=15.0)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    start = args.start
    end = args.end

    print(f"\n{'=' * 60}")
    print(f"Industry Heat v3 Research (corrected backtest)")
    print(f"  Period: {start} -> {end or 'now'}, Pool: {args.pool}, Cost: {args.cost_bps}bps rt")
    print(f"{'=' * 60}")

    board = run_research(ROOT, start, end, args.pool, args.cost_bps)

    cols = ["variant", "status", "n_days", "n_signal_dates", "mean",
            "sharpe", "gross_sharpe", "total_return", "max_drawdown", "win_rate", "avg_names"]
    show = [c for c in cols if c in board.columns]
    print(f"\n{'=' * 60}")
    print("Leaderboard (net of cost, round-trip)")
    print(f"{'=' * 60}")
    print(board[show].to_string(index=False))
    print(f"\nResults saved to {OUT}/variant_comparison_v3.csv")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
