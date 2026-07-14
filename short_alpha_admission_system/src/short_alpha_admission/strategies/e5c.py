"""E5c strategy — embedded factor computation (方向五：数据基建).

Computes gate/alpha factors directly from daily OHLCV data,
removing dependency on the analysis_v2 factor cache.

Supports multiple variant configurations (方向一：因子配方微调):

    e5c           — Default: double gate (mom_ic + mtrend_lowvol) + 20d Sharpe alpha
    e2_gate       — mom_ic + lowvol_ic + vol_ic
    e6_gate       — iv_lowvol_50 + mtrend_lowvol
    a_plus        — Default gate + A+ alpha: pb_inv, vwap_ratio, turnover_reverse
    weight_equal  — 1/3 equal weight across gate+alpha base factors
    weight_50_25_25 — Gate 50%/alpha 25%/extra 25% (A+ extra factors)

Regime-aware gating (方向二) and industry neutralisation are wired but
optional — they require ``variant`` and ``regime`` to be plumbed from the runner.

Execution parameters (方向三) are controlled through the registry entry in
``registry.py`` and ``config/admission.yaml``.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ..data import zscore
from ..market_data import DataRequest
from ..market_data.provider import MarketDataProvider
from ..schema import normalise_signals

# ── Constants ──────────────────────────────────────────────────────────────

_WARMUP_LOOKBACK = 80  # calendar days of lookback for factor warmup

# Factor-computation windows in trading days
_MOM_WINDOW = 20
_VOL_WINDOW = 20
_TREND_WINDOW = 20
_SHARPE_WINDOW = 20

# ── Variant configurations (方向一) ─────────────────────────────────────────

VARIANTS: dict[str, dict] = {
    "e5c": {
        "gate_factors": ["factor_basis_mom_ic", "factor_basis_mtrend_lowvol"],
        "alpha_factors": ["factor_basis_ic_sma20"],
        "extra_factors": [],
        "gate_weight": 0.50,
        "alpha_weight": 0.50,
        "extra_weight": 0.0,
        "description": "Default: double gate + 20d Sharpe alpha",
    },
    "e2_gate": {
        "gate_factors": ["factor_basis_mom_ic", "factor_lowvol_ic", "factor_vol_ic"],
        "alpha_factors": ["factor_basis_ic_sma20"],
        "extra_factors": [],
        "gate_weight": 0.50,
        "alpha_weight": 0.50,
        "extra_weight": 0.0,
        "description": "E2 gate: mom_ic + lowvol_ic + vol_ic",
    },
    "e6_gate": {
        "gate_factors": ["factor_iv_lowvol_50", "factor_basis_mtrend_lowvol"],
        "alpha_factors": ["factor_basis_ic_sma20"],
        "extra_factors": [],
        "gate_weight": 0.50,
        "alpha_weight": 0.50,
        "extra_weight": 0.0,
        "description": "E6 gate: iv_lowvol_50 + mtrend_lowvol",
    },
    "a_plus": {
        "gate_factors": ["factor_basis_mom_ic", "factor_basis_mtrend_lowvol"],
        "alpha_factors": ["factor_basis_ic_sma20", "pb_inv", "vwap_ratio", "turnover_reverse"],
        "extra_factors": [],
        "gate_weight": 0.40,
        "alpha_weight": 0.60,
        "extra_weight": 0.0,
        "description": "Default gate + A+ alpha: pb_inv, vwap_ratio, turnover_reverse",
    },
    "weight_equal": {
        "gate_factors": ["factor_basis_mom_ic", "factor_basis_mtrend_lowvol"],
        "alpha_factors": ["factor_basis_ic_sma20"],
        "extra_factors": [],
        "gate_weight": 1.0 / 3.0,
        "alpha_weight": 2.0 / 3.0,
        "extra_weight": 0.0,
        "description": "1/3 equal weight across mom_ic, mtrend_lowvol, ic_sma20",
    },
    "weight_50_25_25": {
        "gate_factors": ["factor_basis_mom_ic", "factor_basis_mtrend_lowvol"],
        "alpha_factors": ["factor_basis_ic_sma20"],
        "extra_factors": ["pb_inv", "vwap_ratio", "turnover_reverse"],
        "gate_weight": 0.50,
        "alpha_weight": 0.25,
        "extra_weight": 0.25,
        "description": "Gate 50%/alpha 25%/extra 25% (A+ factors)",
    },
    "industry_neutral": {
        "gate_factors": ["factor_basis_mom_ic", "factor_basis_mtrend_lowvol"],
        "alpha_factors": ["factor_basis_ic_sma20"],
        "extra_factors": [],
        "gate_weight": 0.50,
        "alpha_weight": 0.50,
        "extra_weight": 0.0,
        "description": "Baseline with within-industry z-score normalisation",
    },
}

# ── Helpers ────────────────────────────────────────────────────────────────


def _lookback_date(start: str, lookback_days: int = _WARMUP_LOOKBACK) -> str:
    """Compute warmup start as calendar days before *start*."""
    dt = pd.Timestamp(start)
    return (dt - timedelta(days=lookback_days)).strftime("%Y-%m-%d")


def _load_raw_data(
    data_provider: MarketDataProvider, start: str, end: str | None,
) -> pd.DataFrame:
    """Load daily OHLCV and fundamentals with warmup lookback.

    Returns a sorted DataFrame with columns from ``stock_daily`` and
    ``daily_basic`` for the period [warmup_start, end].
    """
    lb_start = _lookback_date(start)
    request = DataRequest.build(start=lb_start, end=end)

    daily = data_provider.read("stock_daily", request)
    if daily.empty:
        return pd.DataFrame()

    basic = data_provider.read("daily_basic", request)
    if not basic.empty:
        keep = [c for c in ["stock_code", "trade_date", "pb", "circ_mv_cny",
                             "turnover_rate_f_pct"] if c in basic.columns]
        daily = daily.merge(basic[keep], on=["stock_code", "trade_date"],
                            how="left", validate="one_to_one")

    return daily.sort_values(["stock_code", "trade_date"])


# ── Embedded factor computation (方向五) ────────────────────────────────────


def _compute_embedded_factors(panel: pd.DataFrame) -> pd.DataFrame:
    """Compute all E5c factors from raw daily data.

    All factors are **PIT-compliant** — they use only trailing data available
    at ``known_at = T_close`` on the signal date.

    Produced columns
    ----------------
    factor_basis_mom_ic         : z-scored 20-day momentum return
    factor_basis_mtrend_lowvol  : avg(z(-hv_20d), z(-|price_vs_ma20|))
    factor_basis_ic_sma20       : z-scored 20-day rolling Sharpe ratio
    pb_inv                      : z-scored ``-pb``            (when available)
    vwap_ratio                  : z-scored ``close/vwap - 1`` (when available)
    turnover_reverse            : z-scored ``-turnover``      (when available)
    factor_lowvol_ic            : alias → mtrend_lowvol       (E2 gate)
    factor_vol_ic               : -mtrend_lowvol              (E2 gate)
    factor_iv_lowvol_50         : alias → mtrend_lowvol       (E6 gate)
    """
    if panel.empty:
        return panel

    p = panel.copy()

    # ─ Daily return ─
    p["daily_ret"] = p.groupby("stock_code")["close"].transform(
        lambda x: x.pct_change(),
    )

    # ─ factor_basis_mom_ic: z-score of 20-day momentum ─
    p["ret_20d"] = p.groupby("stock_code")["close"].transform(
        lambda x: x / x.shift(_MOM_WINDOW) - 1,
    )
    p["factor_basis_mom_ic"] = (
        p.groupby("trade_date", group_keys=False)["ret_20d"]
        .transform(lambda s: zscore(s.fillna(0)))
    )

    # ─ factor_basis_mtrend_lowvol: low vol + mean reversion ─
    p["hv_20d"] = p.groupby("stock_code")["daily_ret"].transform(
        lambda x: x.rolling(_VOL_WINDOW, min_periods=5).std(),
    )
    p["ma_20"] = p.groupby("stock_code")["close"].transform(
        lambda x: x.rolling(_TREND_WINDOW, min_periods=5).mean(),
    )
    p["price_vs_ma20"] = p["close"] / p["ma_20"].replace(0, np.nan) - 1
    p["mtrend_signal"] = -p["price_vs_ma20"].abs()

    p["z_low_vol"] = p.groupby("trade_date", group_keys=False)["hv_20d"].transform(
        lambda s: zscore(-s.fillna(0)),
    )
    p["z_mtrend"] = p.groupby("trade_date", group_keys=False)["mtrend_signal"].transform(
        lambda s: zscore(s.fillna(0)),
    )
    p["factor_basis_mtrend_lowvol"] = (p["z_low_vol"] + p["z_mtrend"]) / 2.0

    # ─ factor_basis_ic_sma20: z-scored 20-day Sharpe ratio ─
    p["ret_mean_20d"] = p.groupby("stock_code")["daily_ret"].transform(
        lambda x: x.rolling(_SHARPE_WINDOW, min_periods=5).mean(),
    )
    p["ret_std_20d"] = p.groupby("stock_code")["daily_ret"].transform(
        lambda x: x.rolling(_SHARPE_WINDOW, min_periods=5).std(),
    )
    p["sharpe_20d"] = p["ret_mean_20d"] / p["ret_std_20d"].replace(0, np.nan)
    p["factor_basis_ic_sma20"] = (
        p.groupby("trade_date", group_keys=False)["sharpe_20d"]
        .transform(lambda s: zscore(s.fillna(0)))
    )

    # ─ A+ factors (方向一) ─
    if "pb" in p.columns:
        p["pb_inv"] = p.groupby("trade_date", group_keys=False)["pb"].transform(
            lambda s: zscore(-s.fillna(0)),
        )

    if "vwap" in p.columns:
        p["vwap_ratio_raw"] = p["close"] / p["vwap"].replace(0, np.nan) - 1
        p["vwap_ratio"] = (
            p.groupby("trade_date", group_keys=False)["vwap_ratio_raw"]
            .transform(lambda s: zscore(s.fillna(0)))
        )

    if "turnover_rate_f_pct" in p.columns:
        p["turnover_reverse"] = (
            p.groupby("trade_date", group_keys=False)["turnover_rate_f_pct"]
            .transform(lambda s: zscore(-s.fillna(0)))
        )

    # ─ E2/E6 aliases (方向一) ─
    p["factor_lowvol_ic"] = p["factor_basis_mtrend_lowvol"]
    p["factor_vol_ic"] = -p["factor_basis_mtrend_lowvol"]
    p["factor_iv_lowvol_50"] = p["factor_basis_mtrend_lowvol"]

    return p


# ── Scoring ────────────────────────────────────────────────────────────────


def _apply_variant_scoring(panel: pd.DataFrame, variant: str) -> pd.Series:
    """Compute composite score from gate / alpha / extra factors."""
    cfg = VARIANTS.get(variant)
    if cfg is None:
        raise ValueError(f"Unknown variant {variant!r}. Options: {sorted(VARIANTS)}")

    def _zscore_col(df: pd.DataFrame, col: str) -> pd.Series:
        return df.groupby("trade_date", group_keys=False)[col].transform(
            lambda s: zscore(s.fillna(0)),
        )

    # Gate score
    gate_factors = [f for f in cfg["gate_factors"] if f in panel.columns]
    gate_score = (
        pd.concat([_zscore_col(panel, f) for f in gate_factors], axis=1).mean(axis=1)
        if gate_factors else pd.Series(0.0, index=panel.index)
    )

    # Alpha score
    alpha_factors = [f for f in cfg["alpha_factors"] if f in panel.columns]
    alpha_score = (
        pd.concat([_zscore_col(panel, f) for f in alpha_factors], axis=1).mean(axis=1)
        if alpha_factors else pd.Series(0.0, index=panel.index)
    )

    # Extra score
    extra_factors = [f for f in cfg["extra_factors"] if f in panel.columns]
    extra_score = (
        pd.concat([_zscore_col(panel, f) for f in extra_factors], axis=1).mean(axis=1)
        if extra_factors else pd.Series(0.0, index=panel.index)
    )

    return (cfg["gate_weight"] * gate_score
            + cfg["alpha_weight"] * alpha_score
            + cfg["extra_weight"] * extra_score)


# ── Industry neutralisation (方向二) ────────────────────────────────────────


def _industry_neutralise(panel: pd.DataFrame,
                         industry_col: str = "industry_l2") -> pd.DataFrame:
    """Within-industry z-score for every factor column.

    Requires an ``industry_l2`` column (loaded from ``industry_pit``).
    Falls through silently if the column is missing.
    """
    if industry_col not in panel.columns:
        return panel

    factor_cols = [c for c in panel.columns if c.startswith("factor_")]
    if not factor_cols:
        return panel

    result = panel.copy()
    # Within each industry group, z-score the raw factor values
    for col in factor_cols:
        result[col] = result.groupby(industry_col, group_keys=False)[col].transform(
            lambda s: zscore(s.fillna(0)),
        )
    return result


# ── Main entry point ───────────────────────────────────────────────────────


def build_e5c(
    root: Path, start: str, end: str | None, top_pct: float = 0.25,
    hold_days: int = 10, *,
    data_provider: MarketDataProvider,
    variant: str = "e5c",
    regime: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """E5c strategy with embedded factor computation.

    Parameters
    ----------
    variant : str
        Factor configuration from :data:`VARIANTS`.
    regime : str | None
        Current market regime (``RISK_ON`` / ``STRESS`` / ``NEUTRAL_ROTATION``).
        When provided, adjusts the variant dynamically:

        * ``RISK_ON``          → normal operation (default ``e5c`` variant)
        * ``STRESS``           → switches to ``e6_gate`` (risk temperature)
        * ``NEUTRAL_ROTATION`` → switches to ``a_plus`` (broader alpha)

    Returns
    -------
    signals : pd.DataFrame
        Normalised signal board ready for the execution layer.
    observations : pd.DataFrame
        Daily-aggregated diagnostics.
    """
    # ─ Dynamic variant selection by regime (方向二) ─
    resolved_variant = _resolve_regime_variant(variant, regime)

    panel = _load_raw_data(data_provider, start, end)
    if panel.empty:
        return pd.DataFrame(), pd.DataFrame()

    panel = _compute_embedded_factors(panel)

    # Industry neutralisation (方向二) — requires industry_pit
    if resolved_variant == "industry_neutral":
        _load_industry(panel, data_provider, start, end)
        panel = _industry_neutralise(panel)

    # Limit to signal dates (warmup data is discarded)
    start_dt = pd.Timestamp(start)
    panel = panel[panel["trade_date"] >= start_dt].copy()
    if panel.empty:
        return pd.DataFrame(), pd.DataFrame()

    panel["score"] = _apply_variant_scoring(panel, resolved_variant)

    # Rank and select top percentile
    panel["rank_pct"] = panel.groupby("trade_date")["score"].rank(pct=True)
    selected = panel[panel["rank_pct"].ge(1 - top_pct)].copy()
    if selected.empty:
        return pd.DataFrame(), pd.DataFrame()

    # Equal-weight within each date
    selected["target_weight"] = (
        1.0 / selected.groupby("trade_date")["stock_code"].transform("count")
    )

    # PIT: factors use trailing data → known at T_close
    selected["known_at"] = data_provider.known_at(
        ["stock_daily", "daily_basic"],
        selected["trade_date"],
    )

    # Normalise to signal board
    artifact = f"embedded_e5c_v2_variant_{resolved_variant}"
    signals = normalise_signals(
        selected.rename(columns={"trade_date": "signal_date"}),
        "e5c", "d10_v1", hold_days, "core",
        "embedded_factor_computation", artifact,
    )
    signals["beta_tag"] = "mom_ic+mtrend_lowvol"
    signals["alpha_tag"] = "ic_sma20"
    signals["capacity_tag"] = "medium"
    signals["e5c_variant"] = resolved_variant
    if regime:
        signals["regime"] = regime

    # Observations
    daily = selected.groupby("trade_date").agg(
        n_names=("stock_code", "nunique"),
    ).reset_index()
    daily["strategy_id"] = "e5c"
    daily["strategy_version"] = "d10_v1"
    daily["source_quality"] = "embedded_factor_computation"
    daily["variant"] = resolved_variant

    return signals, daily


def _resolve_regime_variant(variant: str, regime: str | None) -> str:
    """Map regime → variant when no explicit variant override."""
    if variant != "e5c":
        return variant  # explicit variant takes precedence
    if regime is None:
        return "e5c"
    regime_map = {
        "RISK_ON": "e5c",
        "STRESS": "e6_gate",
        "NEUTRAL_ROTATION": "a_plus",
    }
    return regime_map.get(regime, "e5c")


def _load_industry(panel: pd.DataFrame, data_provider: MarketDataProvider,
                   start: str, end: str | None) -> None:
    """Load industry membership and merge into *panel* in-place."""
    request = DataRequest.build(start=start, end=end)
    ind = data_provider.read("industry_pit", request)
    if ind.empty:
        return
    # Only keep dates that are already in the panel
    panel_dates = set(panel["trade_date"].unique())
    ind = ind[ind["trade_date"].isin(panel_dates)].copy()
    if ind.empty:
        return
    panel.update(
        panel.merge(
            ind[["stock_code", "trade_date", "industry_l2"]],
            on=["stock_code", "trade_date"], how="left", validate="one_to_one",
        ).set_index(panel.index)["industry_l2"]
    )
