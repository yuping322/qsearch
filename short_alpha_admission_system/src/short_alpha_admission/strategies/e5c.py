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
import warnings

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
    # ── Original variants (committed) ──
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
    "e2_clean": {
        "gate_factors": ["factor_basis_mom_ic", "factor_lowvol_ic"],
        "alpha_factors": ["factor_basis_ic_sma20"],
        "extra_factors": [],
        "gate_weight": 0.50,
        "alpha_weight": 0.50,
        "extra_weight": 0.0,
        "description": "E2 clean: mom_ic + lowvol_ic only (removes vol_ic=-lowvol_ic cancellation)",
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
    # ── S2 / Momentum gate variants ──
    "s2_multisource": {
        "gate_factors": ["factor_mom_10", "factor_high_pct_52w", "factor_basis_mom_ic"],
        "alpha_factors": ["factor_basis_ic_sma20"],
        "extra_factors": [],
        "gate_weight": 0.50,
        "alpha_weight": 0.50,
        "extra_weight": 0.0,
        "description": "S2 multisource: 3 momentum signals (10d,52w,20d) + 20d Sharpe alpha",
    },
    "e5c_s2_hybrid": {
        "gate_factors": ["factor_basis_mom_ic", "factor_basis_mtrend_lowvol", "factor_mom_10", "factor_high_pct_52w"],
        "alpha_factors": ["factor_basis_ic_sma20"],
        "extra_factors": [],
        "gate_weight": 0.50,
        "alpha_weight": 0.50,
        "extra_weight": 0.0,
        "description": "E5c+S2 gate: mom_ic + mtrend_lowvol + 10d_mom + 52w_pct",
    },
    "s2_value_gate": {
        "gate_factors": ["factor_mom_10", "factor_high_pct_52w"],
        "alpha_factors": ["pb_inv", "ps_inv", "pe_inv", "factor_basis_ic_sma20"],
        "extra_factors": [],
        "gate_weight": 0.50,
        "alpha_weight": 0.50,
        "extra_weight": 0.0,
        "description": "S2 gate + value alpha (pb/ps/pe) + Sharpe alpha",
    },
    # ── E6 weight variants ──
    "e6_gate_60_40": {
        "gate_factors": ["factor_iv_lowvol_50", "factor_basis_mtrend_lowvol"],
        "alpha_factors": ["factor_basis_ic_sma20"],
        "extra_factors": [],
        "gate_weight": 0.60,
        "alpha_weight": 0.40,
        "extra_weight": 0.0,
        "description": "E6 gate 60%/alpha 40%",
    },
    "e6_gate_40_60": {
        "gate_factors": ["factor_iv_lowvol_50", "factor_basis_mtrend_lowvol"],
        "alpha_factors": ["factor_basis_ic_sma20"],
        "extra_factors": [],
        "gate_weight": 0.40,
        "alpha_weight": 0.60,
        "extra_weight": 0.0,
        "description": "E6 gate 40%/alpha 60%",
    },
    "e6_plus_extra": {
        "gate_factors": ["factor_iv_lowvol_50", "factor_basis_mtrend_lowvol"],
        "alpha_factors": ["factor_basis_ic_sma20"],
        "extra_factors": ["pb_inv", "vwap_ratio", "turnover_reverse", "ps_inv", "pe_inv"],
        "gate_weight": 0.40,
        "alpha_weight": 0.30,
        "extra_weight": 0.30,
        "description": "E6 gate + A+ extra (pb, vwap, turnover, ps, pe)",
    },
    "e6_s4_hybrid": {
        "gate_factors": ["factor_iv_lowvol_50", "factor_basis_mtrend_lowvol"],
        "alpha_factors": ["factor_basis_ic_sma20", "factor_mom_10", "factor_high_pct_52w"],
        "extra_factors": ["pb_inv", "ps_inv", "pe_inv"],
        "gate_weight": 0.40,
        "alpha_weight": 0.40,
        "extra_weight": 0.20,
        "description": "E6 gate + S2 momentum + value extra",
    },
    # ── E6 new variants (方向一: 2026-07-15) ──
    "e6_gate_70_30": {
        "gate_factors": ["factor_iv_lowvol_50", "factor_basis_mtrend_lowvol"],
        "alpha_factors": ["factor_basis_ic_sma20"],
        "extra_factors": [],
        "gate_weight": 0.70,
        "alpha_weight": 0.30,
        "extra_weight": 0.0,
        "description": "E6 gate 70%/alpha 30%: higher conviction gating",
    },
    "e6_alpha_boost": {
        "gate_factors": ["factor_iv_lowvol_50", "factor_basis_mtrend_lowvol"],
        "alpha_factors": ["factor_basis_ic_sma20", "pb_inv", "vwap_ratio", "turnover_reverse"],
        "extra_factors": [],
        "gate_weight": 0.50,
        "alpha_weight": 0.50,
        "extra_weight": 0.0,
        "description": "E6 gate + enhanced alpha: pb_inv, vwap_ratio, turnover_reverse",
    },
    "e6_momentum_blend": {
        "gate_factors": ["factor_iv_lowvol_50", "factor_basis_mtrend_lowvol", "factor_mom_10", "factor_high_pct_52w"],
        "alpha_factors": ["factor_basis_ic_sma20"],
        "extra_factors": [],
        "gate_weight": 0.50,
        "alpha_weight": 0.50,
        "extra_weight": 0.0,
        "description": "E6 gate + momentum: gate includes mom_10 + 52w_pct, alpha unchanged",    },

    # ── Turnover + VWAP variant (方向一: 量缩反转) ──
    "e5c_turnover_contraction": {
        "gate_factors": ["factor_basis_mtrend_lowvol", "vwap_ratio"],
        "alpha_factors": ["turnover_reverse", "factor_basis_ic_sma20"],
        "extra_factors": [],
        "gate_weight": 0.50,
        "alpha_weight": 0.50,
        "extra_weight": 0.0,
        "description": "Turnover contraction + VWAP attraction: declining turnover + positive trend",
    },

    # ── Value + Momentum variant (方向一: 价值动量) ──
    "e5c_value_momentum": {
        "gate_factors": ["pb_inv", "ps_inv", "pe_inv"],
        "alpha_factors": ["factor_basis_ic_sma20", "factor_mom_10", "factor_high_pct_52w"],
        "extra_factors": [],
        "gate_weight": 0.50,
        "alpha_weight": 0.50,
        "extra_weight": 0.0,
        "description": "Value gate filters cheap stocks, momentum alpha picks upside",
    },

    # ── Pure Low-Vol variant (方向一: 纯粹低波) ──
    "e5c_lowvol_pure": {
        "gate_factors": ["factor_basis_mtrend_lowvol"],
        "alpha_factors": ["factor_basis_ic_sma20", "turnover_reverse"],
        "extra_factors": [],
        "gate_weight": 0.60,
        "alpha_weight": 0.40,
        "extra_weight": 0.0,
        "description": "Pure low-vol gate (no momentum exposure), defensive",
    },

    # ── Max Alpha variant (方向一: 全因子增强) ──
    "e5c_all_season": {
        "gate_factors": ["factor_iv_lowvol_50", "factor_basis_mtrend_lowvol"],
        "alpha_factors": ["factor_basis_ic_sma20", "pb_inv", "ps_inv", "pe_inv", "vwap_ratio", "turnover_reverse", "factor_mom_10", "factor_high_pct_52w"],
        "extra_factors": [],
        "gate_weight": 0.40,
        "alpha_weight": 0.60,
        "extra_weight": 0.0,
        "description": "Max alpha variant: E6 gate + all verified A+/S2 factors combined",
    },

    # ── Value gate variants ──
    "value_gate": {
        "gate_factors": ["pb_inv", "ps_inv", "pe_inv"],
        "alpha_factors": ["factor_basis_ic_sma20"],
        "extra_factors": [],
        "gate_weight": 0.50,
        "alpha_weight": 0.50,
        "extra_weight": 0.0,
        "description": "Value gate: pb_inv + ps_inv + pe_inv + Sharpe alpha",
    },
    "value_gate_40_60": {
        "gate_factors": ["pb_inv", "ps_inv", "pe_inv"],
        "alpha_factors": ["factor_basis_ic_sma20"],
        "extra_factors": [],
        "gate_weight": 0.40,
        "alpha_weight": 0.60,
        "extra_weight": 0.0,
        "description": "Value gate 40%/alpha 60%",
    },
    "value_gate_80_20": {
        "gate_factors": ["pb_inv", "ps_inv", "pe_inv"],
        "alpha_factors": ["factor_basis_ic_sma20"],
        "extra_factors": [],
        "gate_weight": 0.80,
        "alpha_weight": 0.20,
        "extra_weight": 0.0,
        "description": "Value gate 80%/alpha 20%",
    },
    "value_gate_pe_inv": {
        "gate_factors": ["pb_inv", "ps_inv", "pe_inv"],
        "alpha_factors": ["factor_basis_ic_sma20", "pe_inv"],
        "extra_factors": [],
        "gate_weight": 0.50,
        "alpha_weight": 0.50,
        "extra_weight": 0.0,
        "description": "Value gate + pe_inv boosted (gate + alpha tiers)",
    },
    "value_plus": {
        "gate_factors": ["factor_basis_mom_ic", "factor_basis_mtrend_lowvol"],
        "alpha_factors": ["factor_basis_ic_sma20", "pb_inv", "ps_inv", "pe_inv", "vwap_ratio", "turnover_reverse"],
        "extra_factors": [],
        "gate_weight": 0.40,
        "alpha_weight": 0.60,
        "extra_weight": 0.0,
        "description": "Default gate + value alpha: pb, ps, pe, vwap, turnover",
    },
    "value_plus_pure": {
        "gate_factors": [],
        "alpha_factors": ["pb_inv", "ps_inv", "pe_inv", "vwap_ratio", "turnover_reverse"],
        "extra_factors": [],
        "gate_weight": 0.0,
        "alpha_weight": 1.0,
        "extra_weight": 0.0,
        "description": "Pure value (no momentum gate): pb, ps, pe, vwap, turnover",
    },
    "value_momentum_gate": {
        "gate_factors": ["factor_basis_mom_ic", "pb_inv", "ps_inv", "pe_inv"],
        "alpha_factors": ["factor_basis_ic_sma20"],
        "extra_factors": [],
        "gate_weight": 0.50,
        "alpha_weight": 0.50,
        "extra_weight": 0.0,
        "description": "Momentum + value gate: mom_ic + pb/ps/pe + Sharpe alpha",
    },
    "value_defensive": {
        "gate_factors": ["factor_basis_mtrend_lowvol", "pb_inv", "ps_inv", "pe_inv"],
        "alpha_factors": ["factor_basis_ic_sma20"],
        "extra_factors": [],
        "gate_weight": 0.60,
        "alpha_weight": 0.40,
        "extra_weight": 0.0,
        "description": "Defensive: lowvol + value gate, reduced alpha weight",
    },
    "value_triple_gate": {
        "gate_factors": ["pb_inv", "ps_inv", "pe_inv", "factor_basis_mom_ic", "factor_basis_mtrend_lowvol"],
        "alpha_factors": ["factor_basis_ic_sma20"],
        "extra_factors": [],
        "gate_weight": 0.60,
        "alpha_weight": 0.40,
        "extra_weight": 0.0,
        "description": "Triple gate: value (pb/ps/pe) + momentum + lowvol",
    },
    "value_vwap_gate": {
        "gate_factors": ["pb_inv", "ps_inv", "pe_inv", "vwap_ratio"],
        "alpha_factors": ["factor_basis_ic_sma20"],
        "extra_factors": [],
        "gate_weight": 0.50,
        "alpha_weight": 0.50,
        "extra_weight": 0.0,
        "description": "Value + VWAP gate: pb/ps/pe + vwap ratio + Sharpe alpha",
    },
    "value_heavy": {
        "gate_factors": ["pb_inv", "ps_inv", "pe_inv"],
        "alpha_factors": ["pb_inv", "ps_inv", "pe_inv", "factor_basis_ic_sma20"],
        "extra_factors": ["vwap_ratio", "turnover_reverse"],
        "gate_weight": 0.50,
        "alpha_weight": 0.30,
        "extra_weight": 0.20,
        "description": "Heavy value: value factors in all tiers",
    },
    "value_trend_hybrid": {
        "gate_factors": ["factor_basis_mtrend_lowvol", "pb_inv", "ps_inv", "pe_inv"],
        "alpha_factors": ["factor_basis_ic_sma20", "factor_mom_10", "factor_high_pct_52w"],
        "extra_factors": ["vwap_ratio", "turnover_reverse"],
        "gate_weight": 0.40,
        "alpha_weight": 0.40,
        "extra_weight": 0.20,
        "description": "Value+trend hybrid: lowvol+value gate + S2 alpha + vwap/turnover",
    },
    # ── Other gate variants ──
    "vwap_momentum": {
        "gate_factors": ["vwap_ratio", "factor_basis_mom_ic"],
        "alpha_factors": ["factor_basis_ic_sma20"],
        "extra_factors": [],
        "gate_weight": 0.50,
        "alpha_weight": 0.50,
        "extra_weight": 0.0,
        "description": "VWAP + momentum gate + Sharpe alpha",
    },
    "mom_lowvol_defensive": {
        "gate_factors": ["factor_basis_mom_ic", "factor_basis_mtrend_lowvol"],
        "alpha_factors": ["factor_basis_ic_sma20"],
        "extra_factors": ["pb_inv", "turnover_reverse"],
        "gate_weight": 0.50,
        "alpha_weight": 0.30,
        "extra_weight": 0.20,
        "description": "Defensive: mom+lowvol gate + pb_inv + turnover_reverse extra",
    },
    "s4_value_trend": {
        "gate_factors": ["factor_basis_mtrend_lowvol", "factor_basis_mom_ic"],
        "alpha_factors": ["factor_basis_ic_sma20", "factor_mom_10", "factor_high_pct_52w"],
        "extra_factors": ["pb_inv", "ps_inv", "pe_inv"],
        "gate_weight": 0.40,
        "alpha_weight": 0.40,
        "extra_weight": 0.20,
        "description": "S4: trend+momentum gate + S2 alpha + value extra (pb/ps/pe)",
    },
    "alpha_blend": {
        "gate_factors": ["factor_basis_mom_ic", "factor_basis_mtrend_lowvol"],
        "alpha_factors": ["factor_basis_ic_sma20", "pb_inv", "ps_inv", "pe_inv", "vwap_ratio", "turnover_reverse"],
        "extra_factors": [],
        "gate_weight": 0.30,
        "alpha_weight": 0.70,
        "extra_weight": 0.0,
        "description": "Alpha blend: light gate (30%) + all alpha factors (70%)",
    },
    "s4_boosted": {
        "gate_factors": ["factor_basis_mtrend_lowvol", "factor_basis_mom_ic"],
        "alpha_factors": ["factor_basis_ic_sma20", "factor_mom_10", "factor_high_pct_52w"],
        "extra_factors": [],
        "gate_weight": 0.30,
        "alpha_weight": 0.70,
        "extra_weight": 0.0,
        "description": "S4 boosted: lowvol gate only (30%) + 4 alpha factors (70%)",
    },
    "alpha_concentrated": {
        "gate_factors": [],
        "alpha_factors": ["factor_basis_ic_sma20", "pb_inv", "ps_inv", "pe_inv", "vwap_ratio", "turnover_reverse", "factor_mom_10", "factor_high_pct_52w"],
        "extra_factors": [],
        "gate_weight": 0.0,
        "alpha_weight": 1.0,
        "extra_weight": 0.0,
        "description": "Alpha concentrated: no gate, all 8 factors as alpha",
    },
    "a_plus_ps": {
        "gate_factors": ["factor_basis_mom_ic", "factor_basis_mtrend_lowvol"],
        "alpha_factors": ["factor_basis_ic_sma20", "pb_inv", "ps_inv", "pe_inv", "vwap_ratio", "turnover_reverse"],
        "extra_factors": [],
        "gate_weight": 0.40,
        "alpha_weight": 0.60,
        "extra_weight": 0.0,
        "description": "A+ with ps_inv and pe_inv: default gate + all value alpha factors",
    },
    "industry_gate_only": {
        "gate_factors": ["factor_basis_mom_ic", "factor_basis_mtrend_lowvol"],
        "alpha_factors": ["factor_basis_ic_sma20"],
        "extra_factors": [],
        "gate_weight": 0.50,
        "alpha_weight": 0.50,
        "extra_weight": 0.0,
        "description": "Industry gate-only: only gate factors get industry z-score",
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
                             "turnover_rate_f_pct", "ps", "pe"] if c in basic.columns]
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

    if "ps" in p.columns:
        p["ps_inv"] = p.groupby("trade_date", group_keys=False)["ps"].transform(
            lambda s: zscore(-s.fillna(0)),
        )

    if "pe" in p.columns:
        p["pe_inv"] = p.groupby("trade_date", group_keys=False)["pe"].transform(
            lambda s: zscore(-s.fillna(0)),
        )


    # ─ S2 / momentum factors (方向一) ─
    # factor_mom_10: z-scored 10-day momentum
    p["ret_10d"] = p.groupby("stock_code")["close"].transform(
        lambda x: x / x.shift(10) - 1,
    )
    p["factor_mom_10"] = (
        p.groupby("trade_date", group_keys=False)["ret_10d"]
        .transform(lambda s: zscore(s.fillna(0)))
    )

    # factor_high_pct_52w: z-scored distance from 52-week high (~250 trading days)
    p["high_52w"] = p.groupby("stock_code")["close"].transform(
        lambda x: x.rolling(250, min_periods=50).max(),
    )
    p["pct_52w"] = p["close"] / p["high_52w"].replace(0, np.nan) - 1
    p["factor_high_pct_52w"] = (
        p.groupby("trade_date", group_keys=False)["pct_52w"]
        .transform(lambda s: zscore(s.fillna(0)))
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
                         industry_col: str = "industry_l2",
                         columns: list[str] | None = None) -> pd.DataFrame:
    """Within-industry z-score for factor columns.

    Requires an ``industry_l2`` column (loaded from ``industry_pit``).
    Falls through silently if the column is missing.
    If ``columns`` is provided, only those columns are neutralised; otherwise
    all ``factor_``-prefixed columns are neutralised.
    """
    if industry_col not in panel.columns:
        return panel

    factor_cols = columns if columns is not None else [c for c in panel.columns if c.startswith("factor_")]
    if not factor_cols:
        return panel

    result = panel.copy()
    # Within each industry group, z-score the raw factor values
    for col in factor_cols:
        result.loc[:, col] = result.groupby(industry_col, group_keys=False)[col].transform(
            lambda s: zscore(s.fillna(0)),
        )
    return result


# ── Main entry point ───────────────────────────────────────────────────────


def build_e5c(
    root: Path, start: str, end: str | None, top_pct: float = 0.25,
    hold_days: int = 10, *,
    data_provider: MarketDataProvider,
    variant: str = "e5c",
    capacity_adaptation: bool = False,
    enforce_industry: bool = False,
    regime_map: dict[str, str] | None = None,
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

    # Industry neutralisation (方向二) — factor-level within-industry z-score
    if resolved_variant == "industry_neutral" or enforce_industry:
        _load_industry(panel, data_provider, start, end)
        panel = _industry_neutralise(panel)

    # Limit to signal dates (warmup data is discarded)
    start_dt = pd.Timestamp(start)
    panel = panel[panel["trade_date"] >= start_dt].copy()
    if panel.empty:
        return pd.DataFrame(), pd.DataFrame()

    if regime_map is not None:
        # Per-date variant scoring based on regime_map
        all_scores = []
        for date in sorted(panel["trade_date"].unique()):
            date_str = str(date.date())
            if date_str in regime_map:
                date_variant = _resolve_regime_variant("e5c", regime_map[date_str])
            else:
                date_variant = "e5c"
            mask = panel["trade_date"] == date
            date_panel = panel[mask].copy()
            date_panel["score"] = _apply_variant_scoring(date_panel, date_variant)
            date_panel["date_variant"] = date_variant
            all_scores.append(date_panel)
        if all_scores:
            panel = pd.concat(all_scores).sort_index()
        else:
            panel[["score", "date_variant"]] = [0.0, "e5c"]
    else:
        panel["score"] = _apply_variant_scoring(panel, resolved_variant)
        panel["date_variant"] = resolved_variant

    # Rank and select top percentile
    panel["rank_pct"] = panel.groupby("trade_date")["score"].rank(pct=True)
    selected = panel[panel["rank_pct"].ge(1 - top_pct)].copy()
    if selected.empty:
        return pd.DataFrame(), pd.DataFrame()

    # Equal-weight within each date
    selected["target_weight"] = (
        1.0 / selected.groupby("trade_date")["stock_code"].transform("count")
    )

    # Capacity adaptation (方向三)
    if capacity_adaptation:
        if "amount" in panel.columns:
            trailing_avg = panel.groupby("stock_code")["amount"].transform(
                lambda x: x.rolling(20, min_periods=5).mean(),
            )
            selected["trailing_avg_amount_20d"] = trailing_avg.loc[selected.index]
        selected = _apply_capacity_adaptation(selected)

    # Industry constraints (方向三)
    if enforce_industry:
        _load_industry(selected, data_provider, start, end)
        selected = _enforce_industry_constraints(selected)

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
    # Remove internal tracking column that leaked through normalization
    if "date_variant" in signals.columns:
        signals.pop("date_variant")
    # Remove scoring internals that survived normalization
    for _col in ("score", "rank_pct", "amount", "trailing_avg_amount_20d"):
        if _col in signals.columns:
            signals.pop(_col)
    signals["beta_tag"] = "mom_ic+mtrend_lowvol"
    signals["alpha_tag"] = "ic_sma20"
    # Override with actual resolved variant when it differs from the default
    if resolved_variant != "e5c":
        signals["beta_tag"] = resolved_variant
        signals["alpha_tag"] = resolved_variant
    signals["capacity_tag"] = "medium"
    signals["e5c_variant"] = "per_date" if regime_map is not None else resolved_variant
    # Per-date variant tracking (方向二 enhancement)
    if regime_map is not None:
        date_to_variant = {
            ds: _resolve_regime_variant("e5c", r)
            for ds, r in regime_map.items()
        }
        date_strs = signals["signal_date"].dt.strftime("%Y-%m-%d").values
        signals["e5c_date_variant"] = [date_to_variant.get(ds, "e5c") for ds in date_strs]
    if regime:
        signals["regime"] = regime
    elif variant == "e5c":
        regime_detected = regime_detect_fallback(panel)
        signals["regime"] = regime_detected

    # Observations
    daily = selected.groupby("trade_date").agg(
        n_names=("stock_code", "nunique"),
    ).reset_index()
    daily["strategy_id"] = "e5c"
    daily["strategy_version"] = "d10_v1"
    daily["source_quality"] = "embedded_factor_computation"
    daily["variant"] = resolved_variant

    return signals, daily


_REGIME_VARIANT_MAP: dict[str, str] = {
    "RISK_ON": "e6_alpha_boost",
    "RISK_ON_DIFFUSION": "e6_alpha_boost",
    "RISK_ON_CONCENTRATED": "e6_gate_60_40",
    "NEUTRAL_ROTATION": "e6_plus_extra",
    "REPAIR_WINDOW": "e6_alpha_boost",
    "STRESS": "value_defensive",
    "RECESSION": "value_defensive",
}


def _resolve_regime_variant(variant: str, regime: str | None) -> str:
    """Select the per-regime optimal variant based on backtest evidence.

    When ``variant`` is ``"e5c"`` (the dynamic default) and ``regime`` is known,
    routes to the variant with the best cost-adjusted risk/return profile for
    that regime. The mapping is grounded in the full-period 37-variant comparison
    and the cost-adjusted e6_gate_60_40 run.

    ======================= ================= ====================================
    Regime                  Routed variant    Rationale
    ======================= ================= ====================================
    RISK_ON / RISK_ON_DIFF. e6_alpha_boost    Bull mkt: best overall variant
    RISK_ON_CONCENTRATED    e6_gate_60_40     Concentrated: safer gate
    NEUTRAL_ROTATION        e6_plus_extra     Rotating: broader factor set
    REPAIR_WINDOW           e6_alpha_boost    Recovery: boost alpha capture
    STRESS / RECESSION      value_defensive   Defense: only +ve 2026 YTD
    ======================= ================= ====================================
    """
    if variant != "e5c":
        return variant
    if regime is None:
       return "e6_gate_60_40"
    return _REGIME_VARIANT_MAP.get(regime, "e6_gate_60_40")


def _load_industry(panel: pd.DataFrame, data_provider: MarketDataProvider,
                   start: str, end: str | None) -> None:
    """Load industry membership and merge into *panel* in-place."""
    if "industry_l2" in panel.columns:
        return
    request = DataRequest.build(start=start, end=end)
    ind = data_provider.read("industry_pit", request)
    if ind.empty:
        return
    # Only keep dates that are already in the panel
    panel_dates = set(panel["trade_date"].unique())
    ind = ind[ind["trade_date"].isin(panel_dates)].copy()
    if ind.empty:
       return
    merged = panel.merge(
        ind[["stock_code", "trade_date", "industry_l2"]],
        on=["stock_code", "trade_date"], how="left", validate="one_to_one",
    )
    panel["industry_l2"] = merged["industry_l2"].values


# ── Capacity adaptation 方向三 ────────────────────────────────────────────


def _apply_capacity_adaptation(selected: pd.DataFrame) -> pd.DataFrame:
    """Reduce weights of low-liquidity stocks and renormalize per date.

    Uses trailing_avg_amount_20d as the liquidity proxy. Stocks below the
    per-date median get a 50%% weight penalty; the available weight is
    redistributed to above-median stocks proportionally.
    """
    if selected.empty:
        return selected
    if "trailing_avg_amount_20d" not in selected.columns:
        return selected

    adapted = selected.copy()

    # Use transform instead of groupby().apply() for pandas 3.x compat
    median_amt = adapted.groupby("trade_date")["trailing_avg_amount_20d"].transform("median")
    below_median = adapted["trailing_avg_amount_20d"] < median_amt
    adapted["target_weight"] = adapted["target_weight"].where(
        ~below_median, adapted["target_weight"] * 0.5,
    )

    # Renormalize per date
    total = adapted.groupby("trade_date")["target_weight"].transform("sum")
    total = total.replace(0, np.nan)
    adapted["target_weight"] /= total

    return adapted


def _enforce_industry_constraints(
    selected: pd.DataFrame,
    max_industry_weight: float = 0.30,
) -> pd.DataFrame:
    """Cap industry weights and renormalize per date."""
    if selected.empty:
        return selected
    if "industry_l2" not in selected.columns:
        return selected

    constrained = selected.copy()

    for date in constrained["trade_date"].unique():
        date_mask = constrained["trade_date"] == date
        group = constrained.loc[date_mask].copy()

        ind_weights = group.groupby("industry_l2")["target_weight"].sum()
        over_limit = ind_weights[ind_weights > max_industry_weight]

        if len(over_limit) == 0:
            continue

        over_limit_names = over_limit.index

        # Cap each over-limit industry to max_industry_weight
        weight_vals = group["target_weight"].values.copy()
        for ind in over_limit_names:
            ind_mask = group["industry_l2"].values == ind
            ind_total = weight_vals[ind_mask].sum()
            scale = max_industry_weight / ind_total
            weight_vals[ind_mask] *= scale

        # Redistribute excess to non-capped industries only
        excess = over_limit.sum() - max_industry_weight * len(over_limit_names)
        non_capped = ~group["industry_l2"].isin(over_limit_names)
        nc_mask = non_capped.values
        nc_total = weight_vals[nc_mask].sum()

        if nc_total > 0 and excess > 1e-12:
            weight_vals[nc_mask] *= (nc_total + excess) / nc_total

        constrained.loc[date_mask, "target_weight"] = weight_vals

    return constrained


# ── Signal overlap & merge (方向四) ────────────────────────────────────────


def _compute_overlap_report(
    e5c_signals: pd.DataFrame,
    other_signals: pd.DataFrame,
) -> pd.DataFrame:
    """Build per-date overlap report shared by merge functions."""
    if e5c_signals.empty or other_signals.empty:
        return pd.DataFrame()
    merged = e5c_signals.merge(
        other_signals,
        on=["signal_date", "stock_code"],
        how="inner",
        suffixes=("_e5c", "_other"),
    )
    e5c_counts = e5c_signals.groupby("signal_date").agg(
        e5c_names=("stock_code", "nunique"),
    )
    other_counts = other_signals.groupby("signal_date").agg(
        other_names=("stock_code", "nunique"),
    )
    overlap_counts = merged.groupby("signal_date").agg(
        overlap_names=("stock_code", "nunique"),
        overlap_weight_sum=("target_weight_e5c", "sum"),
    )
    report = e5c_counts.join(other_counts, how="outer").join(overlap_counts, how="outer").fillna(0)
    report["overlap_names"] = report["overlap_names"].astype(int)
    report["overlap_ratio"] = report["overlap_names"] / report["e5c_names"].replace(0, 1)
    report = report.reset_index()
    expected = {"signal_date", "e5c_names", "other_names",
                "overlap_names", "overlap_ratio", "overlap_weight_sum"}
    report = report[[c for c in expected if c in report.columns]]
    return report


def compute_signal_overlap(
    e5c_signals: pd.DataFrame,
    other_signals: pd.DataFrame,
) -> pd.DataFrame:
    """Compute overlap ratio between two signal boards."""
    if e5c_signals.empty or other_signals.empty:
        return pd.DataFrame()
    return _compute_overlap_report(e5c_signals, other_signals)


def merge_strategy_signals(
    e5c_signals: pd.DataFrame,
    other_signals: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Remove overlapping names from e5c signals, renormalize weights."""
    if e5c_signals.empty:
        return pd.DataFrame(), pd.DataFrame()
    if other_signals.empty:
        return e5c_signals, pd.DataFrame()
    report = _compute_overlap_report(e5c_signals, other_signals)
    max_overlap = report["overlap_ratio"].max() if not report.empty else 0.0
    if max_overlap > 0.80:
        warnings.warn(f"Signal overlap ratio {max_overlap:.2%} exceeds 80% threshold")
    overlap_stocks = (
        e5c_signals.merge(other_signals, on=["signal_date", "stock_code"], how="inner")
        [["signal_date", "stock_code"]]
        .drop_duplicates()
    )
    e5c_out = e5c_signals.merge(
        overlap_stocks.assign(_drop=1),
        on=["signal_date", "stock_code"],
        how="left",
        indicator=True,
    )
    e5c_out = e5c_out[e5c_out["_merge"] == "left_only"].drop(columns=["_drop", "_merge"])

    if not e5c_out.empty:
        total_weights = e5c_out.groupby("signal_date")["target_weight"].transform("sum")
        total_weights = total_weights.replace(0, np.nan)
        e5c_out["target_weight"] /= total_weights
    return e5c_out, report


def merge_strategy_signals_diluted(
    e5c_signals: pd.DataFrame,
    other_signals: pd.DataFrame,
    dilution_factor: float = 0.5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Dilute overlapping name weights instead of removing them."""
    if e5c_signals.empty:
        return pd.DataFrame(), pd.DataFrame()
    if other_signals.empty:
        return e5c_signals, pd.DataFrame()
    report = _compute_overlap_report(e5c_signals, other_signals)
    e5c_out = e5c_signals.copy()
    overlap_map = e5c_out.merge(
        other_signals[["signal_date", "stock_code"]].drop_duplicates(),
        on=["signal_date", "stock_code"],
        how="inner",
        indicator=True,
    )
    overlap_map = overlap_map[overlap_map["_merge"] == "both"][["signal_date", "stock_code"]]
    e5c_out = e5c_out.merge(
        overlap_map.assign(_dilute=True),
        on=["signal_date", "stock_code"],
        how="left",
    ).fillna({"_dilute": False})
    e5c_out.loc[e5c_out["_dilute"], "target_weight"] *= dilution_factor
    e5c_out = e5c_out.drop(columns=["_dilute"])

    if not e5c_out.empty:
        total_weights = e5c_out.groupby("signal_date")["target_weight"].transform("sum")
        total_weights = total_weights.replace(0, np.nan)
        e5c_out["target_weight"] /= total_weights
    return e5c_out, report


# ── Cross-strategy synergy (方向四) ────────────────────────────────────────


def compute_cross_strategy_synergy(
    e5c_signals: pd.DataFrame,
    other_signals: pd.DataFrame,
) -> dict[str, float]:
    """Compute synergy metrics between two strategies''' signal boards."""
    result: dict[str, float] = {"overlap_ratio_mean": 0.0, "weight_correlation": 0.0}
    if e5c_signals.empty or other_signals.empty:
        return result
    e5c_set = set(e5c_signals["stock_code"].unique())
    other_set = set(other_signals["stock_code"].unique())
    overlap = e5c_set & other_set
    result["overlap_ratio_mean"] = len(overlap) / len(e5c_set) if len(e5c_set) > 0 else 0.0
    if len(overlap) >= 2:
        common_dates = set(e5c_signals["signal_date"].unique()) & set(other_signals["signal_date"].unique())
        if common_dates:
            first_date = sorted(common_dates)[0]
            e5c_w = e5c_signals[e5c_signals["signal_date"] == first_date].set_index("stock_code")["target_weight"]
            other_w = other_signals[other_signals["signal_date"] == first_date].set_index("stock_code")["target_weight"]
            shared_codes = sorted(overlap & set(e5c_w.index) & set(other_w.index))
            if len(shared_codes) >= 2:
                e5c_vals = e5c_w[shared_codes].values
                other_vals = other_w[shared_codes].values
                from scipy.stats import pearsonr
                corr, _ = pearsonr(e5c_vals, other_vals)
                result["weight_correlation"] = corr
    return result


# ── Regime detection fallback (方向四) ──────────────────────────────────


def regime_detect_fallback(panel: pd.DataFrame) -> str:
    """Auto-detect market regime from a panel of close prices.

    Uses cross-sectional volatility, average daily returns, and
    recent trend to classify the regime. Falls back to RISK_ON when
    the input is insufficient.

    Returns one of RISK_ON, RISK_ON_DIFFUSION, RISK_ON_CONCENTRATED,
    STRESS, NEUTRAL_ROTATION, REPAIR_WINDOW.
    """
    if panel.empty or "close" not in panel.columns:
        return "RISK_ON"

    # Sort and compute daily returns per stock
    df = panel.sort_values(["stock_code", "trade_date"]).copy()
    df["ret"] = df.groupby("stock_code")["close"].pct_change()

    # Cross-sectional vol per day
    cs_vol = df.groupby("trade_date")["ret"].std().dropna()

    if len(cs_vol) < 5:
        return "RISK_ON"

    last_date = cs_vol.index[-1]
    last_cs_vol = cs_vol.iloc[-1]
    hist_median = cs_vol.median()
    hist_60pct = cs_vol.quantile(0.60)
    hist_80pct = cs_vol.quantile(0.80)

    # Average daily return over windows
    avg_ret_10d = df[df["trade_date"].isin(cs_vol.index[-10:])].groupby("trade_date")["ret"].mean().mean()
    avg_ret_15d = df[df["trade_date"].isin(cs_vol.index[-15:])].groupby("trade_date")["ret"].mean().mean()
    avg_ret_20d = df[df["trade_date"].isin(cs_vol.index[-20:])].groupby("trade_date")["ret"].mean().mean()
    recent_5d = df[df["trade_date"].isin(cs_vol.index[-5:])].groupby("trade_date")["ret"].mean().mean()

    # STRESS: vol spike or sustained decline
    if last_cs_vol > hist_80pct or avg_ret_20d < -0.02:
        return "STRESS"

    # RISK_ON: strong positive trend
    if avg_ret_10d > 0.001:
        # Sub-classify by dispersion
        tail_cs = cs_vol.tail(10).mean()
        if tail_cs <= hist_median:
            return "RISK_ON_DIFFUSION"
        elif tail_cs > hist_60pct:
            return "RISK_ON_CONCENTRATED"
        return "RISK_ON"

    # REPAIR_WINDOW: recovering from decline
    if avg_ret_15d < -0.005 and recent_5d > avg_ret_15d:
        return "REPAIR_WINDOW"

    return "NEUTRAL_ROTATION"
