"""Strictly causal 4-axis A-share market regime labeling (zero disk I/O).

Computes point-in-time trailing market axes directly from a long ``(trade_date,
stock_code)`` market DataFrame and classifies each trading day into the canonical
4-state regime taxonomy shared with ``alpha-governor``:
``("RISK_ON", "NEUTRAL", "RISK_OFF", "STRESS")``.

Design invariants
-----------------
1. **Zero disk I/O**: no hardcoded local ``data/index/`` or ``data/benchmark/`` paths.
2. **Strict causality**: day ``t``'s axes and ``regime_label`` depend strictly on
   observations with ``date <= t``. Perturbing future rows leaves all historical
   outputs bit-identical.
3. **Contract parity**: delegates hysteresis classification to
   ``alpha_governor.governance.regime_tilt.CausalAShareRegimeClassifier`` when
   installed, with an exact deterministic built-in mirror fallback.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

RegimeLabel = Literal["RISK_ON", "NEUTRAL", "RISK_OFF", "STRESS"]
REGIME_LABELS: tuple[RegimeLabel, ...] = ("RISK_ON", "NEUTRAL", "RISK_OFF", "STRESS")
_REGIME_LABEL_SET: frozenset[str] = frozenset(REGIME_LABELS)


@dataclass(frozen=True)
class RegimeCondition:
    """Lightweight regime condition descriptor (backward-compatible, no disk I/O)."""

    target_regimes: tuple[str, ...] = ()
    trend: str = ""
    volatility: str = ""
    size: str = ""
    style: str = ""

    def label(self) -> str:
        if self.target_regimes:
            return "+".join(self.target_regimes)
        parts = [p for p in (self.trend, self.volatility, self.size, self.style) if p]
        return "+".join(parts) if parts else "ALL"


@dataclass(frozen=True)
class RegimeAxisConfig:
    """Trailing window settings for causal 4-axis A-share regime indicators."""

    ma_window: int = 20
    spread_window: int = 20
    vol_short: int = 20
    vol_long: int = 60
    z_window: int = 120
    min_periods: int = 20

    def __post_init__(self) -> None:
        for name in ("ma_window", "spread_window", "vol_short", "vol_long", "z_window", "min_periods"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, int) or val < 2:
                raise ValueError(f"RegimeAxisConfig.{name} must be an int >= 2, got {val!r}")
        if self.vol_long < self.vol_short:
            raise ValueError(
                f"vol_long ({self.vol_long}) must be >= vol_short ({self.vol_short})"
            )


@dataclass(frozen=True)
class RegimeClassifierConfig:
    """Asymmetric Schmitt-trigger hysteresis thresholds matching alpha-governor v11.1."""

    enter_stress_z: float = 1.75
    exit_stress_z: float = 1.10
    enter_risk_on_z: float = 0.60
    exit_risk_on_z: float = 0.15
    enter_risk_off_z: float = -0.60
    exit_risk_off_z: float = -0.15
    enter_confirm_days: int = 2
    exit_confirm_days: int = 3
    min_tilt: float = 0.70
    max_tilt: float = 1.30


class _FallbackCausalClassifier:
    """Exact deterministic mirror of alpha_governor's CausalAShareRegimeClassifier."""

    def __init__(self, cfg: RegimeClassifierConfig) -> None:
        self.cfg = cfg
        self._current_label: RegimeLabel = "NEUTRAL"
        self._pending_label: RegimeLabel | None = None
        self._pending_days: int = 0

    def update(
        self,
        *,
        breadth_z: float,
        size_spread_z: float,
        concentration_z: float,
        vol_ts_z: float,
    ) -> tuple[RegimeLabel, float, float]:
        if not np.isfinite((breadth_z, size_spread_z, concentration_z, vol_ts_z)).all():
            raise ValueError("All four regime axes must be finite")
        bz = float(np.clip(breadth_z, -3.0, 3.0))
        sz = float(np.clip(size_spread_z, -3.0, 3.0))
        cz = float(np.clip(concentration_z, -3.0, 3.0))
        vz = float(np.clip(vol_ts_z, -3.0, 3.0))

        stress_score = 0.55 * max(0.0, vz) + 0.30 * max(0.0, cz) + 0.35 * max(0.0, -bz)
        risk_on_score = 0.45 * bz + 0.25 * sz - 0.15 * max(0.0, cz) - 0.35 * vz

        proposed: RegimeLabel = self._current_label
        if self._current_label == "STRESS":
            if stress_score < self.cfg.exit_stress_z:
                proposed = "RISK_OFF" if risk_on_score <= self.cfg.enter_risk_off_z else "NEUTRAL"
        else:
            if stress_score >= self.cfg.enter_stress_z:
                proposed = "STRESS"
            elif self._current_label == "RISK_ON":
                if risk_on_score <= self.cfg.exit_risk_on_z:
                    proposed = "RISK_OFF" if risk_on_score <= self.cfg.enter_risk_off_z else "NEUTRAL"
            elif self._current_label == "RISK_OFF":
                if risk_on_score >= self.cfg.exit_risk_off_z:
                    proposed = "RISK_ON" if risk_on_score >= self.cfg.enter_risk_on_z else "NEUTRAL"
            else:
                if risk_on_score >= self.cfg.enter_risk_on_z:
                    proposed = "RISK_ON"
                elif risk_on_score <= self.cfg.enter_risk_off_z:
                    proposed = "RISK_OFF"

        if proposed != self._current_label:
            is_entering_defensive = proposed == "STRESS" or (
                self._current_label == "NEUTRAL" and proposed in ("RISK_ON", "RISK_OFF")
            )
            req_days = (
                self.cfg.enter_confirm_days if is_entering_defensive else self.cfg.exit_confirm_days
            )
            if self._pending_label == proposed:
                self._pending_days += 1
            else:
                self._pending_label = proposed
                self._pending_days = 1
            if self._pending_days >= req_days:
                self._current_label = proposed
                self._pending_label = None
                self._pending_days = 0
        else:
            self._pending_label = None
            self._pending_days = 0

        span = 0.5 * (self.cfg.max_tilt - self.cfg.min_tilt)
        stress_pen = 0.20 * max(0.0, stress_score - 1.0)
        gross_tilt = float(
            np.clip(
                1.0 + span * float(np.tanh(0.45 * risk_on_score)) - stress_pen,
                self.cfg.min_tilt,
                self.cfg.max_tilt,
            )
        )
        size_tilt = float(
            np.clip(
                1.0 + span * float(np.tanh(0.50 * sz)),
                self.cfg.min_tilt,
                self.cfg.max_tilt,
            )
        )
        return self._current_label, gross_tilt, size_tilt


def _trailing_zscore(series: pd.Series, window: int, min_periods: int) -> pd.Series:
    """Strictly causal trailing z-score clipped to [-3, 3] with missing values during warmup."""
    s = series.astype(np.float64)
    mean = s.rolling(window=window, min_periods=min_periods).mean()
    std = s.rolling(window=window, min_periods=min_periods).std(ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (s - mean) / std.replace(0.0, np.nan)
    return z.replace([np.inf, -np.inf], np.nan).clip(-3.0, 3.0)


def compute_causal_regime_axes(
    market_df: pd.DataFrame,
    *,
    date_col: str = "trade_date",
    symbol_col: str = "stock_code",
    close_col: str = "close",
    amount_col: str = "amount",
    market_cap_col: str | None = None,
    config: RegimeAxisConfig | None = None,
) -> pd.DataFrame:
    """Compute strictly causal daily 4-axis A-share regime z-scores.

    Returns a DataFrame indexed by sorted tz-naive ``DatetimeIndex`` with columns:
    ``["breadth_z", "size_spread_z", "concentration_z", "vol_ts_z"]``.
    """
    cfg = config or RegimeAxisConfig()
    if market_df is None or market_df.empty:
        raise ValueError("market_df must be non-empty to compute causal regime axes.")
    for req in (date_col, symbol_col, close_col):
        if req not in market_df.columns:
            raise ValueError(f"market_df missing required column {req!r}")

    df = market_df.copy()
    df[date_col] = pd.to_datetime(df[date_col]).dt.tz_localize(None)
    df[symbol_col] = df[symbol_col].astype(str)
    df = (
        df.drop_duplicates(subset=[date_col, symbol_col], keep="last")
        .sort_values([date_col, symbol_col])
    )

    close_wide = df.pivot(index=date_col, columns=symbol_col, values=close_col).sort_index().astype(np.float64)
    rets_wide = close_wide.pct_change(fill_method=None)

    # 1. Breadth: fraction of stocks trading above their causal MA(ma_window)
    ma_wide = close_wide.rolling(cfg.ma_window, min_periods=max(2, cfg.min_periods // 2)).mean()
    valid_ma = close_wide.notna() & ma_wide.notna()
    breadth_raw = ((close_wide > ma_wide) & valid_ma).sum(axis=1) / valid_ma.sum(axis=1).replace(0, np.nan)
    breadth_z = _trailing_zscore(breadth_raw, cfg.z_window, cfg.min_periods)

    amt_wide: pd.DataFrame | None = None
    if amount_col in df.columns:
        amt_wide = (
            df.pivot(index=date_col, columns=symbol_col, values=amount_col)
            .reindex_like(close_wide)
            .astype(np.float64)
        )

    # 2. Size spread: small (bottom 30%) minus large (top 30%) trailing return spread
    #    Bucket membership uses strictly lagged (t-1) size proxy to prevent contemporaneous leakage.
    if market_cap_col and market_cap_col in df.columns:
        size_wide = df.pivot(index=date_col, columns=symbol_col, values=market_cap_col).reindex_like(close_wide).astype(np.float64)
        size_proxy = size_wide.shift(1)
    elif amt_wide is not None:
        size_proxy = amt_wide.rolling(cfg.spread_window, min_periods=1).mean().shift(1)
    else:
        size_proxy = close_wide.shift(1)

    trailing_ret = close_wide.pct_change(cfg.spread_window, fill_method=None)
    size_ranks = size_proxy.rank(axis=1, pct=True)
    small_mask = size_ranks <= 0.30
    large_mask = size_ranks >= 0.70
    small_ret = trailing_ret.where(small_mask).mean(axis=1)
    large_ret = trailing_ret.where(large_mask).mean(axis=1)
    spread_raw = small_ret - large_ret
    size_spread_z = _trailing_zscore(spread_raw, cfg.z_window, cfg.min_periods)

    # 3. Concentration: top-10% dollar-amount share of total market amount
    if amt_wide is not None:
        amt_vals = amt_wide.clip(lower=0.0)
        amt_ranks = amt_vals.rank(axis=1, pct=True)
        total_amt = amt_vals.sum(axis=1).replace(0.0, np.nan)
        top10_amt = amt_vals.where(amt_ranks >= 0.90).sum(axis=1)
        conc_raw = (top10_amt / total_amt).replace([np.inf, -np.inf], np.nan)
        concentration_z = _trailing_zscore(conc_raw, cfg.z_window, cfg.min_periods)
    else:
        concentration_z = pd.Series(np.nan, index=close_wide.index, dtype=np.float64)

    # 4. Volatility term structure: ratio of short-window to long-window equal-weight market vol
    mkt_ret = rets_wide.mean(axis=1)
    vol_s = mkt_ret.rolling(cfg.vol_short, min_periods=max(5, cfg.vol_short // 2)).std(ddof=1)
    vol_l = mkt_ret.rolling(cfg.vol_long, min_periods=max(10, cfg.vol_long // 2)).std(ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        vol_ratio = (vol_s / vol_l.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan)
    vol_ts_z = _trailing_zscore(vol_ratio.where(mkt_ret.notna()), cfg.z_window, cfg.min_periods)

    out = pd.DataFrame(
        {
            "breadth_z": breadth_z.astype(np.float64),
            "size_spread_z": size_spread_z.astype(np.float64),
            "concentration_z": concentration_z.astype(np.float64),
            "vol_ts_z": vol_ts_z.astype(np.float64),
        },
        index=pd.DatetimeIndex(close_wide.index, name=date_col),
    )
    return out


def compute_causal_regime_series(
    market_df: pd.DataFrame,
    *,
    date_col: str = "trade_date",
    symbol_col: str = "stock_code",
    close_col: str = "close",
    amount_col: str = "amount",
    market_cap_col: str | None = None,
    axis_config: RegimeAxisConfig | None = None,
    classifier_config: RegimeClassifierConfig | None = None,
) -> pd.DataFrame:
    """Compute causal 4-axis z-scores and discrete hysteresis-smoothed regime labels.

    Returns DataFrame indexed by ``trade_date`` with columns:
    ``["breadth_z", "size_spread_z", "concentration_z", "vol_ts_z", "regime_label", "gross_tilt", "size_tilt"]``.
    """
    axes = compute_causal_regime_axes(
        market_df,
        date_col=date_col,
        symbol_col=symbol_col,
        close_col=close_col,
        amount_col=amount_col,
        market_cap_col=market_cap_col,
        config=axis_config,
    )
    c_cfg = classifier_config or RegimeClassifierConfig()

    ag_clf = None
    try:
        from alpha_governor.governance.regime_tilt import CausalAShareRegimeClassifier
        from alpha_governor.governance.regime_tilt import RegimeClassifierConfig as AGRegimeClassifierConfig

        ag_clf = CausalAShareRegimeClassifier(
            AGRegimeClassifierConfig(
                enter_stress_z=c_cfg.enter_stress_z,
                exit_stress_z=c_cfg.exit_stress_z,
                enter_risk_on_z=c_cfg.enter_risk_on_z,
                exit_risk_on_z=c_cfg.exit_risk_on_z,
                enter_risk_off_z=c_cfg.enter_risk_off_z,
                exit_risk_off_z=c_cfg.exit_risk_off_z,
                enter_confirm_days=c_cfg.enter_confirm_days,
                exit_confirm_days=c_cfg.exit_confirm_days,
                min_tilt=c_cfg.min_tilt,
                max_tilt=c_cfg.max_tilt,
            )
        )
    except ImportError:
        ag_clf = None

    fallback_clf = _FallbackCausalClassifier(c_cfg) if ag_clf is None else None
    labels: list[str | None] = []
    gross_tilts: list[float] = []
    size_tilts: list[float] = []

    for row in axes.itertuples(index=False):
        # Unknown market state must never activate a NEUTRAL specialist or
        # satisfy confirmation days through a hole in the time series.
        if not np.isfinite(row).all():
            labels.append(None)
            gross_tilts.append(np.nan)
            size_tilts.append(np.nan)
            if ag_clf is not None:
                ag_clf.reset()
            else:
                fallback_clf = _FallbackCausalClassifier(c_cfg)
            continue
        if ag_clf is not None:
            state = ag_clf.update(
                breadth_z=float(row.breadth_z),
                size_spread_z=float(row.size_spread_z),
                concentration_z=float(row.concentration_z),
                vol_ts_z=float(row.vol_ts_z),
            )
            labels.append(str(state.label))
            gross_tilts.append(float(state.gross_tilt))
            size_tilts.append(float(state.size_tilt))
        else:
            assert fallback_clf is not None
            lbl, gt, st = fallback_clf.update(
                breadth_z=float(row.breadth_z),
                size_spread_z=float(row.size_spread_z),
                concentration_z=float(row.concentration_z),
                vol_ts_z=float(row.vol_ts_z),
            )
            labels.append(lbl)
            gross_tilts.append(gt)
            size_tilts.append(st)

    out = axes.copy()
    out["regime_label"] = pd.Series(labels, index=out.index, dtype="object")
    out["gross_tilt"] = pd.Series(gross_tilts, index=out.index, dtype=np.float64)
    out["size_tilt"] = pd.Series(size_tilts, index=out.index, dtype=np.float64)
    return out


def normalize_target_regimes(target_regimes: Collection[str]) -> tuple[str, ...]:
    """Normalize and validate target regime labels against ``REGIME_LABELS``."""
    if isinstance(target_regimes, (str, bytes)):
        raise TypeError("target_regimes must be a collection of labels, not a bare string.")
    cleaned = tuple(dict.fromkeys(str(r).strip().upper() for r in target_regimes if str(r).strip()))
    if not cleaned:
        raise ValueError("target_regimes must be non-empty.")
    unknown = [r for r in cleaned if r not in _REGIME_LABEL_SET]
    if unknown:
        raise ValueError(f"Unknown regime label(s): {unknown}. Valid: {REGIME_LABELS}")
    return cleaned


def build_regime_mask(regime_series: pd.Series, target_regimes: Collection[str]) -> pd.Series:
    """Return a boolean Series indexed by ``trade_date`` marking active target regime days."""
    if not isinstance(regime_series, pd.Series):
        raise TypeError(f"regime_series must be a pandas Series, got {type(regime_series).__name__}")
    targets = set(normalize_target_regimes(target_regimes))
    normalized = regime_series.astype(str).str.strip().str.upper()
    return normalized.isin(targets)


__all__ = [
    "REGIME_LABELS",
    "RegimeAxisConfig",
    "RegimeClassifierConfig",
    "RegimeCondition",
    "RegimeLabel",
    "build_regime_mask",
    "compute_causal_regime_axes",
    "compute_causal_regime_series",
    "normalize_target_regimes",
]
