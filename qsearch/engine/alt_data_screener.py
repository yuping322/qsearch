"""Lightweight PIT Alternative-Data Exploration & Screening Engine for QSearch.

Purpose & Layer Boundary
------------------------
Before committing a new alternative dataset (e.g., Tushare/AKShare dragon-tiger,
block-trade, money-flow, margin, sentiment, or event feeds) into ``qdata``,
researchers explore it locally in ``qsearch`` as temporary Parquet file(s).

This module provides a clean, extensible, fail-closed screening pipeline that
verifies exactly three things before promoting a dataset to ``factor-evaluation``
and ``qdata``:

1. **PIT Availability & Causality Hygiene**:
   - Normalizes ``(trade_date, stock_code)`` keys and snaps non-trading-day
     announcements strictly forward to the next trading day (never backward).
   - Enforces ``release_timing`` (``after_close``, ``intraday``, ``t_plus_1``).
   - Audits optional ``available_ts`` / ``ann_date`` columns for retroactive leaks.
   - Runs a ``lag=0`` vs ``lag=1`` vs ``lag=2`` IC cliff diagnostic (plus
     contemporaneous return correlation) to flag implicit lookahead bias.
2. **Single-Factor IC & 5-Quantile Monotonicity**:
   - Vectorized cross-sectional Spearman RankIC, ICIR, Newey-West HAC t-stat,
     positive-IC hit rate across configurable horizons (default 5/10/20d) using
     strict T+1 Open forward returns (``hfq_open = open * adj_factor`` when
     available).
   - Full 5-quantile (Q1..Q5) mean returns, Q5-Q1 spread, and Spearman
     monotonicity score.
3. **Incremental Orthogonality vs Existing ``MAIN_POOL``**:
   - Automatically builds core ``MAIN_POOL`` style/price-volume anchor factors
     from the market panel and optionally merges pre-cached ``MAIN_POOL`` wide
     Parquet anchors (e.g. exported from ``factor-compute`` / ``alpha-governor``).
   - Computes pairwise max/mean cross-sectional correlation and daily FWL
     cross-sectional OLS residual RankIC / ICIR / IC retention.

Adding a second or N-th alternative dataset requires zero changes to this module:
define a new :class:`AltDataSourceSpec` (in Python or JSON config) and pass it
to :func:`screen_alt_datasets`.
"""

from __future__ import annotations

import glob
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
import pandas as pd

ReleaseTiming = Literal["after_close", "intraday", "t_plus_1"]
AggMethod = Literal["sum", "mean", "last", "first", "max", "min", "count"]


# ---------------------------------------------------------------------------
# 1. Declarative Specifications
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AltFactorTransform:
    """Declarative single-factor transform built from an aligned alt-data table.

    Allows adding new alternative datasets via pure JSON/CLI without writing
    boilerplate code, while still supporting custom Python callables via
    :attr:`custom_fn`.
    """

    name: str
    value_col: str
    op: Literal[
        "raw",
        "rolling_sum",
        "rolling_mean",
        "rolling_std",
        "rolling_zscore",
        "rolling_sum_to_amount",
        "rolling_count",
        "pct_change",
    ] = "raw"
    window: int = 1
    direction: Literal[1, -1] = 1
    min_periods: int | None = None
    custom_fn: Callable[[dict[str, pd.DataFrame], dict[str, pd.DataFrame]], pd.DataFrame] | None = (
        None
    )


@dataclass(frozen=True)
class AltDataSourceSpec:
    """Declarative contract for a temporary local alternative-data Parquet source."""

    name: str
    parquet_paths: tuple[str, ...]
    date_col: str | None = None
    symbol_col: str | None = None
    available_ts_col: str | None = None
    release_timing: ReleaseTiming = "after_close"
    agg_rules: dict[str, AggMethod] = field(default_factory=dict)
    ffill_limit: int = 0
    fill_missing_with_zero: bool = False
    filter_expr: str | None = None
    factors: tuple[AltFactorTransform, ...] = ()

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("AltDataSourceSpec.name must be non-empty.")
        if not self.parquet_paths:
            raise ValueError(f"AltDataSourceSpec({self.name!r}) requires at least one parquet path.")
        if self.release_timing not in ("after_close", "intraday", "t_plus_1"):
            raise ValueError(f"Unsupported release_timing: {self.release_timing!r}")
        if self.ffill_limit < 0:
            raise ValueError(f"ffill_limit must be >= 0, got {self.ffill_limit}")


@dataclass(frozen=True)
class AltScreenConfig:
    """Thresholds and evaluation settings for lightweight alt-data screening."""

    horizons: tuple[int, ...] = (5, 10, 20)
    primary_horizon: int = 20
    n_quantiles: int = 5
    min_cross_section: int = 20
    min_active_days: int = 20
    min_abs_ic: float = 0.015
    min_icir: float = 0.25
    min_monotonicity: float = 0.60
    max_anchor_corr: float = 0.70
    min_resid_ic_retention: float = 0.40
    pit_cliff_lag1_min_retention: float = 0.20
    pit_contemp_corr_warn: float = 0.35
    use_default_anchors: bool = True

    def __post_init__(self) -> None:
        if self.primary_horizon not in self.horizons:
            raise ValueError(
                f"primary_horizon={self.primary_horizon} must be in horizons={self.horizons}"
            )
        if self.n_quantiles < 3:
            raise ValueError(f"n_quantiles must be >= 3, got {self.n_quantiles}")


@dataclass(frozen=True)
class PITHygieneReport:
    """Result of raw alt-data PIT availability and lookahead cliff checks."""

    dataset_name: str
    release_timing: str
    applied_shift_days: int
    raw_rows: int
    aligned_rows: int
    duplicate_key_rows_aggregated: int
    non_trading_day_rows_snapped_forward: int
    future_available_ts_violations: int
    contemp_return_ic: float | None
    lag0_ic: float | None
    lag1_ic: float | None
    lag2_ic: float | None
    lag1_ic_retention: float | None
    pit_status: Literal["CLEAN", "WARNING_PIT_CLIFF", "VIOLATION_AVAILABLE_TS"]
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class HorizonMetrics:
    """Single-horizon cross-sectional IC and 5-quantile monotonicity metrics."""

    horizon: int
    active_days: int
    median_cs_n: int
    coverage_pct: float
    mean_rank_ic: float | None
    ic_std: float | None
    icir: float | None
    nw_tstat: float | None
    ic_pos_rate: float | None
    quantile_means: tuple[float | None, ...]
    long_short_spread: float | None
    monotonicity: float | None


@dataclass(frozen=True)
class OrthogonalityReport:
    """Incremental orthogonality against existing MAIN_POOL anchor factors."""

    n_anchors: int
    anchor_corrs: dict[str, float | None]
    max_abs_corr: float | None
    most_correlated_anchor: str | None
    raw_ic: float | None
    resid_ic: float | None
    resid_icir: float | None
    resid_nw_tstat: float | None
    ic_retention: float | None


@dataclass(frozen=True)
class AltFactorScreenResult:
    """Complete screening verdict for one candidate alternative-data factor."""

    dataset_name: str
    factor_name: str
    direction: int
    verdict: Literal[
        "PROMOTE_TO_FE_AND_QDATA",
        "HOLD_NEEDS_MORE_HISTORY",
        "REJECT_PIT_VIOLATION",
        "REJECT_REDUNDANT",
        "REJECT_WEAK_SIGNAL",
    ]
    reasons: tuple[str, ...]
    pit_hygiene: PITHygieneReport
    horizon_metrics: dict[int, HorizonMetrics]
    orthogonality: OrthogonalityReport

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["horizon_metrics"] = {str(k): v for k, v in d["horizon_metrics"].items()}
        return d


# ---------------------------------------------------------------------------
# 2. Normalization, Loading & Market Panel Construction
# ---------------------------------------------------------------------------


def normalize_symbol(series: pd.Series) -> pd.Series:
    """Normalize A-share ticker strings to canonical 6-digit + suffix or 6-digit form.

    Preserves exchange suffix when present (e.g. ``000001.SZ``), strips whitespace,
    uppercases, and converts ``sz000001`` / ``sh600000`` forms to ``000001.SZ`` /
    ``600000.SH`` for consistent joins across Tushare/AKShare/qdata tables.
    """
    s = series.astype(str).str.strip().str.upper()

    def _norm(val: str) -> str:
        if not val or val == "NAN":
            return val
        if "." in val:
            code, exch = val.split(".", 1)
            return f"{code.zfill(6)}.{exch}"
        if val.startswith(("SH", "SZ", "BJ")) and len(val) == 8 and val[2:].isdigit():
            return f"{val[2:]}.{val[:2]}"
        if val.isdigit() and len(val) <= 6:
            code = val.zfill(6)
            if code.startswith(("6", "9")):
                return f"{code}.SH"
            if code.startswith(("0", "2", "3")):
                return f"{code}.SZ"
            if code.startswith(("4", "8")):
                return f"{code}.BJ"
            return code
        return val

    # Fast vectorized mapping via unique values
    uniq = s.unique()
    mapping = {u: _norm(u) for u in uniq}
    return s.map(mapping)


def _resolve_parquet_files(paths: tuple[str, ...] | list[str] | str) -> list[Path]:
    if isinstance(paths, (str, Path)):
        raw_list = [str(paths)]
    else:
        raw_list = [str(p) for p in paths]
    out: list[Path] = []
    for item in raw_list:
        p = Path(item)
        if p.is_dir():
            out.extend(sorted(p.rglob("*.parquet")))
        elif any(ch in item for ch in ("*", "?", "[")):
            out.extend(sorted(Path(m) for m in glob.glob(item, recursive=True)))
        elif p.exists():
            out.append(p)
        else:
            raise FileNotFoundError(f"Parquet path not found: {item}")
    if not out:
        raise FileNotFoundError(f"No parquet files resolved from: {raw_list}")
    return out


def _detect_column(df: pd.DataFrame, candidates: tuple[str, ...], kind: str) -> str:
    for col in candidates:
        if col in df.columns:
            return col
    raise ValueError(
        f"Could not detect {kind} column among {candidates}; available={list(df.columns)}"
    )


def load_market_wide_panels(
    stock_daily_paths: tuple[str, ...] | list[str] | str,
    *,
    adj_factor_paths: tuple[str, ...] | list[str] | str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, pd.DataFrame]:
    """Load market daily Parquet shard(s) into aligned wide ``(date x symbol)`` panels.

    Computes ``hfq_open`` and ``hfq_close`` when ``adj_factor_paths`` is provided,
    otherwise falls back to raw ``open`` and ``close``.
    """
    files = _resolve_parquet_files(stock_daily_paths)
    dfs = [pd.read_parquet(f) for f in files]
    mkt = pd.concat(dfs, ignore_index=True)

    dcol = _detect_column(mkt, ("trade_date", "date"), "date")
    scol = _detect_column(mkt, ("stock_code", "symbol", "ts_code"), "symbol")

    mkt["trade_date"] = pd.to_datetime(mkt[dcol]).dt.normalize()
    mkt["symbol"] = normalize_symbol(mkt[scol])
    if start_date is not None:
        mkt = mkt[mkt["trade_date"] >= pd.Timestamp(start_date)]
    if end_date is not None:
        mkt = mkt[mkt["trade_date"] <= pd.Timestamp(end_date)]

    mkt = mkt.drop_duplicates(subset=["trade_date", "symbol"], keep="last")
    mkt = mkt.sort_values(["trade_date", "symbol"])

    panels: dict[str, pd.DataFrame] = {}
    for col in ("open", "high", "low", "close", "volume", "amount", "turnover_rate"):
        if col in mkt.columns:
            panels[col] = (
                mkt.pivot(index="trade_date", columns="symbol", values=col)
                .sort_index()
                .astype(np.float64)
            )

    if "close" not in panels:
        raise ValueError("Market daily data must contain a 'close' column.")

    dates = panels["close"].index
    symbols = panels["close"].columns

    if adj_factor_paths is not None:
        adj_files = _resolve_parquet_files(adj_factor_paths)
        adj_df = pd.concat([pd.read_parquet(f) for f in adj_files], ignore_index=True)
        adcol = _detect_column(adj_df, ("trade_date", "date"), "adj date")
        ascol = _detect_column(adj_df, ("stock_code", "symbol", "ts_code"), "adj symbol")
        afcol = _detect_column(adj_df, ("adj_factor",), "adj_factor")
        adj_df["trade_date"] = pd.to_datetime(adj_df[adcol]).dt.normalize()
        adj_df["symbol"] = normalize_symbol(adj_df[ascol])
        adj_df = adj_df.drop_duplicates(subset=["trade_date", "symbol"], keep="last")
        adj_wide = (
            adj_df.pivot(index="trade_date", columns="symbol", values=afcol)
            .reindex(index=dates, columns=symbols)
            .ffill()
            .astype(np.float64)
        )
        panels["adj_factor"] = adj_wide
        panels["hfq_close"] = panels["close"] * adj_wide
        if "open" in panels:
            panels["hfq_open"] = panels["open"] * adj_wide
        else:
            panels["hfq_open"] = panels["hfq_close"]
    else:
        panels["hfq_close"] = panels["close"]
        panels["hfq_open"] = panels.get("open", panels["close"])

    # Basic tradability mask: positive volume and valid execution price
    vol = panels.get("volume")
    if vol is not None:
        panels["tradable"] = (vol > 0) & panels["hfq_open"].notna() & (panels["hfq_open"] > 0)
    else:
        panels["tradable"] = panels["hfq_open"].notna() & (panels["hfq_open"] > 0)

    panels["daily_ret"] = panels["hfq_close"].pct_change(fill_method=None)
    return panels


# ---------------------------------------------------------------------------
# 3. PIT Alignment & Hygiene
# ---------------------------------------------------------------------------


def _snap_dates_forward_to_trading_calendar(
    dates: pd.Series,
    trading_dates: pd.DatetimeIndex,
) -> tuple[pd.Series, int]:
    """Snap any non-trading-day dates strictly forward to the next trading day.

    ``NaT`` entries remain ``NaT`` and are NEVER snapped to ``trading_dates[0]``.
    """
    if len(trading_dates) == 0:
        return pd.Series(pd.NaT, index=dates.index, dtype="datetime64[ns]"), 0
    td_vals = (
        pd.DatetimeIndex(trading_dates)
        .normalize()
        .tz_localize(None)
        .to_numpy(dtype="datetime64[ns]")
    )
    parsed = pd.to_datetime(dates, errors="coerce")
    if getattr(parsed.dt, "tz", None) is not None:
        parsed = parsed.dt.tz_localize(None)
    d_vals = parsed.dt.normalize().to_numpy(dtype="datetime64[ns]")

    valid = ~np.isnat(d_vals)
    idx = np.searchsorted(td_vals, np.where(valid, d_vals, td_vals[0]), side="left")
    in_bounds = valid & (idx < len(td_vals))
    snapped = np.full(len(d_vals), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    snapped[in_bounds] = td_vals[idx[in_bounds]]

    snapped_count = int(np.sum(in_bounds & (snapped != d_vals)))
    return pd.Series(snapped, index=dates.index), snapped_count


def align_alt_data_pit(
    spec: AltDataSourceSpec,
    market_panels: dict[str, pd.DataFrame],
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Load, aggregate, and strictly PIT-align an alternative dataset onto market dates/symbols."""
    files = _resolve_parquet_files(spec.parquet_paths)
    raw = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    raw_rows = len(raw)

    if spec.filter_expr:
        raw = raw.query(spec.filter_expr).copy()

    dcol = spec.date_col or _detect_column(raw, ("trade_date", "date", "ann_date"), "date")
    scol = spec.symbol_col or _detect_column(raw, ("stock_code", "symbol", "ts_code"), "symbol")

    parsed_td = pd.to_datetime(raw[dcol], errors="coerce")
    if getattr(parsed_td.dt, "tz", None) is not None:
        parsed_td = parsed_td.dt.tz_localize(None)
    raw["trade_date"] = parsed_td.dt.normalize()
    raw["symbol"] = normalize_symbol(raw[scol])

    # Check available_ts / ann_date PIT violations before alignment
    future_ts_violations = 0
    if spec.available_ts_col and spec.available_ts_col in raw.columns:
        avail_dt = pd.to_datetime(raw[spec.available_ts_col], errors="coerce")
        if getattr(avail_dt.dt, "tz", None) is not None:
            avail_dt = avail_dt.dt.tz_localize(None)
        if spec.release_timing == "intraday":
            # Intraday signal cannot rely on post-15:00 publication timestamp on the same day
            cutoff = raw["trade_date"] + pd.Timedelta(hours=15)
            future_ts_violations = int((avail_dt > cutoff).sum())
        else:
            future_ts_violations = int((avail_dt.dt.normalize() > raw["trade_date"]).sum())

    trading_dates = market_panels["close"].index
    symbols = market_panels["close"].columns

    # Snap non-trading-day dates strictly forward (never backward)
    snapped_dates, snapped_count = _snap_dates_forward_to_trading_calendar(
        raw["trade_date"], trading_dates
    )
    raw["trade_date"] = snapped_dates
    raw = raw.dropna(subset=["trade_date"])

    # Filter to market universe & date window
    raw = raw[raw["symbol"].isin(symbols)].copy()
    aligned_rows = len(raw)

    # Determine numeric / requested columns to aggregate
    requested_cols = set(spec.agg_rules.keys()) | {f.value_col for f in spec.factors}
    numeric_cols = [
        c
        for c in raw.columns
        if c not in ("trade_date", "symbol", dcol, scol)
        and (c in requested_cols or pd.api.types.is_numeric_dtype(raw[c]))
    ]

    # Count duplicates before aggregation
    n_unique_keys = len(raw[["trade_date", "symbol"]].drop_duplicates())
    dup_rows = max(0, aligned_rows - n_unique_keys)

    agg_dict: dict[str, str] = {}
    for col in numeric_cols:
        if col in spec.agg_rules:
            agg_dict[col] = spec.agg_rules[col]
        elif col in raw.columns and pd.api.types.is_numeric_dtype(raw[col]):
            agg_dict[col] = "mean"

    if dup_rows > 0 and agg_dict:
        grouped = raw.groupby(["trade_date", "symbol"], as_index=False).agg(agg_dict)
    else:
        grouped = raw.drop_duplicates(subset=["trade_date", "symbol"], keep="last")

    # Add event row count column automatically (very useful for event alt data)
    row_counts = raw.groupby(["trade_date", "symbol"]).size().rename("_event_count")

    # Apply release_timing shift: t_plus_1 shifts signal forward by 1 trading day
    applied_shift = 1 if spec.release_timing == "t_plus_1" else 0

    wide_cols: dict[str, pd.DataFrame] = {}
    for col in agg_dict:
        if col not in grouped.columns:
            continue
        w = (
            grouped.pivot(index="trade_date", columns="symbol", values=col)
            .reindex(index=trading_dates, columns=symbols)
            .astype(np.float64)
        )
        if applied_shift > 0:
            w = w.shift(applied_shift)
        if spec.ffill_limit > 0:
            w = w.ffill(limit=spec.ffill_limit)
        if spec.fill_missing_with_zero:
            w = w.fillna(0.0)
        wide_cols[col] = w

    # Always expose _event_count wide panel
    cnt_w = (
        row_counts.astype(np.float64).unstack(fill_value=0.0)
        .reindex(index=trading_dates, columns=symbols)
        .fillna(0.0)
        .astype(np.float64)
    )
    if applied_shift > 0:
        cnt_w = cnt_w.shift(applied_shift)
    wide_cols["_event_count"] = cnt_w

    meta = {
        "raw_rows": raw_rows,
        "aligned_rows": aligned_rows,
        "duplicate_key_rows_aggregated": dup_rows,
        "non_trading_day_rows_snapped_forward": snapped_count,
        "future_available_ts_violations": future_ts_violations,
        "applied_shift_days": applied_shift,
    }
    return wide_cols, meta


def build_alt_factor(
    transform: AltFactorTransform,
    alt_wide: dict[str, pd.DataFrame],
    market_panels: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Compute one wide ``(date x symbol)`` candidate factor strictly causally."""
    if transform.custom_fn is not None:
        raw_factor = transform.custom_fn(alt_wide, market_panels)
    else:
        if transform.value_col not in alt_wide:
            raise KeyError(
                f"Factor {transform.name!r} requested column {transform.value_col!r}, "
                f"available={sorted(alt_wide.keys())}"
            )
        base = alt_wide[transform.value_col]
        w = max(1, int(transform.window))
        mp = transform.min_periods if transform.min_periods is not None else max(1, w // 3)

        if transform.op == "raw":
            raw_factor = base
        elif transform.op == "rolling_sum":
            raw_factor = base.fillna(0.0).rolling(w, min_periods=mp).sum()
            # Mask stocks with zero observations in window if base was sparse
            obs = base.notna().rolling(w, min_periods=1).sum()
            raw_factor = raw_factor.where(obs > 0)
        elif transform.op == "rolling_mean":
            raw_factor = base.rolling(w, min_periods=mp).mean()
        elif transform.op == "rolling_std":
            raw_factor = base.rolling(w, min_periods=max(2, mp)).std()
        elif transform.op == "rolling_zscore":
            mu = base.rolling(w, min_periods=max(2, mp)).mean()
            sd = base.rolling(w, min_periods=max(2, mp)).std().replace(0.0, np.nan)
            raw_factor = (base - mu) / sd
        elif transform.op == "rolling_sum_to_amount":
            amt = market_panels.get("amount")
            if amt is None:
                raise ValueError("rolling_sum_to_amount requires 'amount' in market_panels.")
            num = base.fillna(0.0).rolling(w, min_periods=1).sum()
            obs = base.notna().rolling(w, min_periods=1).sum()
            den = amt.rolling(w, min_periods=mp).sum().replace(0.0, np.nan)
            raw_factor = (num / den).where(obs > 0)
        elif transform.op == "rolling_count":
            raw_factor = base.notna().astype(np.float64).rolling(w, min_periods=1).sum()
            raw_factor = raw_factor.where(raw_factor > 0)
        elif transform.op == "pct_change":
            raw_factor = base.pct_change(periods=w, fill_method=None)
        else:
            raise ValueError(f"Unsupported transform op: {transform.op!r}")

    if transform.direction == -1:
        raw_factor = -raw_factor

    # Mask non-tradable days
    tradable = market_panels.get("tradable")
    if tradable is not None:
        raw_factor = raw_factor.where(tradable)

    return raw_factor.replace([np.inf, -np.inf], np.nan)


# ---------------------------------------------------------------------------
# 4. Vectorized IC, Newey-West t-stat, 5-Quantile Monotonicity & Orthogonality
# ---------------------------------------------------------------------------


def _compute_forward_open_returns(
    market_panels: dict[str, pd.DataFrame],
    horizon: int,
    *,
    entry_shift: int = 1,
) -> pd.DataFrame:
    """Compute strict T+entry_shift Open -> T+entry_shift+horizon Open forward returns."""
    px = market_panels["hfq_open"]
    entry_px = px.shift(-entry_shift)
    exit_px = px.shift(-(entry_shift + horizon))
    fwd = (exit_px / entry_px) - 1.0
    return fwd.replace([np.inf, -np.inf], np.nan)


def _newey_west_tstat(series: np.ndarray, max_lag: int) -> float | None:
    """Compute Newey-West HAC t-statistic for the mean of a 1D time series."""
    x = series[np.isfinite(series)]
    n = len(x)
    if n < 5:
        return None
    mu = float(np.mean(x))
    xc = x - mu
    lag = min(max(1, int(max_lag)), n - 2)
    gamma0 = float(np.dot(xc, xc) / n)
    var = gamma0
    for k in range(1, lag + 1):
        w = 1.0 - k / (lag + 1.0)
        gk = float(np.dot(xc[k:], xc[:-k]) / n)
        var += 2.0 * w * gk
    if var <= 1e-18:
        return None
    se = math.sqrt(var / n)
    return float(mu / se) if se > 0 else None


def _daily_cross_sectional_rank_ic(
    factor: pd.DataFrame,
    target: pd.DataFrame,
    *,
    min_cs: int = 20,
) -> tuple[pd.Series, pd.Series]:
    """Vectorized daily cross-sectional Spearman RankIC and valid sample counts."""
    valid = np.isfinite(factor) & np.isfinite(target)
    cs_n = valid.sum(axis=1)

    f_masked = factor.where(valid)
    t_masked = target.where(valid)

    f_rank = f_masked.rank(axis=1, pct=True)
    t_rank = t_masked.rank(axis=1, pct=True)

    f_c = f_rank.sub(f_rank.mean(axis=1), axis=0)
    t_c = t_rank.sub(t_rank.mean(axis=1), axis=0)

    num = (f_c * t_c).sum(axis=1)
    den = np.sqrt((f_c * f_c).sum(axis=1) * (t_c * t_c).sum(axis=1))

    ic = (num / den.where(den > 1e-12, np.nan)).where(cs_n >= min_cs)
    return ic, cs_n


def evaluate_alt_factor_fast(
    factor: pd.DataFrame,
    market_panels: dict[str, pd.DataFrame],
    config: AltScreenConfig,
    *,
    entry_shift: int = 1,
) -> dict[int, HorizonMetrics]:
    """Compute multi-horizon RankIC, NW t-stat, and 5-quantile monotonicity."""
    tradable_count = market_panels["tradable"].sum(axis=1).replace(0, np.nan)
    results: dict[int, HorizonMetrics] = {}

    for h in config.horizons:
        fwd = _compute_forward_open_returns(market_panels, h, entry_shift=entry_shift)
        ic_s, cs_n = _daily_cross_sectional_rank_ic(
            factor, fwd, min_cs=config.min_cross_section
        )
        valid_ic = ic_s.dropna()
        active_days = int(len(valid_ic))
        active_cs = cs_n[ic_s.notna()]
        median_cs_n = int(active_cs.median()) if len(active_cs) > 0 else 0
        cov_series = (cs_n / tradable_count).where(cs_n > 0).dropna()
        coverage_pct = float(cov_series.mean()) if len(cov_series) > 0 else 0.0

        if active_days >= 3:
            ic_vals = valid_ic.values.astype(np.float64)
            mean_ic = float(np.mean(ic_vals))
            ic_std = float(np.std(ic_vals, ddof=1))
            icir = float(mean_ic / ic_std) if ic_std > 1e-12 else None
            nw_t = _newey_west_tstat(ic_vals, max_lag=h)
            pos_rate = float(np.mean(ic_vals > 0.0))
        else:
            mean_ic = ic_std = icir = nw_t = pos_rate = None

        # 5-Quantile (Q1..Q5) daily cross-sectional sort & monotonicity
        nq = config.n_quantiles
        q_daily: list[list[float]] = [[] for _ in range(nq)]
        for dt in valid_ic.index:
            f_row = factor.loc[dt]
            r_row = fwd.loc[dt]
            m = f_row.notna() & r_row.notna()
            if int(m.sum()) < max(config.min_cross_section, nq * 2):
                continue
            f_vals = f_row[m]
            r_vals = r_row[m]
            ranks = f_vals.rank(method="first", pct=True)
            bins = np.minimum((ranks.values * nq).astype(int), nq - 1)
            r_arr = r_vals.values
            for b in range(nq):
                bm = bins == b
                if np.any(bm):
                    q_daily[b].append(float(np.mean(r_arr[bm])))

        q_means: list[float | None] = [
            float(np.mean(vals)) if len(vals) >= 3 else None for vals in q_daily
        ]
        if all(v is not None for v in q_means):
            ls_spread = float(q_means[-1] - q_means[0])  # type: ignore[operator]
            # Spearman correlation between bin index [0..nq-1] and quantile mean returns
            q_arr = np.array(q_means, dtype=np.float64)
            q_rank = pd.Series(q_arr).rank().values
            idx_rank = np.arange(1, nq + 1, dtype=np.float64)
            mono = float(np.corrcoef(idx_rank, q_rank)[0, 1]) if np.std(q_rank) > 1e-12 else 0.0
        else:
            ls_spread = None
            mono = None

        results[h] = HorizonMetrics(
            horizon=h,
            active_days=active_days,
            median_cs_n=median_cs_n,
            coverage_pct=round(coverage_pct, 4),
            mean_rank_ic=round(mean_ic, 6) if mean_ic is not None else None,
            ic_std=round(ic_std, 6) if ic_std is not None else None,
            icir=round(icir, 4) if icir is not None else None,
            nw_tstat=round(nw_t, 4) if nw_t is not None else None,
            ic_pos_rate=round(pos_rate, 4) if pos_rate is not None else None,
            quantile_means=tuple(round(v, 6) if v is not None else None for v in q_means),
            long_short_spread=round(ls_spread, 6) if ls_spread is not None else None,
            monotonicity=round(mono, 4) if mono is not None else None,
        )

    return results


def build_default_main_pool_anchors(
    market_panels: dict[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """Construct standard MAIN_POOL price-volume/style anchor factors from market panels.

    These represent the core orthogonalized dimensions already saturated in
    ``factor-compute`` / ``alpha-governor`` (short/medium reversal, low volatility,
    liquidity/Amihud, volume-price correlation, turnover/amount stability).
    """
    close = market_panels["hfq_close"]
    ret = market_panels["daily_ret"]
    anchors: dict[str, pd.DataFrame] = {
        "anchor_low_vol_20d": -ret.rolling(20, min_periods=10).std(),
        "anchor_rev_5d": -close.pct_change(5, fill_method=None),
        "anchor_rev_20d": -close.pct_change(20, fill_method=None),
    }
    if "amount" in market_panels:
        amt = market_panels["amount"].replace(0.0, np.nan)
        anchors["anchor_illiq_20d"] = -(ret.abs() / amt).rolling(20, min_periods=10).mean()
        anchors["anchor_amt_std_20d"] = -amt.rank(axis=1, pct=True).rolling(20, min_periods=10).std()
    if "volume" in market_panels:
        vol = market_panels["volume"]
        anchors["anchor_vol_ratio_20d"] = -(vol / vol.rolling(20, min_periods=10).mean().replace(0.0, np.nan))
    return anchors


def load_anchor_dir(
    anchor_dir: str | Path,
    market_panels: dict[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """Load pre-cached MAIN_POOL wide Parquet anchors (one ``<name>.parquet`` per factor)."""
    p = Path(anchor_dir)
    if not p.exists():
        raise FileNotFoundError(f"Anchor directory not found: {anchor_dir}")
    dates = market_panels["close"].index
    symbols = market_panels["close"].columns
    anchors: dict[str, pd.DataFrame] = {}
    for f in sorted(p.glob("*.parquet")):
        df = pd.read_parquet(f)
        df.index = pd.to_datetime(df.index).normalize()
        df.columns = normalize_symbol(pd.Series(df.columns)).values
        anchors[f.stem] = df.reindex(index=dates, columns=symbols).astype(np.float64)
    return anchors


def check_main_pool_orthogonality(
    factor: pd.DataFrame,
    anchors: dict[str, pd.DataFrame],
    market_panels: dict[str, pd.DataFrame],
    config: AltScreenConfig,
) -> OrthogonalityReport:
    """Measure pairwise anchor correlations and FWL cross-sectional OLS residual IC."""
    if not anchors:
        return OrthogonalityReport(
            n_anchors=0,
            anchor_corrs={},
            max_abs_corr=None,
            most_correlated_anchor=None,
            raw_ic=None,
            resid_ic=None,
            resid_icir=None,
            resid_nw_tstat=None,
            ic_retention=None,
        )

    anchor_corrs: dict[str, float | None] = {}
    for aname, adf in anchors.items():
        c_s, _ = _daily_cross_sectional_rank_ic(
            factor, adf, min_cs=config.min_cross_section
        )
        c_valid = c_s.dropna()
        anchor_corrs[aname] = round(float(c_valid.mean()), 4) if len(c_valid) >= 3 else None

    finite_corrs = {k: v for k, v in anchor_corrs.items() if v is not None}
    if finite_corrs:
        most_corr_name = max(finite_corrs, key=lambda k: abs(finite_corrs[k]))
        max_abs_corr = round(abs(finite_corrs[most_corr_name]), 4)
    else:
        most_corr_name = None
        max_abs_corr = None

    # FWL daily cross-sectional OLS residualization against all anchors simultaneously
    fwd = _compute_forward_open_returns(market_panels, config.primary_horizon, entry_shift=1)
    raw_ic_s, _ = _daily_cross_sectional_rank_ic(factor, fwd, min_cs=config.min_cross_section)
    raw_ic = float(raw_ic_s.dropna().mean()) if len(raw_ic_s.dropna()) >= 3 else None

    anchor_names = sorted(anchors.keys())
    resid_panel = pd.DataFrame(np.nan, index=factor.index, columns=factor.columns, dtype=np.float64)
    f_ranks = factor.rank(axis=1, pct=True)
    a_ranks = {k: anchors[k].rank(axis=1, pct=True) for k in anchor_names}

    for dt in raw_ic_s.dropna().index:
        y_s = f_ranks.loc[dt]
        valid_mask = y_s.notna()
        x_cols = []
        for k in anchor_names:
            ak = a_ranks[k].loc[dt]
            if int((ak.notna() & valid_mask).sum()) >= config.min_cross_section:
                x_cols.append(ak)
                valid_mask = valid_mask & ak.notna()
        n_obs = int(valid_mask.sum())
        if n_obs < max(config.min_cross_section, len(x_cols) + 5):
            continue
        y = y_s[valid_mask].values.astype(np.float64)
        if x_cols:
            X = np.column_stack(
                [np.ones(n_obs, dtype=np.float64)]
                + [c[valid_mask].values.astype(np.float64) for c in x_cols]
            )
            beta, *_ = np.linalg.lstsq(X, y, rcond=None)
            resid = y - X @ beta
        else:
            resid = y - np.mean(y)
        resid_panel.loc[dt, y_s.index[valid_mask]] = resid

    resid_ic_s, _ = _daily_cross_sectional_rank_ic(
        resid_panel, fwd, min_cs=config.min_cross_section
    )
    valid_ric = resid_ic_s.dropna()
    if len(valid_ric) >= 3:
        # Align raw_ic to the exact same dates as resid_ic for apples-to-apples retention
        aligned_raw = raw_ic_s.reindex(valid_ric.index).dropna()
        if len(aligned_raw) >= 3:
            raw_ic = float(aligned_raw.mean())
        ric_vals = valid_ric.values.astype(np.float64)
        resid_ic = float(np.mean(ric_vals))
        ric_std = float(np.std(ric_vals, ddof=1))
        resid_icir = float(resid_ic / ric_std) if ric_std > 1e-12 else None
        resid_nw_t = _newey_west_tstat(ric_vals, max_lag=config.primary_horizon)
    else:
        resid_ic = resid_icir = resid_nw_t = None

    ic_retention = None
    if raw_ic is not None and resid_ic is not None and abs(raw_ic) > 1e-6:
        ic_retention = round(float(resid_ic / raw_ic), 4)

    return OrthogonalityReport(
        n_anchors=len(anchors),
        anchor_corrs=anchor_corrs,
        max_abs_corr=max_abs_corr,
        most_correlated_anchor=most_corr_name,
        raw_ic=round(raw_ic, 6) if raw_ic is not None else None,
        resid_ic=round(resid_ic, 6) if resid_ic is not None else None,
        resid_icir=round(resid_icir, 4) if resid_icir is not None else None,
        resid_nw_tstat=round(resid_nw_t, 4) if resid_nw_t is not None else None,
        ic_retention=ic_retention,
    )


def audit_alt_pit_hygiene(
    dataset_name: str,
    spec: AltDataSourceSpec,
    factor: pd.DataFrame,
    market_panels: dict[str, pd.DataFrame],
    align_meta: dict[str, Any],
    config: AltScreenConfig,
) -> PITHygieneReport:
    """Audit PIT timestamp violations and lag=0 vs lag=1 vs lag=2 IC cliff."""
    # Contemporaneous same-day return correlation (diagnoses intraday/close leak)
    contemp_s, _ = _daily_cross_sectional_rank_ic(
        factor, market_panels["daily_ret"], min_cs=config.min_cross_section
    )
    contemp_ic = float(contemp_s.dropna().mean()) if len(contemp_s.dropna()) >= 3 else None

    # Compare lag=0 (entry_shift=1), lag=1 (entry_shift=2), lag=2 (entry_shift=3) on shortest horizon
    diag_h = min(config.horizons)
    lag_ics: list[float | None] = []
    for extra_lag in (0, 1, 2):
        fwd = _compute_forward_open_returns(
            market_panels, diag_h, entry_shift=1 + extra_lag
        )
        ic_s, _ = _daily_cross_sectional_rank_ic(
            factor, fwd, min_cs=config.min_cross_section
        )
        v = ic_s.dropna()
        lag_ics.append(float(v.mean()) if len(v) >= 3 else None)

    lag0, lag1, lag2 = lag_ics
    lag1_ret: float | None = None
    if lag0 is not None and lag1 is not None and abs(lag0) >= config.min_abs_ic:
        lag1_ret = float(lag1 / lag0)

    notes: list[str] = []
    status: Literal["CLEAN", "WARNING_PIT_CLIFF", "VIOLATION_AVAILABLE_TS"] = "CLEAN"

    if align_meta["future_available_ts_violations"] > 0:
        status = "VIOLATION_AVAILABLE_TS"
        notes.append(
            f"Found {align_meta['future_available_ts_violations']} rows where "
            f"{spec.available_ts_col} > trade_date."
        )
    if (
        status == "CLEAN"
        and contemp_ic is not None
        and abs(contemp_ic) >= config.pit_contemp_corr_warn
        and (lag1_ret is not None and lag1_ret < config.pit_cliff_lag1_min_retention)
    ):
        status = "WARNING_PIT_CLIFF"
        notes.append(
            f"High contemporaneous return corr ({contemp_ic:+.4f}) with severe "
            f"lag-1 IC cliff (retention={lag1_ret:.2%}); verify release timestamp."
        )
    elif (
        status == "CLEAN"
        and lag0 is not None
        and abs(lag0) >= 0.05
        and lag1_ret is not None
        and lag1_ret < config.pit_cliff_lag1_min_retention
    ):
        status = "WARNING_PIT_CLIFF"
        notes.append(
            f"Abrupt lag0->lag1 IC drop ({lag0:+.4f} -> {lag1:+.4f}, "
            f"retention={lag1_ret:.2%}); inspect for implicit lookahead."
        )

    if align_meta["non_trading_day_rows_snapped_forward"] > 0:
        notes.append(
            f"Snapped {align_meta['non_trading_day_rows_snapped_forward']} "
            "non-trading-day rows strictly forward to next trading day."
        )
    if align_meta["duplicate_key_rows_aggregated"] > 0:
        notes.append(
            f"Aggregated {align_meta['duplicate_key_rows_aggregated']} duplicate "
            "(trade_date, symbol) rows."
        )

    return PITHygieneReport(
        dataset_name=dataset_name,
        release_timing=spec.release_timing,
        applied_shift_days=int(align_meta["applied_shift_days"]),
        raw_rows=int(align_meta["raw_rows"]),
        aligned_rows=int(align_meta["aligned_rows"]),
        duplicate_key_rows_aggregated=int(align_meta["duplicate_key_rows_aggregated"]),
        non_trading_day_rows_snapped_forward=int(
            align_meta["non_trading_day_rows_snapped_forward"]
        ),
        future_available_ts_violations=int(align_meta["future_available_ts_violations"]),
        contemp_return_ic=round(contemp_ic, 6) if contemp_ic is not None else None,
        lag0_ic=round(lag0, 6) if lag0 is not None else None,
        lag1_ic=round(lag1, 6) if lag1 is not None else None,
        lag2_ic=round(lag2, 6) if lag2 is not None else None,
        lag1_ic_retention=round(lag1_ret, 4) if lag1_ret is not None else None,
        pit_status=status,
        notes=tuple(notes),
    )


# ---------------------------------------------------------------------------
# 5. End-to-End Orchestrator
# ---------------------------------------------------------------------------


def _decide_verdict(
    pit: PITHygieneReport,
    h_metrics: dict[int, HorizonMetrics],
    ortho: OrthogonalityReport,
    config: AltScreenConfig,
) -> tuple[
    Literal[
        "PROMOTE_TO_FE_AND_QDATA",
        "HOLD_NEEDS_MORE_HISTORY",
        "REJECT_PIT_VIOLATION",
        "REJECT_REDUNDANT",
        "REJECT_WEAK_SIGNAL",
    ],
    tuple[str, ...],
]:
    reasons: list[str] = []
    if pit.pit_status == "VIOLATION_AVAILABLE_TS":
        reasons.append(f"PIT available_ts violations: {pit.future_available_ts_violations}")
        return "REJECT_PIT_VIOLATION", tuple(reasons)

    primary = h_metrics[config.primary_horizon]
    if primary.active_days < config.min_active_days or primary.mean_rank_ic is None:
        reasons.append(
            f"Insufficient active days ({primary.active_days} < {config.min_active_days}) "
            f"at {config.primary_horizon}d horizon."
        )
        return "HOLD_NEEDS_MORE_HISTORY", tuple(reasons)

    if ortho.max_abs_corr is not None and ortho.max_abs_corr > config.max_anchor_corr:
        reasons.append(
            f"Redundant with {ortho.most_correlated_anchor} "
            f"(|corr|={ortho.max_abs_corr:.3f} > {config.max_anchor_corr:.2f})."
        )
        return "REJECT_REDUNDANT", tuple(reasons)

    if (
        ortho.ic_retention is not None
        and primary.mean_rank_ic >= config.min_abs_ic
        and ortho.ic_retention < config.min_resid_ic_retention
    ):
        reasons.append(
            f"FWL residual IC retention too low ({ortho.ic_retention:.2%} < "
            f"{config.min_resid_ic_retention:.0%}); signal absorbed by MAIN_POOL."
        )
        return "REJECT_REDUNDANT", tuple(reasons)

    weak = False
    if primary.mean_rank_ic < config.min_abs_ic:
        weak = True
        reasons.append(
            f"Primary {config.primary_horizon}d RankIC={primary.mean_rank_ic:+.4f} "
            f"< {config.min_abs_ic:.4f}."
        )
    if primary.icir is None or primary.icir < config.min_icir:
        weak = True
        reasons.append(
            f"Primary {config.primary_horizon}d ICIR={primary.icir} < {config.min_icir:.2f}."
        )
    if primary.monotonicity is None or primary.monotonicity < config.min_monotonicity:
        weak = True
        reasons.append(
            f"5-quantile monotonicity={primary.monotonicity} < {config.min_monotonicity:.2f}."
        )

    if weak:
        return "REJECT_WEAK_SIGNAL", tuple(reasons)

    if pit.pit_status == "WARNING_PIT_CLIFF":
        reasons.append("Signal passed IC/ortho but triggered PIT cliff warning; verify manually.")
        return "HOLD_NEEDS_MORE_HISTORY", tuple(reasons)

    reasons.append(
        f"Passed PIT hygiene, {config.primary_horizon}d RankIC={primary.mean_rank_ic:+.4f}, "
        f"ICIR={primary.icir:.2f}, mono={primary.monotonicity:.2f}, "
        f"max_anchor_corr={ortho.max_abs_corr}."
    )
    return "PROMOTE_TO_FE_AND_QDATA", tuple(reasons)


def screen_alt_datasets(
    specs: list[AltDataSourceSpec] | tuple[AltDataSourceSpec, ...],
    market_panels: dict[str, pd.DataFrame],
    *,
    config: AltScreenConfig | None = None,
    extra_anchors: dict[str, pd.DataFrame] | None = None,
) -> list[AltFactorScreenResult]:
    """Screen one or more alternative datasets through the unified PIT/IC/Ortho pipeline."""
    cfg = config or AltScreenConfig()

    anchors: dict[str, pd.DataFrame] = {}
    if cfg.use_default_anchors:
        anchors.update(build_default_main_pool_anchors(market_panels))
    if extra_anchors:
        anchors.update(extra_anchors)

    all_results: list[AltFactorScreenResult] = []
    for spec in specs:
        alt_wide, align_meta = align_alt_data_pit(spec, market_panels)
        factors_to_run = spec.factors
        if not factors_to_run:
            # Auto-screen all numeric aggregated columns as raw factors if none specified
            factors_to_run = tuple(
                AltFactorTransform(name=f"{spec.name}_{col}", value_col=col, op="raw")
                for col in sorted(alt_wide.keys())
                if not col.startswith("_")
            )

        for fspec in factors_to_run:
            factor_df = build_alt_factor(fspec, alt_wide, market_panels)
            pit = audit_alt_pit_hygiene(
                spec.name, spec, factor_df, market_panels, align_meta, cfg
            )
            h_metrics = evaluate_alt_factor_fast(factor_df, market_panels, cfg)
            ortho = check_main_pool_orthogonality(factor_df, anchors, market_panels, cfg)
            verdict, reasons = _decide_verdict(pit, h_metrics, ortho, cfg)
            all_results.append(
                AltFactorScreenResult(
                    dataset_name=spec.name,
                    factor_name=fspec.name,
                    direction=fspec.direction,
                    verdict=verdict,
                    reasons=reasons,
                    pit_hygiene=pit,
                    horizon_metrics=h_metrics,
                    orthogonality=ortho,
                )
            )
    return all_results


def format_screen_summary_markdown(
    results: list[AltFactorScreenResult],
    *,
    primary_horizon: int = 20,
) -> str:
    """Render a compact Markdown audit table for screening results."""
    lines = [
        "| Dataset | Factor | PIT | ActiveDays | MedN | "
        f"{primary_horizon}d IC | ICIR | NW-t | Mono | MaxAnchorCorr | ResidIC | Verdict |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in results:
        hm = r.horizon_metrics.get(primary_horizon) or next(iter(r.horizon_metrics.values()))
        ic_str = f"{hm.mean_rank_ic:+.4f}" if hm.mean_rank_ic is not None else "N/A"
        icir_str = f"{hm.icir:+.2f}" if hm.icir is not None else "N/A"
        nwt_str = f"{hm.nw_tstat:+.2f}" if hm.nw_tstat is not None else "N/A"
        mono_str = f"{hm.monotonicity:+.2f}" if hm.monotonicity is not None else "N/A"
        corr_str = (
            f"{r.orthogonality.max_abs_corr:.3f}"
            if r.orthogonality.max_abs_corr is not None
            else "N/A"
        )
        ric_str = (
            f"{r.orthogonality.resid_ic:+.4f}"
            if r.orthogonality.resid_ic is not None
            else "N/A"
        )
        lines.append(
            f"| {r.dataset_name} | {r.factor_name} | {r.pit_hygiene.pit_status} | "
            f"{hm.active_days} | {hm.median_cs_n} | {ic_str} | {icir_str} | "
            f"{nwt_str} | {mono_str} | {corr_str} | {ric_str} | **{r.verdict}** |"
        )
    return "\n".join(lines)
