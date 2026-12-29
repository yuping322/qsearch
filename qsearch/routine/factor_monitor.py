"""Routine effectiveness, decay, lifecycle, crowding, and regime monitoring for factor-compute.

Orchestrates existing read-only libraries without modifying any frozen upstream repo:
- Data loading: ``CoarseLakePanelProvider`` (coarse Parquet lake with causal HFQ adjustment)
  or ``factor_compute.qdata_provider.QDataPanelProvider`` (canonical ``qdata`` snapshot).
- Factor computation: ``factor_compute.get_factors`` (one factor at a time for low RAM).
- Market regime: ``qsearch.core.regime.compute_causal_regime_series``.
- Statistical evaluation & ΔIC tests: ``factor_evaluation.evaluate``, ``compare_slices``,
  ``_compute_forward_returns_panel``, and ``_evaluate_factor_lifecycle``.
- Factor crowding: ``alpha_governor.governance.crowding.compute_cross_sectional_crowding_raw``.
"""

from __future__ import annotations

import gc
import json
import logging
import math
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qsearch.core.regime import REGIME_LABELS, compute_causal_regime_series

logger = logging.getLogger(__name__)

_DAILY_TABLES: frozenset[str] = frozenset(
    {
        "stock_daily",
        "adj_factor",
        "stock_valuation",
        "money_flow",
        "margin_trading",
        "stk_limit_price",
        "block_trade",
        "dragon_tiger",
        "index_daily",
        "industry_daily",
    }
)
_YEAR_RE = re.compile(r"(20\d{2}|19\d{2})")
_ST_PATTERN = re.compile(r"(?:\*?ST|退)", re.IGNORECASE)
_HFQ_PRICE_REFS: frozenset[str] = frozenset(
    {"daily.open", "daily.high", "daily.low", "daily.close", "daily.pre_close"}
)


@dataclass(frozen=True)
class RepresentativeFactorSpec:
    """Declarative specification for one monitored factor from ``factor-compute``."""

    name: str
    label: str = ""
    family: str = "general"
    role: str = "unconditional"  # "unconditional" | "conditional" | "high_attack"
    direction: int = 1
    target_regimes: tuple[str, ...] = ()
    horizon: int | None = None
    # Non-empty for mined (qsearch expression) factors; evaluated on OHLCV panels
    # instead of resolved through ``factor_compute``.
    expression: str = ""
    release_digest: str = ""

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("RepresentativeFactorSpec.name must be non-empty.")
        if self.role not in ("unconditional", "conditional", "high_attack"):
            raise ValueError(
                f"Invalid factor role {self.role!r}; expected unconditional/conditional/high_attack."
            )
        if self.direction not in (1, -1):
            raise ValueError(f"direction must be 1 or -1, got {self.direction!r}.")
        cleaned_regimes = tuple(
            dict.fromkeys(str(r).strip().upper() for r in self.target_regimes if str(r).strip())
        )
        object.__setattr__(self, "target_regimes", cleaned_regimes)
        if self.horizon is not None and self.horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {self.horizon!r}.")


@dataclass(frozen=True)
class FactorMonitorConfig:
    """Configuration for a routine ``factor-compute`` effectiveness monitoring run."""

    factors: tuple[RepresentativeFactorSpec, ...] = ()
    data_root: str | None = None
    start_date: str = "2020-01-01"
    end_date: str = ""
    horizon: int = 20
    entry_shift: int = 1
    groups: int = 5
    min_observations: int = 30
    min_dates: int = 15
    output_dir: str = "artifacts/factor_monitor"
    dry_run: bool = False
    seed: int = 42
    exclude_st: bool = True
    min_listing_days: int = 60
    crowding_window: int = 252
    crowding_step: int = 5
    # Pre-computed rows (by factor name) reused verbatim instead of re-evaluating;
    # populated by ``monitor_state.run_monitor_with_state``.
    reuse_rows: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {self.horizon!r}")
        if self.entry_shift < 0:
            raise ValueError(f"entry_shift must be >= 0, got {self.entry_shift!r}")
        if self.groups < 2:
            raise ValueError(f"groups must be >= 2, got {self.groups!r}")
        if self.min_observations < 2:
            raise ValueError(f"min_observations must be >= 2, got {self.min_observations!r}")
        if self.min_dates < 2:
            raise ValueError(f"min_dates must be >= 2, got {self.min_dates!r}")

    @classmethod
    def from_yaml(cls, path: str | Path) -> FactorMonitorConfig:
        """Load a ``FactorMonitorConfig`` from YAML or JSON."""
        p = Path(path)
        raw_text = p.read_text(encoding="utf-8")
        if p.suffix.lower() in (".yaml", ".yml"):
            import yaml

            data = yaml.safe_load(raw_text) or {}
        else:
            data = json.loads(raw_text)
        if not isinstance(data, dict):
            raise ValueError(f"Factor monitor config must be a mapping, got {type(data).__name__}")
        raw_factors = data.get("factors", [])
        specs = tuple(
            RepresentativeFactorSpec(
                name=str(item["name"]),
                label=str(item.get("label", "")),
                family=str(item.get("family", "general")),
                role=str(item.get("role", "unconditional")),
                direction=int(item.get("direction", 1)),
                target_regimes=tuple(item.get("target_regimes") or ()),
                horizon=int(item["horizon"]) if item.get("horizon") is not None else None,
                expression=str(item.get("expression", "") or ""),
            )
            for item in raw_factors
        )
        kwargs: dict[str, Any] = {
            k: v
            for k, v in data.items()
            if k
            in {
                "data_root",
                "start_date",
                "end_date",
                "horizon",
                "entry_shift",
                "groups",
                "min_observations",
                "min_dates",
                "output_dir",
                "dry_run",
                "seed",
                "exclude_st",
                "min_listing_days",
                "crowding_window",
                "crowding_step",
            }
        }
        return cls(factors=specs, **kwargs)


@dataclass
class FactorMonitorResult:
    """Artifacts and structured outputs produced by ``FactorMonitor.run()``."""

    run_id: str
    run_dir: Path
    report_path: Path
    summary_path: Path
    table_path: Path
    daily_ic_path: Path
    summary: dict[str, Any]
    table: pd.DataFrame = field(default_factory=pd.DataFrame)


def _extract_shard_year(path: Path) -> int | None:
    match = _YEAR_RE.search(path.stem)
    return int(match.group(1)) if match else None


def _safe_float(val: Any) -> float:
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return float("nan")
    return fv if math.isfinite(fv) else float("nan")


def _json_safe(val: Any) -> Any:
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        return round(fv, 6) if math.isfinite(fv) else None
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.bool_,)):
        return bool(val)
    return val


def _fmt_ic(val: Any) -> str:
    fv = _safe_float(val)
    return f"{fv:+.4f}" if math.isfinite(fv) else "-"


def _fmt_pct(val: Any) -> str:
    fv = _safe_float(val)
    return f"{fv * 100:+.1f}%" if math.isfinite(fv) else "-"


def _fmt_p(val: Any) -> str:
    fv = _safe_float(val)
    if not math.isfinite(fv):
        return "-"
    if fv < 0.001:
        return "<0.001"
    return f"{fv:.3f}"


def build_eligibility_panel(
    close: pd.DataFrame,
    volume: pd.DataFrame | None = None,
    name_history: pd.DataFrame | None = None,
    *,
    min_listing_days: int = 60,
    exclude_st: bool = True,
) -> pd.DataFrame:
    """Build a strictly causal boolean eligibility mask aligned to ``close``.

    Filters out:
    - missing or non-positive prices
    - suspended sessions (``volume <= 0`` or missing when ``volume`` is provided)
    - newly listed stocks with fewer than ``min_listing_days`` valid trading sessions
    - ST / ``*ST`` / delisting-risk names on each date via ``name_history`` intervals
    """
    dates = close.index
    syms = close.columns
    elig = close.notna() & (close > 0.0)
    if volume is not None:
        vol_aligned = volume.reindex(index=dates, columns=syms)
        elig = elig & vol_aligned.notna() & (vol_aligned > 0.0)

    if min_listing_days > 1:
        cum_days = (close.notna() & (close > 0.0)).cumsum()
        elig = elig & (cum_days >= min_listing_days)

    if exclude_st and name_history is not None and not name_history.empty:
        name_col = next((c for c in ("new_name", "name", "stock_name", "sec_name") if c in name_history.columns), None)
        eff_col = next((c for c in ("effective_date", "start_date", "begin_date") if c in name_history.columns), None)
        sym_col = next((c for c in ("symbol", "ts_code", "stock_code", "code") if c in name_history.columns), None)
        end_col = "end_date" if "end_date" in name_history.columns else None
        ann_col = "ann_date" if "ann_date" in name_history.columns else None
        if name_col and eff_col and sym_col:
            st_rows = name_history.loc[
                name_history[name_col].astype(str).str.contains(_ST_PATTERN, na=False)
            ]
            if not st_rows.empty:
                st_mask = np.zeros((len(dates), len(syms)), dtype=bool)
                sym_to_col = {str(s): i for i, s in enumerate(syms)}
                bare_to_col = {str(s).split(".")[0]: i for i, s in enumerate(syms)}
                dates_idx = pd.DatetimeIndex(pd.to_datetime(dates))
                if dates_idx.tz is not None:
                    dates_idx = dates_idx.tz_localize(None)
                dates_arr = dates_idx.normalize().to_numpy(dtype="datetime64[ns]")

                def _to_naive_ns(series: pd.Series) -> pd.Series:
                    dt_s = pd.to_datetime(series, errors="coerce")
                    if getattr(dt_s.dt, "tz", None) is not None:
                        dt_s = dt_s.dt.tz_localize(None)
                    return dt_s.astype("datetime64[ns]")

                eff_s = _to_naive_ns(st_rows[eff_col])
                if ann_col is not None:
                    ann_s = _to_naive_ns(st_rows[ann_col])
                    eff_s = pd.concat([eff_s, ann_s], axis=1).max(axis=1).astype("datetime64[ns]")
                eff_arr = eff_s.to_numpy(dtype="datetime64[ns]")
                end_arr = (
                    _to_naive_ns(st_rows[end_col]).to_numpy(dtype="datetime64[ns]")
                    if end_col
                    else np.full(len(st_rows), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
                )
                sym_arr = st_rows[sym_col].astype(str).str.strip().to_numpy()
                for sym, eff_dt, end_dt in zip(sym_arr, eff_arr, end_arr):
                    col_idx = sym_to_col.get(sym)
                    if col_idx is None:
                        col_idx = bare_to_col.get(sym.split(".")[0])
                    if col_idx is None or pd.isna(eff_dt):
                        continue
                    i0 = int(np.searchsorted(dates_arr, eff_dt, side="left"))
                    if pd.isna(end_dt):
                        i1 = len(dates_arr)
                    else:
                        i1 = int(np.searchsorted(dates_arr, end_dt, side="right"))
                    if i0 < i1:
                        st_mask[i0:i1, col_idx] = True
                elig = elig & pd.DataFrame(~st_mask, index=dates, columns=syms)

    return elig.astype(bool)


def _create_coarse_lake_provider_class() -> type[Any]:
    """Build ``CoarseLakePanelProvider`` lazily so ``factor_compute`` stays optional at import time."""
    from factor_compute.parquet_tushare_provider import ParquetStorePanelProvider
    from factor_compute.qdata_provider import QDataProviderError

    class _CoarseLakePanelProvider(ParquetStorePanelProvider):
        """Coarse-parquet adapter with causal HFQ adjustment, turnover fallback, and stock_info industry."""

        def __init__(
            self,
            root: str | Path,
            *,
            min_shard_year: int | None = None,
            instruments: Sequence[str] = (),
            exclude_synthetic: bool = True,
        ) -> None:
            super().__init__(
                root,
                instruments=instruments,
                exclude_synthetic=exclude_synthetic,
                prefer_adjust="none",
            )
            self.min_shard_year = min_shard_year
            self._adj_panel: pd.DataFrame | None = None

        def _find_table_files(self, table: str) -> list[Path]:
            files = super()._find_table_files(table)
            if not files:
                # Real lake stores meta tables as flat files (e.g., meta/stock_info.parquet).
                for sub in ("meta", "event", "daily", "quarterly", "snapshot"):
                    direct = self.root / sub / f"{table}.parquet"
                    if direct.is_file():
                        files.append(direct)
            if self.min_shard_year is not None and table in _DAILY_TABLES and files:
                filtered = []
                for p in files:
                    yr = _extract_shard_year(p)
                    if yr is None or yr >= self.min_shard_year:
                        filtered.append(p)
                if filtered:
                    return filtered
            return files

        def _read_table(self, table: str) -> pd.DataFrame:
            if table in self._table_cache:
                return self._table_cache[table]
            files = self._find_table_files(table)
            if not files:
                raise QDataProviderError(f"Parquet table {table!r} not found under {self.root}")
            frames = [pd.read_parquet(p) for p in files]
            df = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
            if self.exclude_synthetic and "_source" in df.columns:
                df = df.loc[df["_source"] != "synthetic_fixture"]
            if table == "stock_daily" and "adjust" in df.columns:
                sub = df.loc[df["adjust"] == self.prefer_adjust]
                if not sub.empty:
                    df = sub
            # Normalize announce_date alias if any event table uses ann_date.
            if "announce_date" not in df.columns and "ann_date" in df.columns:
                df = df.copy()
                df["announce_date"] = df["ann_date"]
            self._table_cache[table] = df
            return df

        def _get_adj_factor_panel(self) -> pd.DataFrame | None:
            if self._adj_panel is not None:
                return self._adj_panel
            if not self._has_table("adj_factor"):
                return None
            adj = self._pivot_daily_table("adj_factor", "adj_factor")
            # Strictly causal forward-fill of adjustment factor across sessions.
            adj = adj.ffill().where(adj.ffill() > 0.0)
            self._adj_panel = adj
            return adj

        def _compute_panel(self, reference: str) -> pd.DataFrame:
            if reference == "industry.sw_l1" and not self._has_table("industry"):
                dates, syms = self._universe_index()
                if not self._has_table("stock_info"):
                    raise QDataProviderError(
                        "Neither 'industry' nor 'meta/stock_info' found in parquet store"
                    )
                info = self._read_table("stock_info")
                col = "industry" if "industry" in info.columns else "sw_l1"
                if col not in info.columns:
                    raise QDataProviderError(f"stock_info missing industry column ({col!r})")
                mapping = (
                    info.dropna(subset=["symbol", col])
                    .drop_duplicates("symbol", keep="last")
                    .set_index("symbol")[col]
                    .astype(str)
                    .to_dict()
                )
                row = [mapping.get(s, np.nan) for s in syms]
                return pd.DataFrame([row] * len(dates), index=dates, columns=syms)

            if reference == "daily.turnover_rate":
                panel = super()._compute_panel(reference)
                if panel.notna().sum().sum() == 0 and self._has_table("stock_valuation"):
                    val_df = self._read_table("stock_valuation")
                    for cand in ("turnover_ratio", "turnover_rate", "turnover_rate_f"):
                        if cand in val_df.columns and val_df[cand].notna().any():
                            return self._pivot_daily_table("stock_valuation", cand)
                return panel

            if reference in _HFQ_PRICE_REFS:
                raw_panel = super()._compute_panel(reference)
                adj = self._get_adj_factor_panel()
                if adj is not None:
                    return raw_panel * adj
                return raw_panel

            if reference == "fundamental.net_profit_yoy":
                panel = super()._compute_panel(reference)
                if panel.isna().all().all():
                    return self._load_full_panel("pit.net_profit").pct_change(252, fill_method=None)
                return panel.fillna(self._load_full_panel("pit.net_profit").pct_change(252, fill_method=None))

            if reference in ("pit.roe", "pit.operating_revenue_yoy"):
                # high-attack gates use percentage points (roe>2, rev_yoy>15); the
                # coarse-lake fallback derives decimals -> rescale when clearly decimal.
                panel = super()._compute_panel(reference)
                vals = panel.to_numpy(dtype=float)
                vals = vals[np.isfinite(vals)]
                if vals.size and float(np.quantile(np.abs(vals), 0.95)) <= 5.0:
                    return panel * 100.0
                return panel

            return super()._compute_panel(reference)

        def read_optional_table(self, table: str) -> pd.DataFrame | None:
            if not self._has_table(table):
                return None
            return self._read_table(table)

        def release_heavy_caches(self, keep_refs: Sequence[str] = ()) -> None:
            keep = set(keep_refs)
            for k in list(self._panel_cache.keys()):
                if k not in keep:
                    del self._panel_cache[k]
            for tbl in (
                "money_flow",
                "margin_trading",
                "financial_income",
                "financial_balance",
                "financial_cashflow",
                "shareholder",
                "repurchase",
                "adj_factor",
            ):
                self._table_cache.pop(tbl, None)
            gc.collect()

    return _CoarseLakePanelProvider


def _make_in_memory_provider(panels: Mapping[str, pd.DataFrame]) -> Any:
    """Create a lightweight PanelProvider over in-memory wide DataFrames for dry-run tests."""
    from factor_compute.execution import PanelProvider

    class _MemoryPanelProvider(PanelProvider):
        def load(
            self,
            reference: str,
            start: str | None,
            end: str | None,
            lookback: int,
        ) -> pd.DataFrame:
            if reference not in panels:
                raise KeyError(f"Dry-run synthetic panel missing reference {reference!r}")
            panel = panels[reference]
            if start is not None:
                start_ts = pd.Timestamp(start)
                if lookback > 0:
                    prior = panel.index[panel.index < start_ts]
                    if len(prior) > 0:
                        start_ts = prior[max(0, len(prior) - lookback)]
                panel = panel.loc[panel.index >= start_ts]
            if end is not None:
                panel = panel.loc[panel.index <= pd.Timestamp(end)]
            return panel

    return _MemoryPanelProvider()


def _generate_synthetic_dry_run_panels(
    *,
    n_dates: int = 560,
    n_stocks: int = 60,
    seed: int = 42,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Generate deterministic multi-year wide panels for dry-run verification.

    Embeds a decaying reversal-like signal in the final third so tests can confirm
    that the monitor detects effectiveness degradation.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n_dates)
    syms = [f"{i:06d}.SZ" for i in range(1, n_stocks + 1)]
    industries = ["银行", "医药", "电子", "消费", "机械", "化工"]
    ind_row = [industries[i % len(industries)] for i in range(n_stocks)]

    # Latent factor: positive IC early, decaying to zero/negative late.
    signal = rng.normal(0.0, 1.0, size=(n_dates, n_stocks))
    decay_weight = np.where(np.arange(n_dates) < int(n_dates * 0.65), 0.004, -0.001)[:, None]
    stock_vol = (0.012 + 0.018 * (np.arange(n_stocks) / max(n_stocks - 1, 1)))[None, :]
    noise = rng.normal(0.0, 1.0, size=(n_dates, n_stocks)) * stock_vol
    regime_drift = (0.0015 * np.sin(np.arange(n_dates) / 35.0))[:, None]
    rets = regime_drift + decay_weight * signal + noise

    # Build close paths from returns.
    close_mat = np.empty((n_dates, n_stocks), dtype=np.float64)
    close_mat[0] = 15.0 + rng.uniform(0.0, 20.0, size=n_stocks)
    for t in range(1, n_dates):
        close_mat[t] = np.maximum(1.0, close_mat[t - 1] * (1.0 + rets[t]))

    pre_close_mat = np.vstack([close_mat[0:1], close_mat[:-1]])
    open_mat = pre_close_mat * (1.0 + rng.normal(0.0, 0.004, size=(n_dates, n_stocks)))
    high_mat = np.maximum(open_mat, close_mat) * (1.0 + np.abs(rng.normal(0.008, 0.004, size=(n_dates, n_stocks))))
    low_mat = np.minimum(open_mat, close_mat) * (1.0 - np.abs(rng.normal(0.008, 0.004, size=(n_dates, n_stocks))))
    vol_mat = 500_000.0 + np.abs(rng.normal(0.0, 150_000.0, size=(n_dates, n_stocks)))
    amt_mat = vol_mat * close_mat
    turnover_mat = 0.5 + 2.5 * (stock_vol / stock_vol.max()) + np.abs(rng.normal(0.0, 0.5, size=(n_dates, n_stocks)))
    # Higher dividend yield tracks latent signal positively in early period (decays later).
    dv_mat = np.clip(2.0 + 1.2 * signal + rng.normal(0.0, 0.3, size=(n_dates, n_stocks)), 0.0, 8.0)
    mcap_mat = close_mat * (1e8 * (1.0 + 0.5 * (np.arange(n_stocks) % 10)))[None, :]
    pb_mat = np.clip(1.5 + rng.normal(0.0, 0.4, size=(n_dates, n_stocks)), 0.4, 8.0)
    ps_mat = np.clip(2.0 + rng.normal(0.0, 0.5, size=(n_dates, n_stocks)), 0.3, 12.0)

    def _df(mat: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(mat, index=dates, columns=syms, dtype=float)

    ind_df = pd.DataFrame([ind_row] * n_dates, index=dates, columns=syms)
    ni_mat = np.broadcast_to((1e8 + 5e7 * rng.uniform(0.5, 2.0, size=n_stocks))[None, :], (n_dates, n_stocks)).copy()
    ocf_mat = ni_mat * np.clip(1.0 + 0.25 * signal, 0.1, 3.0)
    assets_mat = ni_mat * 12.0

    panels: dict[str, pd.DataFrame] = {
        "daily.open": _df(open_mat),
        "daily.high": _df(high_mat),
        "daily.low": _df(low_mat),
        "daily.close": _df(close_mat),
        "daily.pre_close": _df(pre_close_mat),
        "daily.volume": _df(vol_mat),
        "daily.amount": _df(amt_mat),
        "daily.turnover_rate": _df(turnover_mat),
        "valuation.dv_ttm": _df(dv_mat),
        "valuation.market_cap": _df(mcap_mat),
        "valuation.circulating_market_cap": _df(mcap_mat * 0.8),
        "valuation.pb_ratio": _df(pb_mat),
        "valuation.ps_ratio": _df(ps_mat),
        "industry.sw_l1": ind_df,
        "fundamental.net_profit": _df(ni_mat),
        "fundamental.operating_cash_flow": _df(ocf_mat),
        "fundamental.total_assets": _df(assets_mat),
        "fundamental.operating_revenue": _df(ni_mat * 6.0),
        "fundamental.operating_cost": _df(ni_mat * 4.0),
        "fundamental.net_profit_yoy": _df(0.1 + 0.2 * signal),
        "pit.net_profit": _df(ni_mat),
        "pit.total_equity": _df(assets_mat * 0.5),
        "pit.total_assets": _df(assets_mat),
        "pit.operating_revenue": _df(ni_mat * 6.0),
        "pit.operating_revenue_yoy": _df(0.1 + 0.15 * signal),
        "pit.capex": _df(ni_mat * 0.2),
        "shareholder.num_shareholders_change_pct": _df(-0.05 * signal + rng.normal(0.0, 0.02, size=(n_dates, n_stocks))),
        "event.repurchase_amount": _df(np.maximum(0.0, signal) * 1e6),
        "margin.buy": _df(amt_mat * 0.08 * (1.0 + 0.1 * rng.normal(size=(n_dates, n_stocks)))),
        "money_flow.small_net_inflow": _df(amt_mat * rng.normal(0.0, 0.05, size=(n_dates, n_stocks))),
    }
    aux = {
        "close": panels["daily.close"],
        "volume": panels["daily.volume"],
        "amount": panels["daily.amount"],
        "market_cap": panels["valuation.market_cap"],
        "turnover_rate": panels["daily.turnover_rate"],
        "pb_ratio": panels["valuation.pb_ratio"],
    }
    return panels, aux


def _compute_window_metrics(
    ic_s: pd.Series,
    top_exc_s: pd.Series,
    *,
    horizon: int,
    prefix: str,
) -> dict[str, float]:
    ic_clean = ic_s.dropna()
    n = len(ic_clean)
    if n == 0:
        return {
            f"{prefix}_n": 0.0,
            f"{prefix}_ic": float("nan"),
            f"{prefix}_icir": float("nan"),
            f"{prefix}_pos_ratio": float("nan"),
            f"{prefix}_top_exc_ann": float("nan"),
        }
    ic_mean = float(ic_clean.mean())
    ic_std = float(ic_clean.std(ddof=1)) if n > 1 else float("nan")
    ann_scale = math.sqrt(252.0 / float(horizon))
    icir = (ic_mean / ic_std * ann_scale) if (math.isfinite(ic_std) and ic_std > 1e-12) else float("nan")
    pos_ratio = float((ic_clean > 0.0).mean())
    exc_clean = top_exc_s.reindex(ic_clean.index).dropna()
    top_exc_ann = float(exc_clean.mean() * (252.0 / float(horizon))) if len(exc_clean) > 0 else float("nan")
    return {
        f"{prefix}_n": float(n),
        f"{prefix}_ic": ic_mean,
        f"{prefix}_icir": icir,
        f"{prefix}_pos_ratio": pos_ratio,
        f"{prefix}_top_exc_ann": top_exc_ann,
    }


def _compute_crowding_percentile(
    factor_panel: pd.DataFrame,
    turnover_panel: pd.DataFrame | None,
    pb_panel: pd.DataFrame | None,
    *,
    window: int = 252,
    step: int = 5,
) -> float:
    """Compute strictly causal trailing crowding percentile for the latest date using alpha-governor."""
    try:
        from alpha_governor.governance.crowding import (
            CrowdingConfig,
            compute_cross_sectional_crowding_raw,
        )
    except ImportError:
        return float("nan")

    if factor_panel.empty or (turnover_panel is None and pb_panel is None):
        return float("nan")

    valid_dates = factor_panel.index[factor_panel.notna().sum(axis=1) >= 20]
    if len(valid_dates) == 0:
        return float("nan")
    tail_dates = valid_dates[-max(window, 20) :]
    sampled = list(tail_dates[:: max(1, step)])
    if tail_dates[-1] not in sampled:
        sampled.append(tail_dates[-1])
    if len(sampled) < 5:
        return float("nan")

    cfg = CrowdingConfig(top_pct=0.20, history_window=window, min_history=5, cluster_hhi_weight=0.0)
    raw_scores: list[float] = []
    for dt in sampled:
        f_row = factor_panel.loc[dt].dropna()
        if len(f_row) < 20:
            continue
        frame = pd.DataFrame({"__f__": f_row.astype(float)})
        to_s = (
            turnover_panel.loc[dt].reindex(f_row.index)
            if turnover_panel is not None and dt in turnover_panel.index
            else None
        )
        pb_s = (
            pb_panel.loc[dt].reindex(f_row.index)
            if pb_panel is not None and dt in pb_panel.index
            else None
        )
        score_s = compute_cross_sectional_crowding_raw(
            frame,
            turnover_series=to_s,
            valuation_series=pb_s,
            cluster_map=None,
            cfg=cfg,
        )
        val = _safe_float(score_s.get("__f__", float("nan")))
        if math.isfinite(val):
            raw_scores.append(val)

    if len(raw_scores) < 5:
        return float("nan")
    latest = raw_scores[-1]
    pct = float(np.mean(np.asarray(raw_scores, dtype=np.float64) <= latest))
    return pct


def _classify_health_status(
    *,
    role: str,
    target_regimes: tuple[str, ...],
    latest_regime: str,
    regime_ics: Mapping[str, float],
    lifecycle_state: str,
    ic_base: float,
    ic_1y: float,
    ic_6m: float,
    delta_ic_1y: float,
    welch_p_1y: float,
) -> str:
    """Classify actionable factor health status."""
    if role == "conditional" and target_regimes and latest_regime not in target_regimes:
        target_vals = [_safe_float(regime_ics.get(r, float("nan"))) for r in target_regimes]
        target_vals = [v for v in target_vals if math.isfinite(v)]
        if target_vals and float(np.mean(target_vals)) > 0.01:
            return "OUT_OF_REGIME"

    if lifecycle_state in ("RETIRED", "DORMANT") or (
        math.isfinite(ic_1y) and math.isfinite(ic_6m) and ic_1y <= 0.0 and ic_6m <= 0.0
    ):
        return "BROKEN"

    sig_drop = (
        math.isfinite(welch_p_1y)
        and welch_p_1y < 0.05
        and math.isfinite(delta_ic_1y)
        and delta_ic_1y < -0.015
    )
    sharp_recent_drop = (
        math.isfinite(ic_base)
        and ic_base > 0.0
        and math.isfinite(ic_6m)
        and ic_6m < 0.5 * ic_base
        and ic_6m < 0.015
    )
    if lifecycle_state == "WATCHLIST" or sig_drop or sharp_recent_drop:
        return "DEGRADING"

    return "HEALTHY"


def _resolve_data_root(data_root: str | Path | None) -> Path:
    candidates: list[str | Path] = []
    if data_root is not None and str(data_root).strip():
        candidates.append(data_root)
    for key in ("QDATA_MARKET_DATA_DIR", "QDATA_ROOT", "QUANT_DATA_PLATFORM_ROOT"):
        val = os.environ.get(key, "").strip()
        if val:
            candidates.append(val)
    for cand in candidates:
        p = Path(cand).expanduser()
        if p.exists():
            return p
    raise RuntimeError(
        "No valid data lake directory found. Pass --data-root or set "
        "QDATA_MARKET_DATA_DIR / QDATA_ROOT (or pass --dry-run)."
    )


def _wide_to_regime_long(
    close: pd.DataFrame,
    amount: pd.DataFrame | None,
    market_cap: pd.DataFrame | None,
) -> pd.DataFrame:
    """Convert wide market panels to the minimal long frame required by compute_causal_regime_series."""
    close_s = close.stack(future_stack=True).rename("close")
    parts = [close_s]
    if amount is not None:
        parts.append(amount.reindex(index=close.index, columns=close.columns).stack(future_stack=True).rename("amount"))
    if market_cap is not None:
        parts.append(
            market_cap.reindex(index=close.index, columns=close.columns)
            .stack(future_stack=True)
            .rename("market_cap")
        )
    df = pd.concat(parts, axis=1).reset_index()
    df.columns = ["trade_date", "stock_code", *df.columns[2:]]
    df = df.dropna(subset=["close"])
    return df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)


def _compute_expression_panel(
    provider: Any,
    expression: str,
    start: str | None,
    end: str | None,
) -> pd.DataFrame:
    """Evaluate a mined qsearch expression on the provider's (HFQ) OHLCV panels."""
    from qsearch.engine.fe_admission_bridge import evaluate_qsearch_expression_wide
    from qsearch.routine.lake_market import expression_fields, load_market_panels, panels_to_long

    panels = load_market_panels(provider, start, end, expression_fields(expression))
    long_df = panels_to_long(panels)
    del panels
    wide = evaluate_qsearch_expression_wide(expression, long_df)
    del long_df
    return wide


class FactorMonitor:
    """Orchestrator evaluating representative ``factor-compute`` factors over time."""

    def __init__(self, cfg: FactorMonitorConfig) -> None:
        self.cfg = cfg

    def _build_provider_and_aux(
        self,
    ) -> tuple[Any, dict[str, pd.DataFrame | None], bool, str]:
        if self.cfg.dry_run:
            panels, aux_mem = _generate_synthetic_dry_run_panels(seed=self.cfg.seed)
            return _make_in_memory_provider(panels), aux_mem, True, "synthetic_dry_run"

        root = _resolve_data_root(self.cfg.data_root)
        # Canonical qdata snapshot store has a snapshots/ directory.
        if (root / "snapshots").is_dir():
            from factor_compute.qdata_provider import QDataPanelProvider

            provider = QDataPanelProvider.from_root(root, snapshot="latest", strict=False)
            source_desc = f"qdata:{root}"
        else:
            start_year = int(self.cfg.start_date[:4]) if self.cfg.start_date else 2019
            min_shard_year = max(2015, start_year - 1)
            provider_cls = _create_coarse_lake_provider_class()
            provider = provider_cls(root, min_shard_year=min_shard_year)
            source_desc = f"coarse_parquet:{root}"

        eval_start = self.cfg.start_date or None
        eval_end = self.cfg.end_date or None
        close = provider.load("daily.close", eval_start, eval_end, 1)
        volume = provider.load("daily.volume", eval_start, eval_end, 0)
        amount = provider.load("daily.amount", eval_start, eval_end, 0)
        turnover_rate: pd.DataFrame | None = None
        market_cap: pd.DataFrame | None = None
        pb_ratio: pd.DataFrame | None = None
        name_history: pd.DataFrame | None = None
        for attr, ref in (
            ("turnover_rate", "daily.turnover_rate"),
            ("market_cap", "valuation.market_cap"),
            ("pb_ratio", "valuation.pb_ratio"),
        ):
            try:
                loaded = provider.load(ref, eval_start, eval_end, 0)
            except Exception as exc:
                logger.warning("[FactorMonitor] Optional panel %s unavailable: %s", ref, exc)
                loaded = None
            if attr == "turnover_rate":
                turnover_rate = loaded
            elif attr == "market_cap":
                market_cap = loaded
            elif attr == "pb_ratio":
                pb_ratio = loaded
        if hasattr(provider, "read_optional_table"):
            name_history = provider.read_optional_table("name_history")

        aux: dict[str, pd.DataFrame | None] = {
            "close": close,
            "volume": volume,
            "amount": amount,
            "market_cap": market_cap,
            "turnover_rate": turnover_rate,
            "pb_ratio": pb_ratio,
            "name_history": name_history,
        }
        return provider, aux, False, source_desc

    def run(self) -> FactorMonitorResult:
        provider, aux, used_synthetic, source_desc = self._build_provider_and_aux()

        from factor_compute import get_factors
        from factor_evaluation import compare_slices, evaluate
        from factor_evaluation.admission import (
            _compute_forward_returns_panel,
            _evaluate_factor_lifecycle,
        )

        now = datetime.now(timezone.utc)
        run_id = f"fc_monitor_{now.strftime('%Y%m%d_%H%M%S')}"
        run_dir = Path(self.cfg.output_dir) / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        close = aux["close"]
        assert close is not None
        if self.cfg.start_date and not used_synthetic:
            close = close.loc[close.index >= pd.Timestamp(self.cfg.start_date)]
        if self.cfg.end_date:
            close = close.loc[close.index <= pd.Timestamp(self.cfg.end_date)]
        dates = pd.DatetimeIndex(close.index).sort_values()
        syms = close.columns
        close = close.reindex(index=dates, columns=syms)
        latest_market_date = dates[-1].strftime("%Y-%m-%d")
        eval_start = dates[0].strftime("%Y-%m-%d")
        eval_end = latest_market_date

        logger.info(
            "[FactorMonitor] Loaded universe: %d symbols x %d dates (%s -> %s) from %s",
            len(syms),
            len(dates),
            eval_start,
            eval_end,
            source_desc,
        )

        # Strict causal eligibility mask.
        eligible = build_eligibility_panel(
            close,
            volume=aux.get("volume"),
            name_history=aux.get("name_history"),
            min_listing_days=1 if used_synthetic else self.cfg.min_listing_days,
            exclude_st=self.cfg.exclude_st and not used_synthetic,
        )

        # Causal 4-axis A-share market regime series.
        long_regime_df = _wide_to_regime_long(close, aux.get("amount"), aux.get("market_cap"))
        regime_df = compute_causal_regime_series(long_regime_df)
        del long_regime_df
        regime_series = regime_df["regime_label"].reindex(dates).fillna("UNAVAILABLE")
        latest_regime = str(regime_series.iloc[-1])
        recent_60d_regimes = regime_series.iloc[-60:].value_counts().to_dict()
        recent_20d_regimes = regime_series.iloc[-20:].value_counts().to_dict()
        full_regime_counts = regime_series.value_counts().to_dict()

        # Forward returns cache by horizon.
        fwd_cache: dict[int, pd.DataFrame] = {}

        def _get_fwd(h: int) -> pd.DataFrame:
            if h not in fwd_cache:
                fwd_cache[h] = _compute_forward_returns_panel(
                    close, entry_shift=self.cfg.entry_shift, horizon=h
                )
            return fwd_cache[h]

        turnover_panel = aux.get("turnover_rate")
        if turnover_panel is not None:
            turnover_panel = turnover_panel.reindex(index=dates, columns=syms)
        pb_panel = aux.get("pb_ratio")
        if pb_panel is not None:
            pb_panel = pb_panel.reindex(index=dates, columns=syms)

        # Release raw auxiliary tables not needed during per-factor loop.
        for k in ("volume", "amount", "market_cap", "name_history"):
            aux[k] = None
        gc.collect()

        rows: list[dict[str, Any]] = []
        daily_ic_map: dict[str, pd.Series] = {}
        all_years: set[int] = set()
        latest_settled_date = ""

        for idx, spec in enumerate(self.cfg.factors, start=1):
            h = spec.horizon or self.cfg.horizon
            nw_lags = max(h - 1, 0)
            if spec.name in self.cfg.reuse_rows:
                logger.info("[FactorMonitor] (%d/%d) Reusing unchanged %s", idx, len(self.cfg.factors), spec.name)
                reused = dict(self.cfg.reuse_rows[spec.name])
                rows.append(reused)
                for k in reused:
                    if isinstance(k, str) and k.startswith("ic_") and k[3:].isdigit():
                        if reused[k] is not None and reused[k] == reused[k]:
                            all_years.add(int(k[3:]))
                if reused.get("settled_end") and str(reused["settled_end"]) > latest_settled_date:
                    latest_settled_date = str(reused["settled_end"])
                continue
            logger.info("[FactorMonitor] (%d/%d) Evaluating %s (h=%d)...", idx, len(self.cfg.factors), spec.name, h)
            try:
                if spec.expression:
                    f_panel = _compute_expression_panel(
                        provider, spec.expression, eval_start, eval_end
                    ).reindex(index=dates, columns=syms).astype(np.float64)
                else:
                    wide = get_factors(
                        [spec.name],
                        loader=provider.load,
                        start=eval_start,
                        end=eval_end,
                        output="wide",
                    )
                    if spec.name not in wide.columns.get_level_values(0):
                        raise KeyError(f"factor_compute returned no column for {spec.name!r}")
                    f_panel = wide[spec.name].reindex(index=dates, columns=syms).astype(np.float64)
                    del wide
                if spec.direction == -1:
                    f_panel = -f_panel

                # Clean infs so factor_evaluation validation stays happy.
                f_panel = f_panel.replace([np.inf, -np.inf], np.nan)
                # Guard constant rows/empty panel early.
                if int(f_panel.notna().sum().sum()) < self.cfg.min_observations * self.cfg.min_dates:
                    raise ValueError(f"Insufficient non-NaN factor observations for {spec.name!r}")

                fwd_ret = _get_fwd(h)
                res = evaluate(
                    f_panel,
                    forward_returns=fwd_ret,
                    eligible=eligible,
                    entry_shift=self.cfg.entry_shift,
                    horizon=h,
                    method="rank",
                    min_observations=self.cfg.min_observations,
                    min_dates=self.cfg.min_dates,
                    groups=self.cfg.groups,
                    nw_lags=nw_lags,
                )

                ic_series = res.daily["ic"].astype(float)
                daily_ic_map[spec.name] = ic_series
                valid_ic = ic_series.dropna()
                if valid_ic.empty:
                    raise ValueError(f"No valid daily IC observations for {spec.name!r}")

                settled_end = valid_ic.index[-1].strftime("%Y-%m-%d")
                if not latest_settled_date or settled_end > latest_settled_date:
                    latest_settled_date = settled_end

                # Top-quintile daily active excess vs equal-weight group average.
                grp_piv = res.by_group["mean_return"].unstack("group")
                if self.cfg.groups in grp_piv.columns:
                    top_exc = (grp_piv[self.cfg.groups] - grp_piv.mean(axis=1)).astype(float)
                else:
                    top_exc = pd.Series(np.nan, index=ic_series.index, dtype=float)

                # Multi-window splits anchored to settled IC dates.
                n_valid = len(valid_ic)
                n_1y = min(252, n_valid)
                n_6m = min(126, n_valid)
                n_3m = min(63, n_valid)
                n_1m = min(21, n_valid)
                # Use baseline strictly prior to trailing 252D when available, else first half.
                if n_valid >= 320:
                    idx_base = valid_ic.index[:-252]
                    idx_1y = valid_ic.index[-252:]
                else:
                    split_pt = max(self.cfg.min_dates, n_valid // 2)
                    idx_base = valid_ic.index[:split_pt]
                    idx_1y = valid_ic.index[split_pt:]

                m_full = _compute_window_metrics(valid_ic, top_exc, horizon=h, prefix="full")
                m_base = _compute_window_metrics(valid_ic.loc[idx_base], top_exc, horizon=h, prefix="base")
                m_1y = _compute_window_metrics(valid_ic.loc[idx_1y], top_exc, horizon=h, prefix="1y")
                m_6m = _compute_window_metrics(valid_ic.iloc[-n_6m:], top_exc, horizon=h, prefix="6m")
                m_3m = _compute_window_metrics(valid_ic.iloc[-n_3m:], top_exc, horizon=h, prefix="3m")
                m_1m = _compute_window_metrics(valid_ic.iloc[-n_1m:], top_exc, horizon=h, prefix="1m")

                # Welch ΔIC statistical significance test: recent_1y vs baseline.
                delta_ic_1y = float("nan")
                welch_t_1y = float("nan")
                welch_p_1y = float("nan")
                if len(idx_base) >= self.cfg.min_dates and len(idx_1y) >= self.cfg.min_dates:
                    from factor_evaluation.results import EvaluationResult

                    res_base = EvaluationResult(
                        parameters=res.parameters,
                        daily=res.daily.loc[idx_base],
                        by_group=res.by_group.loc[res.by_group.index.get_level_values(0).isin(idx_base)],
                        summary=res.summary,
                    )
                    res_1y = EvaluationResult(
                        parameters=res.parameters,
                        daily=res.daily.loc[idx_1y],
                        by_group=res.by_group.loc[res.by_group.index.get_level_values(0).isin(idx_1y)],
                        summary=res.summary,
                    )
                    cmp_1y = compare_slices(
                        res_1y,
                        res_base,
                        slice_a="recent_1y",
                        slice_b="baseline",
                        mode="welch",
                        nw_lags=nw_lags,
                        min_dates=self.cfg.min_dates,
                    )
                    delta_ic_1y = cmp_1y.mean_diff
                    welch_t_1y = cmp_1y.t_stat
                    welch_p_1y = cmp_1y.p_value

                # Yearly RankIC trajectory.
                yearly_ics: dict[str, float] = {}
                for yr, grp in valid_ic.groupby(valid_ic.index.year):
                    if len(grp) >= self.cfg.min_dates:
                        all_years.add(int(yr))
                        yearly_ics[f"ic_{yr}"] = float(grp.mean())

                # Regime-conditional RankIC across canonical 4-state taxonomy.
                regime_ics: dict[str, float] = {}
                aligned_reg = regime_series.reindex(valid_ic.index)
                for reg_lbl in REGIME_LABELS:
                    sub = valid_ic.loc[aligned_reg == reg_lbl]
                    regime_ics[reg_lbl] = float(sub.mean()) if len(sub) >= 10 else float("nan")

                # Causal lifecycle status (note settle_lag protects against unsettled tail leak).
                lifecycle = _evaluate_factor_lifecycle(
                    ic_series,
                    horizon=h,
                    settle_lag=self.cfg.entry_shift + h,
                )

                # Latest causal crowding percentile.
                crowding_pct = _compute_crowding_percentile(
                    f_panel,
                    turnover_panel,
                    pb_panel,
                    window=self.cfg.crowding_window,
                    step=self.cfg.crowding_step,
                )

                # Coverage on latest valid factor date (intersected with eligible universe so cov <= 1.0).
                if len(f_panel) > 0 and len(eligible) > 0:
                    latest_elig_mask = eligible.iloc[-1].reindex(f_panel.columns, fill_value=False).astype(bool)
                    latest_valid_cnt = int((f_panel.iloc[-1].notna() & latest_elig_mask).sum())
                    latest_elig_cnt = int(latest_elig_mask.sum())
                else:
                    latest_valid_cnt = 0
                    latest_elig_cnt = 0
                latest_cov = (latest_valid_cnt / latest_elig_cnt) if latest_elig_cnt > 0 else float("nan")

                health_status = _classify_health_status(
                    role=spec.role,
                    target_regimes=spec.target_regimes,
                    latest_regime=latest_regime,
                    regime_ics=regime_ics,
                    lifecycle_state=lifecycle.current_state,
                    ic_base=m_base["base_ic"],
                    ic_1y=m_1y["1y_ic"],
                    ic_6m=m_6m["6m_ic"],
                    delta_ic_1y=delta_ic_1y,
                    welch_p_1y=welch_p_1y,
                )

                # Free wide factor panel immediately.
                del f_panel
                gc.collect()

                row: dict[str, Any] = {
                    "name": spec.name,
                    "label": spec.label or spec.name,
                    "family": spec.family,
                    "role": spec.role,
                    "target_regimes": ",".join(spec.target_regimes),
                    "horizon": h,
                    "direction": spec.direction,
                    "status": "OK",
                    "health_status": health_status,
                    "lifecycle_state": lifecycle.current_state,
                    "consecutive_weak_months": lifecycle.consecutive_weak_months,
                    "settled_end": settled_end,
                    "latest_cov": latest_cov,
                    "crowding_pct": crowding_pct,
                    "n_valid_ic": n_valid,
                    "n_1y_window": n_1y,
                    "n_6m_window": n_6m,
                    "n_3m_window": n_3m,
                    "n_1m_window": n_1m,
                    "full_ic": m_full["full_ic"],
                    "full_icir": m_full["full_icir"],
                    "full_pos_ratio": m_full["full_pos_ratio"],
                    "full_top_exc_ann": m_full["full_top_exc_ann"],
                    "base_ic": m_base["base_ic"],
                    "base_icir": m_base["base_icir"],
                    "1y_ic": m_1y["1y_ic"],
                    "1y_icir": m_1y["1y_icir"],
                    "1y_top_exc_ann": m_1y["1y_top_exc_ann"],
                    "6m_ic": m_6m["6m_ic"],
                    "6m_icir": m_6m["6m_icir"],
                    "6m_top_exc_ann": m_6m["6m_top_exc_ann"],
                    "3m_ic": m_3m["3m_ic"],
                    "1m_ic": m_1m["1m_ic"],
                    "delta_ic_1y_vs_base": delta_ic_1y,
                    "welch_t_1y": welch_t_1y,
                    "welch_p_1y": welch_p_1y,
                    "full_nw_t": float(res.summary.nw_t),
                    "full_nw_p": float(res.summary.nw_p),
                    "error": "",
                    **{f"reg_{k}": v for k, v in regime_ics.items()},
                    **yearly_ics,
                }
                rows.append(row)
            except Exception as exc:
                logger.warning("[FactorMonitor] Factor %s failed: %s", spec.name, exc)
                rows.append(
                    {
                        "name": spec.name,
                        "label": spec.label or spec.name,
                        "family": spec.family,
                        "role": spec.role,
                        "target_regimes": ",".join(spec.target_regimes),
                        "horizon": h,
                        "direction": spec.direction,
                        "status": "ERROR",
                        "health_status": "ERROR",
                        "lifecycle_state": "ERROR",
                        "error": str(exc)[:300],
                    }
                )

            if hasattr(provider, "release_heavy_caches"):
                provider.release_heavy_caches(
                    keep_refs=(
                        "daily.close",
                        "daily.open",
                        "daily.high",
                        "daily.low",
                        "daily.pre_close",
                        "daily.volume",
                        "daily.amount",
                        "daily.turnover_rate",
                        "valuation.market_cap",
                        "valuation.pb_ratio",
                        "industry.sw_l1",
                    )
                )

        table = pd.DataFrame(rows)
        table_path = run_dir / "factor_monitor_table.csv"
        table.to_csv(table_path, index=False)

        daily_ic_df = pd.DataFrame(daily_ic_map) if daily_ic_map else pd.DataFrame(index=dates)
        daily_ic_path = run_dir / "factor_daily_ic.parquet"
        daily_ic_df.to_parquet(daily_ic_path)

        status_counts = (
            table["health_status"].value_counts().to_dict() if not table.empty else {}
        )
        ok_count = int((table["status"] == "OK").sum()) if not table.empty else 0
        err_count = int((table["status"] == "ERROR").sum()) if not table.empty else 0

        summary: dict[str, Any] = {
            "run_id": run_id,
            "generated_at": now.isoformat(),
            "source": source_desc,
            "dry_run": bool(self.cfg.dry_run),
            "used_synthetic_data": used_synthetic,
            "n_symbols": int(len(syms)),
            "n_dates": int(len(dates)),
            "eval_start": eval_start,
            "latest_market_date": latest_market_date,
            "latest_settled_ic_date": latest_settled_date,
            "horizon": int(self.cfg.horizon),
            "entry_shift": int(self.cfg.entry_shift),
            "latest_regime": latest_regime,
            "recent_20d_regimes": {str(k): int(v) for k, v in recent_20d_regimes.items()},
            "recent_60d_regimes": {str(k): int(v) for k, v in recent_60d_regimes.items()},
            "full_regime_counts": {str(k): int(v) for k, v in full_regime_counts.items()},
            "total_factors": len(self.cfg.factors),
            "ok_factors": ok_count,
            "error_factors": err_count,
            "health_status_counts": {str(k): int(v) for k, v in status_counts.items()},
            "years_covered": sorted(all_years),
            "factors": [
                {k: _json_safe(v) for k, v in rec.items()}
                for rec in table.to_dict(orient="records")
            ],
        }
        summary_path = run_dir / "factor_monitor_summary.json"
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        report_md = self._render_markdown_report(summary, table, sorted(all_years))
        report_path = run_dir / "factor_monitor_report.md"
        report_path.write_text(report_md, encoding="utf-8")

        return FactorMonitorResult(
            run_id=run_id,
            run_dir=run_dir,
            report_path=report_path,
            summary_path=summary_path,
            table_path=table_path,
            daily_ic_path=daily_ic_path,
            summary=summary,
            table=table,
        )

    @staticmethod
    def _render_markdown_report(
        summary: dict[str, Any],
        table: pd.DataFrame,
        years: list[int],
    ) -> str:
        lines: list[str] = [
            f"# FC 代表性因子有效性变化监控报告 — `{summary['run_id']}`",
            "",
            f"- **生成时间 (UTC)**: `{summary['generated_at']}`",
            f"- **数据源**: `{summary['source']}` (`dry_run={summary['dry_run']}` | `synthetic={summary['used_synthetic_data']}`)",
            f"- **评估口径**: `horizon={summary['horizon']}D`, `entry_shift={summary['entry_shift']}`, 严格后复权 HFQ + 排除停牌/ST/次新",
            f"- **样本区间**: `{summary['eval_start']}` ~ `{summary['latest_market_date']}`（最新已结算 IC 日期: `{summary['latest_settled_ic_date'] or '-'}`）",
            f"- **股票池规模**: `{summary['n_symbols']}` 只 × `{summary['n_dates']}` 个交易日",
            f"- **当前市场状态**: **`{summary['latest_regime']}`** | 近 20D 分布: `{summary['recent_20d_regimes']}` | 近 60D 分布: `{summary['recent_60d_regimes']}`",
            f"- **因子状态汇总**: 总计 `{summary['total_factors']}` | 成功 `{summary['ok_factors']}` | 失败 `{summary['error_factors']}` | 分布 `{summary['health_status_counts']}`",
            "",
            "## 一、核心有效性变化总表",
            "",
            "| 家族 | 因子 | 中文说明 | 全历史IC | 基线IC | 近1年IC | 近6月IC | 近3月IC | 近1月IC | ΔIC(1Y-基线) | Welch p | 近1Y TopQ超额(年化) | 生命周期 | 拥挤分位 | 健康状态 |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|",
        ]

        status_order = {"BROKEN": 0, "DEGRADING": 1, "OUT_OF_REGIME": 2, "HEALTHY": 3, "ERROR": 4}
        if not table.empty:
            ordered = table.copy()
            ordered["_ord"] = ordered["health_status"].map(status_order).fillna(9)
            ordered = ordered.sort_values(["_ord", "family", "name"])
            for _, r in ordered.iterrows():
                if r.get("status") != "OK":
                    lines.append(
                        f"| {r.get('family', '')} | `{r['name']}` | {r.get('label', '')} | "
                        f"- | - | - | - | - | - | - | - | - | ERROR | - | `ERROR` |"
                    )
                    continue
                crowd = _safe_float(r.get("crowding_pct"))
                crowd_str = f"{crowd * 100:.0f}%" if math.isfinite(crowd) else "-"
                lines.append(
                    f"| {r.get('family', '')} | `{r['name']}` | {r.get('label', '')} | "
                    f"{_fmt_ic(r.get('full_ic'))} | {_fmt_ic(r.get('base_ic'))} | "
                    f"{_fmt_ic(r.get('1y_ic'))} | {_fmt_ic(r.get('6m_ic'))} | "
                    f"{_fmt_ic(r.get('3m_ic'))} | {_fmt_ic(r.get('1m_ic'))} | "
                    f"{_fmt_ic(r.get('delta_ic_1y_vs_base'))} | {_fmt_p(r.get('welch_p_1y'))} | "
                    f"{_fmt_pct(r.get('1y_top_exc_ann'))} | `{r.get('lifecycle_state', '-')}` | "
                    f"{crowd_str} | **`{r.get('health_status', '-')}`** |"
                )

        if years and not table.empty:
            ok_df = table.loc[table["status"] == "OK"].copy()
            if not ok_df.empty:
                lines.extend(["", "## 二、分年度 RankIC 轨迹", ""])
                yr_headers = " | ".join(str(y) for y in years)
                yr_seps = " | ".join("---:" for _ in years)
                lines.append(f"| 家族 | 因子 | {yr_headers} |")
                lines.append(f"|---|---|{yr_seps}|")
                for _, r in ok_df.sort_values(["family", "name"]).iterrows():
                    vals = " | ".join(_fmt_ic(r.get(f"ic_{y}")) for y in years)
                    lines.append(f"| {r.get('family', '')} | `{r['name']}` | {vals} |")

                lines.extend(["", "## 三、4 轴市场状态条件 RankIC", ""])
                reg_headers = " | ".join(REGIME_LABELS)
                reg_seps = " | ".join("---:" for _ in REGIME_LABELS)
                lines.append(f"| 因子 | 角色 | 目标状态 | {reg_headers} |")
                lines.append(f"|---|---|---|{reg_seps}|")
                for _, r in ok_df.sort_values(["role", "family", "name"]).iterrows():
                    vals = " | ".join(_fmt_ic(r.get(f"reg_{lbl}")) for lbl in REGIME_LABELS)
                    lines.append(
                        f"| `{r['name']}` | `{r.get('role', '')}` | `{r.get('target_regimes') or 'ALL'}` | {vals} |"
                    )

        # Alerts section
        if not table.empty:
            alerts: list[str] = []
            for _, r in table.iterrows():
                hs = str(r.get("health_status", ""))
                name = r["name"]
                if hs == "BROKEN":
                    alerts.append(
                        f"- **[失效] `{name}`** ({r.get('label', '')}): "
                        f"近1Y IC={_fmt_ic(r.get('1y_ic'))}, 近6M IC={_fmt_ic(r.get('6m_ic'))}, "
                        f"生命周期=`{r.get('lifecycle_state')}`"
                    )
                elif hs == "DEGRADING":
                    alerts.append(
                        f"- **[衰减预警] `{name}`** ({r.get('label', '')}): "
                        f"基线IC={_fmt_ic(r.get('base_ic'))} → 近1Y IC={_fmt_ic(r.get('1y_ic'))} "
                        f"(Δ={_fmt_ic(r.get('delta_ic_1y_vs_base'))}, p={_fmt_p(r.get('welch_p_1y'))}), "
                        f"近6M IC={_fmt_ic(r.get('6m_ic'))}"
                    )
                elif hs == "OUT_OF_REGIME":
                    alerts.append(
                        f"- **[状态错配] `{name}`** ({r.get('label', '')}): "
                        f"当前状态=`{summary['latest_regime']}` 不在目标状态 `{r.get('target_regimes')}` 内"
                    )
                elif hs == "ERROR":
                    alerts.append(f"- **[计算错误] `{name}`**: `{r.get('error', '')}`")
                crowd = _safe_float(r.get("crowding_pct"))
                if r.get("status") == "OK" and math.isfinite(crowd) and crowd >= 0.85:
                    alerts.append(
                        f"- **[高拥挤] `{name}`** ({r.get('label', '')}): 拥挤度分位=`{crowd * 100:.0f}%` (≥85%)"
                    )
            lines.extend(["", "## 四、重点预警", ""])
            if alerts:
                lines.extend(alerts)
            else:
                lines.append("- 无触发失效/衰减/高拥挤预警的因子。")

        lines.extend(
            [
                "",
                "---",
                "> 注：因 `entry_shift + horizon` 结算滞后，最新约 21 个交易日无已实现前瞻收益；",
                "> 市场状态（Regime）与因子拥挤度均更新至最新行情日期；生命周期状态机使用因果结算滞后（`settle_lag = entry_shift + horizon`）。",
            ]
        )
        return "\n".join(lines) + "\n"


__all__ = [
    "FactorMonitor",
    "FactorMonitorConfig",
    "FactorMonitorResult",
    "RepresentativeFactorSpec",
    "build_eligibility_panel",
]
