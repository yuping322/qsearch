"""Pre-``qdata`` alternative-data staging overlay & dynamic field catalog.

Allows researchers to explore and mine candidate alternative datasets stored as
local Parquet files *before* committing schemas into ``quant-data-platform``
(``qdata``).

Design invariants
-----------------
1. **Zero mutation of global SSOT**: candidate staging columns live strictly in
   a per-run :class:`DynamicFieldCatalog` passed explicitly to
   ``parse_expression(..., extra_fields=...)`` / ``GASearch(extra_fields=...)``
   / LLM prompts. Global ``qsearch.core.field_registry`` is never modified.
2. **Fail-closed PIT hygiene**: every staging dataset is aligned via
   :func:`qsearch.engine.alt_data_screener.align_alt_data_pit` (forward
   non-trading-day snap + ``release_timing`` lag + ``available_ts`` audit).
   Any retroactive ``available_ts`` violation blocks the dataset from entering
   mining when ``strict=True`` (the default).
3. **Clear graduation gate**: :meth:`StagingDataProvider.screen_before_mining`
   runs :func:`screen_alt_datasets` and emits a structured
   ``qdata_promotion_proposal`` listing datasets/factors with verdict
   ``PROMOTE_TO_FE_AND_QDATA``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from qsearch.engine.alt_data_screener import (
    AltDataSourceSpec,
    AltFactorScreenResult,
    AltScreenConfig,
    align_alt_data_pit,
    normalize_symbol,
    screen_alt_datasets,
)

_CORE_PROTECTED_COLS: frozenset[str] = frozenset(
    {"trade_date", "stock_code", "open", "high", "low", "close", "volume", "amount", "returns", "vwap", "adv20"}
)


@dataclass(frozen=True)
class DynamicFieldCatalog:
    """Per-run union of base ``field_registry`` fields and active staging alt fields."""

    base_fields: frozenset[str]
    staging_fields: frozenset[str] = frozenset()
    field_descriptions: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_base_and_staging(
        cls,
        staging_fields: Sequence[str] | frozenset[str] = (),
        descriptions: dict[str, str] | None = None,
    ) -> DynamicFieldCatalog:
        from qsearch.core.field_registry import LLM_AGENT_ALLOW_FIELDS, PRICE_FIELDS

        base = frozenset(sorted(PRICE_FIELDS | LLM_AGENT_ALLOW_FIELDS))
        stg = frozenset(str(f).strip().lower() for f in staging_fields if str(f).strip())
        return cls(
            base_fields=base,
            staging_fields=stg,
            field_descriptions=dict(descriptions or {}),
        )

    @property
    def all_fields(self) -> frozenset[str]:
        return self.base_fields | self.staging_fields

    def ordered_fields(self, max_fields: int = 120) -> list[str]:
        core = sorted(self.base_fields & _CORE_PROTECTED_COLS)
        stg = sorted(self.staging_fields)
        rest = sorted(self.base_fields - set(core) - set(stg))
        combined = list(dict.fromkeys(core + stg + rest))
        return combined[:max_fields]

    def to_prompt_text(self, max_fields: int = 120) -> str:
        return ", ".join(self.ordered_fields(max_fields=max_fields))


@dataclass(frozen=True)
class DatasetOverlayStatus:
    """PIT alignment audit outcome for a single pre-qdata staging dataset."""

    dataset_name: str
    accepted: bool
    added_columns: tuple[str, ...]
    future_available_ts_violations: int
    non_trading_day_rows_snapped_forward: int
    duplicate_key_rows_aggregated: int
    applied_shift_days: int
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StagingOverlayReport:
    """Summary of all staging alt-data overlays attached to a market panel."""

    statuses: tuple[DatasetOverlayStatus, ...]
    added_columns: tuple[str, ...]
    rejected_datasets: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "statuses": [s.to_dict() for s in self.statuses],
            "added_columns": list(self.added_columns),
            "rejected_datasets": list(self.rejected_datasets),
        }


def _long_to_basic_market_panels(long_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    df = long_df.copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.tz_localize(None).dt.normalize()
    df["symbol"] = normalize_symbol(df["stock_code"])
    df = df.drop_duplicates(subset=["trade_date", "symbol"], keep="last")
    panels: dict[str, pd.DataFrame] = {}
    for col in ("open", "high", "low", "close", "volume", "amount"):
        if col in df.columns:
            panels[col] = df.pivot(index="trade_date", columns="symbol", values=col).sort_index().astype(np.float64)
    if "adj_factor" in df.columns:
        adj = df.pivot(index="trade_date", columns="symbol", values="adj_factor").sort_index().astype(np.float64)
        if "close" in panels:
            panels["hfq_close"] = panels["close"] * adj
        if "open" in panels:
            panels["hfq_open"] = panels["open"] * adj
    else:
        if "close" in panels:
            panels["hfq_close"] = panels["close"]
        if "open" in panels:
            panels["hfq_open"] = panels["open"]
    if "hfq_close" in panels:
        panels["daily_ret"] = panels["hfq_close"].pct_change(fill_method=None)
        tradable = panels["hfq_close"].notna() & np.isfinite(panels["hfq_close"])
        if "volume" in panels:
            tradable = tradable & (panels["volume"].fillna(0.0) > 0.0)
        panels["tradable"] = tradable
    return panels


class StagingDataProvider:
    """Overlay local pre-``qdata`` Parquet alt datasets onto a base market provider."""

    def __init__(
        self,
        base_provider: Any | None = None,
        overlay_sources: Sequence[AltDataSourceSpec] = (),
        *,
        strict: bool = True,
        prefix_columns: bool = True,
    ) -> None:
        self._base_provider = base_provider
        self._overlay_sources = tuple(overlay_sources)
        self._strict = bool(strict)
        self._prefix_columns = bool(prefix_columns)

    @property
    def overlay_sources(self) -> tuple[AltDataSourceSpec, ...]:
        return self._overlay_sources

    def load_with_overlay(
        self,
        *,
        base_df: pd.DataFrame | None = None,
        universe: str = "all_a",
        start_date: str = "",
        end_date: str = "",
    ) -> tuple[pd.DataFrame, DynamicFieldCatalog, StagingOverlayReport]:
        """Load base market data, PIT-align overlay Parquet files, and build DynamicFieldCatalog."""
        if base_df is None:
            if self._base_provider is None:
                raise RuntimeError("StagingDataProvider requires either base_provider or explicit base_df.")
            df = self._base_provider.load_price_data(
                universe=universe,
                start_date=start_date,
                end_date=end_date,
            )
        else:
            df = base_df.copy()

        df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.tz_localize(None).dt.normalize()
        df["stock_code"] = normalize_symbol(df["stock_code"])
        df = df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)

        if not self._overlay_sources:
            catalog = DynamicFieldCatalog.from_base_and_staging()
            report = StagingOverlayReport(statuses=(), added_columns=(), rejected_datasets=())
            return df, catalog, report

        market_panels = _long_to_basic_market_panels(df)
        statuses: list[DatasetOverlayStatus] = []
        added_cols_all: list[str] = []
        rejected_names: list[str] = []
        descriptions: dict[str, str] = {}

        for spec in self._overlay_sources:
            wide_cols, meta = align_alt_data_pit(spec, market_panels)
            n_viol = int(meta.get("future_available_ts_violations", 0))
            n_snap = int(meta.get("non_trading_day_rows_snapped_forward", 0))
            n_dup = int(meta.get("duplicate_key_rows_aggregated", 0))
            shift_d = int(meta.get("applied_shift_days", 0))

            if n_viol > 0:
                msg = (
                    f"Staging dataset {spec.name!r} failed PIT audit: "
                    f"{n_viol} future available_ts violation(s)."
                )
                if self._strict:
                    raise ValueError(msg)
                rejected_names.append(spec.name)
                statuses.append(
                    DatasetOverlayStatus(
                        dataset_name=spec.name,
                        accepted=False,
                        added_columns=(),
                        future_available_ts_violations=n_viol,
                        non_trading_day_rows_snapped_forward=n_snap,
                        duplicate_key_rows_aggregated=n_dup,
                        applied_shift_days=shift_d,
                        reason=msg,
                    )
                )
                continue

            ds_added: list[str] = []
            parts: list[pd.DataFrame] = []
            for raw_col, wide_df in wide_cols.items():
                if raw_col == "_event_count":
                    continue
                target_col = f"{spec.name}_{raw_col}".lower() if self._prefix_columns else str(raw_col).lower()
                if target_col in _CORE_PROTECTED_COLS or target_col in df.columns:
                    continue
                long_part = (
                    wide_df.stack(future_stack=True)
                    .rename(target_col)
                    .reset_index()
                    .rename(columns={"level_0": "trade_date", "level_1": "stock_code", "symbol": "stock_code"})
                )
                if "trade_date" not in long_part.columns:
                    long_part = long_part.rename(columns={long_part.columns[0]: "trade_date"})
                if "stock_code" not in long_part.columns:
                    long_part = long_part.rename(columns={long_part.columns[1]: "stock_code"})
                long_part["trade_date"] = pd.to_datetime(long_part["trade_date"]).dt.tz_localize(None).dt.normalize()
                long_part["stock_code"] = long_part["stock_code"].astype(str)
                parts.append(long_part)
                ds_added.append(target_col)
                descriptions[target_col] = f"staging:{spec.name}.{raw_col} (shift+{shift_d}d)"

            for part in parts:
                df = df.merge(part, on=["trade_date", "stock_code"], how="left")

            added_cols_all.extend(ds_added)
            statuses.append(
                DatasetOverlayStatus(
                    dataset_name=spec.name,
                    accepted=True,
                    added_columns=tuple(ds_added),
                    future_available_ts_violations=0,
                    non_trading_day_rows_snapped_forward=n_snap,
                    duplicate_key_rows_aggregated=n_dup,
                    applied_shift_days=shift_d,
                )
            )

        df = df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
        catalog = DynamicFieldCatalog.from_base_and_staging(
            staging_fields=added_cols_all,
            descriptions=descriptions,
        )
        report = StagingOverlayReport(
            statuses=tuple(statuses),
            added_columns=tuple(added_cols_all),
            rejected_datasets=tuple(rejected_names),
        )
        return df, catalog, report

    def load_price_data(
        self,
        universe: str = "all_a",
        start_date: str = "",
        end_date: str = "",
    ) -> pd.DataFrame:
        df, _, _ = self.load_with_overlay(
            universe=universe,
            start_date=start_date,
            end_date=end_date,
        )
        return df

    def screen_before_mining(
        self,
        base_df: pd.DataFrame,
        *,
        screen_config: AltScreenConfig | None = None,
        extra_anchors: dict[str, pd.DataFrame] | None = None,
    ) -> tuple[list[AltFactorScreenResult], dict[str, Any]]:
        """Run ``alt_data_screener`` on all staging datasets and emit a ``qdata`` promotion proposal."""
        if not self._overlay_sources:
            return [], {
                "schema_version": "qdata_promotion_proposal/1.0",
                "promoted_datasets": [],
                "promoted_factors": [],
                "rejected_factors": [],
            }
        panels = _long_to_basic_market_panels(base_df)
        results = screen_alt_datasets(
            list(self._overlay_sources),
            panels,
            config=screen_config,
            extra_anchors=extra_anchors,
        )
        promoted_datasets: set[str] = set()
        promoted_factors: list[dict[str, Any]] = []
        rejected_factors: list[dict[str, Any]] = []

        for res in results:
            d = res.to_dict()
            if res.verdict == "PROMOTE_TO_FE_AND_QDATA":
                promoted_datasets.add(res.dataset_name)
                promoted_factors.append(
                    {
                        "dataset_name": res.dataset_name,
                        "factor_name": res.factor_name,
                        "direction": res.direction,
                        "verdict": res.verdict,
                        "pit_status": res.pit_hygiene.pit_status,
                        "orthogonality": d["orthogonality"],
                        "horizon_metrics": d["horizon_metrics"],
                    }
                )
            else:
                rejected_factors.append(
                    {
                        "dataset_name": res.dataset_name,
                        "factor_name": res.factor_name,
                        "verdict": res.verdict,
                        "reasons": list(res.reasons),
                    }
                )

        proposal = {
            "schema_version": "qdata_promotion_proposal/1.0",
            "promoted_datasets": sorted(promoted_datasets),
            "promoted_factors": promoted_factors,
            "rejected_factors": rejected_factors,
        }
        return results, proposal


__all__ = [
    "DatasetOverlayStatus",
    "DynamicFieldCatalog",
    "StagingDataProvider",
    "StagingOverlayReport",
]
