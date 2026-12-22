"""Causal variable stock-pool matrix builder for QSearch.

Static pools (broad liquidity, PIT index constituents, industry sectors) have zero
external package dependencies. Optional dynamic rolling Ward stock-cluster pools
lazily import from ``alpha_governor.clustering.stock_cluster`` when requested.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


def _import_stock_clusterer():
    """Lazily import Ward stock clustering primitives from ``alpha_governor``."""
    try:
        from alpha_governor.clustering.stock_cluster import (
            META_HIGH_VOL,
            META_LOW_VOL,
            DeterministicStockClusterer,
            StockClusterConfig,
        )
    except ImportError as exc:
        raise ImportError(
            "alpha-governor is required for dynamic Ward cluster pools. "
            "Install it via `pip install -e /path/to/alpha-governor` or "
            "`pip install qsearch[clustering]`."
        ) from exc
    return DeterministicStockClusterer, StockClusterConfig, META_LOW_VOL, META_HIGH_VOL


@dataclass(frozen=True)
class PoolDefinition:
    """Definition and causal boolean membership mask (date x symbol) for one pool."""

    pool_id: str
    pool_type: str  # "BROAD" | "INDEX" | "DYNAMIC_CLUSTER" | "SECTOR"
    description: str
    mask: pd.DataFrame


@dataclass(frozen=True)
class PoolMatrixConfig:
    """Configuration for building static (and optional dynamic Ward) stock pools."""

    min_adv20_rmb: float = 30_000_000.0
    include_broad_fulla: bool = True
    include_index_pools: bool = True
    include_dynamic_clusters: bool = False
    include_top_sectors: int = 0
    min_sector_stocks: int = 40
    cluster_rebalance_step: int = 20
    cluster_config: Any = None
    cluster_lookback_days: int = 120
    cluster_min_coverage_ratio: float = 0.75
    cluster_n_clusters: int = 8
    cluster_shrinkage_lambda: float = 0.20
    cluster_linkage_method: str = "ward"
    cluster_remove_market_beta: bool = True


def _build_pit_index_mask(
    dates: pd.DatetimeIndex,
    symbols: Sequence[str],
    pit_members: Mapping[pd.Timestamp, set[str]],
) -> pd.DataFrame:
    """Build strictly causal PIT index membership mask (asof <= date)."""
    sym_list = [str(s) for s in symbols]
    sym_to_idx = {s: i for i, s in enumerate(sym_list)}
    norm_members: dict[pd.Timestamp, set[str]] = {
        pd.Timestamp(d): set(m) for d, m in pit_members.items()
    }
    pit_dates = sorted(norm_members.keys())
    mat = np.zeros((len(dates), len(sym_list)), dtype=bool)
    if not pit_dates:
        return pd.DataFrame(mat, index=dates, columns=sym_list)

    p_ptr = 0
    current_idx: list[int] = []
    for i, dt in enumerate(dates):
        ts = pd.Timestamp(dt)
        while p_ptr < len(pit_dates) and pit_dates[p_ptr] <= ts:
            members = norm_members[pit_dates[p_ptr]]
            current_idx = [sym_to_idx[s] for s in members if s in sym_to_idx]
            p_ptr += 1
        if current_idx:
            mat[i, current_idx] = True
    return pd.DataFrame(mat, index=dates, columns=sym_list)


def _as_bool_mask(df: pd.DataFrame, index: pd.Index, columns: Sequence[str]) -> pd.DataFrame:
    aligned = df.reindex(index=index, columns=columns)
    return aligned.eq(True)


class PoolMatrixBuilder:
    """Builds a strictly causal dictionary of variable stock pools."""

    def __init__(self, config: PoolMatrixConfig | None = None) -> None:
        self.cfg = config or PoolMatrixConfig()

    def build(
        self,
        *,
        close: pd.DataFrame,
        adv20_rmb: pd.DataFrame,
        ret: pd.DataFrame | None = None,
        index_members: Mapping[str, Mapping[pd.Timestamp, set[str]]] | None = None,
        industry_map: Mapping[str, str] | None = None,
        selected_pools: Sequence[str] | None = None,
    ) -> tuple[dict[str, PoolDefinition], pd.DataFrame | None]:
        dates = pd.DatetimeIndex(close.index)
        symbols = list(close.columns.astype(str))
        allowed = set(selected_pools) if selected_pools else None

        close_aligned = close.copy()
        close_aligned.index = dates
        close_aligned.columns = symbols
        adv_aligned = adv20_rmb.reindex(index=dates, columns=symbols)

        adv_vals = adv_aligned.to_numpy(dtype=np.float64, copy=False)
        close_vals = close_aligned.to_numpy(dtype=np.float64, copy=False)
        liquid_raw = pd.DataFrame(
            np.isfinite(adv_vals)
            & (adv_vals >= self.cfg.min_adv20_rmb)
            & np.isfinite(close_vals),
            index=dates,
            columns=symbols,
        )
        liquid_mask = _as_bool_mask(liquid_raw, dates, symbols)

        pools: dict[str, PoolDefinition] = {}

        if self.cfg.include_broad_fulla and (allowed is None or "FullA_Liquid" in allowed):
            pools["FullA_Liquid"] = PoolDefinition(
                pool_id="FullA_Liquid",
                pool_type="BROAD",
                description=(
                    f"All tradable stocks with ADV20 >= {self.cfg.min_adv20_rmb / 1e6:.0f}M RMB"
                ),
                mask=liquid_mask,
            )

        if self.cfg.include_index_pools and index_members:
            for idx_name, pit_map in sorted(index_members.items()):
                if not pit_map:
                    continue
                if allowed is not None and idx_name not in allowed:
                    continue
                raw_mask = _build_pit_index_mask(dates, symbols, pit_map)
                pool_type = "BROAD" if idx_name == "ZZ800" else "INDEX"
                pools[idx_name] = PoolDefinition(
                    pool_id=idx_name,
                    pool_type=pool_type,
                    description=(
                        f"PIT {idx_name} constituents with ADV20 >= "
                        f"{self.cfg.min_adv20_rmb / 1e6:.0f}M RMB"
                    ),
                    mask=(raw_mask & liquid_mask),
                )

        if self.cfg.include_top_sectors > 0 and industry_map:
            counts: dict[str, list[str]] = {}
            for s in symbols:
                ind = industry_map.get(s, "UNKNOWN")
                if ind and ind != "UNKNOWN":
                    counts.setdefault(ind, []).append(s)
            top_inds = sorted(
                (
                    (ind, syms)
                    for ind, syms in counts.items()
                    if len(syms) >= self.cfg.min_sector_stocks
                ),
                key=lambda kv: (-len(kv[1]), kv[0]),
            )[: self.cfg.include_top_sectors]
            for ind, syms in top_inds:
                pid = f"Sector_{ind}"
                if allowed is not None and pid not in allowed:
                    continue
                col_mask = pd.Series(False, index=symbols, dtype=bool)
                col_mask.loc[syms] = True
                sec_mask = liquid_mask & col_mask.to_numpy(dtype=bool)[None, :]
                pools[pid] = PoolDefinition(
                    pool_id=pid,
                    pool_type="SECTOR",
                    description=f"Industry sector {ind} ({len(syms)} symbols) with liquidity floor",
                    mask=sec_mask,
                )

        cluster_labels: pd.DataFrame | None = None
        want_dyn = self.cfg.include_dynamic_clusters and (
            allowed is None
            or "Dyn_LOW_VOL_CLUSTER" in allowed
            or "Dyn_HIGH_VOL_CLUSTER" in allowed
        )
        if want_dyn:
            if ret is None or ret.empty:
                raise ValueError(
                    "returns wide DataFrame (`ret`) is required when include_dynamic_clusters=True"
                )
            (
                DeterministicStockClusterer,
                StockClusterConfig,
                META_LOW_VOL,
                META_HIGH_VOL,
            ) = _import_stock_clusterer()
            if self.cfg.cluster_config is None:
                c_cfg = StockClusterConfig(
                    lookback_days=self.cfg.cluster_lookback_days,
                    min_coverage_ratio=self.cfg.cluster_min_coverage_ratio,
                    n_clusters=self.cfg.cluster_n_clusters,
                    shrinkage_lambda=self.cfg.cluster_shrinkage_lambda,
                    linkage_method=self.cfg.cluster_linkage_method,
                    remove_market_beta=self.cfg.cluster_remove_market_beta,
                )
            elif isinstance(self.cfg.cluster_config, Mapping):
                c_cfg = StockClusterConfig(**dict(self.cfg.cluster_config))
            else:
                c_cfg = self.cfg.cluster_config

            if len(dates) >= max(30, c_cfg.lookback_days // 2):
                clusterer = DeterministicStockClusterer(c_cfg)
                ret_aligned = ret.reindex(index=dates, columns=symbols)
                fine_mat = pd.DataFrame(index=dates, columns=symbols, dtype=object)
                lo_mask = np.zeros((len(dates), len(symbols)), dtype=bool)
                hi_mask = np.zeros((len(dates), len(symbols)), dtype=bool)
                sym_to_idx = {s: i for i, s in enumerate(symbols)}

                step = max(1, int(self.cfg.cluster_rebalance_step))
                start_i = min(len(dates) - 1, max(20, c_cfg.lookback_days))
                last_snap = None
                for i in range(start_i, len(dates)):
                    if last_snap is None or ((i - start_i) % step == 0):
                        dt = dates[i]
                        elig = [s for s, ok in zip(symbols, liquid_mask.iloc[i].to_numpy()) if ok]
                        if len(elig) >= 10:
                            last_snap = clusterer.fit_asof(
                                returns_wide=ret_aligned,
                                asof_date=dt,
                                eligible_symbols=elig,
                            )
                    if last_snap is not None:
                        fine_mat.iloc[i] = [last_snap.cluster_map.get(s) for s in symbols]
                        for s, meta in last_snap.meta_cluster_map.items():
                            j = sym_to_idx.get(s)
                            if j is None:
                                continue
                            if meta == META_LOW_VOL:
                                lo_mask[i, j] = True
                            elif meta == META_HIGH_VOL:
                                hi_mask[i, j] = True

                cluster_labels = fine_mat
                if allowed is None or "Dyn_LOW_VOL_CLUSTER" in allowed:
                    pools["Dyn_LOW_VOL_CLUSTER"] = PoolDefinition(
                        pool_id="Dyn_LOW_VOL_CLUSTER",
                        pool_type="DYNAMIC_CLUSTER",
                        description="Causal rolling Ward low-volatility meta-cluster (alpha_governor)",
                        mask=pd.DataFrame(lo_mask, index=dates, columns=symbols) & liquid_mask,
                    )
                if allowed is None or "Dyn_HIGH_VOL_CLUSTER" in allowed:
                    pools["Dyn_HIGH_VOL_CLUSTER"] = PoolDefinition(
                        pool_id="Dyn_HIGH_VOL_CLUSTER",
                        pool_type="DYNAMIC_CLUSTER",
                        description="Causal rolling Ward high-volatility meta-cluster (alpha_governor)",
                        mask=pd.DataFrame(hi_mask, index=dates, columns=symbols) & liquid_mask,
                    )

        return pools, cluster_labels


__all__ = [
    "PoolDefinition",
    "PoolMatrixBuilder",
    "PoolMatrixConfig",
]
