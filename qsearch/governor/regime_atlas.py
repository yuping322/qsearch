"""
regime_atlas.py — Phase 1: 因子地貌图 (Factor Regime Atlas)

回答：什么因子在什么 market regime、什么 stock pool 下长期有效？

核心模块:
  - RegimeComputer: 计算每日 6 维 regime 向量
  - RegimeClusterer: K-Means 聚类 regime 向量
  - AtlasBuilder: 构建因子-环境适配矩阵
  - AtlasQuery: 查询 API
"""

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from qsearch.governor.config import GovernorConfig

logger = logging.getLogger(__name__)


@dataclass
class RegimeStats:
    ic_mean: float = 0.0
    ic_ir: float = 0.0
    ic_win_rate: float = 0.0
    long_short_sharpe: float = 0.0
    long_short_return: float = 0.0
    turnover: float = 0.0
    n_observations: int = 0
    ic_stability: float = 0.0


@dataclass
class AtlasMatrix:
    factor_expression: str
    pool: str
    per_regime: dict = field(default_factory=dict)

    def best_regime(self) -> int | None:
        if not self.per_regime:
            return None
        return max(self.per_regime, key=lambda k: self.per_regime[k].ic_ir)

    def best_ic_ir(self) -> float:
        best = self.best_regime()
        if best is None:
            return 0.0
        return self.per_regime[best].ic_ir


@dataclass
class PermanentFactor:
    factor_expression: str
    pool: str
    regime_cluster: int
    ic_ir: float
    ic_win_rate: float
    regime_description: str = ""


class RegimeComputer:
    def __init__(self, data_provider=None, config: GovernorConfig | None = None):
        self.dp = data_provider
        self.config = config or GovernorConfig()

    def compute_regime_vectors(
        self, pool: str, start: str, end: str
    ) -> tuple[np.ndarray, list[str]]:
        """使用统一 regime 模块计算 6 维 regime 向量."""
        from qsearch.core.regime import detect_regime_historical

        pool_map = {"small_scale": "hs300"}
        mapped_pool = pool_map.get(pool, pool)
        df = detect_regime_historical(pool=mapped_pool, start=start, end=end)
        if len(df) == 0:
            return np.empty((0, 6)), []

        # Build regime vectors: [trend_raw, vol_raw, liq_raw, style_raw, size_raw, disp_raw]
        col_map = [
            ("trend_raw", -1, 1),
            ("vol_raw", 0, 1),
            ("liq_raw", 0, 1),
            ("style_raw", -1, 1),
            ("size_raw", -1, 1),
            ("disp_raw", 0, 1),
        ]
        regime_rows = []
        for _, row in df.iterrows():
            vec = []
            for col, dmin, dmax in col_map:
                # BUG-AUDIT (2026-06-08, BUG-R20-NONE-COALESCE): pandas
                # ``.get(col, default)`` does NOT coalesce a stored
                # ``NaN``/``None`` cell to the default. If the regime
                # detector left a column uninitialised for a particular
                # date (e.g. a NaN regime marker from a partial lookback
                # window), ``float(None)`` would raise TypeError and
                # abort the whole regime-atlas build. Coalesce to 0.0
                # explicitly so a missing cell becomes the documented
                # "neutral regime" sentinel rather than an exception.
                v_raw = row.get(col, 0.0)
                v = float(v_raw) if v_raw is not None and not (isinstance(v_raw, float) and v_raw != v_raw) else 0.0
                vec.append(v)
            regime_rows.append(vec)

        regime_vectors = np.array(regime_rows)
        regime_vectors = self._normalize_vectors(regime_vectors)
        date_list = [str(d.date()) for d in df["trade_date"]]

        return regime_vectors, date_list

    def _normalize_vectors(self, vectors: np.ndarray) -> np.ndarray:
        if len(vectors) < 2:
            return vectors
        vectors = vectors.copy()
        for j in range(vectors.shape[1]):
            col = vectors[:, j]
            col_valid = col[~np.isnan(col)]
            if len(col_valid) > 0:
                col[np.isnan(col)] = float(np.median(col_valid))
            else:
                col[np.isnan(col)] = 0.0

            col_min, col_max = col.min(), col.max()
            if col_max > col_min:
                vectors[:, j] = (col - col_min) / (col_max - col_min)
            else:
                vectors[:, j] = 0.5

        return np.clip(vectors, 0, 1)


class RegimeClusterer:
    def __init__(self, n_clusters: int = 12, random_state: int = 42):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.kmeans: KMeans | None = None

    def fit(self, regime_vectors: np.ndarray) -> np.ndarray:
        if len(regime_vectors) < self.n_clusters:
            k = max(2, len(regime_vectors) // 5)
        else:
            k = self.n_clusters

        scaled = self.scaler.fit_transform(regime_vectors)
        self.kmeans = KMeans(n_clusters=k, random_state=self.random_state, n_init=10)
        labels = self.kmeans.fit_predict(scaled)
        return labels

    def predict(self, regime_vector: np.ndarray) -> int:
        if self.kmeans is None:
            return 0
        if regime_vector.ndim == 1:
            regime_vector = regime_vector.reshape(1, -1)
        scaled = self.scaler.transform(regime_vector)
        return int(self.kmeans.predict(scaled)[0])

    def get_cluster_centers(self) -> np.ndarray:
        if self.kmeans is None:
            return np.empty((0, 6))
        return self.kmeans.cluster_centers_


class AtlasBuilder:
    def __init__(
        self,
        db,
        data_provider=None,
        expression_utils=None,
        config: GovernorConfig | None = None,
    ):
        self.db = db
        self.dp = data_provider
        self.expr = expression_utils
        # If no expression_utils provided, use qsearch.lib.expression directly
        if self.expr is None:
            from qsearch.lib.expression import compute_factor_values as _compute_factor_values
            self._compute_factor_values = _compute_factor_values
        self.config = config or GovernorConfig()
        self.regime_computer = RegimeComputer(data_provider, config)
        self.clusterer: RegimeClusterer | None = None
        # Cache for price data: _price_cache[(pool, start, end)] -> DataFrame
        self._price_cache: dict[tuple[str, str, str], pd.DataFrame] = {}

    def build_atlas(
        self,
        factors: list[str],
        pools: list[str] = None,
        start: str = "2020-01-01",
        end: str = "2026-01-01",
    ) -> dict[str, dict[str, AtlasMatrix]]:
        if pools is None:
            pools = self.config.pools

        results = {}
        for pool in pools:
            results[pool] = {}

            regime_vectors, dates = self.regime_computer.compute_regime_vectors(
                pool, start, end
            )
            if len(regime_vectors) < 10:
                logger.warning(f"Insufficient regime data for pool {pool}, skipping")
                continue

            for row in zip(dates, regime_vectors):
                self.db.insert_regime(
                    trade_date=row[0],
                    pool=pool,
                    trend=float(row[1][0]),
                    volatility=float(row[1][1]),
                    liquidity=float(row[1][2]),
                    style=float(row[1][3]),
                    size=float(row[1][4]),
                    dispersion=float(row[1][5]),
                )

            self.clusterer = RegimeClusterer(n_clusters=self.config.k_regimes)
            labels = self.clusterer.fit(regime_vectors)
            self.db.update_regime_clusters(pool, labels)

            for factor_expr in factors:
                atlas = self._build_factor_atlas(factor_expr, pool, dates, regime_vectors, labels)
                if atlas:
                    results[pool][factor_expr] = atlas

        return results

    def _build_factor_atlas(
        self,
        factor_expr: str,
        pool: str,
        dates: list[str],
        regime_vectors: np.ndarray,
        labels: np.ndarray,
    ) -> AtlasMatrix | None:
        ic_series = self._compute_ic_series(factor_expr, pool, dates)
        if ic_series is None or len(ic_series) < self.config.min_observation_days:
            return None

        aligned_dates = [d for d in dates if d in ic_series.index]
        if len(aligned_dates) < self.config.min_regime_samples:
            return None

        date_to_idx = {d: i for i, d in enumerate(dates)}
        aligned_ic = np.array([ic_series.loc[d] for d in aligned_dates])
        aligned_labels = np.array([labels[date_to_idx[d]] for d in aligned_dates])

        atlas = AtlasMatrix(
            factor_expression=factor_expr,
            pool=pool,
        )

        unique_clusters = np.unique(aligned_labels)
        for cluster in unique_clusters:
            mask = aligned_labels == cluster
            if mask.sum() < self.config.min_regime_samples:
                continue

            cluster_ic = aligned_ic[mask]
            stats = RegimeStats(
                ic_mean=float(np.mean(cluster_ic)),
                ic_ir=float(np.mean(cluster_ic) / (np.std(cluster_ic) + 1e-8)),
                ic_win_rate=float(np.mean(cluster_ic > 0)),
                n_observations=int(mask.sum()),
                ic_stability=float(np.std(cluster_ic)),
            )
            atlas.per_regime[int(cluster)] = stats

            self.db.insert_atlas_entry(
                factor_expr=factor_expr,
                pool=pool,
                regime_cluster=int(cluster),
                ic_mean=stats.ic_mean,
                ic_ir=stats.ic_ir,
                ic_win_rate=stats.ic_win_rate,
                n_observations=stats.n_observations,
                ic_stability=stats.ic_stability,
            )

        return atlas if atlas.per_regime else None

    def _compute_ic_series(
        self, factor_expr: str, pool: str, dates: list[str] | None = None
    ) -> pd.Series | None:
        """Compute daily Spearman IC series for a factor.

        Returns None if computation fails (no silent mock fallback).
        Callers must handle None — factor cannot be evaluated on this pool.

        Vectorized: computes factor values once for all dates, then
        groups by trade_date and computes Spearman IC in a single pass.
        """
        if self.dp is None:
            logger.error(
                "[AtlasBuilder] DataProvider is None — cannot compute IC for %s on %s",
                factor_expr[:60], pool,
            )
            return None

        try:
            n_expected = len(dates) if dates else 0

            start = dates[0] if dates else "2020-01-01"
            end = dates[-1] if dates else "2026-01-01"
            cache_key = (pool, start, end)
            if cache_key not in self._price_cache:
                self._price_cache[cache_key] = self.dp.load_price_data(pool, start, end)
            df = self._price_cache[cache_key]
            if df is None or len(df) < 100:
                logger.warning(
                    "[AtlasBuilder] Insufficient price data for %s on %s: %s rows",
                    factor_expr[:60], pool,
                    len(df) if df is not None else 0,
                )
                return None

            df = df.sort_values(["trade_date", "stock_code"]).reset_index(drop=True)
            df["trade_date"] = pd.to_datetime(df["trade_date"])

            # Compute factor values once for all dates
            if self.expr is not None:
                factor_values = self.expr.compute_factor_values(factor_expr, df)
            else:
                factor_values = self._compute_factor_values(factor_expr, df)
            if factor_values is None:
                logger.warning(
                    "[AtlasBuilder] compute_factor_values failed for %s on %s",
                    factor_expr[:60], pool,
                )
                return None

            from scipy.stats import spearmanr

            # Vectorized: group by trade_date and compute Spearman IC
            df_tmp = df[["trade_date"]].copy()
            df_tmp["factor_val"] = factor_values
            df_tmp["returns"] = (
                df["returns"]
                if "returns" in df.columns
                else df.groupby("stock_code")["close"].pct_change()
            )
            df_tmp = df_tmp.dropna(subset=["factor_val", "returns"])

            def _spearman_ic(g):
                if len(g) < 10:
                    return None
                ic, _ = spearmanr(g["factor_val"], g["returns"])
                return ic if not np.isnan(ic) else None

            ic_series = df_tmp.groupby("trade_date").apply(_spearman_ic, include_groups=False)
            ic_series = ic_series.dropna()

            if len(ic_series) < 30:
                logger.warning(
                    "[AtlasBuilder] Insufficient IC data points for %s on %s: %d (need >=30)",
                    factor_expr[:60], pool, len(ic_series),
                )
                return None

            logger.info(
                "[AtlasBuilder] IC computed for %s on %s: %d days from %s expected, mean IC=%.4f",
                factor_expr[:60], pool, len(ic_series), n_expected,
                ic_series.mean(),
            )
            return ic_series

        except Exception as e:
            logger.warning(
                "[AtlasBuilder] IC computation exception for %s on %s: %s",
                factor_expr[:60], pool, e,
            )
            return None

    def _mock_ic_series(self, dates: list[str]) -> pd.Series:
        """Deprecated — raises NotImplementedError. Use real IC computation instead."""
        raise NotImplementedError(
            "_mock_ic_series is disabled. Real IC computation must be used."
        )

    def find_permanent_factors(
        self, min_ic_ir: float = 0.5, min_win_rate: float = 0.6
    ) -> list[PermanentFactor]:
        rows = self.db.find_permanent_factors(min_ic_ir, min_win_rate)
        return [
            PermanentFactor(
                factor_expression=r["factor_expression"],
                pool=r["pool"],
                regime_cluster=r["regime_cluster"],
                ic_ir=r["ic_ir"],
                ic_win_rate=r["ic_win_rate"],
            )
            for r in rows
        ]

    def find_best_factors_for_current(
        self, pool: str, current_regime: np.ndarray, top_k: int = 10
    ) -> list[str]:
        if self.clusterer is None:
            return []

        cluster = self.clusterer.predict(current_regime)
        rows = self.db.get_atlas_for_regime(cluster, pool)
        return [r["factor_expression"] for r in rows[:top_k]]


class AtlasQuery:
    def __init__(self, db):
        self.db = db

    def best_factor_for_regime(self, regime_cluster: int, pool: str) -> str | None:
        rows = self.db.get_atlas_for_regime(regime_cluster, pool)
        return rows[0]["factor_expression"] if rows else None

    def factor_profile(self, factor_expr: str, pool: str) -> list[dict]:
        return self.db.get_atlas_for_factor(factor_expr, pool)

    def all_permanent_factors(self) -> list[dict]:
        return self.db.find_permanent_factors()

    def regime_cluster_summary(self, pool: str, regime_cluster: int) -> dict:
        rows = self.db.get_atlas_for_regime(regime_cluster, pool)
        return {
            "n_factors": len(rows),
            "avg_ic_ir": float(np.mean([r["ic_ir"] for r in rows])) if rows else 0.0,
            "avg_win_rate": float(np.mean([r["ic_win_rate"] for r in rows])) if rows else 0.0,
            "top_factors": [r["factor_expression"][:60] for r in rows[:5]],
        }
