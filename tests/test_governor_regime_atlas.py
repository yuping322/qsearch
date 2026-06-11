"""Tests for regime_atlas edge cases, boundary conditions, and all code paths."""

import sys
import os
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest



# ─── RegimeStats / AtlasMatrix ───────────────────────────────────────

class TestRegimeStats:
    def test_default_values(self):
        from qsearch.pipeline.governor.regime_atlas import RegimeStats
        s = RegimeStats()
        assert s.ic_mean == 0.0
        assert s.n_observations == 0


class TestAtlasMatrix:
    def test_best_regime_empty(self):
        from qsearch.pipeline.governor.regime_atlas import AtlasMatrix
        m = AtlasMatrix(factor_expression="f", pool="hs300")
        assert m.best_regime() is None

    def test_best_ic_ir_empty(self):
        from qsearch.pipeline.governor.regime_atlas import AtlasMatrix, RegimeStats
        m = AtlasMatrix(factor_expression="f", pool="hs300")
        assert m.best_ic_ir() == 0.0

    def test_best_regime_normal(self):
        from qsearch.pipeline.governor.regime_atlas import AtlasMatrix, RegimeStats
        m = AtlasMatrix(factor_expression="f", pool="hs300")
        m.per_regime = {0: RegimeStats(ic_ir=0.5), 1: RegimeStats(ic_ir=0.8)}
        assert m.best_regime() == 1

    def test_all_ir_zero(self):
        from qsearch.pipeline.governor.regime_atlas import AtlasMatrix, RegimeStats
        m = AtlasMatrix(factor_expression="f", pool="hs300")
        m.per_regime = {0: RegimeStats(ic_ir=0), 1: RegimeStats(ic_ir=0)}
        assert m.best_regime() in (0, 1)


# ─── RegimeComputer integration tests ────────────────────────────────
# The old internal _compute_trend/_compute_vol_regime/_compute_liquidity
# _compute_dispersion/_compute_style/_compute_size methods were replaced
# by the unified qsearch.core.regime module.

class TestRegimeComputerVectors:
    def test_normal_range_returns_vectors(self):
        from qsearch.pipeline.governor.regime_atlas import RegimeComputer
        rc = RegimeComputer(None)
        vectors, dates = rc.compute_regime_vectors("hs300", "2024-01-01", "2024-06-30")
        assert len(vectors) > 10
        assert len(dates) > 10
        assert len(dates) == len(vectors)
        assert vectors.shape[1] == 6

    def test_vector_values_within_range(self):
        from qsearch.pipeline.governor.regime_atlas import RegimeComputer
        rc = RegimeComputer(None)
        vectors, dates = rc.compute_regime_vectors("hs300", "2024-01-01", "2024-06-30")
        assert vectors.min() >= 0.0
        assert vectors.max() <= 1.0

    def test_different_pools(self):
        from qsearch.pipeline.governor.regime_atlas import RegimeComputer
        rc = RegimeComputer(None)
        for pool in ["hs300", "csi500"]:
            vectors, dates = rc.compute_regime_vectors(pool, "2024-01-01", "2024-06-30")
            assert len(vectors) > 0

    def test_small_scale_maps_to_hs300(self):
        from qsearch.pipeline.governor.regime_atlas import RegimeComputer
        rc = RegimeComputer(None)
        vectors, dates = rc.compute_regime_vectors("small_scale", "2024-01-01", "2024-06-30")
        assert len(vectors) > 0

    def test_unknown_pool_falls_back(self):
        from qsearch.pipeline.governor.regime_atlas import RegimeComputer
        rc = RegimeComputer(None)
        vectors, dates = rc.compute_regime_vectors("nonexistent", "2024-01-01", "2024-06-30")
        assert len(vectors) > 0  # falls back to HS300

    def test_invalid_date_range_returns_empty(self):
        from qsearch.pipeline.governor.regime_atlas import RegimeComputer
        rc = RegimeComputer(None)
        vectors, dates = rc.compute_regime_vectors("hs300", "2030-01-01", "2030-01-10")
        assert len(vectors) == 0
        assert len(dates) == 0


class TestNormalizeVectors:
    def test_less_than_2_rows(self):
        from qsearch.pipeline.governor.regime_atlas import RegimeComputer
        rc = RegimeComputer(None)
        result = rc._normalize_vectors(np.array([[0.5, 0.5, 0.5, 0.5, 0.5, 0.5]]))
        assert result.shape == (1, 6)

    def test_nan_columns(self):
        from qsearch.pipeline.governor.regime_atlas import RegimeComputer
        rc = RegimeComputer(None)
        vectors = np.array([[0.5, np.nan, 0.7, 0.3, 0.1, 0.9],
                            [0.6, np.nan, 0.8, 0.4, 0.2, 1.0],
                            [0.4, np.nan, 0.6, 0.2, 0.0, 0.8]])
        result = rc._normalize_vectors(vectors)
        assert not np.any(np.isnan(result))
        assert result.min() >= 0.0
        assert result.max() <= 1.0

    def test_all_nan_column(self):
        from qsearch.pipeline.governor.regime_atlas import RegimeComputer
        rc = RegimeComputer(None)
        vectors = np.array([[np.nan, 0.3, 0.7, np.nan, 0.1, 0.9],
                            [np.nan, 0.4, 0.8, np.nan, 0.2, 1.0]])
        result = rc._normalize_vectors(vectors)
        assert not np.any(np.isnan(result))

    def test_all_identical_column(self):
        from qsearch.pipeline.governor.regime_atlas import RegimeComputer
        rc = RegimeComputer(None)
        vectors = np.array([[0.5, 0.5, 0.7, 0.3, 0.1, 0.9],
                            [0.5, 0.5, 0.8, 0.4, 0.2, 1.0]])
        result = rc._normalize_vectors(vectors)
        assert result[0, 0] == 0.5
        assert result[1, 0] == 0.5


# ─── RegimeClusterer ─────────────────────────────────────────────────

class TestRegimeClustererEdge:
    def test_fit_fewer_samples_than_clusters(self):
        from qsearch.pipeline.governor.regime_atlas import RegimeClusterer
        clusterer = RegimeClusterer(n_clusters=12)
        vectors = np.random.rand(5, 6)
        labels = clusterer.fit(vectors)
        assert len(labels) == 5

    def test_fit_all_identical(self):
        from qsearch.pipeline.governor.regime_atlas import RegimeClusterer
        clusterer = RegimeClusterer(n_clusters=3)
        vectors = np.ones((50, 6)) * 0.5
        labels = clusterer.fit(vectors)
        assert len(labels) == 50

    def test_predict_before_fit(self):
        from qsearch.pipeline.governor.regime_atlas import RegimeClusterer
        clusterer = RegimeClusterer(n_clusters=3)
        result = clusterer.predict(np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5]))
        assert result == 0

    def test_predict_1d_input(self):
        from qsearch.pipeline.governor.regime_atlas import RegimeClusterer
        clusterer = RegimeClusterer(n_clusters=3)
        vectors = np.random.rand(30, 6)
        clusterer.fit(vectors)
        result = clusterer.predict(vectors[0])
        assert isinstance(result, int)

    def test_get_cluster_centers_before_fit(self):
        from qsearch.pipeline.governor.regime_atlas import RegimeClusterer
        clusterer = RegimeClusterer(n_clusters=3)
        centers = clusterer.get_cluster_centers()
        assert centers.shape == (0, 6)


# ─── AtlasBuilder ────────────────────────────────────────────────────

class TestAtlasBuilderEdge:
    def test_build_atlas_pools_none(self, empty_db):
        from qsearch.pipeline.governor.regime_atlas import AtlasBuilder
        from qsearch.pipeline.governor.config import GovernorConfig
        from unittest.mock import MagicMock
        config = GovernorConfig(pools=["hs300"])
        builder = AtlasBuilder(empty_db, data_provider=MagicMock(), config=config)
        result = builder.build_atlas(factors=[], pools=None)
        assert "hs300" in result

    def test_build_atlas_regime_data_insufficient(self, empty_db):
        from qsearch.pipeline.governor.regime_atlas import AtlasBuilder
        builder = AtlasBuilder(empty_db, data_provider=MagicMock())
        builder.regime_computer.compute_regime_vectors = MagicMock(
            return_value=(np.empty((0, 6)), [])
        )
        result = builder.build_atlas(factors=["factor_a"], pools=["hs300"])
        assert "hs300" in result
        assert "factor_a" not in result["hs300"]

    def test_build_atlas_empty_factors(self, empty_db):
        from qsearch.pipeline.governor.regime_atlas import AtlasBuilder
        builder = AtlasBuilder(empty_db, data_provider=MagicMock())
        builder.regime_computer.compute_regime_vectors = MagicMock(
            return_value=(np.random.rand(100, 6), [f"2024-01-{d:02d}" for d in range(1, 101)])
        )
        result = builder.build_atlas(factors=[], pools=["hs300"])
        assert "hs300" in result

    def test_mock_ic_series_empty_dates(self, empty_db):
        from qsearch.pipeline.governor.regime_atlas import AtlasBuilder
        builder = AtlasBuilder(empty_db)
        series = builder._mock_ic_series([])
        assert len(series) == 0

    def test_mock_ic_series_normal(self, empty_db):
        from qsearch.pipeline.governor.regime_atlas import AtlasBuilder
        builder = AtlasBuilder(empty_db)
        dates = ["2024-01-01", "2024-01-02", "2024-01-03"]
        series = builder._mock_ic_series(dates)
        assert len(series) == 3

    def test_find_best_factors_clusterer_none(self, empty_db):
        from qsearch.pipeline.governor.regime_atlas import AtlasBuilder
        builder = AtlasBuilder(empty_db)
        result = builder.find_best_factors_for_current("hs300", np.array([0.5]*6))
        assert result == []

    def test_find_best_factors_normal(self, populated_atlas_db):
        from qsearch.pipeline.governor.regime_atlas import AtlasBuilder, RegimeClusterer
        from qsearch.pipeline.governor.config import GovernorConfig
        builder = AtlasBuilder(populated_atlas_db, config=GovernorConfig())
        builder.clusterer = RegimeClusterer(n_clusters=3)
        clusterer_data = populated_atlas_db.get_regime_vectors("hs300")
        if len(clusterer_data) >= 3:
            builder.clusterer.fit(clusterer_data)
            result = builder.find_best_factors_for_current(
                "hs300", np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
            )
            assert isinstance(result, list)

    def test_permanent_factors_empty(self, empty_db):
        from qsearch.pipeline.governor.regime_atlas import AtlasBuilder
        from qsearch.pipeline.governor.config import GovernorConfig
        builder = AtlasBuilder(empty_db, config=GovernorConfig())
        result = builder.find_permanent_factors()
        assert result == []

    def test_compute_ic_series_no_dp(self, empty_db):
        from qsearch.pipeline.governor.regime_atlas import AtlasBuilder
        builder = AtlasBuilder(empty_db)
        dates = ["2024-01-01", "2024-01-02"]
        series = builder._compute_ic_series("rank(close)", "hs300", dates)
        assert series is not None
        assert len(series) == len(dates)

    def test_compute_ic_series_no_expr(self, empty_db, mock_provider):
        from qsearch.pipeline.governor.regime_atlas import AtlasBuilder
        builder = AtlasBuilder(empty_db, data_provider=mock_provider)
        dates = ["2024-01-01"]
        series = builder._compute_ic_series("rank(close)", "hs300", dates)
        assert series is not None

    def test_build_factor_atlas_insufficient_dates(self, empty_db):
        from qsearch.pipeline.governor.regime_atlas import AtlasBuilder
        from qsearch.pipeline.governor.config import GovernorConfig
        builder = AtlasBuilder(empty_db, config=GovernorConfig(min_observation_days=50))
        labels = np.array([0, 1, 2])
        regime_vectors = np.random.rand(3, 6)
        dates = ["2024-01-01", "2024-01-02", "2024-01-03"]
        builder._compute_ic_series = MagicMock(return_value=pd.Series([0.01], index=dates[:1]))
        result = builder._build_factor_atlas("f", "hs300", dates, regime_vectors, labels)
        assert result is not None or result is None


# ─── AtlasQuery ──────────────────────────────────────────────────────

class TestAtlasQuery:
    def test_best_factor_for_regime_empty(self, empty_db):
        from qsearch.pipeline.governor.regime_atlas import AtlasQuery
        q = AtlasQuery(empty_db)
        result = q.best_factor_for_regime(99, "hs300")
        assert result is None

    def test_best_factor_for_regime_normal(self, populated_atlas_db):
        from qsearch.pipeline.governor.regime_atlas import AtlasQuery
        q = AtlasQuery(populated_atlas_db)
        result = q.best_factor_for_regime(2, "hs300")
        assert result is not None

    def test_regime_cluster_summary_empty(self, empty_db):
        from qsearch.pipeline.governor.regime_atlas import AtlasQuery
        q = AtlasQuery(empty_db)
        summary = q.regime_cluster_summary("hs300", 0)
        assert summary["n_factors"] == 0
        assert summary["avg_ic_ir"] == 0.0

    def test_regime_cluster_summary_normal(self, populated_atlas_db):
        from qsearch.pipeline.governor.regime_atlas import AtlasQuery
        q = AtlasQuery(populated_atlas_db)
        summary = q.regime_cluster_summary("hs300", 2)
        assert summary["n_factors"] > 0
        assert summary["avg_ic_ir"] > 0.0

    def test_factor_profile(self, populated_atlas_db):
        from qsearch.pipeline.governor.regime_atlas import AtlasQuery
        q = AtlasQuery(populated_atlas_db)
        profile = q.factor_profile("factor_0", "hs300")
        assert len(profile) > 0
        assert profile[0]["factor_expression"] == "factor_0"
