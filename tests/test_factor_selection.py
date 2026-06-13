"""Tests for qsearch.online.factor_selection — FactorSelector.

Covers:
  1. SelectionConfig normalization
  2. FactorSelector score_and_rank with various scenarios
  3. Individual scoring dimensions (alpha, beta, gamma, delta)
  4. Dedup by family
  5. Sigmoid helper
  6. Edge cases (empty factors, missing data, etc.)
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest


@pytest.fixture
def temp_db():
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    path = tmp.name
    tmp.close()
    yield path
    if os.path.exists(path):
        os.unlink(path)


@pytest.fixture
def governor_db(temp_db):
    from qsearch.governor.governor_db import GovernorDB
    db = GovernorDB(temp_db)
    db.init_schema()
    db.init_online_schema()
    return db


@pytest.fixture
def manager(governor_db):
    from qsearch.governor.ingestion import ActiveFactorsManager
    return ActiveFactorsManager(governor_db)


@pytest.fixture
def sample_factors(manager):
    """Add sample factors for scoring tests."""
    factors = [
        {"expression": "rank(close / open)", "family": "momentum", "pool": "hs300",
         "offline_rank_ic": 0.08, "offline_ic_ir": 0.6},
        {"expression": "rank(volume / adv20)", "family": "liquidity", "pool": "hs300",
         "offline_rank_ic": 0.05, "offline_ic_ir": 0.4},
        {"expression": "rank(roe)", "family": "quality", "pool": "hs300",
         "offline_rank_ic": 0.03, "offline_ic_ir": 0.3},
        {"expression": "rank(ts_sum(returns, 5))", "family": "reversal", "pool": "hs300",
         "offline_rank_ic": 0.06, "offline_ic_ir": 0.5},
        {"expression": "rank(pe_ttm)", "family": "value", "pool": "hs300",
         "offline_rank_ic": 0.04, "offline_ic_ir": 0.35},
    ]
    for f in factors:
        manager.add_factor(f)
    return manager


@pytest.fixture
def selector(manager):
    from qsearch.governor.selection import FactorSelector as OnlineFactorSelector, SelectionConfig
    config = SelectionConfig(top_k=10)
    return OnlineFactorSelector(manager, config)

# ══════════════════════════════════════════════════════════════════
# SelectionConfig
# ══════════════════════════════════════════════════════════════════


class TestSelectionConfig:
    def test_default_config(self):
        from qsearch.governor.selection import SelectionConfig
        cfg = SelectionConfig()
        # All 5 weights (α/β/γ/δ + tier) should sum to 1.0
        total = cfg.alpha_weight + cfg.beta_weight + cfg.gamma_weight + cfg.delta_weight + cfg.tier_weight
        assert abs(total - 1.0) < 0.01
        assert cfg.top_k == 50

    def test_normalization(self):
        from qsearch.governor.selection import SelectionConfig
        cfg = SelectionConfig(alpha_weight=2.0, beta_weight=2.0, gamma_weight=2.0, delta_weight=2.0)
        # All 5 weights should sum to 1.0 after normalization
        total = cfg.alpha_weight + cfg.beta_weight + cfg.gamma_weight + cfg.delta_weight + cfg.tier_weight
        assert abs(total - 1.0) < 0.01

    def test_custom_config(self):
        from qsearch.governor.selection import SelectionConfig
        cfg = SelectionConfig(top_k=20, min_ic=0.02, min_ic_ir=0.3, diversity_penalty=0.2)
        assert cfg.top_k == 20
        assert cfg.min_ic == 0.02
        assert cfg.min_ic_ir == 0.3
        assert cfg.diversity_penalty == 0.2

    def test_config_edge_weights(self):
        from qsearch.governor.selection import SelectionConfig
        cfg = SelectionConfig(alpha_weight=0.0, beta_weight=0.0, gamma_weight=0.0, delta_weight=1.0)
        # delta + tier should sum to 1.0 since alpha/beta/gamma are 0
        total = cfg.delta_weight + cfg.tier_weight
        assert abs(total - 1.0) < 0.01


# ══════════════════════════════════════════════════════════════════
# Sigmoid Helper
# ══════════════════════════════════════════════════════════════════


class TestSigmoid:
    def test_sigmoid_zero(self):
        from qsearch.governor.selection import FactorSelector as OnlineFactorSelector
        assert abs(OnlineFactorSelector._sigmoid(0.0) - 0.5) < 0.01

    def test_sigmoid_positive(self):
        from qsearch.governor.selection import FactorSelector as OnlineFactorSelector
        assert OnlineFactorSelector._sigmoid(5.0) > 0.99
        assert OnlineFactorSelector._sigmoid(2.0) > 0.8

    def test_sigmoid_negative(self):
        from qsearch.governor.selection import FactorSelector as OnlineFactorSelector
        assert OnlineFactorSelector._sigmoid(-5.0) < 0.01
        assert OnlineFactorSelector._sigmoid(-2.0) < 0.2

    def test_sigmoid_large(self):
        from qsearch.governor.selection import FactorSelector as OnlineFactorSelector
        assert abs(OnlineFactorSelector._sigmoid(100.0) - 1.0) < 0.001
        assert abs(OnlineFactorSelector._sigmoid(-100.0) - 0.0) < 0.001


# ══════════════════════════════════════════════════════════════════
# Score Dimensions
# ══════════════════════════════════════════════════════════════════


class TestScoreAlpha:
    def test_alpha_high_ic(self, selector):
        factor = {"offline_rank_ic": 0.10, "id": 1}
        momentum = {"ic_20d": 0.08, "conviction_score": 0.8}
        score = selector._score_alpha(factor, momentum)
        assert 0.0 <= score <= 1.0
        assert score > 0.5  # High IC should give high alpha

    def test_alpha_low_ic(self, selector):
        factor = {"offline_rank_ic": 0.0, "id": 1}
        momentum = {"ic_20d": 0.0, "conviction_score": 0.0}
        score = selector._score_alpha(factor, momentum)
        assert 0.0 <= score <= 1.0

    def test_alpha_missing_momentum(self, selector):
        factor = {"offline_rank_ic": 0.05, "id": 1}
        score = selector._score_alpha(factor, {})
        assert 0.0 <= score <= 1.0

    def test_alpha_negative_ic(self, selector):
        factor = {"offline_rank_ic": -0.08, "id": 1}
        momentum = {"ic_20d": -0.06, "conviction_score": 0.2}
        score = selector._score_alpha(factor, momentum)
        assert 0.0 <= score <= 1.0


class TestScoreBeta:
    def test_beta_high_ir(self, selector):
        factor = {"offline_ic_ir": 1.0, "id": 1}
        momentum = {"ic_velocity": 0.005, "ic_sharpe_60d": 1.5}
        score = selector._score_beta(factor, momentum)
        assert 0.0 <= score <= 1.0
        assert score > 0.5

    def test_beta_low_ir(self, selector):
        factor = {"offline_ic_ir": 0.0, "id": 1}
        momentum = {"ic_velocity": 0.0, "ic_sharpe_60d": 0.0}
        score = selector._score_beta(factor, momentum)
        assert 0.0 <= score <= 1.0

    def test_beta_negative_velocity(self, selector):
        factor = {"offline_ic_ir": 0.5, "id": 1}
        momentum = {"ic_velocity": -0.01, "ic_sharpe_60d": 0.5}
        score = selector._score_beta(factor, momentum)
        assert 0.0 <= score <= 1.0

    def test_beta_missing_momentum(self, selector):
        factor = {"offline_ic_ir": 0.5, "id": 1}
        score = selector._score_beta(factor, {})
        assert 0.0 <= score <= 1.0


class TestScoreGamma:
    def test_gamma_high_diversity(self, selector, manager):
        factor = {"id": 999, "family": "momentum"}
        exposure_map = {}
        score = selector._score_gamma(factor, exposure_map)
        assert 0.0 <= score <= 1.0

    def test_gamma_with_correlation_penalty(self, selector, manager):
        factor = {"id": 1, "family": "momentum"}
        # Create exposure map with highly correlated exposures
        np.random.seed(42)
        base = np.random.randn(100).astype(np.float32)
        exposure_map = {
            1: base,
            2: base + np.random.normal(0, 0.01, 100).astype(np.float32),  # very similar
            3: np.random.randn(100).astype(np.float32),  # different
        }
        score = selector._score_gamma(factor, exposure_map)
        assert 0.0 <= score <= 1.0

    def test_gamma_empty_exposure_map(self, selector):
        factor = {"id": 1, "family": "unknown"}
        score = selector._score_gamma(factor, {})
        assert 0.0 <= score <= 1.0


class TestScoreDelta:
    def test_delta_with_regime_data(self, selector):
        factor = {"id": 1}
        momentum = {}
        regime_data = {"regime_alignment": 0.8}
        score = selector._score_delta(factor, momentum, regime_data)
        assert 0.0 <= score <= 1.0

    def test_delta_without_regime_data(self, selector):
        factor = {"id": 1}
        momentum = {"regime_alignment": 0.7}
        score = selector._score_delta(factor, momentum, None)
        assert 0.0 <= score <= 1.0

    def test_delta_low_alignment(self, selector):
        factor = {"id": 1}
        momentum = {"regime_alignment": 0.0}
        score = selector._score_delta(factor, momentum, None)
        assert 0.0 <= score <= 1.0

    def test_delta_no_data(self, selector):
        factor = {"id": 1}
        score = selector._score_delta(factor, {}, None)
        assert 0.0 <= score <= 1.0
        assert 0.3 <= score <= 0.5  # Default neutral ~0.3775

# ══════════════════════════════════════════════════════════════════
# Score and Rank
# ══════════════════════════════════════════════════════════════════


class TestScoreAndRank:
    def test_empty_factors(self, selector):
        ranked = selector.score_and_rank(pool="nonexistent")
        assert ranked == []

    def test_score_and_rank_basic(self, sample_factors, selector):
        ranked = selector.score_and_rank(pool="hs300")
        assert len(ranked) > 0
        # Should be sorted by composite_score descending
        for i in range(len(ranked) - 1):
            assert ranked[i]["composite_score"] >= ranked[i + 1]["composite_score"]

    def test_score_and_rank_returns_required_fields(self, sample_factors, selector):
        ranked = selector.score_and_rank(pool="hs300")
        for r in ranked:
            assert "id" in r
            assert "expression" in r
            assert "family" in r
            assert "pool" in r
            assert "alpha_score" in r
            assert "beta_score" in r
            assert "gamma_score" in r
            assert "delta_score" in r
            assert "composite_score" in r
            assert "reason" in r

    def test_score_and_rank_top_k(self, sample_factors, selector):
        ranked = selector.score_and_rank(pool="hs300", top_k=2)
        assert len(ranked) <= 2

    def test_score_and_rank_dedup_by_family(self, sample_factors, selector):
        # Add many factors from same family
        manager = sample_factors
        for i in range(20):
            manager.add_factor({
                "expression": f"rank(close / open) * {i}",
                "family": "momentum",
                "pool": "hs300",
                "offline_rank_ic": 0.05,
                "offline_ic_ir": 0.4,
            })
        ranked = selector.score_and_rank(pool="hs300")
        # Count momentum factors
        momentum_count = sum(1 for r in ranked if r["family"] == "momentum")
        assert momentum_count <= selector.config.top_k // 10 + 1

    def test_score_and_rank_with_momentum_data(self, sample_factors, selector):
        momentum_data = [
            {"factor_id": 1, "factor_expression": "rank(close / open)", "ic_20d": 0.08, "ic_velocity": 0.003,
             "ic_sharpe_60d": 1.2, "conviction_score": 0.8, "regime_alignment": 0.7,
             "cusum_stat": 1.0, "decay_slope": 0.0, "half_life_recent": 30.0,
             "ic_acceleration": 0.0001, "ic_win_trend": 0.6},
        ]
        ranked = selector.score_and_rank(pool="hs300", momentum_data=momentum_data)
        assert len(ranked) > 0

    def test_score_and_rank_with_regime_data(self, sample_factors, selector):
        regime_data = {"regime_alignment": 0.9}
        ranked = selector.score_and_rank(pool="hs300", regime_data=regime_data)
        assert len(ranked) > 0

    def test_score_and_rank_reason_strings(self, sample_factors, selector):
        ranked = selector.score_and_rank(pool="hs300")
        for r in ranked:
            assert isinstance(r["reason"], str)
            assert len(r["reason"]) > 0

    def test_score_and_rank_all_pools(self, sample_factors, selector):
        ranked = selector.score_and_rank(pool=None)
        assert len(ranked) > 0


# ══════════════════════════════════════════════════════════════════
# Dedup by Family
# ══════════════════════════════════════════════════════════════════


class TestDedupByFamily:
    def test_dedup_empty(self, selector):
        result = selector._dedup_by_family([])
        assert result == []

    def test_dedup_single_family(self, selector):
        scored = [
            {"family": "momentum", "composite_score": 0.9, "id": 1},
            {"family": "momentum", "composite_score": 0.8, "id": 2},
            {"family": "momentum", "composite_score": 0.7, "id": 3},
        ]
        result = selector._dedup_by_family(scored)
        # top_k=10, max_per_family=1, so only 1 momentum factor
        assert len(result) == 1
        assert result[0]["id"] == 1

    def test_dedup_multiple_families(self, selector):
        scored = [
            {"family": "momentum", "composite_score": 0.9, "id": 1},
            {"family": "liquidity", "composite_score": 0.8, "id": 2},
            {"family": "quality", "composite_score": 0.7, "id": 3},
        ]
        result = selector._dedup_by_family(scored)
        assert len(result) == 3

    def test_dedup_preserves_order(self, selector):
        scored = [
            {"family": "momentum", "composite_score": 0.5, "id": 1},
            {"family": "momentum", "composite_score": 0.9, "id": 2},
            {"family": "momentum", "composite_score": 0.7, "id": 3},
        ]
        result = selector._dedup_by_family(scored)
        # First one encountered wins
        assert result[0]["id"] == 1

    def test_dedup_with_custom_top_k(self, selector):
        selector.config.top_k = 20
        scored = [{"family": f"fam{i}", "composite_score": 1.0, "id": i} for i in range(20)]
        result = selector._dedup_by_family(scored)
        assert len(result) == 20


# ══════════════════════════════════════════════════════════════════
# Score Single Factor
# ══════════════════════════════════════════════════════════════════


class TestScoreSingle:
    def test_score_single_basic(self, selector):
        factor = {"id": 1, "expression": "rank(close/open)", "family": "momentum",
                  "pool": "hs300", "offline_rank_ic": 0.05, "offline_ic_ir": 0.4}
        result = selector._score_single(factor, {}, {}, None)
        assert result["id"] == 1
        assert 0.0 <= result["alpha_score"] <= 1.0
        assert 0.0 <= result["beta_score"] <= 1.0
        assert 0.0 <= result["gamma_score"] <= 1.0
        assert 0.0 <= result["delta_score"] <= 1.0
        assert 0.0 <= result["composite_score"] <= 1.0
        assert isinstance(result["reason"], str)

    def test_score_single_with_momentum(self, selector):
        factor = {"id": 1, "expression": "rank(close/open)", "family": "momentum",
                  "pool": "hs300", "offline_rank_ic": 0.08, "offline_ic_ir": 0.6}
        momentum = {"ic_20d": 0.06, "ic_velocity": 0.002, "ic_sharpe_60d": 1.0,
                    "conviction_score": 0.7, "regime_alignment": 0.8}
        result = selector._score_single(factor, {1: momentum}, {}, None)
        assert result["composite_score"] > 0.3

    def test_score_single_weak_factor(self, selector):
        factor = {"id": 1, "expression": "rank(bad)", "family": "unknown",
                  "pool": "hs300", "offline_rank_ic": 0.0, "offline_ic_ir": 0.0}
        result = selector._score_single(factor, {}, {}, None)
        assert result["composite_score"] >= 0.0


# ══════════════════════════════════════════════════════════════════
# Build Momentum Map
# ══════════════════════════════════════════════════════════════════


class TestBuildMomentumMap:
    def test_build_momentum_map_none(self, selector):
        result = selector._build_momentum_map(None)
        assert result == {}

    def test_build_momentum_map_empty(self, selector):
        result = selector._build_momentum_map([])
        assert result == {}


# ══════════════════════════════════════════════════════════════════
# Load Exposure Map
# ══════════════════════════════════════════════════════════════════


class TestLoadExposureMap:
    def test_load_exposure_map_empty(self, selector):
        result = selector._load_exposure_map([])
        assert result == {}

    def test_load_exposure_map_no_exposures(self, selector, manager):
        factors = [{"id": 1}, {"id": 2}]
        result = selector._load_exposure_map(factors)
        assert result == {}
