"""
Tests for Factor Governor package.

Fixtures (temp_db, config, governor_db, mock_provider, mock_expr_utils,
populated_momentum_db, populated_atlas_db, mock_price_df) live in
root tests/conftest.py.
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest


class TestGovernorDB:
    def test_init_schema(self, governor_db):
        with governor_db._get_conn() as conn:
            tables = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        table_names = [t[0] for t in tables]
        assert "regime_entries" in table_names
        assert "atlas_entries" in table_names
        assert "momentum_entries" in table_names
        assert "lifecycle_entries" in table_names
        assert "capacity_entries" in table_names
        assert "ensemble_entries" in table_names
        assert "poison_logs" in table_names

    def test_insert_and_get_regime(self, governor_db):
        governor_db.insert_regime(
            "2024-01-01", "hs300",
            trend=0.5, volatility=0.3, liquidity=0.7,
            style=0.1, size=-0.2, dispersion=0.4,
            regime_cluster=3,
        )
        rows = governor_db.get_regimes("hs300")
        assert len(rows) == 1
        assert rows[0]["regime_cluster"] == 3

    def test_insert_regime_batch(self, governor_db):
        rows = [
            {"trade_date": "2024-01-01", "pool": "hs300",
             "trend": 0.5, "volatility": 0.3, "liquidity": 0.7,
             "style": 0.1, "size": -0.2, "dispersion": 0.4, "regime_cluster": 1},
            {"trade_date": "2024-01-02", "pool": "hs300",
             "trend": 0.6, "volatility": 0.4, "liquidity": 0.8,
             "style": 0.2, "size": -0.1, "dispersion": 0.5, "regime_cluster": 2},
        ]
        governor_db.insert_regime_batch(rows)
        result = governor_db.get_regimes("hs300")
        assert len(result) == 2

    def test_atlas_entries(self, governor_db):
        governor_db.insert_atlas_entry(
            "rank(close/ts_mean(close,20))", "hs300", 0,
            ic_mean=0.05, ic_ir=0.7, ic_win_rate=0.65,
        )
        rows = governor_db.get_atlas_for_factor("rank(close/ts_mean(close,20))", "hs300")
        assert len(rows) == 1
        assert rows[0]["ic_ir"] == 0.7

    def test_momentum_entries(self, governor_db):
        governor_db.insert_momentum(
            "factor_1", "hs300", "2024-01-01",
            ic_20d=0.04, ic_velocity=0.002, ic_acceleration=0.0001,
            ic_sharpe_60d=0.8, ic_win_trend=0.6, regime_alignment=0.85,
            cusum_stat=1.2, decay_slope=-0.001, half_life_recent=30.0,
            conviction_score=0.75,
        )
        mom = governor_db.get_momentum("factor_1", "hs300")
        assert len(mom) == 1

    def test_lifecycle_entries(self, governor_db):
        governor_db.insert_lifecycle("factor1", "hs300", "growth")
        lifecycle = governor_db.get_lifecycle("factor1", "hs300")
        assert len(lifecycle) == 1
        assert lifecycle[0]["stage"] == "growth"

    def test_find_permanent_factors(self, governor_db):
        governor_db.insert_atlas_entry(
            "permanent_factor", "hs300", 0,
            ic_mean=0.06, ic_ir=0.6, ic_win_rate=0.65,
        )
        permanent = governor_db.find_permanent_factors(min_ic_ir=0.5, min_win_rate=0.6)
        assert len(permanent) == 1


class TestConfig:
    def test_default_config(self):
        from qsearch.pipeline.governor.config import GovernorConfig
        c = GovernorConfig()
        assert len(c.pools) == 4
        assert c.rolling_window == 60

    def test_custom_config(self):
        from qsearch.pipeline.governor.config import GovernorConfig
        c = GovernorConfig(pools=["csi500"], rolling_window=30)
        assert c.pools == ["csi500"]


class TestRegimeComputer:
    @pytest.fixture
    def mock_provider(self):
        from qsearch.pipeline.governor.data_provider import GovernorDataProvider
        return GovernorDataProvider(data_dir="data")

    def test_compute_regime_vectors(self, mock_provider):
        from qsearch.pipeline.governor.regime_atlas import RegimeComputer
        computer = RegimeComputer(mock_provider)
        vectors, dates = computer.compute_regime_vectors("hs300", "2024-01-01", "2024-12-31")
        assert len(vectors) > 0
        assert vectors.shape[1] == 6

    def test_normalize_vectors(self):
        from qsearch.pipeline.governor.regime_atlas import RegimeComputer
        computer = RegimeComputer(None)
        vectors = np.random.randn(100, 6) * 2 + 5
        normalized = computer._normalize_vectors(vectors)
        assert normalized.min() >= 0.0
        assert normalized.max() <= 1.0


class TestRegimeClusterer:
    def test_fit_and_predict(self):
        from qsearch.pipeline.governor.regime_atlas import RegimeClusterer
        clusterer = RegimeClusterer(n_clusters=5)
        vectors = np.random.rand(200, 6)
        labels = clusterer.fit(vectors)
        assert len(labels) == 200
        assert len(np.unique(labels)) > 1


class TestBreakDetector:
    def test_no_break_normal(self):
        from qsearch.pipeline.governor.factor_momentum import BreakDetector
        detector = BreakDetector()
        series = np.random.normal(0.03, 0.05, 100)
        broken, stat, point = detector.detect_structural_break(series)
        assert isinstance(broken, bool)

    def test_break_on_shift(self):
        from qsearch.pipeline.governor.factor_momentum import BreakDetector
        detector = BreakDetector()
        series = np.concatenate([
            np.random.normal(0.05, 0.02, 50),
            np.random.normal(-0.03, 0.02, 50),
        ])
        broken, stat, point = detector.detect_structural_break(series)
        assert broken is True or stat > 0


class TestCoverageAnalyzer:
    def test_find_gaps(self, temp_db):
        from qsearch.pipeline.governor.config import GovernorConfig
        from qsearch.pipeline.governor.frontier_miner import CoverageAnalyzer
        from qsearch.pipeline.governor.governor_db import GovernorDB

        db = GovernorDB(temp_db)
        db.init_schema()
        config = GovernorConfig(k_regimes=5)
        analyzer = CoverageAnalyzer(db, config)
        gaps = analyzer.find_coverage_gaps()
        assert isinstance(gaps, list)


class TestDataDimensionProposer:
    def test_propose_rankings(self, temp_db):
        from qsearch.pipeline.governor.config import GovernorConfig
        from qsearch.pipeline.governor.frontier_miner import DataDimensionProposer
        from qsearch.pipeline.governor.governor_db import GovernorDB

        db = GovernorDB(temp_db)
        db.init_schema()
        config = GovernorConfig()
        proposer = DataDimensionProposer(db, config)
        rankings = proposer.rank_dimensions_by_roi()
        assert len(rankings) > 0


class TestConvictionFilter:
    @pytest.fixture
    def setup(self, temp_db):
        from qsearch.pipeline.governor.config import GovernorConfig
        from qsearch.pipeline.governor.governor_db import GovernorDB

        db = GovernorDB(temp_db)
        db.init_schema()
        config = GovernorConfig()
        for i in range(5):
            db.insert_momentum(
                f"factor_{i}", "hs300", "2024-06-01",
                ic_20d=0.04, ic_velocity=0.002, ic_acceleration=0.0,
                ic_sharpe_60d=0.6, ic_win_trend=0.6,
                regime_alignment=0.7 + i * 0.05,
                cusum_stat=1.5, decay_slope=0.0, half_life_recent=25.0,
                conviction_score=0.65 + i * 0.05,
            )
        return db, config

    def test_evaluate(self, setup):
        db, config = setup
        from qsearch.pipeline.governor.adaptive_ensemble import ConvictionFilter
        cf = ConvictionFilter(db, config)
        score = cf.evaluate("hs300")
        assert 0.0 <= score <= 1.0


class TestCapacityModel:
    def test_estimate_capacity(self):
        from qsearch.pipeline.governor.adaptive_ensemble import CapacityModel
        model = CapacityModel()
        cap = model.estimate_capacity("hs300")
        assert "max_aum" in cap

    def test_filter(self):
        from qsearch.pipeline.governor.adaptive_ensemble import CapacityModel
        model = CapacityModel()
        df = pd.DataFrame({"stock_code": ["000001", "000002"], "amount": [1e8, 1e7]})
        filtered = model.filter_by_capacity(df)
        assert isinstance(filtered, pd.DataFrame)


class TestPoisonGuard:
    def test_market_healthy(self, temp_db):
        from qsearch.pipeline.governor.adaptive_ensemble import PoisonGuard
        from qsearch.pipeline.governor.config import GovernorConfig
        from qsearch.pipeline.governor.governor_db import GovernorDB

        db = GovernorDB(temp_db)
        db.init_schema()
        config = GovernorConfig()
        for i in range(5):
            db.insert_momentum(
                f"factor_{i}", "hs300", "2024-06-01",
                ic_20d=0.04, ic_velocity=0.002, ic_acceleration=0.0,
                ic_sharpe_60d=0.6, ic_win_trend=0.6,
                regime_alignment=0.7, cusum_stat=1.5,
                decay_slope=0.0, half_life_recent=25.0,
                conviction_score=0.7,
            )
        pg = PoisonGuard(db, config)
        broken, reason = pg.is_market_broken("hs300")
        assert broken is False


class TestAdaptiveEnsemble:
    @pytest.fixture
    def setup(self, temp_db):
        from qsearch.pipeline.governor.config import GovernorConfig
        from qsearch.pipeline.governor.data_provider import GovernorDataProvider
        from qsearch.pipeline.governor.expression_utils import ExpressionUtils
        from qsearch.pipeline.governor.governor_db import GovernorDB

        db = GovernorDB(temp_db)
        db.init_schema()
        config = GovernorConfig(min_conviction=0.3)
        for i in range(8):
            db.insert_momentum(
                f"factor_{i}", "hs300", "2024-06-01",
                ic_20d=0.02 + i * 0.015,
                ic_velocity=0.001 * (i - 3),
                ic_acceleration=0.0,
                ic_sharpe_60d=0.3 + i * 0.08,
                ic_win_trend=0.5 + i * 0.04,
                regime_alignment=0.5 + i * 0.06,
                cusum_stat=1.0 + i * 0.3,
                decay_slope=0.0, half_life_recent=25.0,
                conviction_score=0.5 + i * 0.05,
            )
        dp = GovernorDataProvider()
        expr = ExpressionUtils()
        return db, config, dp, expr

    def test_generate_signal(self, setup):
        db, config, dp, expr = setup
        from qsearch.pipeline.governor.adaptive_ensemble import AdaptiveEnsemble
        ensemble = AdaptiveEnsemble(db, None, dp, expr, config, version=2)
        signal = ensemble.generate_today_signal("hs300", n_stocks=5)
        assert signal.pool == "hs300"
        assert len(signal.factors_used) > 0


class TestFactorSelector:
    @pytest.fixture
    def setup(self, temp_db):
        from qsearch.pipeline.governor.config import GovernorConfig
        from qsearch.pipeline.governor.governor_db import GovernorDB

        db = GovernorDB(temp_db)
        db.init_schema()
        config = GovernorConfig()
        for i in range(8):
            db.insert_momentum(
                f"factor_{i}", "hs300", "2024-06-01",
                ic_20d=0.03 + i * 0.005, ic_velocity=0.002,
                ic_acceleration=0.0, ic_sharpe_60d=0.5 + i * 0.05,
                ic_win_trend=0.55, regime_alignment=0.7 + i * 0.03,
                cusum_stat=1.0 + i * 0.3, decay_slope=0.0,
                half_life_recent=20.0, conviction_score=0.5 + i * 0.04,
            )
        return db, config

    def test_select_v1(self, setup):
        db, config = setup
        from qsearch.pipeline.governor.adaptive_ensemble import FactorSelector
        selector = FactorSelector(db, None, config)
        result = selector.select_v1_regime_topk("hs300", top_k=3)
        assert len(result) <= 3

    def test_select_v2(self, setup):
        db, config = setup
        from qsearch.pipeline.governor.adaptive_ensemble import FactorSelector
        selector = FactorSelector(db, None, config)
        result = selector.select_v2_anti_redundancy("hs300", top_k=3)
        assert len(result) <= 3

    def test_select_v3(self, setup):
        db, config = setup
        from qsearch.pipeline.governor.adaptive_ensemble import FactorSelector
        selector = FactorSelector(db, None, config)
        result = selector.select_v3_decay_aware("hs300", top_k=3)
        assert len(result) <= 3


class TestMCICalculator:
    def test_marginal_ic(self, temp_db):
        from qsearch.pipeline.governor.config import GovernorConfig
        from qsearch.pipeline.governor.frontier_miner import MCICalculator
        from qsearch.pipeline.governor.governor_db import GovernorDB

        db = GovernorDB(temp_db)
        db.init_schema()
        config = GovernorConfig()
        for i in range(3):
            db.insert_atlas_entry(
                f"factor_{i}", "hs300", 0,
                ic_mean=0.03 + i * 0.01, ic_ir=0.5 + i * 0.1, ic_win_rate=0.6,
            )
        calculator = MCICalculator(db, config)
        result = calculator.marginal_ic_contribution("factor_2", ["factor_0", "factor_1"], "hs300")
        assert result.factor_expression == "factor_2"

    def test_correlation_matrix(self, temp_db):
        from qsearch.pipeline.governor.config import GovernorConfig
        from qsearch.pipeline.governor.frontier_miner import MCICalculator
        from qsearch.pipeline.governor.governor_db import GovernorDB

        db = GovernorDB(temp_db)
        db.init_schema()
        config = GovernorConfig()
        calculator = MCICalculator(db, config)
        report = calculator.correlation_matrix_with_zoo("factor_x", "hs300")
        assert isinstance(report.max_correlation, float)


class TestLifecycleClassifier:
    @pytest.fixture
    def setup(self, temp_db):
        from qsearch.pipeline.governor.config import GovernorConfig
        from qsearch.pipeline.governor.governor_db import GovernorDB

        db = GovernorDB(temp_db)
        db.init_schema()
        config = GovernorConfig(min_observation_days=5)
        for i in range(15):
            db.insert_momentum(
                "test_factor", "hs300", f"2024-01-{i+1:02d}",
                ic_20d=0.04, ic_velocity=0.002, ic_acceleration=0.0001,
                ic_sharpe_60d=0.7, ic_win_trend=0.6, regime_alignment=0.8,
                cusum_stat=1.5, decay_slope=-0.001, half_life_recent=30.0,
                conviction_score=0.7,
            )
        return db, config

    def test_classify(self, setup):
        db, config = setup
        from qsearch.pipeline.governor.factor_momentum import LifecycleClassifier
        classifier = LifecycleClassifier(db, config)
        stage = classifier.classify("test_factor", "hs300")
        assert stage in ["growth", "prime"]

    def test_report(self, setup):
        db, config = setup
        from qsearch.pipeline.governor.factor_momentum import LifecycleClassifier
        classifier = LifecycleClassifier(db, config)
        report = classifier.get_lifecycle_report()
        assert isinstance(report.total_factors, int)
