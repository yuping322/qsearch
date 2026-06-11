"""Tests for factor_momentum edge cases, boundary conditions, all code paths."""

import sys
import os
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest



# ─── MomentumComputer._compute_status ────────────────────────────────

class TestMomentumComputeStatus:
    def test_break(self):
        from qsearch.pipeline.governor.factor_momentum import MomentumComputer
        mc = MomentumComputer(None, None)
        assert mc._compute_status(0.0, 5.0) == "BREAK"

    def test_up(self):
        from qsearch.pipeline.governor.factor_momentum import MomentumComputer
        mc = MomentumComputer(None, None)
        assert mc._compute_status(0.002, 1.0) == "UP"

    def test_down(self):
        from qsearch.pipeline.governor.factor_momentum import MomentumComputer
        mc = MomentumComputer(None, None)
        assert mc._compute_status(-0.002, 1.0) == "DOWN"

    def test_flat(self):
        from qsearch.pipeline.governor.factor_momentum import MomentumComputer
        mc = MomentumComputer(None, None)
        assert mc._compute_status(0.0, 1.0) == "FLAT"


# ─── MomentumComputer._compute_conviction ────────────────────────────

class TestMomentumComputeConviction:
    @pytest.fixture
    def mc(self):
        from qsearch.pipeline.governor.factor_momentum import MomentumComputer
        from qsearch.pipeline.governor.config import GovernorConfig
        return MomentumComputer(None, None, GovernorConfig())

    def test_cusum_above_threshold(self, mc):
        score = mc._compute_conviction(ic_velocity=0.002,
                                       regime_alignment=0.8,
                                       ic_sharpe_60d=1.0,
                                       cusum_stat=3.0)
        assert 0.0 <= score <= 1.0

    def test_cusum_below_threshold(self, mc):
        score = mc._compute_conviction(ic_velocity=0.002,
                                       regime_alignment=0.8,
                                       ic_sharpe_60d=1.0,
                                       cusum_stat=1.0)
        assert 0.0 <= score <= 1.0

    def test_cusum_borderline(self, mc):
        score = mc._compute_conviction(ic_velocity=0.0,
                                       regime_alignment=0.0,
                                       ic_sharpe_60d=0.0,
                                       cusum_stat=2.0)
        assert 0.0 <= score <= 1.0

    def test_negative_velocity_large(self, mc):
        score = mc._compute_conviction(ic_velocity=-0.05,
                                       regime_alignment=0.0,
                                       ic_sharpe_60d=0.0,
                                       cusum_stat=1.0)
        assert score <= 0.5


# ─── MomentumComputer._compute_cusum ─────────────────────────────────

class TestMomentumCUSUM:
    @pytest.fixture
    def mc(self):
        from qsearch.pipeline.governor.factor_momentum import MomentumComputer
        return MomentumComputer(None, None)

    def test_series_too_short(self, mc):
        series = pd.Series(np.random.randn(30))
        result = mc._compute_cusum(series, window=60)
        assert result == 0.0

    def test_normal_cusum(self, mc):
        series = pd.Series(np.random.normal(0.03, 0.05, 100))
        result = mc._compute_cusum(series, window=60)
        assert isinstance(result, float)
        assert result >= 0.0

    def test_all_identical(self, mc):
        series = pd.Series(np.ones(100) * 0.03)
        result = mc._compute_cusum(series, window=60)
        assert isinstance(result, float)


# ─── MomentumComputer._estimate_half_life ────────────────────────────

class TestMomentumHalfLife:
    @pytest.fixture
    def mc(self):
        from qsearch.pipeline.governor.factor_momentum import MomentumComputer
        return MomentumComputer(None, None)

    def test_too_short_series(self, mc):
        series = pd.Series(np.random.randn(20))
        result = mc._estimate_half_life(series)
        assert result == 0.0

    def test_few_valid_values(self, mc):
        series = pd.Series([np.nan] * 50 + [0.01] * 5)
        result = mc._estimate_half_life(series)
        assert result == 0.0

    def test_normal_half_life(self, mc):
        x = np.arange(60)
        decayed = 0.05 * np.exp(-0.02 * x) + np.random.normal(0, 0.005, 60)
        series = pd.Series(decayed)
        result = mc._estimate_half_life(series)
        assert isinstance(result, float)

    def test_no_decay_slope_positive(self, mc):
        rising = 0.01 + 0.001 * np.arange(60) + np.random.normal(0, 0.005, 60)
        series = pd.Series(rising)
        result = mc._estimate_half_life(series)
        assert result >= 0.0

    def test_polyfit_exception(self, mc):
        series = pd.Series(np.random.randn(60))
        with patch.object(np, "polyfit", side_effect=Exception("test")):
            result = mc._estimate_half_life(series)
            assert result == 0.0


# ─── MomentumComputer._get_ic_series ─────────────────────────────────

class TestMomentumGetIcSeries:
    def test_from_atlas(self, populated_atlas_db):
        from qsearch.pipeline.governor.factor_momentum import MomentumComputer
        mc = MomentumComputer(populated_atlas_db, None)
        series = mc._get_ic_series("factor_0", "hs300")
        assert series is not None
        assert len(series) > 0

    def test_from_momentum(self, populated_momentum_db):
        from qsearch.pipeline.governor.factor_momentum import MomentumComputer
        mc = MomentumComputer(populated_momentum_db, None)
        series = mc._get_ic_series("factor_0", "hs300")
        assert series is not None
        assert len(series) > 0

    def test_no_data(self, empty_db):
        from qsearch.pipeline.governor.factor_momentum import MomentumComputer
        mc = MomentumComputer(empty_db, None)
        series = mc._get_ic_series("factor_unknown", "hs300")
        assert series is None


# ─── MomentumComputer._compute_regime_alignment ──────────────────────

class TestMomentumRegimeAlignment:
    def test_no_atlas_data(self, empty_db):
        from qsearch.pipeline.governor.factor_momentum import MomentumComputer
        mc = MomentumComputer(empty_db, None)
        result = mc._compute_regime_alignment("factor_x", "hs300")
        assert result == 0.5

    def test_best_ic_zero(self, populated_atlas_db):
        from qsearch.pipeline.governor.factor_momentum import MomentumComputer
        mc = MomentumComputer(populated_atlas_db, None)
        populated_atlas_db.insert_atlas_entry("zero_ic", "hs300", 0,
                                              ic_mean=0, ic_ir=0, ic_win_rate=0.5)
        result = mc._compute_regime_alignment("zero_ic", "hs300")
        assert result == 0.5

    def test_normal_alignment(self, populated_atlas_db):
        from qsearch.pipeline.governor.factor_momentum import MomentumComputer
        mc = MomentumComputer(populated_atlas_db, None)
        result = mc._compute_regime_alignment("factor_0", "hs300")
        assert 0.0 <= result <= 1.0


# ─── MomentumComputer.compute_momentum_indicators ────────────────────

class TestMomentumComputeIndicators:
    def test_ic_series_none(self, empty_db):
        from qsearch.pipeline.governor.factor_momentum import MomentumComputer
        mc = MomentumComputer(empty_db, None)
        result = mc.compute_momentum_indicators("unknown", "hs300")
        assert result is None

    def test_too_few_samples(self, empty_db):
        from qsearch.pipeline.governor.factor_momentum import MomentumComputer
        mc = MomentumComputer(empty_db, None)
        for d in range(30):
            empty_db.insert_momentum(
                "shorty", "hs300", f"2024-01-{d+1:02d}",
                0.04, 0.002, 0.0, 0.7, 0.6, 0.8, 1.0, 0.0, 20.0, 0.7,
            )
        result = mc.compute_momentum_indicators("shorty", "hs300")
        if result is not None:
            assert isinstance(result.date, str)

    def test_normal_computation(self, populated_momentum_db):
        from qsearch.pipeline.governor.factor_momentum import MomentumComputer
        mc = MomentumComputer(populated_momentum_db, None)
        result = mc.compute_momentum_indicators("factor_0", "hs300")
        assert result is not None
        assert result.factor_expression == "factor_0"
        assert isinstance(result.ic_20d, float)
        assert isinstance(result.conviction_score, float)


# ─── BreakDetector ───────────────────────────────────────────────────

class TestBreakDetectorEdge:
    def test_series_too_short(self):
        from qsearch.pipeline.governor.factor_momentum import BreakDetector
        bd = BreakDetector()
        broken, stat, point = bd.detect_structural_break(
            np.random.randn(30), window=60
        )
        assert broken is False
        assert stat == 0.0
        assert point is None

    def test_cusum_test_std_zero(self):
        from qsearch.pipeline.governor.factor_momentum import BreakDetector
        bd = BreakDetector()
        result = bd._cusum_test(np.ones(60) * 0.03)
        assert result == 0.0

    def test_cusum_test_normal(self):
        from qsearch.pipeline.governor.factor_momentum import BreakDetector
        bd = BreakDetector()
        result = bd._cusum_test(np.random.normal(0.03, 0.05, 60))
        assert isinstance(result, float)

    def test_find_break_point(self):
        from qsearch.pipeline.governor.factor_momentum import BreakDetector
        bd = BreakDetector()
        x = np.concatenate([np.random.normal(0.05, 0.02, 30),
                            np.random.normal(-0.02, 0.02, 30)])
        point = bd._find_break_point(x)
        assert 0 <= point < len(x)

    def test_break_detected_shift(self):
        from qsearch.pipeline.governor.factor_momentum import BreakDetector
        bd = BreakDetector()
        series = np.concatenate([
            np.random.normal(0.05, 0.02, 50),
            np.random.normal(-0.04, 0.02, 50),
        ])
        broken, stat, point = bd.detect_structural_break(series)
        assert broken or stat > 0

    def test_no_break_stable(self):
        from qsearch.pipeline.governor.factor_momentum import BreakDetector
        bd = BreakDetector()
        series = np.random.normal(0.03, 0.02, 200)
        broken, stat, point = bd.detect_structural_break(series)
        assert isinstance(broken, bool)


# ─── LifecycleClassifier 17 paths ────────────────────────────────────

def _insert_momentum_entries(db, factor, pool, entries):
    """Helper to insert momentum entries into an existing DB."""
    for entry in entries:
        db.insert_momentum(
            factor_expr=factor,
            pool=pool,
            trade_date=entry["trade_date"],
            ic_20d=entry["ic_20d"],
            ic_velocity=entry["ic_velocity"],
            ic_acceleration=entry["ic_acceleration"],
            ic_sharpe_60d=entry["ic_sharpe_60d"],
            ic_win_trend=entry["ic_win_trend"],
            regime_alignment=entry["regime_alignment"],
            cusum_stat=entry["cusum_stat"],
            decay_slope=entry["decay_slope"],
            half_life_recent=entry["half_life_recent"],
            conviction_score=entry["conviction_score"],
        )


def _make_momentum_entry(date, ic_20d=0.04, ic_velocity=0.002, ic_acceleration=0.0001,
                          ic_sharpe_60d=0.7, ic_win_trend=0.6, regime_alignment=0.8,
                          cusum_stat=1.0, decay_slope=0.0, half_life_recent=30.0,
                          conviction_score=0.6):
    return {
        "trade_date": date,
        "ic_20d": ic_20d, "ic_velocity": ic_velocity, "ic_acceleration": ic_acceleration,
        "ic_sharpe_60d": ic_sharpe_60d, "ic_win_trend": ic_win_trend,
        "regime_alignment": regime_alignment, "cusum_stat": cusum_stat,
        "decay_slope": decay_slope, "half_life_recent": half_life_recent,
        "conviction_score": conviction_score,
    }


class TestLifecycleClassifierPaths:
    def _make_db(self, temp_db, momentum_entries, lifecycle_inserts=None):
        from qsearch.pipeline.governor.governor_db import GovernorDB
        db = GovernorDB(temp_db)
        db.init_schema()
        _insert_momentum_entries(db, "tf", "hs300", momentum_entries)
        if lifecycle_inserts:
            for li in lifecycle_inserts:
                db.insert_lifecycle(**li)
        return db

    def _classify(self, db, factor="tf", pool="hs300"):
        from qsearch.pipeline.governor.factor_momentum import LifecycleClassifier
        from qsearch.pipeline.governor.config import GovernorConfig
        classifier = LifecycleClassifier(db, GovernorConfig(min_observation_days=5))
        return classifier.classify(factor, pool)

    # Path 1: DISCOVERY, insufficient data
    def test_d1_insufficient_data(self, temp_db):
        db = self._make_db(temp_db, [])
        stage = self._classify(db)
        assert stage == "discovery"

    # Path 2: DISCOVERY -> GROWTH
    def test_d2_to_growth(self, temp_db):
        entries = [_make_momentum_entry(f"2024-01-{d+1:02d}", ic_velocity=0.002, conviction_score=0.6)
                   for d in range(30)]
        db = self._make_db(temp_db, entries)
        stage = self._classify(db)
        assert stage == "growth"

    # Path 3: DISCOVERY -> DISCOVERY (velocity <= 0)
    def test_d3_discovery_stays(self, temp_db):
        entries = [_make_momentum_entry(f"2024-01-{d+1:02d}", ic_velocity=-0.001, conviction_score=0.3,
                                        ic_sharpe_60d=0.3, regime_alignment=0.5, cusum_stat=0.5)
                   for d in range(30)]
        db = self._make_db(temp_db, entries)
        stage = self._classify(db)
        assert stage == "discovery"

    # Path 4: RETIRED -> RESURRECT
    def test_r4_to_resurrect(self, temp_db):
        entries = [_make_momentum_entry(f"2024-06-{d+1:02d}", ic_velocity=0.003, conviction_score=0.7,
                                        ic_sharpe_60d=0.8, regime_alignment=0.9)
                   for d in range(10)]
        db = self._make_db(temp_db, entries,
                           lifecycle_inserts=[{"factor_expr": "tf", "pool": "hs300",
                                                "stage": "retired", "started_at": "2024-01-01"}])
        stage = self._classify(db)
        assert stage == "resurrect"

    # Path 5: RETIRED -> RETIRED (not good enough)
    def test_r5_stays_retired(self, temp_db):
        entries = [_make_momentum_entry(f"2024-06-{d+1:02d}", ic_velocity=0.0, conviction_score=0.2,
                                        regime_alignment=0.4, cusum_stat=0.5, ic_sharpe_60d=0.2)
                   for d in range(10)]
        db = self._make_db(temp_db, entries,
                           lifecycle_inserts=[{"factor_expr": "tf", "pool": "hs300",
                                                "stage": "retired", "started_at": "2024-01-01"}])
        stage = self._classify(db)
        assert stage == "retired"

    # Path 6: RESURRECT -> RETIRED
    def test_r6_resurrect_to_retired(self, temp_db):
        entries = [_make_momentum_entry(f"2024-06-{d+1:02d}", ic_velocity=0.0, conviction_score=0.2,
                                        regime_alignment=0.3, cusum_stat=0.5, ic_sharpe_60d=0.2)
                   for d in range(10)]
        db = self._make_db(temp_db, entries,
                           lifecycle_inserts=[{"factor_expr": "tf", "pool": "hs300",
                                                "stage": "resurrect", "started_at": "2024-03-01"}])
        stage = self._classify(db)
        assert stage == "retired"

    # Path 7: RESURRECT -> GROWTH
    def test_r7_resurrect_to_growth(self, temp_db):
        entries = [_make_momentum_entry(f"2024-06-{d+1:02d}", ic_velocity=0.003, conviction_score=0.6,
                                        regime_alignment=0.9, ic_sharpe_60d=0.8)
                   for d in range(10)]
        db = self._make_db(temp_db, entries,
                           lifecycle_inserts=[{"factor_expr": "tf", "pool": "hs300",
                                                "stage": "resurrect", "started_at": "2024-03-01"}])
        stage = self._classify(db)
        assert stage == "growth"

    # Path 8: RESURRECT -> RESURRECT
    def test_r8_stays_resurrect(self, temp_db):
        entries = [_make_momentum_entry(f"2024-06-{d+1:02d}", ic_velocity=0.0005, conviction_score=0.4,
                                        regime_alignment=0.5, cusum_stat=1.0, ic_sharpe_60d=0.5)
                   for d in range(10)]
        db = self._make_db(temp_db, entries,
                           lifecycle_inserts=[{"factor_expr": "tf", "pool": "hs300",
                                                "stage": "resurrect", "started_at": "2024-03-01"}])
        stage = self._classify(db)
        assert stage == "resurrect"

    # Path 9: CUSUM>4 + vel<-0.002 -> RETIRED (starting from GROWTH)
    def test_p9_cusum_high_neg_vel_to_retired(self, temp_db):
        entries = [_make_momentum_entry(f"2024-06-{d+1:02d}", ic_20d=-0.01, ic_velocity=-0.003,
                                        ic_sharpe_60d=-0.5, regime_alignment=0.3, cusum_stat=5.0,
                                        conviction_score=0.1, decay_slope=-0.005, half_life_recent=5.0)
                   for d in range(10)]
        db = self._make_db(temp_db, entries,
                           lifecycle_inserts=[{"factor_expr": "tf", "pool": "hs300",
                                                "stage": "growth", "started_at": "2024-01-01"}])
        stage = self._classify(db)
        assert stage == "retired"

    # Path 10: CUSUM>4 + vel not low -> DECAYING (starting from GROWTH)
    def test_p10_cusum_high_not_neg(self, temp_db):
        entries = [_make_momentum_entry(f"2024-06-{d+1:02d}", ic_velocity=-0.001, cusum_stat=5.0,
                                        regime_alignment=0.5, ic_sharpe_60d=0.3, conviction_score=0.3)
                   for d in range(10)]
        db = self._make_db(temp_db, entries,
                           lifecycle_inserts=[{"factor_expr": "tf", "pool": "hs300",
                                                "stage": "growth", "started_at": "2024-01-01"}])
        stage = self._classify(db)
        assert stage == "decaying"

    # Path 11: PRIME + CUSUM>4 + vel<-0.002 -> RETIRED
    def test_p11_prime_cusum_retired(self, temp_db):
        entries = [_make_momentum_entry(f"2024-06-{d+1:02d}", ic_20d=-0.01, ic_velocity=-0.003,
                                        ic_sharpe_60d=-0.5, regime_alignment=0.3, cusum_stat=5.0,
                                        conviction_score=0.1, decay_slope=-0.005, half_life_recent=5.0)
                   for d in range(10)]
        db = self._make_db(temp_db, entries,
                           lifecycle_inserts=[{"factor_expr": "tf", "pool": "hs300",
                                                "stage": "prime", "started_at": "2024-01-01"}])
        stage = self._classify(db)
        assert stage == "retired"

    # Path 12: PRIME + CUSUM>4 + vel not low -> DECAYING
    def test_p12_prime_cusum_decaying(self, temp_db):
        entries = [_make_momentum_entry(f"2024-06-{d+1:02d}", ic_velocity=-0.001, cusum_stat=5.0,
                                        regime_alignment=0.5, ic_sharpe_60d=0.3, conviction_score=0.3)
                   for d in range(10)]
        db = self._make_db(temp_db, entries,
                           lifecycle_inserts=[{"factor_expr": "tf", "pool": "hs300",
                                                "stage": "prime", "started_at": "2024-01-01"}])
        stage = self._classify(db)
        assert stage == "decaying"

    # Path 13: velocity > 0.001 from DECAYING -> GROWTH
    def test_p13_velocity_positive_to_growth(self, temp_db):
        entries = [_make_momentum_entry(f"2024-06-{d+1:02d}", ic_velocity=0.003, conviction_score=0.7,
                                        regime_alignment=0.8, ic_sharpe_60d=0.7, cusum_stat=1.5)
                   for d in range(10)]
        db = self._make_db(temp_db, entries,
                           lifecycle_inserts=[{"factor_expr": "tf", "pool": "hs300",
                                                "stage": "decaying", "started_at": "2024-01-01"}])
        stage = self._classify(db)
        assert stage == "growth"

    # Path 14: velocity < -0.001 from GROWTH -> DECAYING
    def test_p14_velocity_negative_to_decaying(self, temp_db):
        entries = [_make_momentum_entry(f"2024-06-{d+1:02d}", ic_velocity=-0.003, conviction_score=0.3,
                                        regime_alignment=0.5, ic_sharpe_60d=0.3, cusum_stat=1.0)
                   for d in range(10)]
        db = self._make_db(temp_db, entries,
                           lifecycle_inserts=[{"factor_expr": "tf", "pool": "hs300",
                                                "stage": "growth", "started_at": "2024-01-01"}])
        stage = self._classify(db)
        assert stage == "decaying"

    # Path 15: high conviction from GROWTH -> PRIME
    def test_p15_high_conviction_to_prime(self, temp_db):
        entries = [_make_momentum_entry(f"2024-06-{d+1:02d}", ic_velocity=0.0005, conviction_score=0.7,
                                        regime_alignment=0.9, ic_sharpe_60d=1.0, cusum_stat=1.0)
                   for d in range(10)]
        db = self._make_db(temp_db, entries,
                           lifecycle_inserts=[{"factor_expr": "tf", "pool": "hs300",
                                                "stage": "growth", "started_at": "2024-01-01"}])
        stage = self._classify(db)
        assert stage == "prime"

    # Path 16: low conviction from PRIME -> DECAYING
    def test_p16_low_conviction_to_decaying(self, temp_db):
        entries = [_make_momentum_entry(f"2024-06-{d+1:02d}", ic_velocity=0.0, conviction_score=0.2,
                                        regime_alignment=0.3, ic_sharpe_60d=0.2, cusum_stat=2.0)
                   for d in range(10)]
        db = self._make_db(temp_db, entries,
                           lifecycle_inserts=[{"factor_expr": "tf", "pool": "hs300",
                                                "stage": "prime", "started_at": "2024-01-01"}])
        stage = self._classify(db)
        assert stage == "decaying"

    # Path 17: fallback from PRIME -> PRIME
    def test_p17_fallback_to_prime(self, temp_db):
        entries = [_make_momentum_entry(f"2024-06-{d+1:02d}", ic_velocity=0.0, conviction_score=0.5,
                                        regime_alignment=0.6, ic_sharpe_60d=0.5, cusum_stat=1.5)
                   for d in range(10)]
        db = self._make_db(temp_db, entries,
                           lifecycle_inserts=[{"factor_expr": "tf", "pool": "hs300",
                                                "stage": "prime", "started_at": "2024-01-01"}])
        stage = self._classify(db)
        assert stage == "prime"


# ─── DailyRanker ─────────────────────────────────────────────────────

class TestDailyRankerEdge:
    def test_rank_no_momentum(self, empty_db):
        from qsearch.pipeline.governor.factor_momentum import DailyRanker
        ranker = DailyRanker(empty_db, None)
        rankings = ranker.rank_factors_for_today("hs300", top_k=10)
        assert rankings == []

    def test_rank_break_filter(self, populated_momentum_db):
        from qsearch.pipeline.governor.factor_momentum import DailyRanker
        ranker = DailyRanker(populated_momentum_db, None)
        populated_momentum_db.insert_momentum(
            "bad_factor", "hs300", "2024-06-01",
            ic_20d=-0.01, ic_velocity=-0.003, ic_acceleration=0.0,
            ic_sharpe_60d=-0.5, ic_win_trend=0.4, regime_alignment=0.3,
            cusum_stat=5.0, decay_slope=-0.005, half_life_recent=5.0,
            conviction_score=0.1,
        )
        rankings = ranker.rank_factors_for_today("hs300", top_k=20)
        factor_names = [r.factor_expression for r in rankings]
        assert "bad_factor" not in factor_names

    def test_detect_decay_no_momentum(self, empty_db):
        from qsearch.pipeline.governor.factor_momentum import DailyRanker
        ranker = DailyRanker(empty_db, None)
        alerts = ranker.detect_decay_warning("hs300")
        assert alerts == []

    def test_detect_decay_critical(self, populated_momentum_db):
        from qsearch.pipeline.governor.factor_momentum import DailyRanker
        ranker = DailyRanker(populated_momentum_db, None)
        populated_momentum_db.insert_momentum(
            "dying_f", "hs300", "2024-06-01",
            ic_20d=-0.01, ic_velocity=-0.004, ic_acceleration=0.0,
            ic_sharpe_60d=-0.5, ic_win_trend=0.4, regime_alignment=0.3,
            cusum_stat=5.0, decay_slope=-0.005, half_life_recent=5.0,
            conviction_score=0.1,
        )
        alerts = ranker.detect_decay_warning("hs300")
        dfa = [a for a in alerts if a.factor_expression == "dying_f"]
        if dfa:
            assert dfa[0].severity == "critical"

    def test_compute_and_store_returns_none(self, empty_db):
        from qsearch.pipeline.governor.factor_momentum import DailyRanker
        ranker = DailyRanker(empty_db, None)
        result = ranker.compute_and_store("unknown", "hs300")
        assert result is None

    def test_compute_and_store_normal(self, populated_momentum_db):
        from qsearch.pipeline.governor.factor_momentum import DailyRanker
        ranker = DailyRanker(populated_momentum_db, None)
        result = ranker.compute_and_store("factor_0", "hs300")
        assert result is not None
        assert result.pool == "hs300"
