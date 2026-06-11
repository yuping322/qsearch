"""Tests for governor_db edge cases, boundary conditions, and all code paths."""

import json
import sys
import os
from datetime import datetime

import numpy as np
import pytest

from qsearch.pipeline.governor.governor_db import GovernorDB, _numpy_encoder


# ─── _numpy_encoder ──────────────────────────────────────────────────

class TestNumpyEncoder:
    def test_np_integer(self):
        assert _numpy_encoder(np.int32(42)) == 42
        assert isinstance(_numpy_encoder(np.int32(42)), int)

    def test_np_floating(self):
        assert _numpy_encoder(np.float64(3.14)) == 3.14
        assert isinstance(_numpy_encoder(np.float64(3.14)), float)

    def test_np_ndarray(self):
        arr = np.array([1, 2, 3])
        assert _numpy_encoder(arr) == [1, 2, 3]

    def test_datetime(self):
        dt = datetime(2024, 6, 1, 12, 0, 0)
        assert _numpy_encoder(dt) == "2024-06-01T12:00:00"

    def test_np_bool(self):
        assert _numpy_encoder(np.bool_(True)) == "True"

    def test_np_nan(self):
        assert isinstance(_numpy_encoder(np.nan), float)

    def test_python_primitive(self):
        assert _numpy_encoder(42) == 42
        assert _numpy_encoder(3.14) == 3.14
        assert _numpy_encoder("hello") == "hello"
        assert _numpy_encoder(None) is None

    def test_encoder_in_json(self):
        data = {"ic": np.float64(0.05), "n": np.int32(10), "arr": np.array([1, 2])}
        s = json.dumps(data, default=_numpy_encoder)
        parsed = json.loads(s)
        assert parsed["ic"] == 0.05
        assert parsed["n"] == 10
        assert parsed["arr"] == [1, 2]


# ─── GovernorDB init / close ─────────────────────────────────────────

class TestGovernorDBLifecycle:
    def test_init_schema_idempotent(self, governor_db):
        governor_db.init_schema()
        governor_db.init_schema()

    def test_close_and_reopen(self, temp_db):
        db = GovernorDB(temp_db)
        db.init_schema()
        db.insert_regime("2024-01-01", "hs300", 0.5, 0.3, 0.7, 0.1, -0.2, 0.4)
        db.close()
        db2 = GovernorDB(temp_db)
        db2.init_schema()
        rows = db2.get_regimes("hs300")
        assert len(rows) == 1
        db2.close()

    def test_close_no_conn(self):
        db = GovernorDB(":memory:")
        db.close()

    def test_invalid_db_path(self):
        db = GovernorDB("/nonexistent/dir/test.db")
        with pytest.raises(Exception):
            db.init_schema()


# ─── Regime entries ──────────────────────────────────────────────────

class TestRegimeEntriesEdge:
    def test_insert_regime_cluster_none(self, governor_db):
        governor_db.insert_regime(
            "2024-01-01", "hs300", 0.5, 0.3, 0.7, 0.1, -0.2, 0.4,
            regime_cluster=None,
        )
        rows = governor_db.get_regimes("hs300")
        assert rows[0]["regime_cluster"] is None

    def test_get_regimes_with_start_filter(self, governor_db):
        governor_db.insert_regime("2024-01-01", "hs300", 0.5, 0.3, 0.7, 0.1, -0.2, 0.4, 0)
        governor_db.insert_regime("2024-06-01", "hs300", 0.6, 0.4, 0.8, 0.2, -0.1, 0.5, 1)
        rows = governor_db.get_regimes("hs300", start="2024-03-01")
        assert len(rows) == 1

    def test_get_regimes_with_end_filter(self, governor_db):
        governor_db.insert_regime("2024-01-01", "hs300", 0.5, 0.3, 0.7, 0.1, -0.2, 0.4, 0)
        governor_db.insert_regime("2024-06-01", "hs300", 0.6, 0.4, 0.8, 0.2, -0.1, 0.5, 1)
        rows = governor_db.get_regimes("hs300", end="2024-03-01")
        assert len(rows) == 1

    def test_get_regimes_with_both_filters(self, governor_db):
        governor_db.insert_regime("2024-01-01", "hs300", 0.5, 0.3, 0.7, 0.1, -0.2, 0.4, 0)
        governor_db.insert_regime("2024-06-01", "hs300", 0.6, 0.4, 0.8, 0.2, -0.1, 0.5, 1)
        rows = governor_db.get_regimes("hs300", start="2024-03-01", end="2024-07-01")
        assert len(rows) == 1

    def test_get_regimes_no_results(self, governor_db):
        rows = governor_db.get_regimes("csi2000")
        assert len(rows) == 0

    def test_get_regime_vectors_empty(self, governor_db):
        vectors = governor_db.get_regime_vectors("hs300")
        assert isinstance(vectors, np.ndarray)
        assert vectors.shape == (0, 6)

    def test_get_regime_vectors_some(self, governor_db):
        governor_db.insert_regime("2024-01-01", "hs300", 0.5, 0.3, 0.7, 0.1, -0.2, 0.4, 0)
        governor_db.insert_regime("2024-06-01", "hs300", 0.6, 0.4, 0.8, 0.2, -0.1, 0.5, 1)
        vectors = governor_db.get_regime_vectors("hs300")
        assert vectors.shape == (2, 6)

    def test_get_regime_dates_empty(self, governor_db):
        dates = governor_db.get_regime_dates("hs300")
        assert dates == []

    def test_insert_regime_batch_empty(self, governor_db):
        governor_db.insert_regime_batch([])

    def test_update_regime_clusters_length_mismatch(self, governor_db):
        governor_db.insert_regime("2024-01-01", "hs300", 0.5, 0.3, 0.7, 0.1, -0.2, 0.4, None)
        with pytest.raises(ValueError, match="Date count 1 != label count 2"):
            governor_db.update_regime_clusters("hs300", np.array([0, 1]))


# ─── Atlas entries ───────────────────────────────────────────────────

class TestAtlasEntriesEdge:
    def test_insert_and_replace(self, governor_db):
        governor_db.insert_atlas_entry("factor_a", "hs300", 0, ic_mean=0.03, ic_ir=0.5, ic_win_rate=0.6)
        governor_db.insert_atlas_entry("factor_a", "hs300", 0, ic_mean=0.05, ic_ir=0.7, ic_win_rate=0.65)
        rows = governor_db.get_atlas_for_factor("factor_a", "hs300")
        assert len(rows) == 1
        assert rows[0]["ic_mean"] == 0.05

    def test_get_atlas_no_results(self, governor_db):
        rows = governor_db.get_atlas_for_factor("nonexistent", "hs300")
        assert len(rows) == 0

    def test_get_atlas_regime_empty(self, governor_db):
        rows = governor_db.get_atlas_for_regime(99, "hs300")
        assert len(rows) == 0

    def test_find_permanent_factors_empty(self, governor_db):
        rows = governor_db.find_permanent_factors()
        assert len(rows) == 0


# ─── Momentum entries ────────────────────────────────────────────────

class TestMomentumEntriesEdge:
    def test_get_momentum_empty(self, governor_db):
        rows = governor_db.get_momentum("factor_x", "hs300", lookback=60)
        assert len(rows) == 0

    def test_get_latest_momentum_none(self, governor_db):
        result = governor_db.get_latest_momentum("factor_x", "hs300")
        assert result is None

    def test_get_all_latest_momentum_empty(self, governor_db):
        rows = governor_db.get_all_latest_momentum("hs300")
        assert len(rows) == 0

    def test_insert_and_get_by_lookback(self, governor_db):
        for d in range(90):
            governor_db.insert_momentum(
                "factor_a", "hs300", f"2024-01-{d+1:02d}",
                0.04, 0.002, 0.0001, 0.7, 0.6, 0.8,
                1.5, -0.001, 30.0, 0.75,
            )
        rows = governor_db.get_momentum("factor_a", "hs300", lookback=60)
        assert len(rows) == 60


# ─── Lifecycle entries ───────────────────────────────────────────────

class TestLifecycleEntriesEdge:
    def test_started_at_default(self, governor_db):
        governor_db.insert_lifecycle("factor_l", "hs300", "growth")
        rows = governor_db.get_lifecycle("factor_l", "hs300")
        assert rows[0]["started_at"] is not None

    def test_current_lifecycle_no_records(self, governor_db):
        stage = governor_db.get_current_lifecycle("nonexistent", "hs300")
        assert stage == "discovery"

    def test_current_lifecycle_with_ended_at(self, governor_db):
        governor_db.insert_lifecycle("factor_e", "hs300", "retired", started_at="2024-01-01", ended_at="2024-06-01")
        stage = governor_db.get_current_lifecycle("factor_e", "hs300")
        assert stage == "discovery"

    def test_current_lifecycle_active(self, governor_db):
        governor_db.insert_lifecycle("factor_a", "hs300", "growth", started_at="2024-01-01", ended_at=None)
        stage = governor_db.get_current_lifecycle("factor_a", "hs300")
        assert stage == "growth"

    def test_multiple_lifecycles_same_factor(self, governor_db):
        governor_db.insert_lifecycle("factor_m", "hs300", "growth", started_at="2024-01-01", ended_at="2024-03-01")
        governor_db.insert_lifecycle("factor_m", "hs300", "prime", started_at="2024-03-01", ended_at=None)
        rows = governor_db.get_lifecycle("factor_m", "hs300")
        assert len(rows) == 2


# ─── Capacity entries ────────────────────────────────────────────────

class TestCapacityEntries:
    def test_insert_and_replace(self, governor_db):
        governor_db.insert_capacity("factor_a", "hs300", 1e9, 0.001, 0.9)
        governor_db.insert_capacity("factor_a", "hs300", 2e9, 0.002, 0.8)
        with governor_db._get_conn() as conn:
            row = conn.execute(
                "SELECT * FROM capacity_entries WHERE factor_expression=? AND pool=?",
                ("factor_a", "hs300"),
            ).fetchone()
            assert row["liquidity_score"] == 0.8


# ─── Ensemble entries ────────────────────────────────────────────────

class TestEnsembleEntries:
    def test_insert_with_numpy_values(self, governor_db):
        weights = {"factor_a": np.float64(0.6), "factor_b": np.float64(0.4)}
        governor_db.insert_ensemble("2024-06-01", "hs300", weights, 0.8, 2, "OK")
        rows = governor_db.get_ensemble("hs300")
        assert len(rows) == 1
        parsed = json.loads(rows[0]["factor_weights"])
        assert parsed["factor_a"] == 0.6

    def test_get_ensemble_with_date_filters(self, governor_db):
        governor_db.insert_ensemble("2024-01-01", "hs300", {"f": 1.0}, 0.5, 1, "OK")
        governor_db.insert_ensemble("2024-06-01", "hs300", {"f": 1.0}, 0.8, 1, "OK")
        rows = governor_db.get_ensemble("hs300", start="2024-03-01")
        assert len(rows) == 1
        rows2 = governor_db.get_ensemble("hs300", end="2024-03-01")
        assert len(rows2) == 1
        rows3 = governor_db.get_ensemble("hs300", start="2024-03-01", end="2024-07-01")
        assert len(rows3) == 1

    def test_get_ensemble_empty(self, governor_db):
        rows = governor_db.get_ensemble("hs300")
        assert len(rows) == 0


# ─── Poison logs ─────────────────────────────────────────────────────

class TestPoisonLogEntries:
    def test_insert_and_query(self, governor_db):
        governor_db.insert_poison_log("2024-06-01", "hs300", True, "TEST_REASON", all_factor_ic=-0.02)
        governor_db.insert_poison_log("2024-06-02", "hs300", False)
        logs = governor_db.get_recent_poison_logs("hs300", days=10)
        assert len(logs) == 2
        assert logs[0]["detected"] in (True, False)

    def test_query_no_logs(self, governor_db):
        logs = governor_db.get_recent_poison_logs("hs300")
        assert len(logs) == 0

    def test_query_limited_days(self, governor_db):
        for d in range(30):
            governor_db.insert_poison_log(f"2024-06-{d+1:02d}", "hs300", False)
        logs = governor_db.get_recent_poison_logs("hs300", days=5)
        assert len(logs) == 5


# ─── SQL injection safety ────────────────────────────────────────────

class TestSQLInjection:
    def test_pool_injection_attempt(self, governor_db):
        governor_db.insert_regime("2024-01-01", "hs300", 0.5, 0.3, 0.7, 0.1, -0.2, 0.4)
        rows = governor_db.get_regimes("' OR '1'='1")
        assert len(rows) == 0
