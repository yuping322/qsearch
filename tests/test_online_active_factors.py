"""Tests for qsearch.online.active_factors — ActiveFactorsManager.

Covers:
  1. Schema initialization
  2. Factor CRUD (add, list, get, update)
  3. YAML scanning (candidates directory)
  4. Correlation checking
  5. Exposure data save/load
  6. Stats
  7. Edge cases (duplicates, invalid status, empty data)
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
import yaml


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
def sample_factor():
    return {
        "expression": "rank(close / open)",
        "family": "momentum",
        "pool": "hs300",
        "horizon": 5,
        "operators": ["rank"],
        "fields": ["close", "open"],
        "offline_rank_ic": 0.05,
        "offline_ic_ir": 0.4,
        "offline_sharpe": 1.5,
        "offline_turnover": 0.3,
    }


# ══════════════════════════════════════════════════════════════════
# Schema
# ══════════════════════════════════════════════════════════════════


class TestSchema:
    def test_init_schema_creates_tables(self, governor_db):
        with governor_db._get_conn() as conn:
            tables = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        names = {t["name"] for t in tables}
        assert "active_factors" in names
        assert "factor_exposures" in names

    def test_init_schema_idempotent(self, governor_db):
        governor_db.init_schema()
        governor_db.init_online_schema()


# ══════════════════════════════════════════════════════════════════
# Add Factor
# ══════════════════════════════════════════════════════════════════


class TestAddFactor:
    def test_add_basic(self, manager, sample_factor):
        result = manager.add_factor(sample_factor)
        assert result is not None
        assert result["id"] >= 1
        assert result["expression"] == sample_factor["expression"]
        assert result["family"] == "momentum"
        assert result["status"] == "active"

    def test_add_duplicate_normalized(self, manager, sample_factor):
        manager.add_factor(sample_factor)
        dup = dict(sample_factor)
        dup["expression"] = "rank(  close / open  )"
        result = manager.add_factor(dup)
        assert result is None

    def test_add_empty_expression(self, manager):
        result = manager.add_factor({"expression": "", "family": "test"})
        assert result is None

    def test_add_with_all_fields(self, manager):
        factor = {
            "expression": "rank(ts_sum(returns, 5))",
            "family": "reversal",
            "pool": "csi500",
            "horizon": 5,
            "operators": ["rank", "ts_sum"],
            "fields": ["returns"],
            "source_file": "/tmp/test.yaml",
            "source_theme": "test_theme",
            "offline_rank_ic": 0.08,
            "offline_ic_ir": 0.6,
            "offline_sharpe": 2.0,
            "offline_turnover": 0.2,
        }
        result = manager.add_factor(factor)
        assert result is not None
        assert result["expression"] == factor["expression"]
        saved = manager.get_factor(factor_id=result["id"])
        assert saved["pool"] == "csi500"
        assert saved["horizon"] == 5
        assert saved["source_file"] == "/tmp/test.yaml"

    def test_add_family_full_warning(self, manager):
        for i in range(9):
            manager.add_factor({
                "expression": f"rank(close / open) * {i}",
                "family": "momentum",
                "pool": "hs300",
            })
        factors = manager.list_factors(family="momentum")
        full_flags = [f.get("family_full_warning", 0) for f in factors]
        assert 1 in full_flags

    def test_add_correlation_warning_no_exposure(self, manager, sample_factor):
        result = manager.add_factor(sample_factor)
        assert result is not None
        assert result.get("correlation_warning") is None


# ══════════════════════════════════════════════════════════════════
# List / Get Factors
# ══════════════════════════════════════════════════════════════════


class TestListFactors:
    def test_list_empty(self, manager):
        factors = manager.list_factors()
        assert factors == []

    def test_list_all(self, manager, sample_factor):
        manager.add_factor(sample_factor)
        manager.add_factor({
            "expression": "rank(volume / adv20)",
            "family": "liquidity",
            "pool": "csi500",
        })
        factors = manager.list_factors()
        assert len(factors) == 2

    def test_list_filter_by_status(self, manager, sample_factor):
        manager.add_factor(sample_factor)
        manager.update_status(1, "paused")
        active = manager.list_factors(status="active")
        paused = manager.list_factors(status="paused")
        assert len(active) == 0
        assert len(paused) == 1

    def test_list_filter_by_family(self, manager, sample_factor):
        manager.add_factor(sample_factor)
        manager.add_factor({"expression": "rank(roe)", "family": "quality", "pool": "hs300"})
        momentum_factors = manager.list_factors(family="momentum")
        assert len(momentum_factors) == 1
        assert momentum_factors[0]["family"] == "momentum"

    def test_list_filter_by_pool(self, manager, sample_factor):
        manager.add_factor(sample_factor)
        manager.add_factor({"expression": "rank(volume / adv20)", "family": "liquidity", "pool": "csi500"})
        hs300 = manager.list_factors(pool="hs300")
        csi500 = manager.list_factors(pool="csi500")
        assert len(hs300) == 1
        assert len(csi500) == 1

    def test_list_limit_and_offset(self, manager):
        for i in range(10):
            manager.add_factor({"expression": f"rank(close / open) * {i}", "family": "momentum", "pool": "hs300"})
        factors = manager.list_factors(limit=3, offset=0)
        assert len(factors) == 3

    def test_get_factor_by_id(self, manager, sample_factor):
        result = manager.add_factor(sample_factor)
        factor = manager.get_factor(factor_id=result["id"])
        assert factor is not None
        assert factor["expression"] == sample_factor["expression"]

    def test_get_factor_by_expression(self, manager, sample_factor):
        manager.add_factor(sample_factor)
        factor = manager.get_factor(expression=sample_factor["expression"])
        assert factor is not None
        assert factor["family"] == "momentum"

    def test_get_factor_not_found(self, manager):
        assert manager.get_factor(factor_id=999) is None
        assert manager.get_factor(expression="nonexistent") is None


# ══════════════════════════════════════════════════════════════════
# Update Status
# ══════════════════════════════════════════════════════════════════


class TestUpdateStatus:
    def test_update_to_inactive(self, manager, sample_factor):
        manager.add_factor(sample_factor)
        updated = manager.update_status(1, "inactive", "tester", "testing")
        assert updated["status"] == "inactive"
        assert updated["reviewed_by"] == "tester"
        assert updated["human_notes"] == "testing"

    def test_update_to_paused(self, manager, sample_factor):
        manager.add_factor(sample_factor)
        updated = manager.update_status(1, "paused")
        assert updated["status"] == "paused"

    def test_update_to_archived(self, manager, sample_factor):
        manager.add_factor(sample_factor)
        updated = manager.update_status(1, "archived")
        assert updated["status"] == "archived"

    def test_update_to_rejected(self, manager, sample_factor):
        manager.add_factor(sample_factor)
        updated = manager.update_status(1, "rejected")
        assert updated["status"] == "rejected"

    def test_update_invalid_status(self, manager, sample_factor):
        manager.add_factor(sample_factor)
        with pytest.raises(ValueError, match="Invalid status"):
            manager.update_status(1, "invalid_status")

    def test_update_nonexistent_factor(self, manager):
        result = manager.update_status(999, "active")
        assert result is None

    def test_update_preserves_notes(self, manager, sample_factor):
        manager.add_factor(sample_factor)
        manager.update_status(1, "paused", human_notes="first note")
        manager.update_status(1, "active")
        factor = manager.get_factor(factor_id=1)
        assert factor["human_notes"] == "first note"


# ══════════════════════════════════════════════════════════════════
# Exposure Data
# ══════════════════════════════════════════════════════════════════


class TestExposure:
    def test_save_and_load_exposure(self, manager, sample_factor):
        result = manager.add_factor(sample_factor)
        fid = result["id"]
        exposure = np.random.randn(100).astype(np.float32)
        saved = manager.save_exposure(fid, "2026-06-12", exposure, n_stocks=100, n_days=1)
        assert saved is True
        loaded = manager.get_exposure(fid, "2026-06-12")
        assert loaded is not None
        assert np.allclose(loaded, exposure)

    def test_get_latest_exposure(self, manager, sample_factor):
        result = manager.add_factor(sample_factor)
        fid = result["id"]
        exp1 = np.random.randn(50).astype(np.float32)
        exp2 = np.random.randn(50).astype(np.float32)
        manager.save_exposure(fid, "2026-06-11", exp1)
        manager.save_exposure(fid, "2026-06-12", exp2)
        loaded = manager.get_exposure(fid)
        assert loaded is not None
        assert np.allclose(loaded, exp2)

    def test_get_exposure_not_found(self, manager):
        loaded = manager.get_exposure(999)
        assert loaded is None

    def test_save_exposure_duplicate_date(self, manager, sample_factor):
        result = manager.add_factor(sample_factor)
        fid = result["id"]
        exp1 = np.random.randn(50).astype(np.float32)
        exp2 = np.random.randn(50).astype(np.float32)
        manager.save_exposure(fid, "2026-06-12", exp1)
        manager.save_exposure(fid, "2026-06-12", exp2)
        loaded = manager.get_exposure(fid, "2026-06-12")
        assert np.allclose(loaded, exp2)


# ══════════════════════════════════════════════════════════════════
# Stats
# ══════════════════════════════════════════════════════════════════


class TestStats:
    def test_stats_empty(self, manager):
        stats = manager.stats()
        assert stats["total_factors"] == 0
        assert stats["active_factors"] == 0
        assert stats["exposure_days"] == 0

    def test_stats_with_factors(self, manager, sample_factor):
        manager.add_factor(sample_factor)
        manager.add_factor({"expression": "rank(volume / adv20)", "family": "liquidity", "pool": "csi500"})
        stats = manager.stats()
        assert stats["total_factors"] == 2
        assert stats["active_factors"] == 2
        assert "momentum" in stats["by_family"]
        assert "liquidity" in stats["by_family"]

    def test_stats_with_exposure(self, manager, sample_factor):
        result = manager.add_factor(sample_factor)
        manager.save_exposure(result["id"], "2026-06-12", np.random.randn(50).astype(np.float32))
        stats = manager.stats()
        assert stats["exposure_days"] == 1
        assert stats["total_exposures"] == 1

    def test_stats_by_status(self, manager, sample_factor):
        manager.add_factor(sample_factor)
        manager.update_status(1, "paused")
        stats = manager.stats()
        assert stats["by_status"].get("active", 0) == 0
        assert stats["by_status"].get("paused", 0) == 1


# ══════════════════════════════════════════════════════════════════
# Convenience Methods
# ══════════════════════════════════════════════════════════════════


class TestConvenience:
    def test_get_active_ids(self, manager, sample_factor):
        manager.add_factor(sample_factor)
        manager.add_factor({"expression": "rank(volume / adv20)", "family": "liquidity", "pool": "hs300"})
        manager.update_status(2, "paused")
        active_ids = manager.get_active_ids()
        assert 1 in active_ids
        assert 2 not in active_ids

    def test_get_active_expressions(self, manager, sample_factor):
        manager.add_factor(sample_factor)
        manager.add_factor({"expression": "rank(volume / adv20)", "family": "liquidity", "pool": "csi500"})
        manager.update_status(2, "paused")
        active = manager.get_active_expressions()
        assert len(active) == 1
        assert sample_factor["expression"] in active

    def test_get_active_expressions_by_pool(self, manager, sample_factor):
        manager.add_factor(sample_factor)
        manager.add_factor({"expression": "rank(volume / adv20)", "family": "liquidity", "pool": "csi500"})
        hs300 = manager.get_active_expressions(pool="hs300")
        csi500 = manager.get_active_expressions(pool="csi500")
        assert len(hs300) == 1
        assert len(csi500) == 1


# ══════════════════════════════════════════════════════════════════
# Normalization
# ══════════════════════════════════════════════════════════════════


class TestNormalization:
    def test_normalize_expr_removes_whitespace(self):
        from qsearch.governor.ingestion import ActiveFactorsManager
        assert ActiveFactorsManager._normalize_expr("rank( close / open )") == "rank(close/open)"

    def test_normalize_expr_lowercase(self):
        from qsearch.governor.ingestion import ActiveFactorsManager
        assert ActiveFactorsManager._normalize_expr("RANK(CLOSE / OPEN)") == "rank(close/open)"

    def test_normalize_expr_empty(self):
        from qsearch.governor.ingestion import ActiveFactorsManager
        assert ActiveFactorsManager._normalize_expr("") == ""
