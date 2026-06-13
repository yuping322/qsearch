"""Tests for strategies/run_online_routine.py — OnlineRoutine.

Covers:
  1. OnlineRoutine initialization
  2. scan_candidates (with mocked YAML dir)
  3. score_factors (with populated DB)
  4. generate_report
  5. run_daily (end-to-end with mocked DB)
  6. run_weekly
  7. Edge cases: empty DB, shutdown signal, errors
"""

from __future__ import annotations

import json
import os
import signal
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
def routine(temp_db, tmp_path):
    from strategies.run_online_routine import OnlineRoutine
    r = OnlineRoutine(governor_db_path=temp_db, pools=["hs300", "csi500"])
    r._get_manager()
    r._manager.candidates_dir = tmp_path / "candidates"
    return r


@pytest.fixture
def populated_routine(temp_db, tmp_path):
    """Routine with pre-populated factors."""
    from strategies.run_online_routine import OnlineRoutine
    from qsearch.governor.governor_db import GovernorDB
    from qsearch.governor.ingestion import ActiveFactorsManager
    
    db = GovernorDB(temp_db)
    db.init_schema()
    db.init_online_schema()
    manager = ActiveFactorsManager(db)
    
    factors = [
        {"expression": "rank(close / open)", "family": "momentum", "pool": "hs300",
         "offline_rank_ic": 0.08, "offline_ic_ir": 0.6},
        {"expression": "rank(volume / adv20)", "family": "liquidity", "pool": "csi500",
         "offline_rank_ic": 0.05, "offline_ic_ir": 0.4},
        {"expression": "rank(roe)", "family": "quality", "pool": "hs300",
         "offline_rank_ic": 0.03, "offline_ic_ir": 0.3},
        {"expression": "rank(ts_mean(close, 20) / open)", "family": "momentum", "pool": "csi500",
         "offline_rank_ic": 0.06, "offline_ic_ir": 0.5},
        {"expression": "rank(pe)", "family": "value", "pool": "hs300",
         "offline_rank_ic": 0.04, "offline_ic_ir": 0.35},
    ]
    for f in factors:
        manager.add_factor(f)
    
    r = OnlineRoutine(governor_db_path=temp_db, pools=["hs300", "csi500"])
    r._get_manager()
    r._manager.candidates_dir = tmp_path / "candidates"
    return r


# ══════════════════════════════════════════════════════════════════
# Initialization
# ══════════════════════════════════════════════════════════════════


class TestInit:
    def test_init_defaults(self):
        from strategies.run_online_routine import OnlineRoutine
        r = OnlineRoutine()
        assert r.pools == ["hs300", "csi500", "csi1000", "csi2000"]
        assert r.governor_db_path is not None

    def test_init_custom(self, temp_db):
        from strategies.run_online_routine import OnlineRoutine
        r = OnlineRoutine(governor_db_path=temp_db, pools=["hs300"])
        assert r.pools == ["hs300"]
        assert r.governor_db_path == temp_db

    def test_init_db_lazy(self, temp_db):
        """DB should not be initialized until first use."""
        from strategies.run_online_routine import OnlineRoutine
        r = OnlineRoutine(governor_db_path=temp_db)
        assert r._db is None
        # Access triggers init
        r._init_db()
        assert r._db is not None


# ══════════════════════════════════════════════════════════════════
# scan_candidates
# ══════════════════════════════════════════════════════════════════


class TestScanCandidates:
    def test_scan_no_candidates(self, routine):
        """When no YAML candidates dir exists, returns empty."""
        result = routine.scan_candidates(lookback_days=1)
        assert result == []

    def test_scan_with_yaml_file(self, routine, tmp_path):
        """With a YAML file in candidates dir, factors get added."""
        # Create a candidates dir with a YAML file
        from datetime import datetime, timedelta
        today = datetime.now()
        date_str = today.strftime("%Y-%m-%d")
        candidates_dir = tmp_path / "candidates" / date_str
        candidates_dir.mkdir(parents=True)
        
        yaml_file = candidates_dir / "test_factors.yaml"
        yaml_content = [
            {"expression": "rank(close / open)", "family": "momentum", "pool": "hs300"},
            {"expression": "rank(volume / adv20)", "family": "liquidity", "pool": "csi500"},
        ]
        import yaml
        with open(yaml_file, "w") as f:
            yaml.dump(yaml_content, f)
        
        # Patch the candidates_dir on the manager
        from qsearch.governor.ingestion import ActiveFactorsManager
        routine._get_manager()
        routine._manager.candidates_dir = candidates_dir.parent
        
        result = routine.scan_candidates(lookback_days=1)
        assert len(result) == 2
        assert result[0]["expression"] == "rank(close / open)"

    def test_scan_deduplicates(self, populated_routine):
        """Scanning same factors again returns empty."""
        result = populated_routine.scan_candidates(lookback_days=1)
        assert result == []

    def test_scan_handles_malformed_yaml(self, routine, tmp_path):
        """Malformed YAML files are skipped."""
        from datetime import datetime, timedelta
        today = datetime.now()
        date_str = today.strftime("%Y-%m-%d")
        candidates_dir = tmp_path / "candidates" / date_str
        candidates_dir.mkdir(parents=True)
        
        bad_file = candidates_dir / "bad.yaml"
        with open(bad_file, "w") as f:
            f.write("invalid: yaml")
        
        from qsearch.governor.ingestion import ActiveFactorsManager
        routine._get_manager()
        routine._manager.candidates_dir = candidates_dir.parent
        
        result = routine.scan_candidates(lookback_days=1)
        assert result == []


# ══════════════════════════════════════════════════════════════════
# score_factors
# ══════════════════════════════════════════════════════════════════


class TestScoreFactors:
    def test_score_empty_db(self, routine):
        """Empty DB returns empty list."""
        result = routine.score_factors()
        assert result == []

    def test_score_with_factors(self, populated_routine):
        """Populated DB returns scored factors."""
        result = populated_routine.score_factors()
        assert len(result) > 0
        for r in result:
            assert "composite_score" in r
            assert "alpha_score" in r
            assert "beta_score" in r
            assert "gamma_score" in r
            assert "delta_score" in r
            assert "reason" in r

    def test_score_by_pool(self, populated_routine):
        """Filter by pool returns only factors for that pool."""
        result = populated_routine.score_factors(pool="hs300")
        assert len(result) > 0
        for r in result:
            assert r["pool"] == "hs300"

    def test_score_order(self, populated_routine):
        """Results are sorted by composite_score descending."""
        result = populated_routine.score_factors()
        scores = [r["composite_score"] for r in result]
        assert scores == sorted(scores, reverse=True)


# ══════════════════════════════════════════════════════════════════
# generate_report
# ══════════════════════════════════════════════════════════════════


class TestGenerateReport:
    def test_report_structure(self, populated_routine):
        """Report has expected structure."""
        report = populated_routine.generate_report()
        assert "timestamp" in report
        assert "stats" in report
        assert "top_factors" in report
        assert "pool" in report
        assert report["stats"]["total_factors"] >= 5
        assert report["stats"]["active_factors"] >= 5

    def test_report_top_factors(self, populated_routine):
        """Top factors have required fields."""
        report = populated_routine.generate_report()
        for f in report["top_factors"]:
            assert "id" in f
            assert "expression" in f
            assert "composite_score" in f
            assert "reason" in f

    def test_report_saves_to_db(self, populated_routine):
        """Report is saved to monitoring_reports table."""
        report = populated_routine.generate_report()
        # Check DB
        from qsearch.governor.governor_db import GovernorDB
        db = GovernorDB(populated_routine.governor_db_path)
        with db._get_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM monitoring_reports WHERE report_type = 'daily'"
            ).fetchall()
        assert len(rows) >= 1

    def test_report_empty_db(self, routine):
        """Empty DB generates report with zero counts."""
        report = routine.generate_report()
        assert report["stats"]["total_factors"] == 0
        assert report["top_factors"] == []


# ══════════════════════════════════════════════════════════════════
# run_daily
# ══════════════════════════════════════════════════════════════════


class TestRunDaily:
    def test_run_daily_structure(self, populated_routine):
        """run_daily returns expected result structure."""
        results = populated_routine.run_daily()
        assert "type" in results
        assert results["type"] == "daily"
        assert "timestamp" in results
        assert "pools" in results
        assert "summary" in results
        assert "scan" in results
        assert "report" in results

    def test_run_daily_pools(self, populated_routine):
        """All configured pools are processed."""
        results = populated_routine.run_daily()
        assert "hs300" in results["pools"]
        assert "csi500" in results["pools"]

    def test_run_daily_summary_ok(self, populated_routine):
        """Summary status is OK when no errors."""
        results = populated_routine.run_daily()
        assert results["summary"]["status"] == "OK"

    def test_run_daily_empty_db(self, routine):
        """Empty DB still produces valid results."""
        results = routine.run_daily()
        assert results["summary"]["status"] in ("OK", "PARTIAL")
        assert results["report"]["total_factors"] == 0


# ══════════════════════════════════════════════════════════════════
# run_weekly
# ══════════════════════════════════════════════════════════════════


class TestRunWeekly:
    def test_run_weekly_structure(self, populated_routine):
        """run_weekly returns expected result structure."""
        results = populated_routine.run_weekly()
        assert "type" in results
        assert results["type"] == "weekly"
        assert "snapshot" in results
        assert "summary" in results

    def test_run_weekly_snapshot(self, populated_routine):
        """Weekly snapshot has factor counts."""
        results = populated_routine.run_weekly()
        assert results["snapshot"]["total"] >= 5
        assert "by_status" in results["snapshot"]
        assert "by_family" in results["snapshot"]

    def test_run_weekly_empty_db(self, routine):
        """Empty DB weekly still works."""
        results = routine.run_weekly()
        assert results["snapshot"]["total"] == 0


# ══════════════════════════════════════════════════════════════════
# Edge Cases
# ══════════════════════════════════════════════════════════════════


class TestEdgeCases:
    def test_shutdown_signal_handling(self, populated_routine):
        """Shutdown signal stops processing gracefully."""
        from strategies.run_online_routine import _shutdown_requested
        import strategies.run_online_routine as routine_module
        
        # Set shutdown flag before run
        routine_module._shutdown_requested = True
        try:
            results = populated_routine.run_daily()
            assert results["summary"]["status"] == "SHUTDOWN"
        finally:
            routine_module._shutdown_requested = False

    def test_score_factors_error_handling(self, routine):
        """Score with uninitialized DB returns empty gracefully."""
        result = routine.score_factors()
        assert result == []

    def test_scan_error_handling(self, routine):
        """Scan with invalid candidates dir returns empty."""
        result = routine.scan_candidates(lookback_days=1)
        assert result == []

    def test_report_error_handling(self, routine):
        """Report with empty DB still returns valid structure."""
        report = routine.generate_report()
        assert report["stats"]["total_factors"] == 0
