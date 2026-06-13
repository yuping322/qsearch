"""Tests for qsearch.lib._coverage — OperatorCoverageMap and PairStats.

Covers:
  1. PairStats dataclass
  2. OperatorCoverageMap with in-memory SQLite
  3. get_cold_pairs, get_hot_pairs, suggest_explore_pairs
  4. Edge cases: empty DB, no operator_set, single-operator factors
"""

from __future__ import annotations

import json
import sqlite3

import pytest

from qsearch.lib._coverage import OperatorCoverageMap, PairStats


class TestPairStats:
    def test_defaults(self):
        ps = PairStats(a="rank", b="ts_mean", attempts=5, avg_score=0.6, avg_ic=0.03, avg_ir=0.4)
        assert ps.a == "rank"
        assert ps.b == "ts_mean"
        assert ps.attempts == 5

    def test_key_sorted(self):
        ps = PairStats(a="ts_mean", b="rank", attempts=3, avg_score=0.5, avg_ic=0.02, avg_ir=0.3)
        assert ps.key == ("rank", "ts_mean")

    def test_str_representation(self):
        ps = PairStats(a="rank", b="ts_mean", attempts=5, avg_score=0.6, avg_ic=0.03, avg_ir=0.4)
        s = str(ps)
        assert "rank" in s and "ts_mean" in s
        assert "attempts=5" in s


@pytest.fixture
def empty_conn():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute(
        "CREATE TABLE IF NOT EXISTS factors ("
        "  operator_set TEXT, score REAL, ic_mean REAL, ic_ir REAL"
        ")"
    )
    yield conn
    conn.close()


@pytest.fixture
def populated_conn():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute(
        "CREATE TABLE IF NOT EXISTS factors ("
        "  operator_set TEXT, score REAL, ic_mean REAL, ic_ir REAL"
        ")"
    )
    rows = [
        (json.dumps(["rank", "ts_mean"]), 0.8, 0.05, 0.6),
        (json.dumps(["rank", "ts_mean"]), 0.7, 0.04, 0.5),
        (json.dumps(["rank", "ts_std"]), 0.6, 0.03, 0.4),
        (json.dumps(["ts_mean", "ts_std"]), 0.5, 0.02, 0.3),
        (json.dumps(["rank", "ts_sum"]), 0.9, 0.06, 0.7),
        (json.dumps(["rank", "ts_sum", "ts_mean"]), 0.75, 0.045, 0.55),
        (json.dumps(["rank"]), 0.4, 0.01, 0.2),
        (None, 0.3, 0.01, 0.1),
        ("invalid json", 0.2, 0.0, 0.0),
    ]
    conn.executemany(
        "INSERT INTO factors (operator_set, score, ic_mean, ic_ir) VALUES (?, ?, ?, ?)",
        rows,
    )
    conn.commit()
    yield conn
    conn.close()


class TestOperatorCoverageMap:
    def test_init(self, empty_conn):
        ocm = OperatorCoverageMap(empty_conn)
        assert ocm._conn is empty_conn

    def test_empty_db_all_pair_stats(self, empty_conn):
        ocm = OperatorCoverageMap(empty_conn)
        stats = ocm._all_pair_stats()
        assert stats == {}

    def test_empty_db_cold_pairs(self, empty_conn):
        ocm = OperatorCoverageMap(empty_conn)
        cold = ocm.get_cold_pairs()
        assert isinstance(cold, list)
        assert len(cold) > 0

    def test_empty_db_hot_pairs(self, empty_conn):
        ocm = OperatorCoverageMap(empty_conn)
        hot = ocm.get_hot_pairs()
        assert hot == []

    def test_empty_db_suggest_explore(self, empty_conn):
        ocm = OperatorCoverageMap(empty_conn)
        suggestions = ocm.suggest_explore_pairs()
        assert isinstance(suggestions, list)

    def test_populated_all_pair_stats(self, populated_conn):
        ocm = OperatorCoverageMap(populated_conn)
        stats = ocm._all_pair_stats()
        assert len(stats) >= 5
        key_rm = tuple(sorted(["rank", "ts_mean"]))
        assert stats[key_rm].attempts == 3

    def test_populated_cold_pairs(self, populated_conn):
        ocm = OperatorCoverageMap(populated_conn)
        cold = ocm.get_cold_pairs(min_attempts=0)
        tried_keys = set(ocm._all_pair_stats().keys())
        for pair in cold:
            assert pair not in tried_keys

    def test_populated_hot_pairs(self, populated_conn):
        ocm = OperatorCoverageMap(populated_conn)
        hot = ocm.get_hot_pairs(top_n=3)
        assert len(hot) <= 3
        if hot:
            assert hot[0].attempts > 0

    def test_populated_suggest_explore(self, populated_conn):
        ocm = OperatorCoverageMap(populated_conn)
        suggestions = ocm.suggest_explore_pairs(n=5)
        assert isinstance(suggestions, list)
        tried_keys = set(ocm._all_pair_stats().keys())
        for pair in suggestions:
            assert pair not in tried_keys

    def test_get_cold_pairs_with_min_attempts(self, populated_conn):
        ocm = OperatorCoverageMap(populated_conn)
        cold = ocm.get_cold_pairs(min_attempts=1)
        tried = ocm._all_pair_stats()
        for pair in cold:
            count = tried.get(pair, PairStats("", "", 0, 0, 0, 0)).attempts
            assert count <= 1

    def test_get_cold_pairs_limit(self, populated_conn):
        ocm = OperatorCoverageMap(populated_conn)
        cold = ocm.get_cold_pairs(limit=3)
        assert len(cold) <= 3

    def test_tried_pairs(self, populated_conn):
        ocm = OperatorCoverageMap(populated_conn)
        tried = ocm._tried_pairs()
        assert len(tried) >= 5
        assert tuple(sorted(["rank", "ts_mean"])) in tried

    def test_candidate_universe(self, populated_conn):
        ocm = OperatorCoverageMap(populated_conn)
        universe = ocm._candidate_universe()
        assert "rank" in universe
        assert "ts_mean" in universe


class TestEdgeCases:
    def test_db_with_only_single_operator_factors(self):
        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row
        conn.execute(
            "CREATE TABLE IF NOT EXISTS factors ("
            "  operator_set TEXT, score REAL, ic_mean REAL, ic_ir REAL"
            ")"
        )
        conn.execute(
            "INSERT INTO factors (operator_set, score, ic_mean, ic_ir) VALUES (?, ?, ?, ?)",
            (json.dumps(["rank"]), 0.5, 0.02, 0.3),
        )
        conn.commit()
        ocm = OperatorCoverageMap(conn)
        assert ocm._all_pair_stats() == {}
        conn.close()

    def test_db_with_all_null_operator_sets(self):
        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row
        conn.execute(
            "CREATE TABLE IF NOT EXISTS factors ("
            "  operator_set TEXT, score REAL, ic_mean REAL, ic_ir REAL"
            ")"
        )
        conn.execute(
            "INSERT INTO factors (operator_set, score, ic_mean, ic_ir) VALUES (?, ?, ?, ?)",
            (None, 0.5, 0.02, 0.3),
        )
        conn.commit()
        ocm = OperatorCoverageMap(conn)
        assert ocm._all_pair_stats() == {}
        conn.close()

    def test_db_with_three_operators_generates_all_pairs(self):
        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row
        conn.execute(
            "CREATE TABLE IF NOT EXISTS factors ("
            "  operator_set TEXT, score REAL, ic_mean REAL, ic_ir REAL"
            ")"
        )
        conn.execute(
            "INSERT INTO factors (operator_set, score, ic_mean, ic_ir) VALUES (?, ?, ?, ?)",
            (json.dumps(["rank", "ts_mean", "ts_std"]), 0.6, 0.03, 0.4),
        )
        conn.commit()
        ocm = OperatorCoverageMap(conn)
        stats = ocm._all_pair_stats()
        assert len(stats) == 3
        conn.close()
