"""Tests for qsearch.services.online.meta_evolution — get_insights_for_decision.

Covers:
  1. get_insights_for_decision with mocked MinerKB / sqlite3.Connection
  2. get_insights_for_decision with None input
  3. get_insights_for_decision with exception handling
  4. Re-exported types from qsearch.lib._evolution
"""

from __future__ import annotations

import sqlite3
from unittest.mock import MagicMock, patch

import pytest

from qsearch.services.online.meta_evolution import get_insights_for_decision
from qsearch.lib._evolution import (
    EvolutionStrategy,
    InsightSignal,
    INSIGHT_CONFIDENCE_THRESHOLD,
    INSIGHT_MIN_EVIDENCE,
    select_strategy,
)


class TestGetInsightsForDecision:
    def test_with_none_input(self):
        result = get_insights_for_decision(None)
        assert result == []

    def test_with_raw_connection(self):
        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row
        conn.execute(
            "CREATE TABLE insights ("
            "  insight_type TEXT, key TEXT, value TEXT, confidence REAL, evidence_count INTEGER"
            ")"
        )
        conn.execute(
            "INSERT INTO insights VALUES (?, ?, ?, ?, ?)",
            ("top_operator", "rank", "high IC", 0.85, 5),
        )
        conn.execute(
            "INSERT INTO insights VALUES (?, ?, ?, ?, ?)",
            ("weak_operator", "ts_std", "low IC", 0.72, 3),
        )
        conn.commit()

        result = get_insights_for_decision(conn)
        assert len(result) == 2
        assert result[0]["insight_type"] == "top_operator"
        assert result[0]["confidence"] == 0.85
        conn.close()

    def test_with_mocked_minerkb(self):
        mock_kb = MagicMock()
        mock_conn = MagicMock()
        mock_kb._conn = mock_conn
        mock_conn.execute.return_value.fetchall.return_value = [
            {"insight_type": "anti_pattern", "key": "no_nonlinear", "value": "bad",
             "confidence": 0.9, "evidence_count": 4},
        ]
        result = get_insights_for_decision(mock_kb)
        assert len(result) == 1
        assert result[0]["insight_type"] == "anti_pattern"

    def test_empty_table(self):
        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row
        conn.execute(
            "CREATE TABLE insights ("
            "  insight_type TEXT, key TEXT, value TEXT, confidence REAL, evidence_count INTEGER"
            ")"
        )
        conn.commit()
        result = get_insights_for_decision(conn)
        assert result == []
        conn.close()

    def test_exception_handling(self):
        """Exception during DB access should return empty list."""
        bad_kb = MagicMock()
        bad_kb._conn.execute.side_effect = Exception("DB error")
        result = get_insights_for_decision(bad_kb)
        assert result == []

    def test_ordering_by_confidence(self):
        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row
        conn.execute(
            "CREATE TABLE insights ("
            "  insight_type TEXT, key TEXT, value TEXT, confidence REAL, evidence_count INTEGER"
            ")"
        )
        conn.execute(
            "INSERT INTO insights VALUES (?, ?, ?, ?, ?)",
            ("top_operator", "a", "v1", 0.5, 2),
        )
        conn.execute(
            "INSERT INTO insights VALUES (?, ?, ?, ?, ?)",
            ("top_operator", "b", "v2", 0.9, 5),
        )
        conn.execute(
            "INSERT INTO insights VALUES (?, ?, ?, ?, ?)",
            ("top_operator", "c", "v3", 0.7, 3),
        )
        conn.commit()
        result = get_insights_for_decision(conn)
        assert len(result) == 3
        # Should be ordered by confidence DESC
        confidences = [r["confidence"] for r in result]
        assert confidences == sorted(confidences, reverse=True)
        conn.close()

    def test_top_n_limit(self):
        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row
        conn.execute(
            "CREATE TABLE insights ("
            "  insight_type TEXT, key TEXT, value TEXT, confidence REAL, evidence_count INTEGER"
            ")"
        )
        for i in range(20):
            conn.execute(
                "INSERT INTO insights VALUES (?, ?, ?, ?, ?)",
                ("top_operator", f"k{i}", f"v{i}", 0.5 + i * 0.02, 3),
            )
        conn.commit()
        result = get_insights_for_decision(conn, top_n=5)
        assert len(result) <= 5
        conn.close()


class TestReExports:
    def test_evolution_strategy_values(self):
        assert EvolutionStrategy.EXPLOIT.value == "exploit"
        assert EvolutionStrategy.EXPLORE.value == "explore"
        assert EvolutionStrategy.RECOMBINE.value == "recombine"
        assert EvolutionStrategy.SIMPLIFY.value == "simplify"

    def test_insight_signal_from_row(self):
        row = {"insight_type": "top_operator", "key": "rank", "confidence": 0.85,
               "evidence_count": 5, "value": "high IC"}
        signal = InsightSignal.from_row(row)
        assert signal.insight_type == "top_operator"
        assert signal.key == "rank"
        assert signal.confidence == 0.85

    def test_insight_signal_is_strong(self):
        signal = InsightSignal(insight_type="top_operator", key="rank",
                                confidence=0.85, evidence_count=5)
        assert signal.is_strong() is True

    def test_insight_signal_not_strong(self):
        signal = InsightSignal(insight_type="top_operator", key="rank",
                                confidence=0.5, evidence_count=1)
        assert signal.is_strong() is False

    def test_select_strategy_default(self):
        from qsearch.lib._trajectory import TrajectoryMetrics
        metrics = TrajectoryMetrics(
            exploration_diversity=0.5,
            convergence_rate=0.5,
            stability_score=0.5,
            consecutive_declines=0,
            best_score=50,
            best_expression="rank(close)",
            num_iterations=5,
        )
        strategy = select_strategy(metrics, current_score=50)
        assert strategy in list(EvolutionStrategy)

    def test_select_strategy_simplify_deep_nesting(self):
        from qsearch.lib._trajectory import TrajectoryMetrics
        metrics = TrajectoryMetrics(
            exploration_diversity=0.5,
            convergence_rate=0.5,
            stability_score=0.5,
            consecutive_declines=0,
            best_score=50,
            best_expression="rank(close)",
            num_iterations=5,
        )
        strategy = select_strategy(metrics, current_score=50, nesting_depth=9)
        assert strategy == EvolutionStrategy.SIMPLIFY

    def test_select_strategy_exploit_high_score(self):
        from qsearch.lib._trajectory import TrajectoryMetrics
        metrics = TrajectoryMetrics(
            exploration_diversity=0.2,
            convergence_rate=0.8,
            stability_score=0.9,
            consecutive_declines=0,
            best_score=80,
            best_expression="rank(close)",
            num_iterations=10,
        )
        strategy = select_strategy(metrics, current_score=70)
        assert strategy == EvolutionStrategy.EXPLOIT

    def test_select_strategy_explore_low_score_early(self):
        from qsearch.lib._trajectory import TrajectoryMetrics
        metrics = TrajectoryMetrics(
            exploration_diversity=0.5,
            convergence_rate=0.3,
            stability_score=0.3,
            consecutive_declines=0,
            best_score=20,
            best_expression="rank(close)",
            num_iterations=2,
        )
        strategy = select_strategy(metrics, current_score=15)
        assert strategy == EvolutionStrategy.EXPLORE

    def test_select_strategy_recombine_plateaued(self):
        from qsearch.lib._trajectory import TrajectoryMetrics
        metrics = TrajectoryMetrics(
            exploration_diversity=0.5,
            convergence_rate=0.2,
            stability_score=0.3,
            consecutive_declines=3,
            best_score=50,
            best_expression="rank(close)",
            num_iterations=5,
        )
        strategy = select_strategy(metrics, current_score=40)
        assert strategy == EvolutionStrategy.RECOMBINE

    def test_select_strategy_with_insights_anti_pattern(self):
        from qsearch.lib._trajectory import TrajectoryMetrics
        metrics = TrajectoryMetrics(
            exploration_diversity=0.5,
            convergence_rate=0.5,
            stability_score=0.5,
            consecutive_declines=0,
            best_score=50,
            best_expression="rank(close)",
            num_iterations=5,
        )
        insights = [
            InsightSignal(insight_type="anti_pattern", key="no_nonlinear",
                          confidence=0.9, evidence_count=5),
        ]
        strategy = select_strategy(metrics, current_score=40, insights=insights)
        assert strategy == EvolutionStrategy.EXPLORE

    def test_select_strategy_with_insights_top_operator(self):
        from qsearch.lib._trajectory import TrajectoryMetrics
        metrics = TrajectoryMetrics(
            exploration_diversity=0.5,
            convergence_rate=0.5,
            stability_score=0.5,
            consecutive_declines=0,
            best_score=50,
            best_expression="rank(close)",
            num_iterations=5,
        )
        insights = [
            InsightSignal(insight_type="top_operator", key="rank",
                          confidence=0.85, evidence_count=5),
        ]
        strategy = select_strategy(metrics, current_score=45, insights=insights)
        assert strategy == EvolutionStrategy.EXPLOIT

    def test_select_strategy_with_dict_insights(self):
        from qsearch.lib._trajectory import TrajectoryMetrics
        metrics = TrajectoryMetrics(
            exploration_diversity=0.5,
            convergence_rate=0.5,
            stability_score=0.5,
            consecutive_declines=0,
            best_score=50,
            best_expression="rank(close)",
            num_iterations=5,
        )
        insights = [
            {"insight_type": "anti_pattern", "key": "no_nonlinear",
             "confidence": 0.9, "evidence_count": 5, "value": "bad"},
        ]
        strategy = select_strategy(metrics, current_score=40, insights=insights)
        assert strategy == EvolutionStrategy.EXPLORE

    def test_threshold_constants(self):
        assert INSIGHT_CONFIDENCE_THRESHOLD == 0.7
        assert INSIGHT_MIN_EVIDENCE == 3
