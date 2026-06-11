"""
Test suite for qsearch.review — dual LLM cross-review and A/B test framework.

Covers:
  - CrossReviewResult dataclass
  - CrossReviewer (4 merge strategies, batch review, edge cases, parsing)
  - ABTestRunner (basic run, stress test, agree/disagree extremes)
  - ABTestReport (to_markdown, to_dict)
"""

import json
import logging
from unittest.mock import MagicMock

import numpy as np
import pytest

from qsearch.review.cross_review import CrossReviewer, CrossReviewResult
try:
    from qsearch.review.ab_test import ABTestRunner, ABTestReport
except ModuleNotFoundError:
    pytest.skip("Skipped: review.ab_test (deleted)", allow_module_level=True)

logging.basicConfig(level=logging.CRITICAL)


# ═══════════════════════════════════════════════════════════════
#  Helpers
# ═══════════════════════════════════════════════════════════════

def _make_mock_llm(generate_return: str):
    """Create a mock LLM with a generate() method returning a preset string."""
    llm = MagicMock()
    llm.generate = MagicMock(return_value=generate_return)
    return llm


def _make_mock_factor(expression="rank(close/open - 1)", rank_ic=0.04, ic_ir=0.5, sharpe=0.8):
    """Create a mock factor entry with expression and metrics dict."""
    entry = MagicMock()
    entry.expression = expression
    entry.metrics = {"rank_ic": rank_ic, "ic_ir": ic_ir, "sharpe": sharpe}
    return entry


def _llm_response(ors=70, interp=60, rec="adopt"):
    """Build a well-formed LLM response string."""
    return (
        f"OVERFITTING={ors}\n"
        f"INTERPRETABILITY={interp}\n"
        f"RECOMMENDATION={rec}"
    )


SAMPLE_FACTORS = [
    ("rank(close/open - 1)", 0.045, 0.60, 0.9),
    ("ts_delta(close, 5) / ts_delta(close, 20)", 0.030, 0.42, 0.5),
    ("rank(ts_corr(close, volume, 20))", 0.025, 0.35, 0.4),
    ("zscore(close) * rank(volume)", 0.018, 0.28, 0.3),
    ("ts_mean(close, 10) / ts_mean(close, 60) - 1", 0.055, 0.72, 1.2),
]


# ═══════════════════════════════════════════════════════════════
#  1. CrossReviewResult dataclass
# ═══════════════════════════════════════════════════════════════

class TestCrossReviewResult:
    def test_default_values(self):
        r = CrossReviewResult(expression="x")
        assert r.expression == "x"
        assert r.agreement is False
        assert r.disagreement_score == 0.0
        assert r.divergence_flags == []
        assert r.metrics == {}

    def test_full_result(self):
        r = CrossReviewResult(
            expression="rank(close)",
            metrics={"rank_ic": 0.04},
            primary_overfitting=80,
            primary_interpretability=70,
            primary_recommendation="adopt",
            secondary_overfitting=75,
            secondary_interpretability=65,
            secondary_recommendation="adopt",
            agreement=True,
            consensus_overfitting=75,
            consensus_interpretability=65,
            consensus_recommendation="adopt",
            disagreement_score=0.05,
            divergence_flags=[],
        )
        assert r.agreement is True
        assert r.consensus_recommendation == "adopt"


# ═══════════════════════════════════════════════════════════════
#  2. CrossReviewer — basic
# ═══════════════════════════════════════════════════════════════

class TestCrossReviewerBasic:
    def test_agreement_adopt(self):
        p = _make_mock_llm(_llm_response(80, 70, "adopt"))
        s = _make_mock_llm(_llm_response(75, 65, "adopt"))
        reviewer = CrossReviewer(p, s)
        result = reviewer.review_single("rank(close/open - 1)", {"rank_ic": 0.04})

        assert result.agreement is True
        assert result.primary_recommendation == "adopt"
        assert result.secondary_recommendation == "adopt"
        assert result.consensus_recommendation == "adopt"
        assert result.primary_overfitting == 80.0
        assert result.secondary_overfitting == 75.0
        assert result.primary_interpretability == 70.0
        assert result.secondary_interpretability == 65.0

    def test_agreement_reject(self):
        p = _make_mock_llm(_llm_response(20, 15, "reject"))
        s = _make_mock_llm(_llm_response(25, 10, "reject"))
        reviewer = CrossReviewer(p, s)
        result = reviewer.review_single("ts_corr(close, close, 1)", {"rank_ic": 0.01})

        assert result.agreement is True
        assert result.consensus_recommendation == "reject"

    def test_disagreement_rec_conflict_conservative(self):
        p = _make_mock_llm(_llm_response(85, 80, "adopt"))
        s = _make_mock_llm(_llm_response(30, 25, "reject"))
        reviewer = CrossReviewer(p, s, strategy="conservative")
        result = reviewer.review_single("complex(formula)", {"rank_ic": 0.03})

        assert result.agreement is False
        assert "rec_conflict" in result.divergence_flags
        assert "ors_divergence" in result.divergence_flags
        assert "interp_divergence" in result.divergence_flags
        # conservative: reject > review > adopt, so reject wins
        assert result.consensus_recommendation == "reject"
        # min for scores
        assert result.consensus_overfitting == 30.0
        assert result.consensus_interpretability == 25.0
        assert result.disagreement_score > 0.5

    def test_disagreement_ors_only(self):
        p = _make_mock_llm(_llm_response(90, 60, "adopt"))
        s = _make_mock_llm(_llm_response(50, 55, "adopt"))
        reviewer = CrossReviewer(p, s)
        result = reviewer.review_single("rank(close)")

        assert result.agreement is True                  # rec 一致
        assert "ors_divergence" in result.divergence_flags
        assert "rec_conflict" not in result.divergence_flags
        # conservative: min ORS
        assert result.consensus_overfitting == 50.0

    def test_disagreement_interp_only(self):
        p = _make_mock_llm(_llm_response(70, 85, "review"))
        s = _make_mock_llm(_llm_response(65, 20, "review"))
        reviewer = CrossReviewer(p, s)
        result = reviewer.review_single("rank(close)")

        assert result.agreement is True
        assert "interp_divergence" in result.divergence_flags
        assert "rec_conflict" not in result.divergence_flags
        assert result.consensus_interpretability == 20.0


# ═══════════════════════════════════════════════════════════════
#  3. CrossReviewer — merge strategies
# ═══════════════════════════════════════════════════════════════

class TestCrossReviewerStrategies:
    def _make_disagreeing_llms(self):
        p = _make_mock_llm(_llm_response(85, 80, "adopt"))
        s = _make_mock_llm(_llm_response(30, 25, "reject"))
        return p, s

    def test_conservative_disagree(self):
        p, s = self._make_disagreeing_llms()
        reviewer = CrossReviewer(p, s, strategy="conservative")
        result = reviewer.review_single("x")
        assert result.consensus_overfitting == 30.0
        assert result.consensus_interpretability == 25.0
        assert result.consensus_recommendation == "reject"

    def test_average_disagree(self):
        p, s = self._make_disagreeing_llms()
        reviewer = CrossReviewer(p, s, strategy="average")
        result = reviewer.review_single("x")
        assert result.consensus_overfitting == 57.5
        assert result.consensus_interpretability == 52.5
        # average: primary wins on rec tiebreak
        assert result.consensus_recommendation == "adopt"

    def test_primary_wins_disagree(self):
        p, s = self._make_disagreeing_llms()
        reviewer = CrossReviewer(p, s, strategy="primary_wins")
        result = reviewer.review_single("x")
        assert result.consensus_overfitting == 85.0
        assert result.consensus_interpretability == 80.0
        assert result.consensus_recommendation == "adopt"

    def test_flag_only_disagree(self):
        p, s = self._make_disagreeing_llms()
        reviewer = CrossReviewer(p, s, strategy="flag_only")
        result = reviewer.review_single("x")
        # flag_only: 不改值，保留 primary
        assert result.consensus_overfitting == 85.0
        assert result.consensus_interpretability == 80.0
        assert result.consensus_recommendation == "adopt"
        assert result.agreement is False
        assert "rec_conflict" in result.divergence_flags

    def test_review_vs_adopt_conservative(self):
        """review vs adopt → conservative picks review."""
        p = _make_mock_llm(_llm_response(70, 60, "adopt"))
        s = _make_mock_llm(_llm_response(65, 55, "review"))
        reviewer = CrossReviewer(p, s, strategy="conservative")
        result = reviewer.review_single("x")
        assert result.consensus_recommendation == "review"

    def test_review_vs_reject_conservative(self):
        """review vs reject → conservative picks reject."""
        p = _make_mock_llm(_llm_response(50, 40, "review"))
        s = _make_mock_llm(_llm_response(45, 35, "reject"))
        reviewer = CrossReviewer(p, s, strategy="conservative")
        result = reviewer.review_single("x")
        assert result.consensus_recommendation == "reject"


# ═══════════════════════════════════════════════════════════════
#  4. CrossReviewer — edge cases
# ═══════════════════════════════════════════════════════════════

class TestCrossReviewerEdgeCases:
    def test_empty_metrics(self):
        p = _make_mock_llm(_llm_response(60, 50, "review"))
        s = _make_mock_llm(_llm_response(55, 45, "review"))
        reviewer = CrossReviewer(p, s)
        result = reviewer.review_single("rank(close)", {})
        assert result.agreement is True
        assert result.consensus_overfitting == 55.0

    def test_llm_returns_garbage_then_parse(self):
        """LLM returns nonsense text — should default to 50/50/review."""
        p = _make_mock_llm("Random text without structured output")
        s = _make_mock_llm(_llm_response(70, 60, "adopt"))
        reviewer = CrossReviewer(p, s)
        result = reviewer.review_single("rank(close)", {"rank_ic": 0.04})

        # primary should default to 50/50/review since parsing fails
        assert result.primary_overfitting == 50.0
        assert result.primary_interpretability == 50.0
        assert result.primary_recommendation == "review"
        # secondary should parse correctly
        assert result.secondary_overfitting == 70.0
        assert result.secondary_interpretability == 60.0
        assert result.secondary_recommendation == "adopt"

    def test_llm_returns_partial(self):
        """LLM returns only OVERFITTING and INTERPRETABILITY, no recommendation."""
        p = _make_mock_llm("OVERFITTING=60\nINTERPRETABILITY=55\n(no rec line)")
        s = _make_mock_llm(_llm_response(65, 50, "review"))
        reviewer = CrossReviewer(p, s)
        result = reviewer.review_single("rank(close)")

        assert result.primary_overfitting == 60.0
        assert result.primary_interpretability == 55.0
        # no recommendation found → defaults to "review"
        assert result.primary_recommendation == "review"

    def test_llm_generate_raises(self):
        """LLM.generate() raises an exception — should default gracefully."""
        p = _make_mock_llm(_llm_response(70, 60, "adopt"))
        s = MagicMock()
        s.generate = MagicMock(side_effect=RuntimeError("API error"))
        reviewer = CrossReviewer(p, s)
        result = reviewer.review_single("rank(close)")

        # secondary should default to 50/50/review on error
        assert result.secondary_overfitting == 50.0
        assert result.secondary_interpretability == 50.0
        assert result.secondary_recommendation == "review"

    def test_llm_with_chinese_punctuation(self):
        """LLM uses Chinese colon/punctuation in output."""
        p = _make_mock_llm("OVERFITTING：80\nINTERPRETABILITY：70\nRECOMMENDATION：adopt")
        s = _make_mock_llm(_llm_response(75, 65, "adopt"))
        reviewer = CrossReviewer(p, s)
        result = reviewer.review_single("rank(close)")

        assert result.primary_overfitting == 80.0
        assert result.primary_interpretability == 70.0
        assert result.primary_recommendation == "adopt"

    def test_llm_with_near_boundary_scores(self):
        """Score near boundaries (0, 100, negatives, >100)."""
        p = _make_mock_llm("OVERFITTING=-10\nINTERPRETABILITY=150\nRECOMMENDATION=review")
        s = _make_mock_llm(_llm_response(50, 50, "review"))
        reviewer = CrossReviewer(p, s)
        result = reviewer.review_single("rank(close)")

        assert 0.0 <= result.primary_overfitting <= 100.0
        assert 0.0 <= result.primary_interpretability <= 100.0

    def test_batch_review_returns_correct_count(self):
        p = _make_mock_llm(_llm_response(70, 60, "adopt"))
        s = _make_mock_llm(_llm_response(65, 55, "adopt"))
        reviewer = CrossReviewer(p, s)

        factors = [_make_mock_factor(expr, ic, ir, sh)
                   for expr, ic, ir, sh in SAMPLE_FACTORS]
        results = reviewer.review_batch(factors)
        assert len(results) == len(SAMPLE_FACTORS)
        assert all(isinstance(r, CrossReviewResult) for r in results)

    def test_batch_review_empty(self):
        p = _make_mock_llm(_llm_response(70, 60, "adopt"))
        s = _make_mock_llm(_llm_response(65, 55, "adopt"))
        reviewer = CrossReviewer(p, s)
        results = reviewer.review_batch([])
        assert results == []

    def test_batch_review_with_dict_entries(self):
        """Test batch review with plain dict instead of object."""
        p = _make_mock_llm(_llm_response(70, 60, "adopt"))
        s = _make_mock_llm(_llm_response(65, 55, "adopt"))
        reviewer = CrossReviewer(p, s)
        results = reviewer.review_batch([{"expression": "rank(close)"}])
        assert len(results) == 1
        assert results[0].expression == "rank(close)"


# ═══════════════════════════════════════════════════════════════
#  5. CrossReviewer — parsing
# ═══════════════════════════════════════════════════════════════

class TestCrossReviewerParsing:
    def test_parse_scores_standard(self):
        ors, interp = CrossReviewer._parse_scores(
            "OVERFITTING=75\nINTERPRETABILITY=60\nRECOMMENDATION=adopt"
        )
        assert ors == 75.0
        assert interp == 60.0

    def test_parse_scores_case_insensitive(self):
        ors, interp = CrossReviewer._parse_scores(
            "overfitting=80\ninterpretability=55"
        )
        assert ors == 80.0
        assert interp == 55.0

    def test_parse_scores_with_spaces(self):
        ors, interp = CrossReviewer._parse_scores(
            "OVERFITTING = 90\nINTERPRETABILITY = 85"
        )
        assert ors == 90.0
        assert interp == 85.0

    def test_parse_scores_empty(self):
        ors, interp = CrossReviewer._parse_scores("")
        assert ors == 50.0
        assert interp == 50.0

    def test_parse_scores_one_missing(self):
        ors, interp = CrossReviewer._parse_scores("OVERFITTING=70")
        assert ors == 70.0
        assert interp == 50.0

    def test_parse_recommendation_standard(self):
        assert CrossReviewer._parse_recommendation("RECOMMENDATION=adopt") == "adopt"
        assert CrossReviewer._parse_recommendation("RECOMMENDATION=review") == "review"
        assert CrossReviewer._parse_recommendation("RECOMMENDATION=reject") == "reject"

    def test_parse_recommendation_from_last_line(self):
        """If no RECOMMENDATION= line, takes last adopt/review/reject word."""
        assert CrossReviewer._parse_recommendation("some text\nadopt") == "adopt"
        assert CrossReviewer._parse_recommendation("blah\n  reject  ") == "reject"

    def test_parse_recommendation_empty(self):
        assert CrossReviewer._parse_recommendation("") == "review"

    def test_parse_recommendation_ignore_partial(self):
        """Should not match words containing adopt/review/reject."""
        assert CrossReviewer._parse_recommendation("pre-review\npost-adoption") == "review"
        # "review" is a standalone token in "pre-review", but the split would give "pre-review"
        # which != "review". So it would look further. The last line "post-adoption" != "adopt".
        # So default to "review".


# ═══════════════════════════════════════════════════════════════
#  6. ABTestReport
# ═══════════════════════════════════════════════════════════════

class TestABTestReport:
    def test_defaults(self):
        r = ABTestReport()
        assert r.n_factors == 0
        assert r.agreement_rate == 0.0
        assert r.ors_correlation == 0.0

    def test_to_dict(self):
        r = ABTestReport(n_factors=10, agreement_rate=0.8)
        d = r.to_dict()
        assert d["n_factors"] == 10
        assert d["agreement_rate"] == 0.8
        assert "per_factor" in d

    def test_to_markdown_contains_sections(self):
        r = ABTestReport(n_factors=5, strategy="conservative",
                         agreement_rate=0.8, ors_correlation=0.92,
                         recommendation_divergence={"adopt→adopt": 3, "adopt→review": 2},
                         primary_rec_distribution={"adopt": 3, "review": 2, "reject": 0},
                         secondary_rec_distribution={"adopt": 3, "review": 2, "reject": 0},
                         consensus_rec_distribution={"adopt": 3, "review": 2, "reject": 0})
        md = r.to_markdown()
        assert "A/B" in md
        assert "一致性" in md
        assert "80.0%" in md
        assert "adopt" in md
        assert "review" in md

    def test_to_markdown_empty_report(self):
        r = ABTestReport()
        md = r.to_markdown()
        assert "A/B" in md
        assert "0" in md


# ═══════════════════════════════════════════════════════════════
#  7. ABTestRunner — basic
# ═══════════════════════════════════════════════════════════════

class TestABTestRunnerBasic:
    def test_run_single_factor(self):
        p = _make_mock_llm(_llm_response(80, 70, "adopt"))
        s = _make_mock_llm(_llm_response(75, 65, "adopt"))
        runner = ABTestRunner(p, s)
        factors = [_make_mock_factor()]
        report = runner.run(factors)

        assert report.n_factors == 1
        assert report.agreement_rate == 1.0
        assert report.n_rec_conflict == 0
        assert report.rec_changed_by_dual == 0
        assert len(report.per_factor) == 1
        assert report.per_factor[0]["expression"] == "rank(close/open - 1)"

    def test_run_multiple_factors_all_agree(self):
        n = 10
        p = _make_mock_llm(_llm_response(80, 70, "adopt"))
        s = _make_mock_llm(_llm_response(75, 65, "adopt"))
        runner = ABTestRunner(p, s)
        factors = [_make_mock_factor() for _ in range(n)]
        report = runner.run(factors)

        assert report.n_factors == n
        assert report.agreement_rate == 1.0
        assert report.n_rec_conflict == 0
        assert report.n_flagged == 0

    def test_run_all_disagree(self):
        n = 10
        p = _make_mock_llm(_llm_response(85, 80, "adopt"))
        s = _make_mock_llm(_llm_response(25, 20, "reject"))
        runner = ABTestRunner(p, s, strategy="conservative")
        factors = [_make_mock_factor() for _ in range(n)]
        report = runner.run(factors)

        assert report.n_factors == n
        assert report.agreement_rate == 0.0
        assert report.n_rec_conflict == n
        assert report.n_flagged == n
        assert report.rec_changed_by_dual == n  # all changed from adopt to reject

    def test_run_mixed_agreement(self):
        """Simulate mixed responses: different LLM responses per factor."""
        p = MagicMock()
        p.generate = MagicMock(side_effect=[
            _llm_response(80, 70, "adopt"),
            _llm_response(80, 70, "adopt"),
            _llm_response(80, 70, "adopt"),
            _llm_response(30, 25, "reject"),
            _llm_response(50, 45, "review"),
        ])
        s = MagicMock()
        s.generate = MagicMock(side_effect=[
            _llm_response(75, 65, "adopt"),    # agree
            _llm_response(20, 15, "reject"),    # disagree: adopt vs reject
            _llm_response(70, 60, "review"),    # disagree: adopt vs review
            _llm_response(25, 20, "reject"),    # agree: reject
            _llm_response(50, 45, "review"),    # agree: review
        ])
        runner = ABTestRunner(p, s, strategy="conservative")
        factors = [_make_mock_factor() for _ in range(5)]
        report = runner.run(factors)

        # agreement: factors 0, 3, 4 → 3/5
        assert report.agreement_rate == 0.6
        # conflicts: factors 1, 2
        assert report.n_rec_conflict == 2
        # rec_changed: factor 1 (adopt→reject), factor 2 (adopt→review)
        assert report.rec_changed_by_dual == 2

    def test_run_empty_factors(self):
        p = _make_mock_llm(_llm_response(70, 60, "adopt"))
        s = _make_mock_llm(_llm_response(65, 55, "adopt"))
        runner = ABTestRunner(p, s)
        report = runner.run([])
        assert report.n_factors == 0
        assert report.agreement_rate == 0.0

    def test_run_stress_many_factors(self):
        """Stress test with 100 factors."""
        n = 100
        np.random.seed(42)
        responses = []
        for _ in range(n):
            ors = int(np.random.uniform(30, 90))
            interp = int(np.random.uniform(20, 80))
            rec = np.random.choice(["adopt", "review", "reject"])
            responses.append(_llm_response(ors, interp, rec))

        p = _make_mock_llm("")  # will be overridden
        p.generate = MagicMock(side_effect=responses)

        s = _make_mock_llm("")
        s_responses = []
        for _ in range(n):
            ors = int(np.random.uniform(30, 90))
            interp = int(np.random.uniform(20, 80))
            rec = np.random.choice(["adopt", "review", "reject"])
            s_responses.append(_llm_response(ors, interp, rec))
        s.generate = MagicMock(side_effect=s_responses)

        runner = ABTestRunner(p, s)
        factors = [_make_mock_factor() for _ in range(n)]
        report = runner.run(factors)

        assert report.n_factors == n
        assert 0.0 <= report.agreement_rate <= 1.0
        assert len(report.per_factor) == n
        assert len(report.disagreement_distribution) == n
        assert -1.0 <= report.ors_correlation <= 1.0 or abs(report.ors_correlation) < 1e-9

        # Verify markdown renders
        md = report.to_markdown()
        assert "A/B" in md
        assert str(n) in md


# ═══════════════════════════════════════════════════════════════
#  8. ABTestRunner — report distribution accuracy
# ═══════════════════════════════════════════════════════════════

class TestABTestReportDistributions:
    def test_recommendation_distributions_match(self):
        p = _make_mock_llm(_llm_response(80, 70, "adopt"))
        s = _make_mock_llm(_llm_response(75, 65, "adopt"))
        runner = ABTestRunner(p, s)
        factors = [_make_mock_factor() for _ in range(5)]
        report = runner.run(factors)

        assert report.primary_rec_distribution["adopt"] == 5
        assert report.primary_rec_distribution["review"] == 0
        assert report.primary_rec_distribution["reject"] == 0

    def test_rec_divergence_matrix_entries(self):
        p = MagicMock()
        p.generate = MagicMock(side_effect=[
            _llm_response(80, 70, "adopt"),
            _llm_response(30, 25, "reject"),
            _llm_response(50, 45, "review"),
        ])
        s = MagicMock()
        s.generate = MagicMock(side_effect=[
            _llm_response(75, 65, "adopt"),
            _llm_response(20, 15, "reject"),
            _llm_response(50, 45, "review"),
        ])
        runner = ABTestRunner(p, s)
        factors = [_make_mock_factor() for _ in range(3)]
        report = runner.run(factors)

        assert report.recommendation_divergence["adopt→adopt"] == 1
        assert report.recommendation_divergence["reject→reject"] == 1
        assert report.recommendation_divergence["review→review"] == 1


# ═══════════════════════════════════════════════════════════════
#  9. CrossReviewResult — disagreement_score precision
# ═══════════════════════════════════════════════════════════════

class TestDisagreementScore:
    def test_full_agreement_zero_score(self):
        p = _make_mock_llm(_llm_response(70, 60, "adopt"))
        s = _make_mock_llm(_llm_response(70, 60, "adopt"))
        reviewer = CrossReviewer(p, s)
        result = reviewer.review_single("x")
        assert result.disagreement_score == 0.0

    def test_rec_divergence_partial_score(self):
        p = _make_mock_llm(_llm_response(70, 60, "adopt"))
        s = _make_mock_llm(_llm_response(70, 60, "review"))
        reviewer = CrossReviewer(p, s)
        result = reviewer.review_single("x")
        # ORS/interp diff = 0, rec diff: adopt(2) vs review(1) → abs(2-1)/2 = 0.5
        # disagreement = 0.3 * 0.5 = 0.15
        assert result.disagreement_score == 0.15

    def test_full_opposite_score(self):
        p = _make_mock_llm(_llm_response(100, 100, "adopt"))
        s = _make_mock_llm(_llm_response(0, 0, "reject"))
        reviewer = CrossReviewer(p, s)
        result = reviewer.review_single("x")
        # ors diff = 1.0, interp diff = 1.0, rec diff = |2-0|/2 = 1.0
        # disagreement = 0.35*1.0 + 0.35*1.0 + 0.3*1.0 = 1.0
        assert result.disagreement_score == 1.0


# ═══════════════════════════════════════════════════════════════
#  10. Integration-style: CrossReviewer with real-looking factors
# ═══════════════════════════════════════════════════════════════

class TestIntegrationStyle:
    def test_end_to_end_with_mock_pipeline_context(self):
        p = _make_mock_llm(_llm_response(75, 65, "adopt"))
        s = _make_mock_llm(_llm_response(70, 60, "adopt"))
        reviewer = CrossReviewer(p, s)

        factors = [_make_mock_factor(expr, ic, ir, sh)
                   for expr, ic, ir, sh in SAMPLE_FACTORS]
        results = reviewer.review_batch(factors)

        for r in results:
            assert r.agreement is True
            assert r.expression
            assert r.primary_overfitting == 75.0
            assert r.secondary_overfitting == 70.0

        runner = ABTestRunner(p, s)
        report = runner.run(factors)
        assert report.n_factors == len(SAMPLE_FACTORS)
        assert report.agreement_rate == 1.0

    def test_against_mock_as_in_smart_pipeline(self):
        """Test with MagicMock pattern matching smart_pipeline test helpers."""
        p = MagicMock()
        p.generate = MagicMock(return_value=_llm_response(65, 55, "review"))
        s = MagicMock()
        s.generate = MagicMock(return_value=_llm_response(60, 50, "review"))

        factors = []
        for expr, ic, ir, sh in SAMPLE_FACTORS:
            entry = MagicMock()
            entry.expression = expr
            entry.metrics = {"rank_ic": ic, "ic_ir": ir, "sharpe": sh}
            factors.append(entry)

        reviewer = CrossReviewer(p, s)
        results = reviewer.review_batch(factors)
        assert len(results) == len(SAMPLE_FACTORS)
        for r in results:
            assert r.consensus_recommendation == "review"
