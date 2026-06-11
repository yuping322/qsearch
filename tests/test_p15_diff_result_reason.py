"""Regression tests for DiffSearchResult.reason field (P2.0, 2026-06-06).

Bug: ``search_from_seed`` previously returned ``valid=False`` with no
diagnostic. The P5 caller (``_run_single_diff``) silently discarded the
seed, leaving no way to tell apart a snap failure, a parser rejection, or
low IC. This test pins the new ``reason`` field on ``DiffSearchResult``
and the corresponding log line in the P5 caller.

All tests are unit-level — they mock the trainer and snap_formula paths
so no torch training is performed.
"""
import logging
from unittest.mock import MagicMock, patch

import pytest


# ── 1. DiffSearchResult.reason field exists with correct default ─────


class TestDiffSearchResultReason:
    def test_reason_field_exists(self):
        from qsearch.engine.diff.searcher import DiffSearchResult
        r = DiffSearchResult(
            expression="rank(close)", ic=0.05, snapped=True, verified=True,
        )
        assert hasattr(r, "reason"), (
            "DiffSearchResult must have a 'reason' field (P2.0)"
        )
        # Default empty string keeps backward compatibility for code that
        # constructs DiffSearchResult without supplying a reason.
        assert r.reason == ""

    def test_reason_field_accepts_string(self):
        from qsearch.engine.diff.searcher import DiffSearchResult
        r = DiffSearchResult(
            expression="rank(close)", ic=0.05, snapped=True, verified=True,
            reason="ok",
        )
        assert r.reason == "ok"

    def test_reason_can_be_constructed_with_all_known_values(self):
        """Pin the three reachable reason values so a refactor that
        renames them is a deliberate, reviewed change. (Previously
        pinned 4 values including ``expression_fallback``; removed
        2026-06-07 because the BUG-FIX guard at searcher.py:196 makes
        it unreachable — empty formula is caught by the first branch
        and triggers ``empty_snap``, never ``expression_fallback``.)"""
        from qsearch.engine.diff.searcher import DiffSearchResult
        for reason in ("ok", "empty_snap", "parser_rejected"):
            r = DiffSearchResult(
                expression="rank(close)", ic=0.0, snapped=False, verified=False,
                reason=reason,
            )
            assert r.reason == reason


# ── 2. search_from_seed populates reason from snap output ────────────


class TestSearchFromSeedReason:
    """Pin the reason classification logic added in P2.0.

    The trainer is fully mocked so no real torch ops fire. The mock
    pattern is wrapped in a single ``patches`` fixture that stays alive
    for the duration of each test, so the ``search_from_seed`` call
    below sees the mocks.
    """

    @pytest.fixture
    def patches(self, monkeypatch):
        """Apply the standard set of mocks for a search_from_seed call.

        Returns a dict of mock handles so individual tests can swap out
        the snap_formula return value.
        """
        from qsearch.engine.diff.searcher import DiffAlphaSearcher
        from qsearch.engine.diff.config import DiffSearchConfig

        cfg = DiffSearchConfig(search_iters=2, hardening_iters=1, verbose=False)
        searcher = DiffAlphaSearcher(config=cfg)

        mock_trainer = MagicMock()
        mock_trainer.tree = MagicMock()
        mock_trainer.train.return_value = {"best_ic": 0.05, "fd_recoveries": 0}
        searcher._ensure_data = MagicMock(
            return_value={"var_tensors": {}, "forward_returns": None}
        )

        snap_mock = MagicMock(return_value=("rank(close)", True, ""))
        monkeypatch.setattr(
            "qsearch.engine.diff.searcher.DiffAlphaTrainer",
            MagicMock(return_value=mock_trainer),
        )
        monkeypatch.setattr("qsearch.engine.diff.searcher.snap_formula", snap_mock)
        monkeypatch.setattr(
            "qsearch.engine.diff.searcher.init_tree_from_formula",
            MagicMock(return_value=True),
        )

        return {"searcher": searcher, "snap_mock": snap_mock}

    def test_reason_ok_for_valid_snap(self, patches):
        from qsearch.engine.diff.searcher import DiffSearchResult
        patches["snap_mock"].return_value = ("rank(close)", True, "")
        r = patches["searcher"].search_from_seed(
            "rank(close)", universe="csi500",
            start_date="2024-01-01", end_date="2024-02-01", horizon=2,
        )
        assert isinstance(r, DiffSearchResult)
        assert r.reason == "ok", f"expected 'ok', got {r.reason!r}"
        assert r.valid is True

    def test_reason_empty_snap(self, patches):
        """When snap_formula returns empty string + valid=False, the
        reason is 'empty_snap' (the BUG-FIX guard at searcher.py:172
        substitutes 'identity(close)' as expression)."""
        from qsearch.engine.diff.searcher import DiffSearchResult
        patches["snap_mock"].return_value = ("", False, "")
        r = patches["searcher"].search_from_seed(
            "rank(close)", universe="csi500",
            start_date="2024-01-01", end_date="2024-02-01", horizon=2,
        )
        assert isinstance(r, DiffSearchResult)
        assert r.reason == "empty_snap", f"expected 'empty_snap', got {r.reason!r}"
        # valid is False because expression='identity(close)' != formula=''
        assert r.valid is False
        assert r.expression == "identity(close)"

    def test_reason_parser_rejected(self, patches):
        """Non-empty formula + valid=False → parser_rejected."""
        from qsearch.engine.diff.searcher import DiffSearchResult
        patches["snap_mock"].return_value = ("malformed(!!", False, "")
        r = patches["searcher"].search_from_seed(
            "rank(close)", universe="csi500",
            start_date="2024-01-01", end_date="2024-02-01", horizon=2,
        )
        assert isinstance(r, DiffSearchResult)
        assert r.reason == "parser_rejected", f"expected 'parser_rejected', got {r.reason!r}"
        assert r.valid is False


# ── 3. _run_single_diff logs the reason for valid=False ──────────────


class TestRunSingleDiffLogging:
    """The P5 caller must surface the reason via a log line so P5
    diagnostics can spot silent seed discards."""

    def test_run_single_diff_logs_valid_false_reason(self, caplog, monkeypatch):
        """Patch ``search_from_seed`` to return a result with valid=False +
        reason='parser_rejected', and confirm the P5 log line includes
        the reason. The SmartPipeline instance is constructed with
        ``__new__`` to bypass ``__init__`` (we only need
        ``_run_single_diff``)."""
        from qsearch.engine.diff.searcher import DiffSearchResult
        from qsearch.pipeline.smart_pipeline import SmartPipeline

        sp = SmartPipeline.__new__(SmartPipeline)

        # _run_single_diff reads:
        #   self.ctx.cfg.stock_pools (for pool)
        #   self.cfg.smart_diff_iters / self.cfg.smart_diff_harden (for config)
        #   self.ctx.cfg.effective_start_date() / effective_end_date()
        #   self.ctx.cfg.horizon
        #   self.ctx.zoo
        #   self._evaluator_pool
        #   self._expr_to_theme
        # We mock both ``self.cfg`` (top-level PipelineConfig) and
        # ``self.ctx.cfg`` (the merged run config) — they are distinct
        # attributes on the SmartPipeline instance.
        sp.cfg = MagicMock()
        sp.cfg.smart_diff_iters = 10
        sp.cfg.smart_diff_harden = 5

        sp.ctx = MagicMock()
        sp.ctx.cfg = MagicMock()
        sp.ctx.cfg.stock_pools = ["csi500"]
        sp.ctx.cfg.effective_start_date.return_value = "2024-01-01"
        sp.ctx.cfg.effective_end_date.return_value = "2024-02-01"
        sp.ctx.cfg.horizon = 5
        sp.ctx.zoo = MagicMock()
        sp._evaluator_pool = {}
        sp._expr_to_theme = {}

        result = DiffSearchResult(
            expression="malformed(!!", ic=-0.01, snapped=True, verified=False,
            valid=False, reason="parser_rejected",
        )
        # Set _diff_searcher directly so _run_single_diff's
        # ``hasattr(self, '_diff_searcher')`` check is True and the
        # internal DiffAlphaSearcher is not constructed.
        sp._diff_searcher = MagicMock()
        sp._diff_searcher.search_from_seed = MagicMock(return_value=result)

        with caplog.at_level(logging.INFO, logger="qsearch.pipeline.smart_pipeline"):
            sp._run_single_diff("rank(close)")

        info_messages = [
            r.getMessage() for r in caplog.records
            if r.name == "qsearch.pipeline.smart_pipeline"
            and r.levelno == logging.INFO
        ]
        assert any(
            "valid=False" in m and "parser_rejected" in m and "rank(close" in m
            for m in info_messages
        ), (
            "P5 caller must log a line with reason='parser_rejected' "
            f"when search_from_seed returns valid=False. Got: {info_messages!r}"
        )


# ── 4. search_from_seed always logs regex+seeding fallback ───────────


class TestRegexSeedingFallbackLog:
    """P2.0: when init_tree_from_formula and seed_pytorch_weights both
    fail, an INFO log line must be emitted regardless of `verbose`
    (production `_run_single_diff` calls with `verbose=False` default)."""

    def test_fallback_log_emitted_even_when_verbose_false(self, caplog, monkeypatch):
        from qsearch.engine.diff.searcher import DiffSearchResult
        from qsearch.engine.diff.searcher import DiffAlphaSearcher
        from qsearch.engine.diff.config import DiffSearchConfig

        cfg = DiffSearchConfig(search_iters=2, hardening_iters=1, verbose=False)
        searcher = DiffAlphaSearcher(config=cfg)

        mock_trainer = MagicMock()
        mock_trainer.tree = MagicMock()
        mock_trainer.train.return_value = {"best_ic": 0.0, "fd_recoveries": 0}
        searcher._ensure_data = MagicMock(return_value={"var_tensors": {}, "forward_returns": None})

        with patch("qsearch.engine.diff.searcher.DiffAlphaTrainer", return_value=mock_trainer), \
             patch("qsearch.engine.diff.searcher.init_tree_from_formula", return_value=False), \
             patch("qsearch.engine.diff.searcher.seed_pytorch_weights", return_value=False), \
             patch("qsearch.engine.diff.searcher.snap_formula", return_value=("rank(close)", True, "")):
            with caplog.at_level(logging.INFO, logger="qsearch.engine.diff.searcher"):
                searcher.search_from_seed(
                    "some_unmatched_formula(xyz)",
                    universe="csi500",
                    start_date="2024-01-01", end_date="2024-02-01",
                    horizon=2, verbose=False,  # ← verbose=False: must still log
                )

        messages = [r.getMessage() for r in caplog.records
                    if r.name == "qsearch.engine.diff.searcher"
                    and r.levelno == logging.INFO]
        assert any("init fallback to random" in m and "regex + seeding both failed" in m
                   for m in messages), (
            "P2.0: must log the random-init fallback at INFO regardless "
            f"of verbose flag. Got: {messages!r}"
        )


# ── 5. _run_single_diff warns loudly on regression of BUG-FIX guard ──


class TestRunSingleDiffEmptyExpressionWarning:
    """P2.0 (2026-06-07): if the BUG-FIX guard in searcher.py:196 is
    ever regressed (i.e. ``expression`` becomes ``None`` or ``""``),
    ``_run_single_diff`` must log at WARNING — not stay silent.
    """

    def _make_sp(self, result):
        """Build a SmartPipeline instance bypassing __init__."""
        from qsearch.pipeline.smart_pipeline import SmartPipeline

        sp = SmartPipeline.__new__(SmartPipeline)
        sp.cfg = MagicMock()
        sp.cfg.smart_diff_iters = 10
        sp.cfg.smart_diff_harden = 5

        sp.ctx = MagicMock()
        sp.ctx.cfg = MagicMock()
        sp.ctx.cfg.stock_pools = ["csi500"]
        sp.ctx.cfg.effective_start_date.return_value = "2024-01-01"
        sp.ctx.cfg.effective_end_date.return_value = "2024-02-01"
        sp.ctx.cfg.horizon = 5
        sp.ctx.zoo = MagicMock()
        sp._evaluator_pool = {}
        sp._expr_to_theme = {}
        sp._diff_searcher = MagicMock()
        sp._diff_searcher.search_from_seed = MagicMock(return_value=result)
        return sp

    def test_warning_when_expression_is_empty(self, caplog):
        from qsearch.engine.diff.searcher import DiffSearchResult

        # Simulate a regression: BUG-FIX guard is broken, expression is "".
        result = DiffSearchResult(
            expression="", ic=0.0, snapped=False, verified=False,
            valid=False, reason="empty_snap",
        )
        sp = self._make_sp(result)

        with caplog.at_level(logging.WARNING, logger="qsearch.pipeline.smart_pipeline"):
            sp._run_single_diff("rank(close)")

        warnings = [r.getMessage() for r in caplog.records
                    if r.name == "qsearch.pipeline.smart_pipeline"
                    and r.levelno == logging.WARNING]
        assert any(
            "empty/None expression" in m and "BUG-FIX guard" in m
            for m in warnings
        ), (
            "P2.0: regression of BUG-FIX guard must produce a WARNING, "
            f"not silent skip. Got: {warnings!r}"
        )

    def test_warning_when_expression_is_none(self, caplog):
        from qsearch.engine.diff.searcher import DiffSearchResult

        result = DiffSearchResult(
            expression=None, ic=0.0, snapped=False, verified=False,
            valid=False, reason="empty_snap",
        )
        sp = self._make_sp(result)

        with caplog.at_level(logging.WARNING, logger="qsearch.pipeline.smart_pipeline"):
            sp._run_single_diff("rank(close)")

        warnings = [r.getMessage() for r in caplog.records
                    if r.name == "qsearch.pipeline.smart_pipeline"
                    and r.levelno == logging.WARNING]
        assert any("empty/None expression" in m for m in warnings), (
            f"P2.0: expression=None must also warn. Got: {warnings!r}"
        )
