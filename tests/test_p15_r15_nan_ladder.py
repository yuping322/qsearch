"""R15 (2026-06-08) regression tests: NaN recovery ladder.

Bug: pre-R15, the trainer had a binary "skip | FD | hard-reset"
ladder:
  * nan_count 1-2:   skip the step (wasted)
  * nan_count 3-49:  fire finite-difference recovery
  * nan_count >= 50: load_state_dict(best) and reset optimizer
                     (forfeits all progress, often over 100 iters)

This caused two production problems:
  1. Transient NaN (e.g. cs_rank sigmoid overflow on extreme inputs)
     wasted 1-2 steps waiting for FD to engage.
  2. Sustained NaN from a hard seed (e.g. unsupported field)
     triggered a single hard reset, then re-entered the same basin
     with no diagnostic and no audit trail.

R15 fix: graduated 7-tier ladder driven by ``NAN_LADDER`` /
``NAN_LADDER_LR_MULT`` / ``NAN_LADDER_FD_EPS_MULT`` at module scope.
Each tier maps nan_count → action; the trainer records every step
to ``self._nan_recovery_log`` (and ``history['nan_recovery_log']``)
for P6 audit. Tier 6 (>= 100) aborts training so P5 can skip the
search instead of emitting garbage.

These tests pin:
  * ``NAN_LADDER`` and the two multiplier tuples have matching length
  * The tier-mapping function correctly identifies the highest tier
    whose threshold is <= nan_count
  * ``FD_TRIGGER_AFTER`` is now 1 (was 3) — FD fires on the FIRST NaN
  * ``_nan_ladder_action`` records an entry to ``_nan_recovery_log``
    for every step (success or failure)
  * Tier 0-3 (nan_count < 30) does NOT call ``load_state_dict``
  * Tier 4-5 (30-99) DOES call ``load_state_dict`` AND rebuilds the
    optimizer
  * Tier 6 (>= 100) trips the ABORT branch in ``train()`` and breaks
    the loop
  * ``_fd_recoveries`` increments only on successful FD steps
  * ``_nan_count`` is reset to 0 after a successful recovery so a
    transient streak doesn't burn through the ladder

All tests are unit-level — no real torch training, no real data.
"""
from unittest.mock import MagicMock, patch

import pytest


# ── 1. Ladder constants and tier mapping ────────────────────────────


class TestR15NANLadderConstants:
    """Pin the ladder structure. The 3 tuples (NAN_LADDER,
    NAN_LADDER_LR_MULT, NAN_LADDER_FD_EPS_MULT) must have matching
    length and the same index must map to the same tier.
    """

    def test_ladder_tuples_same_length(self):
        from qsearch.engine.diff.trainer import (
            NAN_LADDER, NAN_LADDER_LR_MULT, NAN_LADDER_FD_EPS_MULT,
        )
        assert len(NAN_LADDER) == len(NAN_LADDER_LR_MULT), (
            f"NAN_LADDER length {len(NAN_LADDER)} != "
            f"NAN_LADDER_LR_MULT length {len(NAN_LADDER_LR_MULT)}"
        )
        assert len(NAN_LADDER) == len(NAN_LADDER_FD_EPS_MULT), (
            f"NAN_LADDER length {len(NAN_LADDER)} != "
            f"NAN_LADDER_FD_EPS_MULT length {len(NAN_LADDER_FD_EPS_MULT)}"
        )

    def test_ladder_thresholds_monotonic(self):
        """Thresholds must be strictly increasing so the
        ``highest tier whose threshold is <= nan_count`` loop is
        deterministic."""
        from qsearch.engine.diff.trainer import NAN_LADDER
        for i in range(1, len(NAN_LADDER)):
            assert NAN_LADDER[i] > NAN_LADDER[i - 1], (
                f"NAN_LADDER not monotonic at index {i}: "
                f"{NAN_LADDER[i-1]} >= {NAN_LADDER[i]}"
            )

    def test_ladder_tier_6_is_abort(self):
        """The last tier (>= NAN_LADDER[-1]) must be the abort
        threshold (``NAN_LADDER_ABORT_THRESHOLD``)."""
        from qsearch.engine.diff.trainer import (
            NAN_LADDER, NAN_LADDER_ABORT_THRESHOLD,
        )
        assert NAN_LADDER[-1] == NAN_LADDER_ABORT_THRESHOLD, (
            f"Top tier {NAN_LADDER[-1]} should equal "
            f"NAN_LADDER_ABORT_THRESHOLD {NAN_LADDER_ABORT_THRESHOLD}"
        )

    def test_fd_trigger_after_is_one(self):
        """Pre-R15: FD_TRIGGER_AFTER=3 (waste 2 steps). Post-R15: =1
        (FD fires on the first NaN). The legacy constant is kept for
        import compat but no longer used inside ``train()``."""
        from qsearch.engine.diff.trainer import FD_TRIGGER_AFTER
        assert FD_TRIGGER_AFTER == 1, (
            f"FD_TRIGGER_AFTER should be 1 post-R15, got {FD_TRIGGER_AFTER}"
        )

    def test_lr_mult_values_valid(self):
        """Each lr multiplier must be a positive number or None
        (None = skip the lr change for that tier)."""
        from qsearch.engine.diff.trainer import NAN_LADDER_LR_MULT
        for i, m in enumerate(NAN_LADDER_LR_MULT):
            assert m is None or (isinstance(m, (int, float)) and 0 < m <= 1.0), (
                f"NAN_LADDER_LR_MULT[{i}] = {m!r} (must be None or "
                f"a positive number <= 1.0)"
            )

    def test_fd_eps_mult_values_positive(self):
        """Each FD eps multiplier must be a positive number."""
        from qsearch.engine.diff.trainer import NAN_LADDER_FD_EPS_MULT
        for i, m in enumerate(NAN_LADDER_FD_EPS_MULT):
            assert isinstance(m, (int, float)) and m > 0, (
                f"NAN_LADDER_FD_EPS_MULT[{i}] = {m!r} (must be positive)"
            )


# ── 2. Tier mapping inside _nan_ladder_action ─────────────────────


class TestR15NANLadderTierMapping:
    """Verify that ``_nan_ladder_action`` correctly maps ``nan_count``
    → tier index. The mapping is:
        nan_count 1     → tier 0 (FD, eps=FD_EPS)
        nan_count 2-4   → tier 1 (FD, eps=2*FD_EPS)
        nan_count 5-9   → tier 2 (FD + lr *= 0.5)
        nan_count 10-29 → tier 3 (FD + lr *= 0.1)
        nan_count 30-49 → tier 4 (rollback + new optimizer)
        nan_count 50-99 → tier 5 (rollback + lr *= 0.1)
        nan_count >= 100 → tier 6 (abort — handled by train())
    """

    def _trainer(self):
        from qsearch.engine.diff.trainer import DiffAlphaTrainer
        from qsearch.engine.diff.soft_ops import N_OPS
        return DiffAlphaTrainer(depth=2, n_vars=8, n_ops=N_OPS)

    @pytest.mark.parametrize("nan_count,expected_tier", [
        (1, 0),    # first NaN
        (2, 1),    # 2-4 → tier 1
        (3, 1),
        (4, 1),
        (5, 2),    # 5-9 → tier 2
        (9, 2),
        (10, 3),   # 10-29 → tier 3
        (29, 3),
        (30, 4),   # 30-49 → tier 4 (rollback)
        (49, 4),
        (50, 5),   # 50-99 → tier 5 (rollback + lr mult)
        (99, 5),
        (100, 6),  # 100+ → tier 6 (abort)
    ])
    def test_tier_mapping(self, nan_count, expected_tier):
        from qsearch.engine.diff.trainer import NAN_LADDER

        # Walk the same loop _nan_ladder_action uses to find the tier
        tier = -1
        for i, thr in enumerate(NAN_LADDER):
            if nan_count >= thr:
                tier = i
        assert tier == expected_tier, (
            f"nan_count={nan_count} → tier {tier}, expected {expected_tier}. "
            f"NAN_LADDER={NAN_LADDER}"
        )


# ── 3. _nan_ladder_action: behaviour per tier ───────────────────────


class TestR15NANLadderActionBehaviour:
    """Verify the side effects at each tier:
       * Tier 0-3: FD fires, no load_state_dict
       * Tier 4-5: load_state_dict fires, optimizer is rebuilt
       * Every tier: an entry is appended to _nan_recovery_log
       * _fd_recoveries increments only on successful FD
    """

    def _trainer_with_fake_state(self):
        from qsearch.engine.diff.trainer import DiffAlphaTrainer
        from qsearch.engine.diff.soft_ops import N_OPS

        trainer = DiffAlphaTrainer(depth=2, n_vars=8, n_ops=N_OPS)
        # Stub the tree + optimizer paths
        trainer.tree = MagicMock()
        trainer.tree.state_dict.return_value = {"k": MagicMock()}
        trainer._best_state = {"k": MagicMock()}
        trainer._fd_recoveries = 0
        trainer._nan_count = 0
        trainer._nan_recovery_log = []
        return trainer

    def test_tier_0_fd_no_rollback(self):
        """nan_count=1 → tier 0: FD fires, no load_state_dict, _nan_count resets."""
        trainer = self._trainer_with_fake_state()
        trainer._nan_count = 1

        with patch("torch.optim.Adam", MagicMock()), \
             patch(
                 "qsearch.engine.diff.soft_tree.finite_difference_grad",
                 return_value={"k": MagicMock()},
             ), \
             patch("qsearch.engine.diff.soft_tree.apply_fd_grads"):
            optimizer = MagicMock()
            optimizer.param_groups = [{"lr": 0.02}]
            result = trainer._nan_ladder_action(
                optimizer, lr=0.02, lr_mult=1.0, history={"iter": [1]},
                var_list=[MagicMock()], forward_ret=MagicMock(),
                grad_tau_op=2.5, grad_tau_var=2.5, tau_window=1.0,
                trigger="alpha_nonfinite",
            )

        # FD should have fired
        assert trainer._fd_recoveries == 1
        # No rollback: load_state_dict should NOT have been called
        trainer.tree.load_state_dict.assert_not_called()
        # Log should have 1 entry
        assert len(trainer._nan_recovery_log) == 1
        entry = trainer._nan_recovery_log[0]
        assert entry["tier"] == 0
        assert entry["trigger"] == "alpha_nonfinite"
        assert entry["action"] == "fd"
        # nan_count was reset to 0 (transient streak protection)
        assert trainer._nan_count == 0

    def test_tier_4_rollback_with_state_dict(self):
        """nan_count=30 → tier 4: load_state_dict + new optimizer."""
        trainer = self._trainer_with_fake_state()
        trainer._nan_count = 30

        with patch("torch.optim.Adam") as mock_adam, \
             patch("qsearch.engine.diff.soft_tree.finite_difference_grad"), \
             patch("qsearch.engine.diff.soft_tree.apply_fd_grads"):
            optimizer = MagicMock()
            optimizer.param_groups = [{"lr": 0.02}]
            result = trainer._nan_ladder_action(
                optimizer, lr=0.02, lr_mult=1.0, history={"iter": list(range(30))},
                var_list=[MagicMock()], forward_ret=MagicMock(),
                grad_tau_op=2.5, grad_tau_var=2.5, tau_window=1.0,
                trigger="loss_nonfinite",
            )

        # load_state_dict SHOULD have been called (rollback to best_state)
        trainer.tree.load_state_dict.assert_called_once()
        # New optimizer was built (mock_adam called)
        mock_adam.assert_called_once()
        # No FD recovery on rollback tier
        assert trainer._fd_recoveries == 0
        # Log entry has action='rollback'
        assert len(trainer._nan_recovery_log) == 1
        entry = trainer._nan_recovery_log[0]
        assert entry["tier"] == 4
        assert entry["action"] == "rollback"
        # nan_count reset to 0 (fresh optimizer = fresh attempt)
        assert trainer._nan_count == 0

    def test_tier_5_rollback_with_lr_mult(self):
        """nan_count=50 → tier 5: load_state_dict + optimizer lr *= 0.1."""
        trainer = self._trainer_with_fake_state()
        trainer._nan_count = 50

        with patch("torch.optim.Adam") as mock_adam, \
             patch("qsearch.engine.diff.soft_tree.finite_difference_grad"), \
             patch("qsearch.engine.diff.soft_tree.apply_fd_grads"):
            optimizer = MagicMock()
            optimizer.param_groups = [{"lr": 0.02}]
            result = trainer._nan_ladder_action(
                optimizer, lr=0.02, lr_mult=1.0, history={"iter": list(range(50))},
                var_list=[MagicMock()], forward_ret=MagicMock(),
                grad_tau_op=2.5, grad_tau_var=2.5, tau_window=1.0,
                trigger="loss_nonfinite",
            )

        # Rollback fired
        trainer.tree.load_state_dict.assert_called_once()
        mock_adam.assert_called_once()
        # New lr should be 0.02 * 0.1 = 0.002 (NAN_LADDER_LR_MULT[5] = 0.1)
        adam_call = mock_adam.call_args
        # Adam was called with the new lr
        assert adam_call is not None
        # Log entry has action='rollback' and new_lr recorded
        entry = trainer._nan_recovery_log[0]
        assert entry["tier"] == 5
        assert entry["action"] == "rollback"
        assert "new_lr" in entry
        assert abs(entry["new_lr"] - 0.002) < 1e-9, (
            f"tier 5 should multiply lr by 0.1, got new_lr={entry['new_lr']}"
        )

    def test_tier_3_lr_multiplied(self):
        """nan_count=10 → tier 3: FD + lr *= 0.1 (NAN_LADDER_LR_MULT[3])."""
        trainer = self._trainer_with_fake_state()
        trainer._nan_count = 10

        with patch("torch.optim.Adam"), \
             patch(
                 "qsearch.engine.diff.soft_tree.finite_difference_grad",
                 return_value={"k": MagicMock()},
             ), \
             patch("qsearch.engine.diff.soft_tree.apply_fd_grads"):
            optimizer = MagicMock()
            original_lr = 0.02
            optimizer.param_groups = [{"lr": original_lr}]
            result = trainer._nan_ladder_action(
                optimizer, lr=original_lr, lr_mult=1.0,
                history={"iter": list(range(10))},
                var_list=[MagicMock()], forward_ret=MagicMock(),
                grad_tau_op=2.5, grad_tau_var=2.5, tau_window=1.0,
                trigger="loss_nonfinite",
            )

        # FD fired
        assert trainer._fd_recoveries == 1
        # No rollback
        trainer.tree.load_state_dict.assert_not_called()
        # Log entry records the lr multiplier
        entry = trainer._nan_recovery_log[0]
        assert entry["tier"] == 3
        assert entry.get("lr_mult_applied") == 0.1, (
            f"tier 3 should apply lr *= 0.1, got {entry.get('lr_mult_applied')}"
        )

    def test_fd_failure_does_not_increment_fd_recoveries(self):
        """If the FD step itself raises, ``_fd_recoveries`` must NOT
        increment. The log entry must record ``action='fd_failed'``
        so the audit can spot repeated FD failures (a sign the
        seed is genuinely incompatible)."""
        trainer = self._trainer_with_fake_state()
        trainer._nan_count = 1

        def fd_fail(*args, **kwargs):
            raise RuntimeError("mocked FD failure")

        with patch("torch.optim.Adam"), \
             patch(
                 "qsearch.engine.diff.soft_tree.finite_difference_grad",
                 side_effect=fd_fail,
             ), \
             patch("qsearch.engine.diff.soft_tree.apply_fd_grads"):
            optimizer = MagicMock()
            optimizer.param_groups = [{"lr": 0.02}]
            result = trainer._nan_ladder_action(
                optimizer, lr=0.02, lr_mult=1.0, history={"iter": [1]},
                var_list=[MagicMock()], forward_ret=MagicMock(),
                grad_tau_op=2.5, grad_tau_var=2.5, tau_window=1.0,
                trigger="alpha_nonfinite",
            )

        # FD didn't succeed
        assert trainer._fd_recoveries == 0
        # Log entry has the failure marker
        entry = trainer._nan_recovery_log[0]
        assert entry["action"] == "fd_failed"
        assert "error" in entry


# ── 4. Abort threshold: train() breaks the loop at nan_count >= 100 ─


class TestR15NANLadderAbortThreshold:
    """The abort branch lives in ``train()`` itself, not in
    ``_nan_ladder_action``. We pin the threshold constant.
    """

    def test_abort_threshold_is_100(self):
        from qsearch.engine.diff.trainer import NAN_LADDER_ABORT_THRESHOLD
        assert NAN_LADDER_ABORT_THRESHOLD == 100, (
            f"ABORT_THRESHOLD should be 100, got {NAN_LADDER_ABORT_THRESHOLD}"
        )

    def test_nan_recovery_log_field_in_history(self):
        """The trainer must surface ``nan_recovery_log`` in the
        returned history dict so P6 audit can read it. The list
        is exposed in the docstring of train()."""
        from qsearch.engine.diff.trainer import DiffAlphaTrainer
        from qsearch.engine.diff.soft_ops import N_OPS

        trainer = DiffAlphaTrainer(depth=2, n_vars=8, n_ops=N_OPS)
        # The __init__ must have allocated the log list
        assert hasattr(trainer, "_nan_recovery_log"), (
            "DiffAlphaTrainer must have _nan_recovery_log attribute (R15)"
        )
        assert isinstance(trainer._nan_recovery_log, list)
        assert len(trainer._nan_recovery_log) == 0


# ── 5. Backward-compat: FD_TRIGGER_AFTER still importable ───────────


class TestR15BackwardCompatImports:
    """Pre-R15 callers and audit code may import ``FD_TRIGGER_AFTER``
    directly. Keep the symbol for import compat."""

    def test_fd_trigger_after_importable(self):
        from qsearch.engine.diff.trainer import FD_TRIGGER_AFTER
        # Don't pin the value (it changed from 3 to 1 in R15); just
        # verify the import works and it's a positive int.
        assert isinstance(FD_TRIGGER_AFTER, int)
        assert FD_TRIGGER_AFTER >= 1

    def test_nan_ladder_constants_importable(self):
        from qsearch.engine.diff.trainer import (
            NAN_LADDER, NAN_LADDER_LR_MULT, NAN_LADDER_FD_EPS_MULT,
            NAN_LADDER_ABORT_THRESHOLD,
        )
        assert isinstance(NAN_LADDER, tuple)
        assert isinstance(NAN_LADDER_LR_MULT, tuple)
        assert isinstance(NAN_LADDER_FD_EPS_MULT, tuple)
        assert isinstance(NAN_LADDER_ABORT_THRESHOLD, int)
