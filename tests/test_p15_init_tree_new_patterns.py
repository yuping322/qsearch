"""Regression tests for init_tree_from_formula Patterns 17 & 18 (P2.0, 2026-06-06).

Bug: ``init_tree_from_formula`` previously had no regex covering
``op1(var_a sym op2(var_b, N))`` (e.g. ``rank(close - ts_mean(volume, 20))``)
or its mirror ``op1(op2(var_a, N) sym var_b)`` (e.g.
``rank(ts_mean(close, 20) - open)``). These are the highest-frequency GA
seed shapes in money-flow / volatility themes — falling through to
``seed_pytorch_weights`` and then random init wasted the seed signal.

P2.0 (2026-06-06) adds:
  - Pattern 17: ``op1(var_a sym op2(var_b, N))`` → root=binary, node0=identity, node1=op2
  - Pattern 18: ``op1(op2(var_a, N) sym var_b)`` → root=binary, node0=op2, node1=identity

All tests run on CPU with a fresh tree (no torch op needs to fire).
"""
import math
from unittest.mock import MagicMock

import pytest

# Skip the whole module if torch is missing — init_from_formula needs
# torch.no_grad to set leaf_logits / op_logits in-place.
torch = pytest.importorskip("torch")


# ── 1. helpers ───────────────────────────────────────────────────────


def _build_tree(depth=2, n_vars=None, n_ops=None):
    from qsearch.engine.diff.soft_tree import DiffAlphaTree
    from qsearch.engine.diff.config import VAR_NAMES
    from qsearch.engine.diff.soft_ops import N_OPS
    if n_vars is None:
        n_vars = len(VAR_NAMES)
    if n_ops is None:
        n_ops = N_OPS
    return DiffAlphaTree(depth=depth, n_vars=n_vars, n_ops=n_ops)


def _identity_idx():
    from qsearch.engine.diff.soft_ops import OP_NAME_TO_IDX
    return OP_NAME_TO_IDX["identity"]


# ── 2. Pattern 17 — op1(var_a sym op2(var_b, N)) ────────────────────


class TestPattern17:
    """Pattern 17: rank(close - ts_mean(volume, 20)) shape."""

    def test_rank_close_minus_ts_mean_matches(self):
        from qsearch.engine.diff.init_from_formula import init_tree_from_formula
        from qsearch.engine.diff.config import VAR_NAMES
        from qsearch.engine.diff.soft_ops import OP_NAME_TO_IDX

        tree = _build_tree()
        var_names = list(VAR_NAMES)
        close_idx = var_names.index("close")
        volume_idx = var_names.index("volume")

        result = init_tree_from_formula(
            tree, "rank(close - ts_mean(volume, 20))", var_names=var_names,
        )
        assert result is True, "Pattern 17 should match rank(close - ts_mean(volume, 20))"

        with torch.no_grad():
            # L0 = close (set to +5.0), L1 unchanged
            assert tree.leaf_logits[0, close_idx].item() == pytest.approx(5.0, abs=1e-6)
            # L2 = volume, L3 unchanged
            assert tree.leaf_logits[2, volume_idx].item() == pytest.approx(5.0, abs=1e-6)

            # node0 (L0, L1) = identity gate ON — passthrough L0=close.
            # When the spec is {"op": "identity", "gate": True}, _init_node
            # delegates to _init_gate which sets gate_logit=+2.0 but does
            # NOT touch op_logits (those stay at random). The semantic
            # encoding of "identity" is in the gate, not the op_logits.
            identity_idx = _identity_idx()
            assert tree.internal_nodes[0].gate_logit.item() == pytest.approx(2.0, abs=1e-6)
            # node0's op_logits remain at the random init from __init__
            # (we don't assert on them — they're unconstrained).

            # node1 (L2, L3) = ts_mean with window=20
            ts_mean_idx = OP_NAME_TO_IDX["ts_mean"]
            assert tree.internal_nodes[1].op_logits[ts_mean_idx].item() == pytest.approx(5.0, abs=1e-6)
            # window_logit must be the logit that maps to window=20
            # logit = log(t/(1-t)) where t = (20 - 5) / (120 - 5) = 15/115
            from qsearch.engine.diff.config import MIN_WINDOW, MAX_WINDOW
            t = (20 - MIN_WINDOW) / (MAX_WINDOW - MIN_WINDOW)
            t = max(0.01, min(0.99, t))
            expected_logit = math.log(t / (1 - t))
            assert tree.internal_nodes[1].window_logit.item() == pytest.approx(expected_logit, abs=1e-5)

            # root (node2) = sub
            sub_idx = OP_NAME_TO_IDX["sub"]
            assert tree.internal_nodes[2].op_logits[sub_idx].item() == pytest.approx(5.0, abs=1e-6)

    def test_zscore_close_divide_ts_std(self):
        """Mirror test: zscore(close / ts_std(close, 5)) — root='div'."""
        from qsearch.engine.diff.init_from_formula import init_tree_from_formula
        from qsearch.engine.diff.config import VAR_NAMES
        from qsearch.engine.diff.soft_ops import OP_NAME_TO_IDX

        tree = _build_tree()
        var_names = list(VAR_NAMES)
        close_idx = var_names.index("close")

        result = init_tree_from_formula(
            tree, "zscore(close / ts_std(close, 5))", var_names=var_names,
        )
        assert result is True

        with torch.no_grad():
            # L0 = close, L2 = close
            assert tree.leaf_logits[0, close_idx].item() == pytest.approx(5.0, abs=1e-6)
            assert tree.leaf_logits[2, close_idx].item() == pytest.approx(5.0, abs=1e-6)
            # root = div
            div_idx = OP_NAME_TO_IDX["div"]
            assert tree.internal_nodes[2].op_logits[div_idx].item() == pytest.approx(5.0, abs=1e-6)
            # node1 = ts_std
            ts_std_idx = OP_NAME_TO_IDX["ts_std"]
            assert tree.internal_nodes[1].op_logits[ts_std_idx].item() == pytest.approx(5.0, abs=1e-6)

    def test_pattern_17_rejects_unknown_op(self):
        """``rank(close - foo(volume, 20))`` → foo not in OP_NAME_TO_IDX → return False."""
        from qsearch.engine.diff.init_from_formula import init_tree_from_formula
        from qsearch.engine.diff.config import VAR_NAMES

        tree = _build_tree()
        result = init_tree_from_formula(
            tree, "rank(close - foo(volume, 20))", var_names=list(VAR_NAMES),
        )
        assert result is False

    def test_pattern_17_rejects_unknown_var(self):
        """``rank(xxx - ts_mean(volume, 20))`` → xxx not in var_names → return False."""
        from qsearch.engine.diff.init_from_formula import init_tree_from_formula
        from qsearch.engine.diff.config import VAR_NAMES

        tree = _build_tree()
        result = init_tree_from_formula(
            tree, "rank(xxx - ts_mean(volume, 20))", var_names=list(VAR_NAMES),
        )
        assert result is False

    def test_pattern_17_rejects_outer_unknown_op(self):
        """``qqq(close - ts_mean(volume, 20))`` → outer op qqq unknown → return False."""
        from qsearch.engine.diff.init_from_formula import init_tree_from_formula
        from qsearch.engine.diff.config import VAR_NAMES

        tree = _build_tree()
        result = init_tree_from_formula(
            tree, "qqq(close - ts_mean(volume, 20))", var_names=list(VAR_NAMES),
        )
        assert result is False

    def test_pattern_17_does_not_match_pattern_6(self):
        """Pattern 17 must not steal simple ``op(var op var)`` shapes
        (those should still go to Pattern 6)."""
        from qsearch.engine.diff.init_from_formula import init_tree_from_formula
        from qsearch.engine.diff.config import VAR_NAMES
        from qsearch.engine.diff.soft_ops import OP_NAME_TO_IDX

        tree = _build_tree()
        var_names = list(VAR_NAMES)
        close_idx = var_names.index("close")
        open_idx = var_names.index("open")

        result = init_tree_from_formula(
            tree, "rank(close - open)", var_names=var_names,
        )
        assert result is True

        with torch.no_grad():
            # Pattern 6 spec: var_indices = [close_idx, 0, open_idx, 0]
            assert tree.leaf_logits[0, close_idx].item() == pytest.approx(5.0, abs=1e-6)
            assert tree.leaf_logits[2, open_idx].item() == pytest.approx(5.0, abs=1e-6)
            # Pattern 6 sets node0 = sub, node1 = identity (gate on)
            sub_idx = OP_NAME_TO_IDX["sub"]
            assert tree.internal_nodes[0].op_logits[sub_idx].item() == pytest.approx(5.0, abs=1e-6)


# ── 3. Pattern 18 — op1(op2(var_a, N) sym var_b) ────────────────────


class TestPattern18:
    """Pattern 18: rank(ts_mean(close, 20) - open) shape."""

    def test_rank_ts_mean_minus_open_matches(self):
        from qsearch.engine.diff.init_from_formula import init_tree_from_formula
        from qsearch.engine.diff.config import VAR_NAMES
        from qsearch.engine.diff.soft_ops import OP_NAME_TO_IDX

        tree = _build_tree()
        var_names = list(VAR_NAMES)
        close_idx = var_names.index("close")
        open_idx = var_names.index("open")

        result = init_tree_from_formula(
            tree, "rank(ts_mean(close, 20) - open)", var_names=var_names,
        )
        assert result is True, "Pattern 18 should match rank(ts_mean(close, 20) - open)"

        with torch.no_grad():
            # L0 = close, L2 = open
            assert tree.leaf_logits[0, close_idx].item() == pytest.approx(5.0, abs=1e-6)
            assert tree.leaf_logits[2, open_idx].item() == pytest.approx(5.0, abs=1e-6)

            # node0 (L0, L1) = ts_mean with window=20
            ts_mean_idx = OP_NAME_TO_IDX["ts_mean"]
            assert tree.internal_nodes[0].op_logits[ts_mean_idx].item() == pytest.approx(5.0, abs=1e-6)
            from qsearch.engine.diff.config import MIN_WINDOW, MAX_WINDOW
            t = (20 - MIN_WINDOW) / (MAX_WINDOW - MIN_WINDOW)
            t = max(0.01, min(0.99, t))
            expected_logit = math.log(t / (1 - t))
            assert tree.internal_nodes[0].window_logit.item() == pytest.approx(expected_logit, abs=1e-5)

            # node1 (L2, L3) = identity gate ON — passthrough L2=open.
            # See Pattern 17 test for why we check gate_logit, not
            # op_logits[identity_idx].
            identity_idx = _identity_idx()
            assert tree.internal_nodes[1].gate_logit.item() == pytest.approx(2.0, abs=1e-6)

            # root (node2) = sub
            sub_idx = OP_NAME_TO_IDX["sub"]
            assert tree.internal_nodes[2].op_logits[sub_idx].item() == pytest.approx(5.0, abs=1e-6)

    def test_zscore_ts_std_divide_volume(self):
        """``zscore(ts_std(returns, 60) / volume)`` — root='div'."""
        from qsearch.engine.diff.init_from_formula import init_tree_from_formula
        from qsearch.engine.diff.config import VAR_NAMES
        from qsearch.engine.diff.soft_ops import OP_NAME_TO_IDX

        tree = _build_tree()
        var_names = list(VAR_NAMES)
        returns_idx = var_names.index("returns")
        volume_idx = var_names.index("volume")

        result = init_tree_from_formula(
            tree, "zscore(ts_std(returns, 60) / volume)", var_names=var_names,
        )
        assert result is True

        with torch.no_grad():
            assert tree.leaf_logits[0, returns_idx].item() == pytest.approx(5.0, abs=1e-6)
            assert tree.leaf_logits[2, volume_idx].item() == pytest.approx(5.0, abs=1e-6)
            div_idx = OP_NAME_TO_IDX["div"]
            assert tree.internal_nodes[2].op_logits[div_idx].item() == pytest.approx(5.0, abs=1e-6)

    def test_pattern_18_rejects_unknown_inner_op(self):
        from qsearch.engine.diff.init_from_formula import init_tree_from_formula
        from qsearch.engine.diff.config import VAR_NAMES

        tree = _build_tree()
        result = init_tree_from_formula(
            tree, "rank(foo(close, 20) - open)", var_names=list(VAR_NAMES),
        )
        assert result is False

    def test_pattern_18_rejects_unknown_var(self):
        from qsearch.engine.diff.init_from_formula import init_tree_from_formula
        from qsearch.engine.diff.config import VAR_NAMES

        tree = _build_tree()
        result = init_tree_from_formula(
            tree, "rank(ts_mean(xxx, 20) - open)", var_names=list(VAR_NAMES),
        )
        assert result is False

    def test_pattern_18_does_not_match_pattern_1(self):
        """``rank(ts_mean(close, 20))`` (no binary part) should still go
        to Pattern 1, not Pattern 18. Pattern 18's regex requires a sym
        before var_b, so this is naturally not matched."""
        from qsearch.engine.diff.init_from_formula import init_tree_from_formula
        from qsearch.engine.diff.config import VAR_NAMES
        from qsearch.engine.diff.soft_ops import OP_NAME_TO_IDX

        tree = _build_tree()
        var_names = list(VAR_NAMES)
        close_idx = var_names.index("close")

        result = init_tree_from_formula(
            tree, "rank(ts_mean(close, 20))", var_names=var_names,
        )
        assert result is True

        with torch.no_grad():
            # Pattern 1 sets root = rank, node0 = ts_mean(window=20)
            rank_idx = OP_NAME_TO_IDX["rank"]
            ts_mean_idx = OP_NAME_TO_IDX["ts_mean"]
            assert tree.internal_nodes[2].op_logits[rank_idx].item() == pytest.approx(5.0, abs=1e-6)
            assert tree.internal_nodes[0].op_logits[ts_mean_idx].item() == pytest.approx(5.0, abs=1e-6)
            assert tree.leaf_logits[0, close_idx].item() == pytest.approx(5.0, abs=1e-6)


# ── 4. Realistic GA seed roundtrip via search_from_seed ─────────────


class TestSearchFromSeedNewPatterns:
    """End-to-end check: init succeeds → tree is partially seeded → search
    produces a non-None result with a populated reason. Skips the actual
    training (would need real data)."""

    def test_init_succeeds_then_searcher_returns_result(self, monkeypatch):
        from qsearch.engine.diff.init_from_formula import init_tree_from_formula
        from qsearch.engine.diff.config import VAR_NAMES
        from qsearch.engine.diff.searcher import DiffAlphaSearcher, DiffSearchResult
        from qsearch.engine.diff.config import DiffSearchConfig

        cfg = DiffSearchConfig(search_iters=2, hardening_iters=1, verbose=False)
        searcher = DiffAlphaSearcher(config=cfg)

        # Mock the trainer (no real torch ops).
        mock_trainer = MagicMock()
        mock_trainer.tree = _build_tree()
        mock_trainer.train.return_value = {"best_ic": 0.05, "fd_recoveries": 0}
        searcher._ensure_data = MagicMock(return_value={"var_tensors": {}, "forward_returns": None})

        # Verify the new pattern matches before the search runs.
        ok = init_tree_from_formula(mock_trainer.tree, "rank(close - ts_mean(volume, 20))")
        assert ok is True

        from unittest.mock import patch
        with patch("qsearch.engine.diff.searcher.DiffAlphaTrainer", return_value=mock_trainer), \
             patch("qsearch.engine.diff.searcher.snap_formula", return_value=("rank(close - ts_mean(volume, 20))", True, "")):
            r = searcher.search_from_seed(
                "rank(close - ts_mean(volume, 20))",
                universe="csi500", start_date="2024-01-01", end_date="2024-02-01",
                horizon=2,
            )
        assert isinstance(r, DiffSearchResult)
        assert r.reason == "ok"
        assert r.valid is True


# ── 5. Pattern 17b — bare op2(var, N) sym var_b ─────────────────────


class TestPattern17b:
    """Pattern 17b: ts_mean(close, 20) - open shape (no outer unary).

    This is the bare form of Pattern 18 — common in volatility / mean-
    reversion GA outputs that don't need a rank/zscore shell.
    """

    def test_ts_mean_minus_open_matches(self):
        from qsearch.engine.diff.init_from_formula import init_tree_from_formula
        from qsearch.engine.diff.config import VAR_NAMES
        from qsearch.engine.diff.soft_ops import OP_NAME_TO_IDX

        tree = _build_tree()
        var_names = list(VAR_NAMES)
        close_idx = var_names.index("close")
        open_idx = var_names.index("open")

        result = init_tree_from_formula(
            tree, "ts_mean(close, 20) - open", var_names=var_names,
        )
        assert result is True, "Pattern 17b should match ts_mean(close, 20) - open"

        with torch.no_grad():
            # L0 = close, L2 = open
            assert tree.leaf_logits[0, close_idx].item() == pytest.approx(5.0, abs=1e-6)
            assert tree.leaf_logits[2, open_idx].item() == pytest.approx(5.0, abs=1e-6)

            # node0 = ts_mean with window=20
            ts_mean_idx = OP_NAME_TO_IDX["ts_mean"]
            assert tree.internal_nodes[0].op_logits[ts_mean_idx].item() == pytest.approx(5.0, abs=1e-6)
            from qsearch.engine.diff.config import MIN_WINDOW, MAX_WINDOW
            t = (20 - MIN_WINDOW) / (MAX_WINDOW - MIN_WINDOW)
            t = max(0.01, min(0.99, t))
            expected_logit = math.log(t / (1 - t))
            assert tree.internal_nodes[0].window_logit.item() == pytest.approx(expected_logit, abs=1e-5)

            # node1 = identity (gate ON) — passthrough L2=open
            assert tree.internal_nodes[1].gate_logit.item() == pytest.approx(2.0, abs=1e-6)

            # root = sub
            sub_idx = OP_NAME_TO_IDX["sub"]
            assert tree.internal_nodes[2].op_logits[sub_idx].item() == pytest.approx(5.0, abs=1e-6)

    def test_ts_std_divide_volume(self):
        from qsearch.engine.diff.init_from_formula import init_tree_from_formula
        from qsearch.engine.diff.config import VAR_NAMES
        from qsearch.engine.diff.soft_ops import OP_NAME_TO_IDX

        tree = _build_tree()
        var_names = list(VAR_NAMES)
        returns_idx = var_names.index("returns")
        volume_idx = var_names.index("volume")

        result = init_tree_from_formula(
            tree, "ts_std(returns, 60) / volume", var_names=var_names,
        )
        assert result is True

        with torch.no_grad():
            assert tree.leaf_logits[0, returns_idx].item() == pytest.approx(5.0, abs=1e-6)
            assert tree.leaf_logits[2, volume_idx].item() == pytest.approx(5.0, abs=1e-6)
            div_idx = OP_NAME_TO_IDX["div"]
            assert tree.internal_nodes[2].op_logits[div_idx].item() == pytest.approx(5.0, abs=1e-6)

    def test_pattern_17b_rejects_unknown_op(self):
        from qsearch.engine.diff.init_from_formula import init_tree_from_formula
        from qsearch.engine.diff.config import VAR_NAMES

        tree = _build_tree()
        result = init_tree_from_formula(
            tree, "foo(close, 20) - open", var_names=list(VAR_NAMES),
        )
        assert result is False

    def test_pattern_17b_rejects_unknown_var(self):
        from qsearch.engine.diff.init_from_formula import init_tree_from_formula
        from qsearch.engine.diff.config import VAR_NAMES

        tree = _build_tree()
        result = init_tree_from_formula(
            tree, "ts_mean(xxx, 20) - open", var_names=list(VAR_NAMES),
        )
        assert result is False


# ── 6. Pattern 18b — bare var_a sym op2(var_b, N) ───────────────────


class TestPattern18b:
    """Pattern 18b: close - ts_mean(volume, 20) shape (no outer unary).

    Mirror of Pattern 17b.
    """

    def test_close_minus_ts_mean_matches(self):
        from qsearch.engine.diff.init_from_formula import init_tree_from_formula
        from qsearch.engine.diff.config import VAR_NAMES
        from qsearch.engine.diff.soft_ops import OP_NAME_TO_IDX

        tree = _build_tree()
        var_names = list(VAR_NAMES)
        close_idx = var_names.index("close")
        volume_idx = var_names.index("volume")

        result = init_tree_from_formula(
            tree, "close - ts_mean(volume, 20)", var_names=var_names,
        )
        assert result is True

        with torch.no_grad():
            assert tree.leaf_logits[0, close_idx].item() == pytest.approx(5.0, abs=1e-6)
            assert tree.leaf_logits[2, volume_idx].item() == pytest.approx(5.0, abs=1e-6)

            # node0 = identity (gate ON) — passthrough L0=close
            assert tree.internal_nodes[0].gate_logit.item() == pytest.approx(2.0, abs=1e-6)

            # node1 = ts_mean with window=20
            ts_mean_idx = OP_NAME_TO_IDX["ts_mean"]
            assert tree.internal_nodes[1].op_logits[ts_mean_idx].item() == pytest.approx(5.0, abs=1e-6)
            from qsearch.engine.diff.config import MIN_WINDOW, MAX_WINDOW
            t = (20 - MIN_WINDOW) / (MAX_WINDOW - MIN_WINDOW)
            t = max(0.01, min(0.99, t))
            expected_logit = math.log(t / (1 - t))
            assert tree.internal_nodes[1].window_logit.item() == pytest.approx(expected_logit, abs=1e-5)

            # root = sub
            sub_idx = OP_NAME_TO_IDX["sub"]
            assert tree.internal_nodes[2].op_logits[sub_idx].item() == pytest.approx(5.0, abs=1e-6)

    def test_open_divide_ts_std(self):
        from qsearch.engine.diff.init_from_formula import init_tree_from_formula
        from qsearch.engine.diff.config import VAR_NAMES
        from qsearch.engine.diff.soft_ops import OP_NAME_TO_IDX

        tree = _build_tree()
        var_names = list(VAR_NAMES)
        open_idx = var_names.index("open")
        close_idx = var_names.index("close")

        result = init_tree_from_formula(
            tree, "open / ts_std(close, 5)", var_names=var_names,
        )
        assert result is True

        with torch.no_grad():
            assert tree.leaf_logits[0, open_idx].item() == pytest.approx(5.0, abs=1e-6)
            assert tree.leaf_logits[2, close_idx].item() == pytest.approx(5.0, abs=1e-6)
            div_idx = OP_NAME_TO_IDX["div"]
            assert tree.internal_nodes[2].op_logits[div_idx].item() == pytest.approx(5.0, abs=1e-6)

    def test_pattern_18b_rejects_unknown_op(self):
        from qsearch.engine.diff.init_from_formula import init_tree_from_formula
        from qsearch.engine.diff.config import VAR_NAMES

        tree = _build_tree()
        result = init_tree_from_formula(
            tree, "close - foo(volume, 20)", var_names=list(VAR_NAMES),
        )
        assert result is False

    def test_pattern_18b_does_not_steal_pattern_7(self):
        """Pattern 7's domain is the bare binary form
        ``(op1(var_a, N1) op op2(var_b, N2))`` — double-windowed. Pattern
        18b only handles SINGLE windowed on the right. ``(ts_mean(close, 20) -
        ts_mean(open, 30))`` should still fall to Pattern 7."""
        from qsearch.engine.diff.init_from_formula import init_tree_from_formula
        from qsearch.engine.diff.config import VAR_NAMES
        from qsearch.engine.diff.soft_ops import OP_NAME_TO_IDX

        tree = _build_tree()
        var_names = list(VAR_NAMES)
        close_idx = var_names.index("close")
        open_idx = var_names.index("open")

        result = init_tree_from_formula(
            tree, "(ts_mean(close, 20) - ts_mean(open, 30))", var_names=var_names,
        )
        assert result is True

        with torch.no_grad():
            # Pattern 7 sets BOTH node0 and node1 to their windowed ops
            ts_mean_idx = OP_NAME_TO_IDX["ts_mean"]
            assert tree.internal_nodes[0].op_logits[ts_mean_idx].item() == pytest.approx(5.0, abs=1e-6)
            assert tree.internal_nodes[1].op_logits[ts_mean_idx].item() == pytest.approx(5.0, abs=1e-6)


# ── 7. Pattern 14 (quantile) / 15 (where) spec-key warning ──────────


class TestUnconsumedSpecKeyWarning:
    """Pin the new dedupe-warn behaviour in _init_node for spec keys
    that the soft init does not consume (Pattern 14's ``q``,
    Pattern 15's ``cond_op``)."""

    def test_quantile_q_warns_once(self, caplog):
        import logging
        from qsearch.engine.diff.init_from_formula import (
            init_tree_from_formula, _WARNED_SPEC_KEYS,
        )
        from qsearch.engine.diff.config import VAR_NAMES

        # Reset dedupe so we can observe the warning reliably across tests
        _WARNED_SPEC_KEYS.clear()

        tree = _build_tree()
        with caplog.at_level(logging.WARNING, logger="qsearch.engine.diff.init_from_formula"):
            ok = init_tree_from_formula(
                tree, "quantile(close, 20, 0.9)", var_names=list(VAR_NAMES),
            )
        assert ok is True
        msgs = [r.getMessage() for r in caplog.records
                if r.name == "qsearch.engine.diff.init_from_formula"
                and r.levelno == logging.WARNING]
        assert any("'q'" in m and "quantile" in m for m in msgs), (
            "Pattern 14's q field must trigger a one-time warning. "
            f"Got: {msgs!r}"
        )

    def test_where_cond_op_warns_once(self, caplog):
        import logging
        from qsearch.engine.diff.init_from_formula import (
            init_tree_from_formula, _WARNED_SPEC_KEYS,
        )
        from qsearch.engine.diff.config import VAR_NAMES

        _WARNED_SPEC_KEYS.clear()

        tree = _build_tree()
        with caplog.at_level(logging.WARNING, logger="qsearch.engine.diff.init_from_formula"):
            ok = init_tree_from_formula(
                tree, "where(close > open, high, low)", var_names=list(VAR_NAMES),
            )
        assert ok is True
        msgs = [r.getMessage() for r in caplog.records
                if r.name == "qsearch.engine.diff.init_from_formula"
                and r.levelno == logging.WARNING]
        assert any("'cond_op'" in m and "where" in m for m in msgs), (
            "Pattern 15's cond_op field must trigger a one-time warning. "
            f"Got: {msgs!r}"
        )

    def test_warn_deduped_across_calls(self, caplog):
        """Calling init twice with the same unconsumed spec key should
        produce only ONE warning per process (the dedupe set is
        module-level)."""
        import logging
        from qsearch.engine.diff.init_from_formula import (
            init_tree_from_formula, _WARNED_SPEC_KEYS,
        )
        from qsearch.engine.diff.config import VAR_NAMES

        _WARNED_SPEC_KEYS.clear()

        with caplog.at_level(logging.WARNING, logger="qsearch.engine.diff.init_from_formula"):
            init_tree_from_formula(
                _build_tree(), "quantile(close, 20, 0.9)", var_names=list(VAR_NAMES),
            )
            init_tree_from_formula(
                _build_tree(), "quantile(close, 30, 0.5)", var_names=list(VAR_NAMES),
            )
        msgs = [r.getMessage() for r in caplog.records
                if r.name == "qsearch.engine.diff.init_from_formula"
                and r.levelno == logging.WARNING
                and "'q'" in r.getMessage()]
        assert len(msgs) == 1, (
            f"Dedupe should reduce 2 quantile inits to 1 warning, got {len(msgs)}: {msgs!r}"
        )
