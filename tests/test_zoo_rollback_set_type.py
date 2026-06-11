"""Regression: _evict_entry rollback must preserve _subtree_index bucket type.

The 2026-06-03 log run showed 45+ `Zoo add failed for 'list' object has
no attribute 'add'` warnings. Root cause: the rollback path inside
_evict_entry used `setdefault(h, []).append(...)` (initializing a list),
but the canonical add path uses `setdefault(h, set()).add(...)` (set).
Once rollback fired for any hash, that bucket was permanently typed as
list, breaking subsequent adds with the same subtree hash.

This test forces a rollback via monkey-patched _db_execute, then verifies
the bucket type and that a fresh add with the same hash succeeds.
"""
import pytest


def test_evict_rollback_keeps_subtree_index_as_set():
    """After _evict_entry rollback, _subtree_index must remain set-typed."""
    from qsearch.engine.zoo import AlphaZoo, AlphaEntry

    zoo = AlphaZoo(":memory:")

    def _entry(eid: str, expr: str, hash_bucket: str = "h_shared") -> AlphaEntry:
        e = AlphaEntry(
            id=eid,
            expression=expr,
            normalized_expr=expr,
            subtree_hashes=[hash_bucket],
            stock_pool="hs300",
            horizon=5,
        )
        e.metrics["rank_ic"] = 0.05  # > ZOO_ENTRY_IC floor
        e.metrics["metric_path"] = "full"
        return e

    e1 = _entry("e1", "rank(close)")
    # Bypass strict quality gates for this regression test (we only care
    # about the rollback path keeping the bucket type as set).
    assert zoo.add(e1, force=True) is True
    assert isinstance(zoo._subtree_index["h_shared"], set), (
        f"sanity: bucket should be set, got {type(zoo._subtree_index['h_shared'])}"
    )

    # Force a rollback by monkey-patching _db_execute to raise
    orig = zoo._db_execute

    def boom(*a, **kw):
        raise RuntimeError("force rollback")

    zoo._db_execute = boom
    e2 = _entry("e2", "zscore(close)")
    # add() returns False because the DB call inside fails, but the SUBSEQUENT
    # rollback in the except block is what we want to exercise.
    zoo.add(e2, force=True)
    zoo._db_execute = orig

    # After rollback, the bucket MUST still be a set, not a list
    assert isinstance(zoo._subtree_index["h_shared"], set), (
        f"BUG 3 regression: bucket type is {type(zoo._subtree_index['h_shared'])}"
    )

    # A fresh add() with the same hash must succeed (no
    # `'list' object has no attribute 'add'` crash).
    e3 = _entry("e3", "ts_mean(close, 5)")
    try:
        zoo.add(e3, force=True)
    except AttributeError as e:
        pytest.fail(
            f"BUG 3 regression: fresh add() raised AttributeError: {e}"
        )
    assert "h_shared" in zoo._subtree_index
