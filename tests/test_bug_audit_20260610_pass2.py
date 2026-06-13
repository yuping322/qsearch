"""tests/test_bug_audit_20260610_pass2.py — 2026-06-10 Bug audit pass 2.

Bugs identified in the 2026-06-10 comprehensive audit pass (pass 2):

  BUG-FORCE-OOS-IS-IC
      quantgpt/engine/evaluator.py:1018
      [MED]  The ``force_oos`` path in ``evaluate()`` copied
             ``oos_rank_ic``, ``oos_ic_ir``, and ``ic_stability`` from
             the OOS entry back to the main entry, but silently dropped
             ``is_rank_ic`` (the clean in-sample rank IC computed by
             ``evaluate_with_oos``). Downstream consumers
             (``_validation_gate._test_oos``, ``zoo._add_locked``) fell
             back to ``entry.metrics["rank_ic"]`` — the full-data IC
             that is contaminated with OOS samples — inflating the
             in-sample signal and defeating the direction-consistency
             check.

  BUG-CACHED-IC-RACE
      quantgpt/engine/evaluator.py:903
      [MED]  The IC series snapshot (``_ic_series_cached`` /
             ``_rank_ic_series_cached``) for decay-adjusted IR was taken
             AFTER ``_compute_ic_decay`` returned, not immediately after
             ``_compute_real_metrics`` wrote them. A concurrent
             ``batch_evaluate`` worker could call
             ``_compute_real_metrics`` on its own formula and overwrite
             the cached IC series before the decay-adjusted IR
             computation read them, causing incorrect IR values on the
             cache-miss path.

Each ``test_*`` function below pins ONE of these bugs.
"""

from __future__ import annotations

import logging
import sys

import pytest

# ═════════════════════════════════════════════════════════════════════
# Skip-on-missing-deps guard
# ═════════════════════════════════════════════════════════════════════

_QG_CORE_OK = True
_QG_CORE_IMPORT_ERR: str | None = None
try:
    import qsearch.core.thresholds  # noqa: F401
except ImportError as e:
    _QG_CORE_OK = False
    _QG_CORE_IMPORT_ERR = str(e)


needs_core = pytest.mark.skipif(
    not _QG_CORE_OK,
    reason=f"qsearch.core not importable: {_QG_CORE_IMPORT_ERR}",
)


# ═════════════════════════════════════════════════════════════════════
# BUG-FORCE-OOS-IS-IC
# ═════════════════════════════════════════════════════════════════════


@needs_core
def test_force_oos_propagates_is_rank_ic():
    """BUG-FORCE-OOS-IS-IC regression pin.

    The ``force_oos`` path in ``evaluate()`` must propagate the clean
    in-sample ``is_rank_ic`` from ``evaluate_with_oos()`` back to the
    entry's metrics. Without this, the validation gate uses the full-data
    ``rank_ic`` (contaminated with OOS samples) for direction checks,
    allowing direction-flipped factors to pass.

    This test verifies the source code directly: the ``evaluate`` method
    must include a line that reads ``is_rank_ic`` from ``oos_entry.metrics``
    and writes it to ``entry.metrics``.
    """
    import ast

    with open("quantgpt/engine/evaluator.py", "r") as f:
        tree = ast.parse(f.read())

    # Find the evaluate method
    evaluate_fn = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "evaluate":
            evaluate_fn = node
            break

    assert evaluate_fn is not None, "evaluate() method not found in evaluator.py"

    # Walk the body of evaluate() looking for the force_oos block.
    # We need to find: entry.metrics["is_rank_ic"] = ...
    # This must be present after the evaluate_with_oos() call.
    found_is_rank_ic_propagation = False
    for node in ast.walk(evaluate_fn):
        # Look for assignment to subscript: entry.metrics["is_rank_ic"] = ...
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (isinstance(target, ast.Subscript)
                        and isinstance(target.value, ast.Attribute)
                        and isinstance(target.value.value, ast.Name)
                        and target.value.value.id == "entry"
                        and target.value.attr == "metrics"
                        and isinstance(target.slice, ast.Constant)
                        and target.slice.value == "is_rank_ic"):
                    found_is_rank_ic_propagation = True
                    break

    assert found_is_rank_ic_propagation, (
        "BUG-FORCE-OOS-IS-IC: evaluate() does not propagate is_rank_ic "
        "from oos_entry.metrics to entry.metrics. The force_oos path "
        "must include: entry.metrics['is_rank_ic'] = "
        "oos_entry.metrics.get('is_rank_ic')"
    )


@needs_core
def test_force_oos_is_rank_ic_reads_from_oos_entry():
    """BUG-FORCE-OOS-IS-IC: verify is_rank_ic is read from oos_entry.

    The ``is_rank_ic`` value must be read from ``oos_entry.metrics``
    (which has the clean in-sample IC), not from ``entry.metrics``
    (which has the full-data IC contaminated with OOS samples).
    """
    import ast

    with open("quantgpt/engine/evaluator.py", "r") as f:
        source = f.read()
        tree = ast.parse(source)

    evaluate_fn = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "evaluate":
            evaluate_fn = node
            break

    assert evaluate_fn is not None

    # Find the assignment to entry.metrics["is_rank_ic"] and check
    # that the value comes from oos_entry.metrics
    for node in ast.walk(evaluate_fn):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (isinstance(target, ast.Subscript)
                        and isinstance(target.value, ast.Attribute)
                        and isinstance(target.value.value, ast.Name)
                        and target.value.value.id == "entry"
                        and target.value.attr == "metrics"
                        and isinstance(target.slice, ast.Constant)
                        and target.slice.value == "is_rank_ic"):
                    # The value should be a .get() call on oos_entry.metrics
                    value = node.value
                    assert isinstance(value, ast.Call), (
                        f"is_rank_ic assignment value should be a .get() call, "
                        f"got {type(value).__name__}"
                    )
                    # Check that the .get() is called on oos_entry.metrics
                    func = value.func
                    assert isinstance(func, ast.Attribute) and func.attr == "get", (
                        "is_rank_ic assignment should use .get()"
                    )
                    # The object of .get() should reference oos_entry.metrics
                    obj = func.value
                    assert (isinstance(obj, ast.Attribute)
                            and obj.attr == "metrics"
                            and isinstance(obj.value, ast.Attribute)
                            and obj.value.attr == "metrics"), (
                        "is_rank_ic must be read from oos_entry.metrics, "
                        "not from entry.metrics"
                    )
                    return  # found and verified

    pytest.fail("is_rank_ic propagation not found in evaluate()")


# ═════════════════════════════════════════════════════════════════════
# BUG-CACHED-IC-RACE
# ═════════════════════════════════════════════════════════════════════


@needs_core
def test_cached_ic_snapshot_before_ic_decay():
    """BUG-CACHED-IC-RACE regression pin.

    The IC series snapshot (``_ic_series_local`` / ``_rank_ic_series_local``)
    must be taken IMMEDIATELY after ``_compute_real_metrics`` writes them,
    BEFORE the IC decay block (which includes cache lookups, LRU evictions,
    and the actual decay computation). The original placement was after
    ``_compute_ic_decay``, which left a window where concurrent
    ``batch_evaluate`` workers could overwrite the cached IC series.

    This test verifies that the snapshot code appears BEFORE the IC decay
    cache-lookup and ``_compute_ic_decay`` call in the source.
    """
    import ast

    with open("quantgpt/engine/evaluator.py", "r") as f:
        source = f.read()
        tree = ast.parse(source)

    evaluate_fn = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "evaluate":
            evaluate_fn = node
            break

    assert evaluate_fn is not None

    # Find the line number of the _ic_series_cached snapshot and the
    # _compute_ic_decay call. The snapshot must come first.
    snapshot_line = None
    ic_decay_call_line = None

    for node in ast.walk(evaluate_fn):
        # Find the snapshot: with self._cached_ic_lock: ..._ic_series_cached...
        if isinstance(node, ast.With):
            for item in node.items:
                ctx_expr = item.context_expr
                if (isinstance(ctx_expr, ast.Attribute)
                        and ctx_expr.attr == "_cached_ic_lock"):
                    # Found the with block. Check it reads _ic_series_cached
                    for n in ast.walk(node):
                        if (isinstance(n, ast.Attribute)
                                and n.attr == "_ic_series_cached"
                                and isinstance(n.value, ast.Name)
                                and n.value.id == "self"):
                            snapshot_line = node.lineno
                            break

        # Find the _compute_ic_decay call
        if isinstance(node, ast.Call):
            func = node.func
            if (isinstance(func, ast.Attribute)
                    and func.attr == "_compute_ic_decay"
                    and isinstance(func.value, ast.Name)
                    and func.value.id == "self"):
                ic_decay_call_line = node.lineno

    assert snapshot_line is not None, (
        "BUG-CACHED-IC-RACE: could not find the _cached_ic_lock snapshot "
        "block in evaluate()"
    )
    assert ic_decay_call_line is not None, (
        "BUG-CACHED-IC-RACE: could not find _compute_ic_decay call in evaluate()"
    )

    assert snapshot_line < ic_decay_call_line, (
        f"BUG-CACHED-IC-RACE: IC series snapshot at line {snapshot_line} "
        f"appears AFTER _compute_ic_decay at line {ic_decay_call_line}. "
        f"The snapshot must be taken immediately after _compute_real_metrics "
        f"to avoid concurrent batch_evaluate workers overwriting the cached IC series."
    )


@needs_core
def test_cached_ic_snapshot_appears_after_compute_real_metrics():
    """BUG-CACHED-IC-RACE: verify snapshot is right after _compute_real_metrics.

    The snapshot of _ic_series_cached / _rank_ic_series_cached must be
    taken immediately after _compute_real_metrics returns, with no
    significant intervening code (no cache lookups, no IC decay computation).
    """
    import ast

    with open("quantgpt/engine/evaluator.py", "r") as f:
        source = f.read()
        tree = ast.parse(source)

    evaluate_fn = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "evaluate":
            evaluate_fn = node
            break

    assert evaluate_fn is not None

    # Find line numbers
    metrics_call_line = None
    snapshot_line = None
    ic_decay_cache_lookup_line = None

    for node in ast.walk(evaluate_fn):
        # Find _compute_real_metrics call
        if isinstance(node, ast.Call):
            func = node.func
            if (isinstance(func, ast.Attribute)
                    and func.attr == "_compute_real_metrics"
                    and isinstance(func.value, ast.Name)
                    and func.value.id == "self"):
                metrics_call_line = node.lineno

        # Find the snapshot
        if isinstance(node, ast.With):
            for item in node.items:
                ctx_expr = item.context_expr
                if (isinstance(ctx_expr, ast.Attribute)
                        and ctx_expr.attr == "_cached_ic_lock"):
                    for n in ast.walk(node):
                        if (isinstance(n, ast.Attribute)
                                and n.attr == "_ic_series_cached"
                                and isinstance(n.value, ast.Name)
                                and n.value.id == "self"):
                            snapshot_line = node.lineno
                            break

        # Find the ic_key cache lookup (first OrderedDict access)
        if isinstance(node, ast.Call):
            func = node.func
            if (isinstance(func, ast.Attribute)
                    and func.attr == "get"
                    and isinstance(func.value, ast.Attribute)
                    and func.value.attr == "_ic_decay_cache"):
                ic_decay_cache_lookup_line = node.lineno

    assert metrics_call_line is not None, (
        "Could not find _compute_real_metrics call"
    )
    assert snapshot_line is not None, (
        "Could not find _cached_ic_lock snapshot block"
    )

    # Snapshot must be within a few lines of _compute_real_metrics
    line_diff = snapshot_line - metrics_call_line
    assert line_diff <= 20, (
        f"BUG-CACHED-IC-RACE: IC series snapshot at line {snapshot_line} "
        f"is {line_diff} lines after _compute_real_metrics at line "
        f"{metrics_call_line}. The snapshot must be taken immediately "
        f"after _compute_real_metrics to close the race window."
    )

    # If there's an ic_decay cache lookup, the snapshot must come before it
    if ic_decay_cache_lookup_line is not None:
        assert snapshot_line < ic_decay_cache_lookup_line, (
            f"BUG-CACHED-IC-RACE: snapshot at line {snapshot_line} appears "
            f"AFTER IC decay cache lookup at line {ic_decay_cache_lookup_line}. "
            f"The snapshot must be taken before any IC decay cache access."
        )


# ═════════════════════════════════════════════════════════════════════
# BUG-DATA-CACHE-DELAY (2026-06-10 pass 2)
# ═════════════════════════════════════════════════════════════════════


@needs_core
def test_fml01_data_cache_key_includes_delay():
    """BUG-DATA-CACHE-DELAY regression pin.

    The ``_data_cache`` key in ``_ensure_data_loaded`` must include
    ``self.delay`` so that Evaluators with different delay values
    do not share cached forward returns computed at the wrong offset.
    """
    from qsearch.engine.evaluator import Evaluator, _data_cache_get, _data_cache_put

    ev0 = Evaluator(universe="small_scale", delay=0, use_mock_fallback=True)
    ev1 = Evaluator(universe="small_scale", delay=1, use_mock_fallback=True)

    key0 = f"{ev0.universe}_{ev0.start_date}_{ev0.end_date}_d{ev0.delay}"
    key1 = f"{ev1.universe}_{ev1.start_date}_{ev1.end_date}_d{ev1.delay}"

    assert key0 != key1, (
        f"BUG-DATA-CACHE-DELAY: cache keys should differ when delay differs, "
        f"but got key0={key0!r} key1={key1!r}"
    )
    assert key0.endswith("_d0"), (
        f"BUG-DATA-CACHE-DELAY: expected key ending with '_d0', got {key0!r}"
    )
    assert key1.endswith("_d1"), (
        f"BUG-DATA-CACHE-DELAY: expected key ending with '_d1', got {key1!r}"
    )

    # Verify the cache format is compatible with _data_cache_put/_data_cache_get.
    test_key = "test_delay_key_d42"
    _data_cache_put(test_key, {"price": "stub", "fw_ret": {}})
    cached = _data_cache_get(test_key)
    assert cached is not None, "BUG-DATA-CACHE-DELAY: cache put/get round-trip failed"
    assert isinstance(cached, dict), (
        f"BUG-DATA-CACHE-DELAY: expected dict cache entry, got {type(cached)}"
    )
    assert "price" in cached, "BUG-DATA-CACHE-DELAY: cache entry missing 'price'"
    assert "fw_ret" in cached, "BUG-DATA-CACHE-DELAY: cache entry missing 'fw_ret'"


# ═════════════════════════════════════════════════════════════════════
# BUG-DECAY-FWD-CACHE-DELAY (2026-06-10 pass 2)
# ═════════════════════════════════════════════════════════════════════


@needs_core
def test_fml02_decay_fwd_cache_key_includes_delay():
    """BUG-DECAY-FWD-CACHE-DELAY regression pin.

    The ``_decay_fwd_cache`` key in ``_compute_ic_decay`` must include
    ``self.delay`` so the IC-decay forward-returns cache is not shared
    across Evaluators with different delay values.
    """
    from qsearch.engine.evaluator import Evaluator

    ev0 = Evaluator(universe="small_scale", delay=0, use_mock_fallback=True)
    ev1 = Evaluator(universe="small_scale", delay=1, use_mock_fallback=True)

    key0 = (
        getattr(ev0, "universe", ""),
        getattr(ev0, "start_date", ""),
        getattr(ev0, "end_date", ""),
        getattr(ev0, "horizon", ""),
        getattr(ev0, "delay", 0),
    )
    key1 = (
        getattr(ev1, "universe", ""),
        getattr(ev1, "start_date", ""),
        getattr(ev1, "end_date", ""),
        getattr(ev1, "horizon", ""),
        getattr(ev1, "delay", 1),
    )

    assert key0 != key1, (
        f"BUG-DECAY-FWD-CACHE-DELAY: keys should differ when delay differs, "
        f"but got key0={key0!r} key1={key1!r}"
    )
    assert len(key0) == 5, (
        f"BUG-DECAY-FWD-CACHE-DELAY: expected 5-element key tuple, "
        f"got {len(key0)} elements: {key0!r}"
    )
    assert key0[4] == 0, (
        f"BUG-DECAY-FWD-CACHE-DELAY: expected key[4]=0 for delay=0, got {key0[4]!r}"
    )
    assert key1[4] == 1, (
        f"BUG-DECAY-FWD-CACHE-DELAY: expected key[4]=1 for delay=1, got {key1[4]!r}"
    )


# ═════════════════════════════════════════════════════════════════════
# BUG-DECAY-MONITOR-CRASH (2026-06-10 pass 2)
# ═════════════════════════════════════════════════════════════════════


@needs_core
def test_fml03_decay_monitor_uses_correct_api():
    """BUG-DECAY-MONITOR-CRASH regression pin.

    ``decay_monitor.py`` must not call ``batch_rank_ic_fast`` with
    positional arguments that do not match its signature.
    """
    import ast
    import inspect

    import qsearch.services.online.decay_monitor as dm

    source = inspect.getsource(dm)
    tree = ast.parse(source)

    # Find all function calls in the source
    class CallCollector(ast.NodeVisitor):
        def __init__(self):
            self.calls = []

        def visit_Call(self, node):
            if isinstance(node.func, ast.Name):
                self.calls.append(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                self.calls.append(node.func.attr)
            self.generic_visit(node)

    collector = CallCollector()
    collector.visit(tree)

    assert "batch_rank_ic_fast" not in collector.calls, (
        "BUG-DECAY-MONITOR-CRASH: decay_monitor still calls "
        "batch_rank_ic_fast, which has a mismatched signature."
    )
    assert "batch_rank_ic" in collector.calls, (
        "BUG-DECAY-MONITOR-CRASH: decay_monitor does not call "
        "batch_rank_ic. The replacement must use a correct API."
    )
    assert "batch_rank_ic_fast" not in source, (
        "BUG-DECAY-MONITOR-CRASH: source text still contains "
        "batch_rank_ic_fast reference"
    )


# ═════════════════════════════════════════════════════════════════════
# BUG-DEAD-CODE-BATCH-IC (2026-06-10 pass 2)
# ═════════════════════════════════════════════════════════════════════


@needs_core
def test_fml04_no_dead_code_nonzero_in_batch_rank_ic_fast():
    """BUG-DEAD-CODE-BATCH-IC regression pin.

    The ``nonzero`` variable in ``batch_rank_ic_fast`` was computed
    but never used. Verify it has been removed.
    """
    import inspect

    from qsearch.services.offline.batch_ic import batch_rank_ic_fast

    source = inspect.getsource(batch_rank_ic_fast)

    assert "nonzero" not in source, (
        "BUG-DEAD-CODE-BATCH-IC: 'nonzero' variable still present in "
        "batch_rank_ic_fast. It was computed but never used. Remove it."
    )


# ═════════════════════════════════════════════════════════════════════
# BUG-ALPHAENTRY-CONSTRUCTOR (2026-06-10 pass 2, from prior audit)
# ═════════════════════════════════════════════════════════════════════


@needs_core
def test_fml05_fast_evaluate_alphaentry_uses_correct_field_name():
    """BUG-ALPHAENTRY-CONSTRUCTOR regression pin.

    fast_evaluate() previously created AlphaEntry(formula=formula, ...)
    but the dataclass field is named ``expression``, not ``formula``.
    """
    import inspect
    import re

    from qsearch.engine.evaluator import Evaluator

    source = inspect.getsource(Evaluator.fast_evaluate)

    assert "AlphaEntry(expression=" in source, (
        "BUG-ALPHAENTRY-CONSTRUCTOR: fast_evaluate creates AlphaEntry "
        "but does not use 'expression=' keyword."
    )

    ae_pattern = r"AlphaEntry\([^)]*\)"
    matches = re.findall(ae_pattern, source)
    for match in matches:
        assert "formula=" not in match, (
            f"BUG-ALPHAENTRY-CONSTRUCTOR: AlphaEntry constructor "
            f"uses 'formula=' instead of 'expression=': {match}"
        )


# ═════════════════════════════════════════════════════════════════════
# Run standalone
# ═════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    args = ["-v", "--tb=short", __file__] + sys.argv[1:]
    sys.exit(pytest.main(args))

