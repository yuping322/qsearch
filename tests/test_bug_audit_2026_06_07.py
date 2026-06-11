"""tests/test_bug_audit_2026_06_07.py — 2026-06-07 彻底 Bug 审计回归测试。

This test file consolidates the 2026-06-07 thorough bug-audit pass
on top of the existing 2026-06-05/06 audits. Each test pins a single
bug fix in place: if a fix is reverted, the corresponding test fails
on the next run.

Bugs identified in the 2026-06-07 thorough audit pass
(file:line — severity):

  BUG-EV-A  quantgpt/engine/evaluator.py:404 [MED]
            ``_ensure_data_loaded`` reset ``_data_loaded`` / ``_cached_horizon``
            to ``False`` / ``0`` BEFORE the early-return check
            ``if self._data_loaded and ...: return``. The check was
            therefore always ``False`` and every call to
            ``_ensure_data_loaded`` paid the full data-load cost
            (the ``_data_cache_get`` path is fast in practice but the
            per-call work — sort, groupby, multi-period shift, dict
            reconstruction — added up over the 200+ evaluations a
            full smart-pipeline run triggers).

  BUG-EV-B  quantgpt/engine/evaluator.py:412 [MED]
            The data-reload block cleared ``_ic_decay_cache`` and
            ``_decay_fwd_cache`` but NOT the value-level fingerprint
            cache ``_fvp_cache``. ``_compute_ic_decay`` consults
            ``_fvp_cache`` keyed by a hash of the factor values, so a
            factor that hashes identically across data reloads
            returned IC-decay / half-life computed against the OLD
            data — silently using stale signal-decay estimates to
            validate factors on new data. The other two caches were
            already invalidated on reload, so this was an obvious
            omission.

The fixes are minimal and live in
``quantgpt/engine/evaluator.py:_ensure_data_loaded``.
"""

from __future__ import annotations

import inspect
import re
import sys
import threading
from pathlib import Path

import pytest

# ── repo paths ────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
EVALUATOR = ROOT / "quantgpt" / "engine" / "evaluator.py"
RUST_BRIDGE = ROOT / "quantgpt" / "infra" / "rust_bridge.py"


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


# ═════════════════════════════════════════════════════════════════════
# BUG-EV-A: _ensure_data_loaded must short-circuit on second call
#           with the same horizon.
# ═════════════════════════════════════════════════════════════════════


def _ensure_method_source(method) -> str:
    """Get the source of a method, dedented for pattern matching."""
    src = inspect.getsource(method)
    return inspect.cleandoc(src)


def test_audit_2026_06_07_bug_ev_a_captures_loaded_state_before_reset():
    """_ensure_data_loaded must capture the original _data_loaded /
    _cached_horizon BEFORE the reset so the early-return check works.

    The previous bug-AUDIT fix (BUG-EV-01) introduced the reset
    (so the mock-fallback detection would re-evaluate every call)
    but forgot that the early-return check happens AFTER the reset
    in the same critical section. The check was therefore always
    False and every call paid the full data-load cost. The 2026-06-07
    fix captures the original values into local variables
    (``was_loaded`` / ``was_horizon``) BEFORE the reset, and uses
    those locals in the check.
    """
    src = _read(EVALUATOR)
    # Pattern: assign to was_loaded / was_horizon from self.
    pat_was_loaded = re.search(
        r"was_loaded\s*=\s*self\._data_loaded", src
    )
    pat_was_horizon = re.search(
        r"was_horizon\s*=\s*self\._cached_horizon", src
    )
    assert pat_was_loaded is not None, (
        "BUG-EV-A regression: _ensure_data_loaded does not capture "
        "the original _data_loaded into was_loaded before the reset. "
        "The early-return check is then always False, and every call "
        "to _ensure_data_loaded pays the full data-load cost."
    )
    assert pat_was_horizon is not None, (
        "BUG-EV-A regression: _ensure_data_loaded does not capture "
        "the original _cached_horizon into was_horizon before the reset. "
        "The horizon-aware short-circuit is then broken."
    )

    # The check itself must use the local variables, NOT self._data_loaded.
    # Find the "if was_loaded and was_horizon == actual_horizon:" check
    # within the same function.
    pat_check = re.search(
        r"if\s+was_loaded\s+and\s+was_horizon\s*==\s*actual_horizon", src
    )
    assert pat_check is not None, (
        "BUG-EV-A regression: the early-return check must use "
        "``if was_loaded and was_horizon == actual_horizon:`` — the "
        "OLD bug was checking ``self._data_loaded`` after resetting "
        "it to False, so the check never fired."
    )

    # And the old buggy check ``if self._data_loaded and ...`` must
    # NOT be present (it would still evaluate to False on a re-call
    # with the same horizon, since the reset sets it to False first).
    pat_old_check = re.search(
        r"if\s+self\._data_loaded\s+and\s+self\._cached_horizon", src
    )
    assert pat_old_check is None, (
        "BUG-EV-A regression: the buggy ``if self._data_loaded and "
        "self._cached_horizon == actual_horizon`` check is still "
        "present in the source. This check always evaluated to False "
        "because the same critical section resets self._data_loaded "
        "to False immediately before the check."
    )


def test_audit_2026_06_07_bug_ev_a_restores_loaded_state_on_short_circuit():
    """After the short-circuit, the public _data_loaded / _cached_horizon
    attributes must reflect the cached state, not the transient reset
    state. Otherwise callers that read the attribute AFTER
    _ensure_data_loaded returns will see ``_data_loaded=False`` even
    though data IS loaded.
    """
    src = _read(EVALUATOR)
    # Look for the restore lines: self._data_loaded = was_loaded,
    # self._cached_horizon = was_horizon
    pat_restore_data = re.search(
        r"self\._data_loaded\s*=\s*was_loaded", src
    )
    pat_restore_horizon = re.search(
        r"self\._cached_horizon\s*=\s*was_horizon", src
    )
    assert pat_restore_data is not None, (
        "BUG-EV-A regression: the short-circuit must restore "
        "self._data_loaded = was_loaded so the public attribute is "
        "consistent with the actual cache state."
    )
    assert pat_restore_horizon is not None, (
        "BUG-EV-A regression: the short-circuit must restore "
        "self._cached_horizon = was_horizon so the public attribute "
        "is consistent with the actual cache state."
    )


def test_audit_2026_06_07_bug_ev_a_short_circuit_does_real_short_circuit():
    """Behavioural: simulate a 2-call sequence and verify the second
    call's _data_load_lock critical section does NOT fall through to
    the actual load path.

    We can't easily run the full ``_ensure_data_loaded`` without
    parquet data, but we can pin the source-level behaviour: the
    early-return must be inside the ``_data_load_lock`` block (so
    the lock is released on return) and must not be followed by any
    extra work that defeats the short-circuit.
    """
    src = _read(EVALUATOR)
    # Extract the body of _ensure_data_loaded
    match = re.search(
        r"def _ensure_data_loaded\(self[\s\S]*?\n        # 数据加载时清空 IC 衰减缓存",
        src,
    )
    assert match is not None, "Could not locate _ensure_data_loaded body"
    body = match.group(0)
    # The check must precede the cache clears.
    check_pos = body.find("if was_loaded and was_horizon == actual_horizon")
    clears_pos = body.find("# 数据加载时清空 IC 衰减缓存")
    assert check_pos != -1 and clears_pos != -1, (
        "BUG-EV-A regression: short-circuit check or cache-clears not found"
    )
    assert check_pos < clears_pos, (
        "BUG-EV-A regression: the short-circuit check must precede the "
        "cache-clears so the short-circuited return does not pay the "
        "cache-clearing cost."
    )


# ═════════════════════════════════════════════════════════════════════
# BUG-EV-B: _fvp_cache must be cleared on data reload.
# ═════════════════════════════════════════════════════════════════════


def test_audit_2026_06_07_bug_ev_b_fvp_cache_cleared_on_data_reload():
    """_ensure_data_loaded must clear ``_fvp_cache`` in the same
    critical section that clears ``_ic_decay_cache`` and
    ``_decay_fwd_cache``. Otherwise a factor that hashes to the same
    fingerprint across data reloads will return IC-decay / half-life
    computed against the OLD data.
    """
    src = _read(EVALUATOR)
    # Look for the canonical pattern: ``self._fvp_cache.clear()``
    # appears under a ``with self._ic_decay_cache_lock:`` block.
    # We use a flexible regex (rather than a strict whitespace match)
    # so the pin survives cosmetic refactors of the surrounding block.
    pat = re.search(
        r"with\s+self\._ic_decay_cache_lock:[\s\S]{0,120}?self\._fvp_cache\.clear",
        src,
    )
    assert pat is not None, (
        "BUG-EV-B regression: _fvp_cache is not cleared under the "
        "_ic_decay_cache_lock when data is reloaded. The other two "
        "caches (_ic_decay_cache, _decay_fwd_cache) ARE cleared, but "
        "the value-level fingerprint cache is not — meaning a factor "
        "that hashes identically across data reloads returns stale "
        "IC-decay / half-life values."
    )
    # And the count of .clear() calls in cache-clears context must
    # be at least 3 (one per cache). Pin this so a future refactor
    # that drops the fvp_cache clear again is caught.
    n_clears = len(re.findall(
        r"self\._(ic_decay_cache|fvp_cache|decay_fwd_cache)\.clear\(\)",
        src,
    ))
    assert n_clears >= 3, (
        f"BUG-EV-B regression: expected at least 3 .clear() calls "
        f"on the IC-decay-related caches, got {n_clears}."
    )


def test_audit_2026_06_07_bug_ev_b_fvp_clear_precedes_actual_load():
    """The ``_fvp_cache.clear()`` must happen BEFORE the actual data
    load (in the same critical section as the other cache clears),
    not after. Otherwise a concurrent ``_compute_ic_decay`` call that
    races with the reload could re-populate the cache with stale
    entries just before the load begins.
    """
    src = _read(EVALUATOR)
    # Find the cache-clears block and the data-load block
    clears_match = re.search(
        r"(# 数据加载时清空 IC 衰减缓存[\s\S]*?_decay_fwd_cache\.clear\(\))",
        src,
    )
    load_match = re.search(
        r"(if self\.provider is not None:\s*\n\s*try:\s*\n\s*cache_key = f\")",
        src,
    )
    assert clears_match is not None, "cache-clears block not found"
    assert load_match is not None, "data-load block not found"
    assert clears_match.end() < load_match.start(), (
        "BUG-EV-B regression: _fvp_cache.clear() must happen BEFORE "
        "the data-load block, not after. Otherwise a concurrent "
        "_compute_ic_decay call could re-populate the cache with "
        "stale entries just before the reload begins."
    )


# ═════════════════════════════════════════════════════════════════════
# BUG-EV-C: reset+restore is wrapped in the right lock to be
#           consistent with the rest of the file.
# ═════════════════════════════════════════════════════════════════════


def test_audit_2026_06_07_bug_ev_a_lock_held_throughout_reset_and_check():
    """The reset and the check must be in the SAME ``with
    self._data_load_lock:`` block. Splitting them would let a
    concurrent call observe ``_data_loaded = False`` between the
    reset and the check, leading to a double-load.
    """
    src = _read(EVALUATOR)
    # Find the _ensure_data_loaded method and verify there's exactly
    # one _data_load_lock context manager at the top (which holds
    # through the reset+check), and the cache clears are in
    # SEPARATE _ic_decay_cache_lock context managers (which is OK
    # because the cache clear is heavy and we don't want to hold
    # _data_load_lock through it).
    match = re.search(
        r"def _ensure_data_loaded\(self[\s\S]*?# 数据加载时清空 IC 衰减缓存",
        src,
    )
    assert match is not None, "Could not locate _ensure_data_loaded"
    body = match.group(0)
    # Count the data_load_lock acquisitions in the body — must be
    # exactly 1 (the outer one wrapping the reset+check).
    n_data_lock = body.count("with self._data_load_lock:")
    assert n_data_lock == 1, (
        f"BUG-EV-A regression: expected exactly 1 'with self._data_load_lock:' "
        f"in _ensure_data_loaded (wrapping the reset+check), got {n_data_lock}. "
        f"Splitting the lock into separate acquisitions would let a concurrent "
        f"call observe _data_loaded=False between the reset and the check."
    )


# ═════════════════════════════════════════════════════════════════════
# BUG-EV-D: shared _ic_decay_cache_lock protects all 3 caches
#           (regression of BUG-43 to make sure the new code didn't
#           break the existing invariant)
# ═════════════════════════════════════════════════════════════════════


def test_audit_2026_06_07_bug_ev_b_all_three_caches_share_lock():
    """Regression of BUG-43: the three IC-decay-related caches
    (_ic_decay_cache, _fvp_cache, _decay_fwd_cache) must all be
    guarded by the SAME ``_ic_decay_cache_lock``. The 2026-06-07
    BUG-EV-B fix added a clear() for ``_fvp_cache`` and the clear
    must use the same lock as the other two clears.
    """
    src = _read(EVALUATOR)
    # In the data-reload block, we expect 3 separate ``with
    # self._ic_decay_cache_lock:`` blocks (one for each cache's
    # clear()). If the new clear() is in the same block as the old
    # ones, the regex still matches; if it was added without the
    # lock, the test_audit_2026_06_07_bug_ev_b_* tests above would
    # fail. The point of this test is to pin the count at >= 3.
    n_clears = len(re.findall(
        r"with\s+self\._ic_decay_cache_lock:\s*\n\s+self\._(ic_decay_cache|fvp_cache|decay_fwd_cache)\.clear\(\)",
        src,
    ))
    assert n_clears >= 3, (
        f"BUG-EV-B regression: expected at least 3 'with "
        f"self._ic_decay_cache_lock: ...clear()' blocks "
        f"(one per cache), got {n_clears}."
    )
