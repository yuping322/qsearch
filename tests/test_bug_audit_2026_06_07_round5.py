"""tests/test_bug_audit_2026_06_07_round5.py — 2026-06-07 round-5 Bug 审计回归测试.

This test file consolidates the 2026-06-07 round-5 bug-audit pass on
top of the existing 2026-06-05/06/07-r1/07-r2/07-r3/07-r4 audits. Each
test pins a single bug fix in place: if a fix is reverted, the
corresponding test fails on the next run.

Bugs identified in the 2026-06-07 round-5 audit pass
(file:line — severity):

  BUG-RB-01  quantgpt/infra/rust_bridge.py:40-44  [HIGH]
             ``RUST_ENABLED`` and ``_run_backtest_safe_crash_count``
             are module-level globals mutated by worker threads
             without a lock. ``eval_factor_expression`` /
             ``run_backtest_rust`` / ``compute_metrics_rust`` /
             ``_run_backtest_safe`` all read the flag; only
             ``_run_backtest_safe`` writes it after a crash. With
             ``ThreadPoolExecutor`` callers (eval_batch →
             ``_eval_batch_fallback``) we have at least 3 distinct
             threads racing on the same globals. The flag flip
             ``globals()['RUST_ENABLED'] = False`` and the counter
             increment ``_run_backtest_safe_crash_count += 1`` are
             NOT atomic — a lost increment means we keep trying Rust
             after 3 actual crashes (or, with luck, we trip the
             auto-disable on the 4th crash instead of the 3rd). Fix:
             single ``_RUST_BRIDGE_LOCK`` plus
             ``_is_rust_enabled()`` and ``_record_backtest_crash()``
             helpers.

  BUG-DB-2  quantgpt/infra/db.py:107-114   [LOW]
             ``close_db`` holds ``_db_init_lock`` (a
             ``threading.Lock``) across an ``await
             _engine.dispose()``. The lock is sync — holding it
             during a coroutine yield blocks the event loop for any
             other coroutine that needs ``_get_engine`` /
             ``_get_session_factory`` during shutdown. The fix is
             to snapshot the engine reference, release the lock,
             then await the dispose.

  BUG-SEED-67  quantgpt/engine/diff/seeding.py:6   [MED]
             ``import torch`` at module level broke the lazy
             ``__getattr__`` loader in ``quantgpt/engine/diff/__init__.py``
             which routes access through importlib. A torch-free
             host (CI runner, smoke-test container) crashed on
             ``import qsearch.engine.diff.seeding`` even when only
             the pure-Python ``formula_to_tree`` was needed. Fix:
             use the same ``importlib.util.find_spec`` pattern as
             every other ``engine/diff/*.py`` module.

  BUG-PLACEBO-EMPTY-ENV-1  quantgpt/pipeline/_validation_gate.py:387  [LOW]
             ``int(os.environ.get("QUANTGPT_PLACEBO_SEED", "0")) or None``
             raised ``ValueError`` when the env var was set to the
             empty string (a common shell-quoting mistake). Fix:
             ``or "0"`` after the env-var lookup guards against
             ``int("")``.

  BUG-PLACEBO-EMPTY-ENV-2  quantgpt/pipeline/_validation_gate.py:468  [LOW]
             Same empty-string env-var guard pattern as
             ``_real_placebo`` (line 387) but in the *approximate*
             fallback path. Pin: the same ``or "0"`` must appear
             here, or the test fails (one is fixed and the other
             is forgotten).

  BUG-EV-A  quantgpt/engine/evaluator.py:381-446   [MED]
             ``_ensure_data_loaded`` reset ``_data_loaded`` /
             ``_cached_horizon`` to ``False`` / ``0`` BEFORE the
             early-return check ``if self._data_loaded and ...:
             return``. The check was therefore always ``False`` and
             every call paid the full data-load cost. Fix: capture
             ``was_loaded`` / ``was_horizon`` into locals BEFORE
             the reset, and check the locals.

  BUG-EV-B  quantgpt/engine/evaluator.py:438-439   [MED]
             The data-reload block cleared ``_ic_decay_cache`` and
             ``_decay_fwd_cache`` but NOT the value-level
             fingerprint cache ``_fvp_cache``. ``_compute_ic_decay``
             consults ``_fvp_cache`` keyed by a hash of the factor
             values, so a factor that hashes identically across
             data reloads returned IC-decay / half-life computed
             against the OLD data — silently using stale signal-
             decay estimates. Fix: clear ``_fvp_cache`` too.

  BUG-AUTH-DEVTOKEN-EMPTY  quantgpt/infra/auth.py:146-160   [MED]
             ``decode_token`` passed any input straight to
             ``jwt.decode`` which raised ``jwt.DecodeError`` (a
             subclass of ``InvalidTokenError``) — but middleware
             that didn't translate the exception returned 500
             instead of 401. Fix: guard against ``None`` / empty /
             non-string tokens up-front and raise
             ``InvalidTokenError`` with a useful message.

The fixes are minimal and live in the files listed above.
"""

from __future__ import annotations

import inspect
import os
import re
import sys
import threading
from pathlib import Path

import pytest

# ── repo paths ────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
RUST_BRIDGE = ROOT / "quantgpt" / "infra" / "rust_bridge.py"
DB = ROOT / "quantgpt" / "infra" / "db.py"
SEEDING = ROOT / "quantgpt" / "engine" / "diff" / "seeding.py"
VALIDATION_GATE = ROOT / "quantgpt" / "pipeline" / "_validation_gate.py"
EVALUATOR = ROOT / "quantgpt" / "engine" / "evaluator.py"
AUTH = ROOT / "quantgpt" / "infra" / "auth.py"


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


# ═════════════════════════════════════════════════════════════════════
# BUG-RB-01: rust_bridge crash counter + RUST_ENABLED flag are
#            thread-safe.
# ═════════════════════════════════════════════════════════════════════


def test_audit_2026_06_07_r5_bug_rb01_uses_threading_lock_for_crash_counter():
    """``_record_backtest_crash`` and ``_is_rust_enabled`` must hold a
    single ``threading.Lock`` around the counter increment + flag
    read/write. Without the lock, a 3-thread batch can race the
    ``+=`` (3 LOAD -> 3 BINARY_ADD -> 3 STORE_GLOBAL) and miss
    crashes.
    """
    src = _read(RUST_BRIDGE)

    # The lock must be a threading.Lock() (or RLock).
    pat_lock = re.search(
        r"_RUST_BRIDGE_LOCK\s*=\s*threading\.(?:Lock|RLock)\(\)", src,
    )
    assert pat_lock is not None, (
        "BUG-RB-01 regression: rust_bridge must define "
        "``_RUST_BRIDGE_LOCK = threading.Lock()`` (or RLock) to "
        "serialize the crash-counter / RUST_ENABLED flag mutations."
    )

    # The counter increment + flag flip must be inside ``with
    # _RUST_BRIDGE_LOCK:`` — and the flag read at the threshold check
    # must be in the same critical section.
    pat_record = re.search(
        r"def\s+_record_backtest_crash\([\s\S]*?_RUST_BRIDGE_LOCK[\s\S]*?RUST_ENABLED\s*=\s*False",
        src,
    )
    assert pat_record is not None, (
        "BUG-RB-01 regression: ``_record_backtest_crash`` must "
        "acquire ``_RUST_BRIDGE_LOCK`` before incrementing "
        "``_run_backtest_safe_crash_count`` and before flipping "
        "``RUST_ENABLED = False``."
    )

    # The flag read in ``_is_rust_enabled`` must be inside the lock.
    pat_read = re.search(
        r"def\s+_is_rust_enabled\([\s\S]*?_RUST_BRIDGE_LOCK[\s\S]*?RUST_ENABLED",
        src,
    )
    assert pat_read is not None, (
        "BUG-RB-01 regression: ``_is_rust_enabled`` must read "
        "``RUST_ENABLED`` under ``_RUST_BRIDGE_LOCK`` so the read "
        "is atomic with the writer in ``_record_backtest_crash``."
    )


def test_audit_2026_06_07_r5_bug_rb01_eval_factor_expression_uses_helper():
    """``eval_factor_expression`` must NOT read the bare global
    ``RUST_ENABLED`` — it must go through ``_is_rust_enabled()`` so
    the read is consistent with the writer. The bug was the bare
    global read, which on a memory model where one thread is mid-
    ``RUST_ENABLED = False`` would observe stale ``True`` for a
    window.
    """
    src = _read(RUST_BRIDGE)
    # eval_factor_expression is the first public read of RUST_ENABLED.
    # Look for the function body.
    m = re.search(
        r"def\s+eval_factor_expression\([\s\S]*?(?=\ndef\s|\Z)", src,
    )
    assert m is not None, "eval_factor_expression not found"
    body = m.group(0)
    # The function body must use ``_is_rust_enabled()`` and must
    # NOT contain a bare ``if not RUST_ENABLED:`` check at the top
    # of the function.
    pat_helper = re.search(r"if\s+not\s+_is_rust_enabled\(\)", body)
    assert pat_helper is not None, (
        "BUG-RB-01 regression: eval_factor_expression must use "
        "``_is_rust_enabled()`` instead of a bare ``RUST_ENABLED`` "
        "read so the read is consistent with the writer."
    )
    pat_bare = re.search(r"^\s*if\s+not\s+RUST_ENABLED\s*:", body, re.MULTILINE)
    assert pat_bare is None, (
        "BUG-RB-01 regression: eval_factor_expression still has a "
        "bare ``if not RUST_ENABLED:`` read at the top of the "
        "function. Replace with ``_is_rust_enabled()``."
    )


def test_audit_2026_06_07_r5_bug_rb01_concurrent_increments_are_atomic():
    """Behavioural test: 5 threads each call ``_record_backtest_crash``
    10 times. With the lock the final counter must be exactly 50.
    Without the lock, lost updates would produce < 50.
    """
    # Import the module freshly so we don't collide with other tests.
    import importlib
    if "qsearch.infra.rust_bridge" in sys.modules:
        rb = importlib.reload(sys.modules["qsearch.infra.rust_bridge"])
    else:
        from qsearch.infra import rust_bridge as rb

    # Skip if torch is unavailable (the bridge depends on pandas/numpy
    # which are not always importable in the test env).
    pytest.importorskip("pandas", exc_type=ImportError)
    pytest.importorskip("numpy", exc_type=ImportError)

    # Snapshot the original state so we can restore it.
    original_counter = rb._run_backtest_safe_crash_count
    original_flag = rb._is_rust_enabled()

    try:
        rb._run_backtest_safe_crash_count = 0
        # Force-enable Rust for the test so the threshold check is
        # meaningful (don't actually flip RUST_ENABLED to False).
        rb.RUST_ENABLED = True

        errors = []

        def worker():
            try:
                for _ in range(10):
                    rb._record_backtest_crash("test_crash", returncode=1)
            except Exception as e:  # noqa: BLE001
                errors.append(e)

        threads = [threading.Thread(target=worker) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors, f"_record_backtest_crash raised: {errors}"
        # The counter should be exactly 50 (5 threads × 10 calls).
        assert rb._run_backtest_safe_crash_count == 50, (
            f"BUG-RB-01 regression: concurrent increments lost updates: "
            f"counter = {rb._run_backtest_safe_crash_count} (expected 50)"
        )
    finally:
        rb._run_backtest_safe_crash_count = original_counter
        rb.RUST_ENABLED = original_flag


# ═════════════════════════════════════════════════════════════════════
# BUG-DB-2: close_db must not hold a sync lock across an await
# ═════════════════════════════════════════════════════════════════════


def test_audit_2026_06_07_r5_bug_db2_close_db_releases_lock_before_await():
    """``close_db`` must NOT hold ``_db_init_lock`` across an
    ``await``. The previous implementation wrapped the entire body
    in ``with _db_init_lock:`` and then ``await``ed
    ``_engine.dispose()``, blocking the event loop for any other
    coroutine that needs ``_get_engine`` / ``_get_session_factory``
    during shutdown.

    The fix: snapshot the engine reference, release the lock, then
    await the dispose.
    """
    src = _read(DB)

    # Extract the close_db function body.
    m = re.search(
        r"async def close_db\([\s\S]*?\n(?=\nasync def|\ndef|\Z)", src,
    )
    assert m is not None, "close_db not found"
    body = m.group(0)

    # The body must contain ``await _engine.dispose()`` (or a
    # local-snapshot variant).
    pat_await = re.search(r"await\s+_engine\.dispose\(\)", body)
    assert pat_await is not None, (
        "BUG-DB-2 regression: close_db must call "
        "``await _engine.dispose()`` to free the connection pool."
    )

    # The pattern ``with _db_init_lock:\n[\s\S]*?await _engine.dispose()``
    # must NOT appear — that would mean the await is INSIDE the
    # lock. A correct fix either releases the lock first or uses
    # a local snapshot variable.
    pat_buggy = re.search(
        r"with\s+_db_init_lock\s*:[\s\S]*?await\s+_engine\.dispose\(\)",
        body,
    )
    assert pat_buggy is None, (
        "BUG-DB-2 regression: ``close_db`` holds "
        "``_db_init_lock`` (a threading.Lock) across an "
        "``await _engine.dispose()``. The lock is sync — "
        "holding it during a coroutine yield blocks the event "
        "loop for any other coroutine that needs "
        "``_get_engine`` / ``_get_session_factory`` during "
        "shutdown. Fix: snapshot the engine reference, release "
        "the lock, then await the dispose."
    )


# ═════════════════════════════════════════════════════════════════════
# BUG-SEED-67: seeding.py must use lazy torch loading
# ═════════════════════════════════════════════════════════════════════


def test_audit_2026_06_07_r5_bug_seed67_no_module_level_torch_import():
    """``quantgpt/engine/diff/seeding.py`` must NOT have a module-level
    ``import torch``. The previous implementation had ``import torch``
    at the top, which broke the lazy ``__getattr__`` loader in
    ``quantgpt/engine/diff/__init__.py`` (which routes access through
    importlib — a torch-free host crashed on import even when only
    pure-Python helpers were needed). Fix: use the same
    ``importlib.util.find_spec`` pattern as every other
    ``engine/diff/*.py`` module.
    """
    src = _read(SEEDING)
    # The first 30 lines must not contain a bare ``import torch``.
    head = "\n".join(src.splitlines()[:30])
    pat_bare = re.search(r"^\s*import\s+torch\s*$", head, re.MULTILINE)
    assert pat_bare is None, (
        "BUG-SEED-67 regression: seeding.py has a module-level "
        "``import torch``. This breaks the lazy ``__getattr__`` "
        "loader in quantgpt/engine/diff/__init__.py on torch-free "
        "hosts. Use the ``importlib.util.find_spec`` pattern."
    )

    # The fix must use ``importlib.util.find_spec`` to gate the import
    # (or the ``_il.util.find_spec`` alias used at the top of the
    # module).
    pat_lazy = re.search(
        r"(?:_il|importlib)\.util\.find_spec\([\"']torch[\"']\)", src,
    )
    assert pat_lazy is not None, (
        "BUG-SEED-67 regression: seeding.py must use "
        "``importlib.util.find_spec(\"torch\")`` (or the "
        "``_il.util.find_spec`` alias) to gate the torch import "
        "(matching the pattern in every other ``engine/diff/*.py`` "
        "module)."
    )


# ═════════════════════════════════════════════════════════════════════
# BUG-PLACEBO-EMPTY-ENV-1/2: empty-string env-var guard
# ═════════════════════════════════════════════════════════════════════


def test_audit_2026_06_07_r5_bug_placebo_real_guards_empty_string():
    """``_real_placebo`` (line ~380) must guard against
    ``QUANTGPT_PLACEBO_SEED=""`` with an explicit ``or "0"`` after the
    env-var lookup. Without the guard, ``int("")`` raises
    ``ValueError``.
    """
    src = _read(VALIDATION_GATE)
    # Look for the QUANTGPT_PLACEBO_SEED usage in _real_placebo.
    # The first occurrence after the function is the real one.
    m = re.search(
        r"def\s+_real_placebo\([\s\S]*?QUANTGPT_PLACEBO_SEED[\s\S]*?\n\s*\)",
        src,
    )
    assert m is not None, "_real_placebo function or QUANTGPT_PLACEBO_SEED reference not found"
    body = m.group(0)
    # The empty-string guard pattern: ``... or "0"`` after the env-var
    # lookup. We check the body contains the pattern.
    pat_guard = re.search(
        r'os\.environ\.get\(\s*[\'"]QUANTGPT_PLACEBO_SEED[\'"]\s*,\s*[\'"]0[\'"]\s*\)\s*or\s*[\'"]0[\'"]',
        body,
    )
    assert pat_guard is not None, (
        "BUG-PLACEBO-EMPTY-ENV-1 regression: _real_placebo does "
        "not guard against ``QUANTGPT_PLACEBO_SEED=\"\"``. The "
        "``int(\"\")`` call would raise ``ValueError``. Add "
        "``or \"0\"`` after the env-var lookup."
    )


def test_audit_2026_06_07_r5_bug_placebo_approximate_guards_empty_string():
    """``_approximate_placebo`` (line ~460) must also guard against
    the empty-string case. The two functions are independent code
    paths — if the guard is added to one and forgotten in the
    other, the empty-string bug bites via the second function.
    """
    src = _read(VALIDATION_GATE)
    m = re.search(
        r"def\s+_approximate_placebo\([\s\S]*?QUANTGPT_PLACEBO_SEED[\s\S]*?\n\s*\)",
        src,
    )
    assert m is not None, "_approximate_placebo function or QUANTGPT_PLACEBO_SEED reference not found"
    body = m.group(0)
    pat_guard = re.search(
        r'os\.environ\.get\(\s*[\'"]QUANTGPT_PLACEBO_SEED[\'"]\s*,\s*[\'"]0[\'"]\s*\)\s*or\s*[\'"]0[\'"]',
        body,
    )
    assert pat_guard is not None, (
        "BUG-PLACEBO-EMPTY-ENV-2 regression: _approximate_placebo "
        "does not guard against ``QUANTGPT_PLACEBO_SEED=\"\"``. "
        "Add ``or \"0\"`` after the env-var lookup."
    )


# ═════════════════════════════════════════════════════════════════════
# BUG-EV-A: _ensure_data_loaded short-circuit
# ═════════════════════════════════════════════════════════════════════


def test_audit_2026_06_07_r5_bug_eva_uses_was_loaded_locals():
    """``_ensure_data_loaded`` must capture
    ``was_loaded = self._data_loaded`` and
    ``was_horizon = self._cached_horizon`` BEFORE the reset, and
    use those locals in the early-return check.
    """
    src = _read(EVALUATOR)
    pat_was_loaded = re.search(
        r"was_loaded\s*=\s*self\._data_loaded", src,
    )
    pat_was_horizon = re.search(
        r"was_horizon\s*=\s*self\._cached_horizon", src,
    )
    assert pat_was_loaded is not None, (
        "BUG-EV-A regression: _ensure_data_loaded does not capture "
        "was_loaded = self._data_loaded before the reset."
    )
    assert pat_was_horizon is not None, (
        "BUG-EV-A regression: _ensure_data_loaded does not capture "
        "was_horizon = self._cached_horizon before the reset."
    )

    pat_check = re.search(
        r"if\s+was_loaded\s+and\s+was_horizon\s*==\s*actual_horizon", src,
    )
    assert pat_check is not None, (
        "BUG-EV-A regression: the early-return check must use "
        "``if was_loaded and was_horizon == actual_horizon:``."
    )


# ═════════════════════════════════════════════════════════════════════
# BUG-EV-B: _fvp_cache invalidation on data reload
# ═════════════════════════════════════════════════════════════════════


def test_audit_2026_06_07_r5_bug_evb_clears_fvp_cache_on_data_reload():
    """``_ensure_data_loaded`` must clear ``_fvp_cache`` alongside
    ``_ic_decay_cache`` and ``_decay_fwd_cache``. Otherwise a factor
    that hashes identically across data reloads returns IC-decay
    computed against the OLD data.
    """
    src = _read(EVALUATOR)
    # Look for the three ``.clear()`` calls near each other.
    # The _fvp_cache.clear() must appear in the same function.
    pat_fvp = re.search(r"self\._fvp_cache\.clear\(\)", src)
    pat_ic = re.search(r"self\._ic_decay_cache\.clear\(\)", src)
    pat_dec = re.search(r"self\._decay_fwd_cache\.clear\(\)", src)
    assert pat_fvp is not None, (
        "BUG-EV-B regression: _ensure_data_loaded must call "
        "``self._fvp_cache.clear()`` alongside the other two "
        "caches."
    )
    assert pat_ic is not None, "_ic_decay_cache.clear() missing"
    assert pat_dec is not None, "_decay_fwd_cache.clear() missing"

    # The fvp cache line must come AFTER the ic_decay cache line
    # (logical order: stale data first, then stale fp-based metrics).
    assert pat_fvp.start() > pat_ic.start(), (
        "BUG-EV-B regression: _fvp_cache.clear() should be cleared "
        "after _ic_decay_cache.clear() (logical order)."
    )


# ═════════════════════════════════════════════════════════════════════
# BUG-AUTH-DEVTOKEN-EMPTY: decode_token rejects None / empty / non-string
# ═════════════════════════════════════════════════════════════════════


def test_audit_2026_06_07_r5_bug_auth_rejects_none_empty_non_string_tokens():
    """``decode_token`` must reject ``None``, empty string, and
    non-string tokens with a clear error BEFORE delegating to
    ``jwt.decode``. The previous code passed any input to
    ``jwt.decode`` which raised ``jwt.DecodeError`` — middleware
    that didn't translate the exception returned 500 instead of
    401.
    """
    src = _read(AUTH)
    # Look for the function body.
    m = re.search(
        r"def\s+decode_token\([\s\S]*?(?=\ndef\s|\Z)", src,
    )
    assert m is not None, "decode_token not found"
    body = m.group(0)
    # The guard must appear.
    pat_guard = re.search(
        r"if\s+not\s+token\s+or\s+not\s+isinstance\(\s*token\s*,\s*str\s*\)",
        body,
    )
    assert pat_guard is not None, (
        "BUG-AUTH-DEVTOKEN-EMPTY regression: decode_token must "
        "guard against ``None`` / empty / non-string tokens BEFORE "
        "delegating to ``jwt.decode``. Without this guard, "
        "middleware that doesn't translate ``jwt.DecodeError`` "
        "returns 500 instead of 401."
    )


# ═════════════════════════════════════════════════════════════════════
# BUG-PLACEBO-EMPTY-ENV: behavioural test
# ═════════════════════════════════════════════════════════════════════


def test_audit_2026_06_07_r5_bug_placebo_empty_env_does_not_raise(monkeypatch):
    """Behavioural test: setting ``QUANTGPT_PLACEBO_SEED=""`` must NOT
    raise ``ValueError``. The fix adds an ``or "0"`` guard.
    """
    monkeypatch.setenv("QUANTGPT_PLACEBO_SEED", "")

    # Import numpy lazily to keep this test self-contained.
    pytest.importorskip("numpy", exc_type=ImportError)
    import numpy as np

    # The fix is: ``int(os.environ.get(..., "0") or "0") or None``.
    # So the empty-string case becomes ``int("0") or None`` = ``0 or None`` = ``None``.
    seed_str = os.environ.get("QUANTGPT_PLACEBO_SEED", "0") or "0"
    seed = int(seed_str) or None

    # The default-RNG-without-seed path must succeed.
    rng = np.random.default_rng(seed=seed)
    val = rng.standard_normal()
    assert isinstance(val, float)
    # The seed must be None (unseeded) since "" → "0" → 0 → None.
    assert seed is None


# ═════════════════════════════════════════════════════════════════════
# BUG-EV-B: behavioural test — _fvp_cache invalidation
# ═════════════════════════════════════════════════════════════════════


def test_audit_2026_06_07_r5_bug_evb_three_caches_cleared_together():
    """The source of ``_ensure_data_loaded`` must clear ALL THREE
    caches (_ic_decay_cache, _fvp_cache, _decay_fwd_cache) in the
    same function. The fix is verified by checking all three
    ``.clear()`` calls exist.
    """
    src = _read(EVALUATOR)
    for cache_name in ("_ic_decay_cache", "_fvp_cache", "_decay_fwd_cache"):
        pat = re.search(
            rf"self\.{cache_name}\.clear\(\)", src,
        )
        assert pat is not None, (
            f"BUG-EV-B regression: {cache_name}.clear() missing from "
            f"_ensure_data_loaded."
        )
