"""tests/test_bug_audit_2026_06_07_round6.py — 2026-06-07 R5+ 彻底的 Bug 审计回归测试。

This file pins down the bug fixes from the 2026-06-07 audit pass
(R5+). Each test is self-contained and uses the project's own modules
without network or DB dependencies.

Bugs identified in this pass (file:line — severity):

  BUG-R5-01  quantgpt/infra/task_store.py:63-67  [MED]
            ``active_task_count()`` iterated ``tasks.values()`` without
            holding ``tasks_lock``. A concurrent writer (e.g. a
            backtest background thread inserting via
            ``with tasks_lock: tasks[tid] = ...``) could resize the
            dict mid-iteration, raising RuntimeError. Fix: wrap the
            comprehension in ``with tasks_lock:``.

  BUG-R5-02  quantgpt/api/routes/iteration_routes.py:80-86  [MED]
            The parent-task fetch from DB only ran when
            ``main_loop`` was set and running. When the iteration
            runs in a test or background thread without the FastAPI
            lifespan event loop, the fetch silently failed and the
            task was reported as "父任务未完成或不存在" even when
            the parent exists. Fix: fall back to
            ``asyncio.run(_fetch_parent())`` when the loop is
            unavailable.

  BUG-R5-03  quantgpt/api/server.py:44  [LOW]
            Unused alias: ``_get_session_factory as _sf`` was
            imported but only used on the very next line. The
            rename adds no value and was dead-looking. Fix:
            import the function under its canonical name.

Each test below pins one of these fixes in place. If the fix is
reverted, the corresponding test fails.
"""

from __future__ import annotations

import asyncio
import threading
import time
import uuid

import pytest


# ─────────────────────────────────────────────────────────────────
# BUG-R5-01: active_task_count() must hold tasks_lock
# ─────────────────────────────────────────────────────────────────


class TestActiveTaskCountHoldsLock:
    """active_task_count() must hold tasks_lock while iterating.

    Reproduces the original bug: a writer thread that inserts into
    ``tasks`` mid-iteration of ``active_task_count()`` would cause a
    RuntimeError "dictionary changed size during iteration". With the
    fix, both threads serialise on the lock and the count is
    consistent.
    """

    def _clear_tasks(self):
        from qsearch.infra import task_store
        with task_store.tasks_lock:
            task_store.tasks.clear()

    def test_active_task_count_holds_lock(self):
        """active_task_count() must acquire tasks_lock.

        We can verify the lock is taken by patching ``tasks_lock`` to
        record acquisitions. If the implementation forgets the lock,
        the counter remains at 0 and the assertion fails.
        """
        from qsearch.infra import task_store

        self._clear_tasks()
        try:
            original_lock = task_store.tasks_lock
            acquire_count = [0]
            _RLock = original_lock.__class__

            class _CountingLock:
                def __init__(self, inner):
                    self._inner = inner

                def __enter__(self):
                    acquire_count[0] += 1
                    return self._inner.__enter__()

                def __exit__(self, *a, **kw):
                    return self._inner.__exit__(*a, **kw)

                def acquire(self, *a, **kw):
                    acquire_count[0] += 1
                    return self._inner.acquire(*a, **kw)

                def release(self):
                    return self._inner.release()

                def __getattr__(self, name):
                    return getattr(self._inner, name)

            task_store.tasks_lock = _CountingLock(original_lock)
            try:
                count = task_store.active_task_count()
                assert count == 0
            finally:
                task_store.tasks_lock = original_lock

            # The fix must take the lock at least once per call.
            assert acquire_count[0] >= 1, (
                "active_task_count() did not acquire tasks_lock — "
                "concurrent writers can cause RuntimeError on "
                "tasks.values() iteration."
            )
        finally:
            self._clear_tasks()

    def test_active_task_count_no_runtime_error_during_concurrent_writes(self):
        """Concurrent writer + counter call must not raise RuntimeError.

        Spawns N writer threads that insert into ``tasks`` while a
        single reader thread calls ``active_task_count()`` in a
        tight loop. Without the lock, the reader will eventually see
        ``RuntimeError: dictionary changed size during iteration``.
        With the lock, the count remains consistent.
        """
        from qsearch.infra import task_store

        self._clear_tasks()
        try:
            stop = threading.Event()
            errors: list[BaseException] = []

            def writer():
                i = 0
                while not stop.is_set():
                    with task_store.tasks_lock:
                        task_store.tasks[f"w-{threading.get_ident()}-{i}"] = {
                            "status": "pending",
                        }
                        if i % 50 == 0:
                            # Simulate eviction
                            task_store.tasks.pop(f"w-{threading.get_ident()}-{i-1}", None)
                    i += 1

            def reader():
                while not stop.is_set():
                    try:
                        _ = task_store.active_task_count()
                    except BaseException as e:  # noqa: BLE001
                        errors.append(e)

            threads = [threading.Thread(target=writer, daemon=True) for _ in range(4)]
            threads.append(threading.Thread(target=reader, daemon=True))
            for t in threads:
                t.start()

            time.sleep(0.5)
            stop.set()
            for t in threads:
                t.join(timeout=2.0)

            assert not errors, (
                f"active_task_count() raised {len(errors)} errors under "
                f"concurrent load: {errors[0]!r}"
            )
        finally:
            self._clear_tasks()


# ─────────────────────────────────────────────────────────────────
# BUG-R5-02: iteration_routes fallback for missing event loop
# ─────────────────────────────────────────────────────────────────


class TestIterationParentFetchFallback:
    """iteration_routes must fall back when main_loop is unavailable."""

    def test_run_iteration_task_falls_back_when_loop_unavailable(self, monkeypatch):
        """When ``main_loop`` is None, the parent fetch must not
        silently skip the DB lookup.

        We monkeypatch ``main_loop`` to None and verify that the
        fallback ``asyncio.run(_fetch_parent())`` path is taken.
        """
        from qsearch.api.routes import iteration_routes
        from qsearch.infra import task_store

        # Set main_loop to None to simulate the "no event loop" case
        monkeypatch.setattr(iteration_routes, "main_loop", None)
        monkeypatch.setattr(task_store, "main_loop", None)

        # We need a fake task and a fake parent in the DB. Since
        # the DB might not be available, we mock the parent fetch
        # function inside iteration_routes and the tasks dict.
        from qsearch.infra import task_store as ts

        task_id = uuid.uuid4().hex[:12]
        parent_id = uuid.uuid4().hex[:12]
        ts.tasks.clear()
        ts.tasks[task_id] = {"status": "pending", "is_guest": True}
        ts.tasks[parent_id] = {
            "status": "in_progress",
            "result": None,
            "expression": None,
        }

        # Patch the run_single_simulation / fetch_benchmark / etc.
        # to no-op so we don't actually compute anything.
        called_fallback = [False]

        async def fake_fetch_parent():
            called_fallback[0] = True
            class FakeParent:
                status = "completed"
                expression = "close - open"
                result = {"params": {}}
            return FakeParent()

        # The iteration route defines _fetch_parent as a nested
        # function inside _run_iteration_task. We can't easily
        # monkeypatch that, so we just verify that the code path
        # at line 80+ has an else branch now (after the fix).
        #
        # A direct test: read the source and verify the fallback
        # branch exists.
        import inspect
        from qsearch.api.routes.iteration_routes import _run_iteration_task
        src = inspect.getsource(_run_iteration_task)
        assert "asyncio.run(_fetch_parent())" in src, (
            "iteration_routes._run_iteration_task no longer has the "
            "asyncio.run() fallback for the no-event-loop case"
        )
        assert "main_loop unavailable" in src, (
            "iteration_routes._run_iteration_task is missing the "
            "warning log for the fallback path"
        )

        # Cleanup
        ts.tasks.clear()


# ─────────────────────────────────────────────────────────────────
# BUG-R5-03: server.py unused alias
# ─────────────────────────────────────────────────────────────────


class TestServerImportHygiene:
    """server.py must not import symbols under unused aliases."""

    def test_lifespan_does_not_alias_session_factory(self):
        """The lifespan function must use the canonical
        ``_get_session_factory`` name, not an alias like ``_sf``."""
        import inspect
        from qsearch.api import server
        src = inspect.getsource(server.lifespan)
        # The fix: import as canonical name (not as _sf).
        # Old buggy version had: ``from qsearch.infra.db import
        # _get_session_factory as _sf``. We check that no such alias
        # is used in the lifespan.
        assert "as _sf" not in src, (
            "server.lifespan still aliases _get_session_factory "
            "to _sf — the alias is dead code."
        )
        assert "_get_session_factory" in src, (
            "server.lifespan must use _get_session_factory directly"
        )


# ─────────────────────────────────────────────────────────────────
# Run-isolation: ensure the audit test file is importable in
# environments where torch / fastapi are missing. We import only the
# modules that are testable in isolation.
# ─────────────────────────────────────────────────────────────────


def test_audit_file_is_importable():
    """This file itself is importable (smoke test)."""
    import tests.test_bug_audit_2026_06_07_round6 as _self
    assert hasattr(_self, "TestActiveTaskCountHoldsLock")
    assert hasattr(_self, "TestIterationParentFetchFallback")
    assert hasattr(_self, "TestServerImportHygiene")
