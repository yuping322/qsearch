"""Process-level concurrent tests for try_resource_lock vs resource_lock.

These tests use ``multiprocessing.Process`` to create real OS-level fcntl
lock contention from separate processes.  This exercises the exact same
code path that concurrent pipeline instances hit.
"""

import multiprocessing
import os
import sys
import time
from pathlib import Path

import pytest

from qsearch.pipeline._single_instance import (
    RESOURCE_LOCK_DIR,
    resource_lock,
    try_resource_lock,
)

# ── Process-level worker helpers ───────────────────────────────────────
# These must be module-level so multiprocessing.spawn can pickle them.


def _hold_and_wait(resource_name: str, hold_s: float, ready: multiprocessing.Event) -> None:
    """Acquire *resource_name* lock, signal *ready*, hold for *hold_s* seconds."""
    with resource_lock(resource_name, timeout_s=15.0):
        ready.set()
        time.sleep(hold_s)


def _try_lock(resource_name: str, timeout_s: float, q: multiprocessing.Queue) -> None:
    """Try try_resource_lock and report (acquired_bool | 'error', detail)."""
    try:
        with try_resource_lock(resource_name, timeout_s=timeout_s) as acquired:
            q.put(("acquired", acquired))
    except Exception as exc:
        q.put(("error", str(exc)))



def _try_lock_with_hold(resource_name: str, timeout_s: float, hold_s: float, q: multiprocessing.Queue) -> None:
    """Try try_resource_lock and hold for hold_s if acquired, simulating real pipeline use.

    The acquirer holds the lock for *hold_s* seconds so other concurrent
    workers experience genuine contention — what real pipeline instances
    do when writing shared resources.
    """
    try:
        with try_resource_lock(resource_name, timeout_s=timeout_s) as acquired:
            if acquired:
                time.sleep(hold_s)
            q.put(("acquired", acquired))
    except Exception as exc:
        q.put(("error", str(exc)))


def _hard_lock(resource_name: str, timeout_s: float, q: multiprocessing.Queue) -> None:
    """Try resource_lock and report ('acquired' | 'runtime_error' | 'error', detail)."""
    try:
        with resource_lock(resource_name, timeout_s=timeout_s):
            q.put(("acquired", True))
    except RuntimeError as exc:
        q.put(("runtime_error", str(exc)))
    except Exception as exc:
        q.put(("error", str(exc)))



def _pipeline_style_worker(
    knowledge_name: str, checkpoint_name: str, iterations: int, q: multiprocessing.Queue
) -> None:
    """Simulate pipeline access pattern: interleaved knowledge + checkpoints locks.

    Must be module-level so ``multiprocessing.Process`` (spawn) can pickle it.
    """
    for i in range(iterations):
        with try_resource_lock(knowledge_name, timeout_s=0.5) as acquired:
            q.put(("knowledge", i, acquired))
        with try_resource_lock(checkpoint_name, timeout_s=0.5) as acquired:
            q.put(("checkpoint", i, acquired))


# ── auto-use: mark all tests in this module as Linux/macOS only ────────
pytestmark = pytest.mark.skipif(
    sys.platform == "win32",
    reason="fcntl-based locks are POSIX-only",
)


# ── Tests ──────────────────────────────────────────────────────────────


class TestTryResourceLockSequential:
    """Sequential (no contention) behaviour — baseline."""

    def test_acquires(self):
        """Normal acquisition yields True."""
        with try_resource_lock("seq_test") as acquired:
            assert acquired is True

    def test_acquires_twice(self):
        """Release and re-acquire works."""
        with try_resource_lock("seq_test_2") as acquired:
            assert acquired is True
        with try_resource_lock("seq_test_2") as acquired:
            assert acquired is True

    def test_timeout_false_when_no_contention(self):
        """Even with zero timeout, if no one holds the lock we get True."""
        with try_resource_lock("seq_test_3", timeout_s=0) as acquired:
            assert acquired is True


class TestTryResourceLockContention:
    """Cross-process lock contention — exercises the fcntl contention path."""

    def test_timeout_yields_false(self):
        """Another process holds the lock → try_resource_lock yields False."""
        res_name = f"contention_{os.getpid()}_{int(time.time())}"
        ready = multiprocessing.Event()
        holder = multiprocessing.Process(
            target=_hold_and_wait,
            args=(res_name, 2.0, ready),
        )
        holder.start()
        assert ready.wait(timeout=5), "holder didn't acquire lock in time"

        with try_resource_lock(res_name, timeout_s=0.3) as acquired:
            assert acquired is False, "expected lock timeout to yield False"

        holder.join(timeout=5)
        assert not holder.is_alive(), "holder didn't finish"

    def test_resource_lock_still_raises_on_timeout(self):
        """resource_lock (hard) raises RuntimeError on timeout — no degradation."""
        res_name = f"hard_{os.getpid()}_{int(time.time())}"
        ready = multiprocessing.Event()
        q = multiprocessing.Queue()

        holder = multiprocessing.Process(
            target=_hold_and_wait,
            args=(res_name, 2.0, ready),
        )
        holder.start()
        assert ready.wait(timeout=5), "holder didn't acquire lock in time"

        contender = multiprocessing.Process(
            target=_hard_lock,
            args=(res_name, 0.3, q),
        )
        contender.start()
        tag, detail = q.get(timeout=10)

        contender.join(timeout=5)
        holder.join(timeout=5)

        assert tag == "runtime_error", (
            f"Expected runtime_error but got {tag!r}: {detail}"
        )

    def test_concurrent_contention_all_survive(self):
        """5 workers fight for the same lock → all finish, some skip gracefully."""
        res_name = f"race_{os.getpid()}_{int(time.time())}"
        q = multiprocessing.Queue()
        workers = [
            multiprocessing.Process(
                target=_try_lock_with_hold,
                args=(res_name, 0.0, 1.0, q),
            )
            for _ in range(5)
        ]

        for w in workers:
            w.start()

        results = []
        for _ in workers:
            try:
                tag, detail = q.get(timeout=30)
                results.append((tag, detail))
            except Exception:
                pass

        for w in workers:
            w.join(timeout=5)
            if w.is_alive():
                w.kill()
                w.join(timeout=2)

        # At least one worker must have acquired the lock
        true_count = sum(
            1 for tag, val in results if tag == "acquired" and val is True
        )
        false_count = sum(
            1 for tag, val in results if tag == "acquired" and val is False
        )

        assert len(results) == len(workers), (
            f"Expected {len(workers)} results, got {len(results)}"
        )
        assert true_count >= 1, (
            f"Expected ≥1 lock acquisition, got {true_count}"
        )
        # timeout_s=0.0 guarantees immediate contention for all but one worker
        assert false_count >= 1, (
            f"Expected ≥1 timeout (contention), got {false_count} "
            f"(all {true_count} acquired — rare but possible)"
        )

    @pytest.mark.slow
    def test_concurrent_pipeline_style_access(self):
        """Simulate real pipeline pattern: knowledge + checkpoints locks side by side.

        Workers repeatedly grab different resource locks, interleaving the
        knowledge and checkpoints resources the way the pipeline does.
        """
        res_know = f"k_{os.getpid()}_{int(time.time())}"
        res_ckpt = f"c_{os.getpid()}_{int(time.time())}"
        q = multiprocessing.Queue()

        workers = [
            multiprocessing.Process(
                target=_pipeline_style_worker,
                args=(res_know, res_ckpt, 3, q),
            )
            for _ in range(4)
        ]

        for w in workers:
            w.start()

        collected = 0
        expected = 4 * 3 * 2  # 4 workers × 3 iters × 2 locks each
        while collected < expected:
            try:
                q.get(timeout=30)
                collected += 1
            except Exception:
                break

        for w in workers:
            w.join(timeout=5)
            if w.is_alive():
                w.kill()
                w.join(timeout=2)

        assert collected >= expected * 0.5, (
            f"Collected only {collected}/{expected} results before timeout"
        )


# ── Cleanup leftover lock files ────────────────────────────────────────


def _clean_test_locks() -> None:
    """Remove any leftover lock files from tests above."""
    dir_path = Path(RESOURCE_LOCK_DIR)
    if not dir_path.exists():
        return
    pid = os.getpid()
    ts = int(time.time())
    for f in dir_path.glob("contention_*.lock"):
        f.unlink(missing_ok=True)
    for f in dir_path.glob("hard_*.lock"):
        f.unlink(missing_ok=True)
    for f in dir_path.glob("race_*.lock"):
        f.unlink(missing_ok=True)
    for f in dir_path.glob("k_*.lock"):
        f.unlink(missing_ok=True)
    for f in dir_path.glob("c_*.lock"):
        f.unlink(missing_ok=True)
    for f in dir_path.glob("seq_test*.lock"):
        f.unlink(missing_ok=True)
