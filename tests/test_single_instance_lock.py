"""Tests for the cross-process single-instance lock used by the runner."""

import os
import sys
import time
from pathlib import Path

import pytest

from qsearch.pipeline._single_instance import (
    LOCK_FILENAME,
    single_instance_lock,
)


pytestmark = pytest.mark.skipif(
    sys.platform == "win32",
    reason="fcntl-based locks are POSIX-only",
)


@pytest.fixture
def lock_dir(tmp_path: Path) -> Path:
    """Per-test scratch dir for the lock file."""
    return tmp_path


def test_lock_acquires_and_releases(lock_dir: Path):
    """Acquiring and exiting the context releases the lock cleanly."""
    lock_path = lock_dir / LOCK_FILENAME

    with single_instance_lock(lock_dir=lock_dir, timeout_s=0.5):
        # Lock file is created and contains the holder pid.
        assert lock_path.exists()
        pid_text = lock_path.read_text().strip()
        assert pid_text == str(os.getpid())

    # Released: lock file is removed.
    assert not lock_path.exists()


def test_second_acquire_raises_with_live_holder(lock_dir: Path):
    """A second process / fd attempting to lock while held raises."""
    import fcntl

    lock_path = lock_dir / LOCK_FILENAME
    holder_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(holder_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.ftruncate(holder_fd, 0)
        os.write(holder_fd, f"{os.getpid()}\n".encode())
        os.fsync(holder_fd)

        with pytest.raises(RuntimeError, match="Another pipeline runner"):
            with single_instance_lock(lock_dir=lock_dir, timeout_s=0.5):
                pass
    finally:
        fcntl.flock(holder_fd, fcntl.LOCK_UN)
        os.close(holder_fd)
        if lock_path.exists():
            lock_path.unlink()


def test_stale_lock_is_cleaned(lock_dir: Path):
    """A lock file pointing at a dead pid is removed before we try to lock."""
    import fcntl

    lock_path = lock_dir / LOCK_FILENAME
    # Pick a pid that's almost certainly not alive. PID 1 is init on
    # most systems and EPERM won't fire for this test process; use a
    # very high number that doesn't exist.
    dead_pid = 2_000_000_000
    assert not _pid_alive_check(dead_pid), "test assumption: pid must be dead"

    lock_path.write_text(f"{dead_pid}\n")
    # Simulate a real held lock so the stale-clean path actually has
    # to release something. Open a non-blocking lock and then write
    # the dead pid; then release the fd but leave the file — the
    # cleaner must remove the file by reading the pid.
    fd = os.open(lock_path, os.O_RDWR)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    fcntl.flock(fd, fcntl.LOCK_UN)
    os.close(fd)

    with single_instance_lock(lock_dir=lock_dir, timeout_s=0.5):
        # The dead pid file is gone, replaced by ours.
        assert lock_path.exists()
        assert lock_path.read_text().strip() == str(os.getpid())


def test_lock_serializes_two_sequential_acquires(lock_dir: Path):
    """Two sequential acquires (first released) work normally."""
    with single_instance_lock(lock_dir=lock_dir, timeout_s=0.5):
        pass
    with single_instance_lock(lock_dir=lock_dir, timeout_s=0.5):
        pass
    # Both should have run to completion without raising.



def test_lock_released_on_exception(lock_dir: Path):
    """Lock is released even if the protected block raises."""
    lock_path = lock_dir / LOCK_FILENAME

    with pytest.raises(ValueError, match="boom"):
        with single_instance_lock(lock_dir=lock_dir, timeout_s=0.5):
            assert lock_path.exists()
            raise ValueError("boom")

    # Lock file is cleaned up after the exception.
    assert not lock_path.exists()


def test_garbage_lock_file_is_cleaned(lock_dir: Path):
    """A lock file with no readable pid is treated as stale and removed."""
    lock_path = lock_dir / LOCK_FILENAME
    lock_path.write_text("")  # empty → not a valid pid

    with single_instance_lock(lock_dir=lock_dir, timeout_s=0.5):
        assert lock_path.exists()
        assert lock_path.read_text().strip() == str(os.getpid())


# ── helpers ────────────────────────────────────────────────────────────


def _pid_alive_check(pid: int) -> bool:
    """Re-implementation of the private helper for test assertion use."""
    import errno

    try:
        os.kill(pid, 0)
    except OSError as e:
        return e.errno != errno.ESRCH
    return True
