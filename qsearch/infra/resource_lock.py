"""Cross-process single-instance lock and per-resource locking.

Multi-instance concurrency model:

``python -m qsearch.pipeline.runner`` now defaults to allowing multiple
concurrent instances. Each instance uses its own ``alpha_zoo_<ts>.db`` so
the per-database Zoo lock never conflicts across runs.  The following
shared resources are protected by per-resource ``fcntl`` locks:

* ``checkpoints/``  → ``resource_lock("checkpoints")``
* ``docs/knowledge/`` → ``resource_lock("knowledge")``

Shared SQLite databases (``ger.db``, ``hypothesis_zoo.db``, ``governor.db``)
rely on WAL + ``busy_timeout=5000`` + retry logic, which is sufficient
for multi-process concurrency without additional fcntl locks.

This module also provides ``try_resource_lock()`` which gracefully handles
timeout by logging a warning and yielding False instead of raising.

"""

from __future__ import annotations

import errno
import fcntl
import logging
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

logger = logging.getLogger(__name__)

LOCK_FILENAME = ".quantgpt_pipeline.lock"

# Fail fast: the user almost certainly did not mean to start two runs.
# The Zoo lock waits ~60s; this one is deliberately shorter.
LOCK_ACQUIRE_TIMEOUT_S = 3.0
LOCK_RETRY_INTERVAL_S = 0.25
RESOURCE_LOCK_TIMEOUT_S = 15.0


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError as e:
        if e.errno == errno.ESRCH:
            return False
        return True  # EPERM / others: process exists, just not ours
    return True


def _read_pid(lock_path: Path) -> Optional[int]:
    try:
        with open(lock_path) as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


def _clean_stale_lock(lock_path: Path) -> Optional[int]:
    """Remove the lock file if the recorded pid is no longer alive.

    Returns the stale pid (for logging) or None if nothing was cleaned.
    """
    pid = _read_pid(lock_path)
    if pid is None:
        # Empty/garbage lock file — best-effort clean.
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass
        return None
    if not _pid_alive(pid):
        try:
            lock_path.unlink()
            logger.warning(
                "[SingleInstance] Stale lock (pid %d not alive) removed: %s",
                pid, lock_path,
            )
            return pid
        except FileNotFoundError:
            return pid
    return None


@contextmanager
def single_instance_lock(
    lock_dir: Optional[Path] = None,
    *,
    scope_id: str | None = None,
    timeout_s: float = LOCK_ACQUIRE_TIMEOUT_S,
) -> Iterator[None]:
    """Acquire a process-wide lock scoped by *scope_id* so only one runner per scope runs at a time.

    When *scope_id* is given (e.g. the db_path), the lock file becomes
    .quantgpt_pipeline_<scope_id>.lock, allowing concurrent runs with
    different scope_ids.

    Args:
        lock_dir: directory holding the lock file (default: cwd).
        scope_id: optional scope label; if provided, the lock filename
                  is scoped to it so different scopes can run in parallel.
        timeout_s: how long to wait for the lock before raising.
                   Set to 0 to fail immediately on contention.

    Raises:
        RuntimeError: if the lock is held by another live process after
                      the timeout expires.
    """
    if sys.platform == "win32":
        # fcntl is POSIX-only; the project itself doesn't claim Windows
        # support (the Zoo lock also relies on fcntl). Skip rather than
        # silently fail.
        logger.warning(
            "[SingleInstance] Windows detected, skipping cross-process lock. "
            "Two concurrent runs may corrupt shared state."
        )
        yield
        return

    lock_filename = f".quantgpt_pipeline_{scope_id.replace(chr(47), chr(95)).replace(chr(92), chr(95))}.lock" if scope_id else LOCK_FILENAME
    lock_dir = Path(lock_dir) if lock_dir else Path.cwd()
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_path = lock_dir / lock_filename

    _clean_stale_lock(lock_path)

    fd: Optional[int] = None
    waited = 0.0
    while True:
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.ftruncate(fd, 0)
            os.write(fd, f"{os.getpid()}\n".encode())
            os.fsync(fd)
            break
        except OSError as e:
            if e.errno not in (errno.EWOULDBLOCK, errno.EAGAIN):
                if fd is not None:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                raise
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
                fd = None
            holder_pid = _read_pid(lock_path)
            if holder_pid and not _pid_alive(holder_pid):
                _clean_stale_lock(lock_path)
                continue
            if waited >= timeout_s:
                raise RuntimeError(
                    f"Another pipeline runner is already running "
                    f"(pid={holder_pid}, lock={lock_path}). "
                    f"Wait for it to finish, kill the holder or increase timeout_s."
                ) from None
            time.sleep(LOCK_RETRY_INTERVAL_S)
            waited += LOCK_RETRY_INTERVAL_S

    assert fd is not None
    try:
        logger.info(
            "[SingleInstance] Acquired pipeline lock (pid=%d) at %s",
            os.getpid(), lock_path,
        )
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            os.close(fd)
        except OSError:
            pass
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass
        logger.info("[SingleInstance] Released pipeline lock.")



RESOURCE_LOCK_DIR = Path.cwd() / ".resource_locks"


def _acquire_fcntl_lock(lock_path: Path, pid: int, timeout_s: float) -> int:
    """Try to acquire an exclusive fcntl lock on *lock_path* with retry.

    Returns the open file descriptor, or raises RuntimeError on timeout.
    """
    fd = None
    waited = 0.0
    while True:
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.ftruncate(fd, 0)
            os.write(fd, f"{pid}\n".encode())
            os.fsync(fd)
            return fd
        except OSError as e:
            if e.errno not in (errno.EWOULDBLOCK, errno.EAGAIN):
                if fd is not None:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                raise
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
                fd = None
            if waited >= timeout_s:
                holder_pid = _read_pid(lock_path)
                raise RuntimeError(
                    f"Resource lock {lock_path.name} held by pid={holder_pid}, "
                    f"timed out after {timeout_s}s. "
                    f"Set timeout_s higher or kill the holder."
                ) from None
            time.sleep(LOCK_RETRY_INTERVAL_S)
            waited += LOCK_RETRY_INTERVAL_S


@contextmanager
def resource_lock(
    resource_name: str,
    timeout_s: float = LOCK_ACQUIRE_TIMEOUT_S,
) -> Iterator[None]:
    """Acquire a per-resource fcntl lock.

    Two processes writing to the same resource will block (up to *timeout_s*)
    rather than corrupt each other's data. Different resources can proceed
    in parallel.

    Args:
        resource_name: short label like ``"checkpoints"``, ``"knowledge"``.
        timeout_s: max seconds to wait before raising.

    Raises:
        RuntimeError: if the lock is already held and the timeout expires.
    """
    lock_dir = RESOURCE_LOCK_DIR
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_path = lock_dir / f"{resource_name}.lock"

    fd = _acquire_fcntl_lock(lock_path, os.getpid(), timeout_s)
    try:
        logger.debug(
            "[ResourceLock] Acquired %s (pid=%d)",
            lock_path, os.getpid(),
        )
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            os.close(fd)
        except OSError:
            pass
        logger.debug("[ResourceLock] Released %s", lock_path)



@contextmanager
def try_resource_lock(
    resource_name: str,
    timeout_s: float = RESOURCE_LOCK_TIMEOUT_S,
    *,
    skip_on_timeout: bool = True,
) -> Iterator[bool]:
    """Like :func:`resource_lock` but more forgiving.

    Yields ``True`` if the lock was acquired, ``False`` if acquisition
    timed out (and *skip_on_timeout* is True).  This lets the caller
    decide whether to proceed or skip the protected work.

    When *skip_on_timeout* is False and the lock times out, raises
    ``RuntimeError`` (same as :func:`resource_lock`).

    Args:
        resource_name: short label forwarded to :func:`resource_lock`.
        timeout_s: how long to wait before giving up.
        skip_on_timeout: when True, log a warning and yield False instead
            of raising on timeout.  The caller should check the yielded
            value before accessing the resource.
    """
    try:
        with resource_lock(resource_name, timeout_s=timeout_s):
            yield True
    except RuntimeError as e:
        if not skip_on_timeout:
            raise
        logger.warning(
            "[ResourceLock] %s lock timed out after %.1fs — skipping "
            "protected operation.  Contention from another pipeline instance.  "
            "Increase timeout_s if this is expected.",
            resource_name, timeout_s,
        )
        yield False
    except Exception:
        if not skip_on_timeout:
            raise
        logger.warning(
            "[ResourceLock] %s lock failed unexpectedly — skipping.  "
            "Exception details follow.",
            resource_name, exc_info=True,
        )
        yield False
