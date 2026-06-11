"""Comprehensive concurrent pipeline test suite.

Usage:
    python -m pytest tests/test_concurrent_comprehensive.py -v --tb=short
    python -m pytest tests/test_concurrent_comprehensive.py -v --tb=short -k "staggered"

Scenarios:
    A1: Staggered start (0s/10s/20s) — 3 mock instances
    A2: Late join (30s delay) — 2 mock instances
    B1: ger.db stress 8 workers (4W + 4R)
    B2: ger.db stress 16 workers (8W + 8R)
    C1: N=3 mock x 2 rounds — reproducibility
    D1: Kill one of 3 instances — survivor integrity
"""

import logging
import os
import signal
import subprocess
import sys
import tempfile
import time
from multiprocessing import Event, Process, Queue
from pathlib import Path

import pytest

from tests.conftest_concurrent import (
    _ger_reader_worker,
    _ger_writer_worker,
    check_db_integrity,
    create_test_ger_db,
    create_test_hypothesis_db,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s %(message)s",
)
logger = logging.getLogger("test_concurrent_comp")
info = logger.info
err = logger.error
warn = logger.warning

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PYTHON = os.environ.get(
    "QUANTGPT_PYTHON",
    "/Users/fengzhi/.pyenv/versions/3.12.0/bin/python3",
)

# ── Helpers ────────────────────────────────────────────────────────────


def _launch_pipeline(
    tmpdir: str,
    i: int,
    env: dict,
    extra_args: list[str] | None = None,
) -> tuple[subprocess.Popen, str]:
    """Launch one pipeline subprocess, return (Popen, log_path)."""
    log_path = os.path.join(tmpdir, f"pipeline_{i}.log")
    log_fh = open(log_path, "w")
    cmd = [PYTHON, "-u", "-m", "qsearch.pipeline.runner", "--mode", "mock"]
    if extra_args:
        cmd.extend(extra_args)
    p = subprocess.Popen(
        cmd,
        cwd=tmpdir,
        env=env,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
    )
    return p, log_path, log_fh


def _wait_pipeline(p: subprocess.Popen, log_fh, log_path: str, i: int, timeout: float) -> tuple[int, float]:
    """Wait for pipeline to finish, return (returncode, elapsed)."""
    started = time.time()
    try:
        p.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        warn("  [%d] PID %d TIMEOUT after %.0fs — killing", i, p.pid, timeout)
        p.kill()
        p.wait(timeout=5)
        return -9, time.time() - started
    finally:
        log_fh.close()
    return p.returncode, time.time() - started


def _print_log_tail(log_path: str, n_lines: int = 20) -> None:
    """Print last *n_lines* of a pipeline log."""
    try:
        with open(log_path) as f:
            lines = f.readlines()
        err("       Last %d lines of %s:", n_lines, log_path)
        for line in lines[-n_lines:]:
            err("       %s", line.rstrip())
    except Exception:
        pass


def _setup_shared_resources(tmpdir: str) -> dict:
    """Create shared resources in tmpdir. Returns paths dict."""
    ger_db = os.path.join(tmpdir, "ger.db")
    hyp_db = os.path.join(tmpdir, "hypothesis_zoo.db")
    ckpt_dir = os.path.join(tmpdir, "checkpoints")
    kb_dir = os.path.join(tmpdir, "docs", "knowledge")

    create_test_ger_db(ger_db)
    create_test_hypothesis_db(hyp_db)
    os.makedirs(ckpt_dir, exist_ok=True)
    for sub in ("rules", "findings", "failures", "seeds"):
        os.makedirs(os.path.join(kb_dir, sub), exist_ok=True)
    seed_path = os.path.join(kb_dir, "seeds", "stub.md")
    if not os.path.exists(seed_path):
        with open(seed_path, "w") as f:
            f.write("---\nexpression: rank(close/open-1)\ndate: 2025-01-01\nsource: stub\n---\n")

    return {
        "ger_db": ger_db,
        "hyp_db": hyp_db,
        "ckpt_dir": ckpt_dir,
        "kb_dir": kb_dir,
        "tmpdir": tmpdir,
    }


def _verify_shared_resources(resources: dict) -> bool:
    """Verify all shared resources are intact. Returns True if all OK."""
    all_ok = True
    if not check_db_integrity(resources["ger_db"]):
        err("  ✗ ger.db integrity FAILED")
        all_ok = False
    else:
        info("  ✓ ger.db integrity")
    if not check_db_integrity(resources["hyp_db"]):
        err("  ✗ hypothesis_zoo.db integrity FAILED")
        all_ok = False
    else:
        info("  ✓ hypothesis_zoo.db integrity")
    if not os.path.isdir(resources["ckpt_dir"]):
        err("  ✗ checkpoints/ missing")
        all_ok = False
    else:
        info("  ✓ checkpoints/ accessible")
    for sub in ("rules", "findings", "failures", "seeds"):
        if not os.path.isdir(os.path.join(resources["kb_dir"], sub)):
            err("  ✗ docs/knowledge/%s missing", sub)
            all_ok = False
    if all_ok:
        info("  ✓ docs/knowledge/ accessible")
    return all_ok


# ═══════════════════════════════════════════════════════════════════════
# A1: Staggered start
# ═══════════════════════════════════════════════════════════════════════


@pytest.mark.timeout(300)
def test_staggered_start():
    """A1: 3 instances starting at 0s/10s/20s delays.

    Verifies late-joining instances don't disrupt running ones.
    """
    info("=" * 60)
    info("A1: Staggered start — 3 instances at 0s/10s/20s")
    info("=" * 60)

    with tempfile.TemporaryDirectory(prefix="concurrent_A1_") as tmpdir:
        resources = _setup_shared_resources(tmpdir)
        env = os.environ.copy()
        env["QUANTGPT_KB_DIR"] = resources["kb_dir"]
        env["QUANTGPT_MEM_LIMIT_GB"] = "6"

        procs_info = []
        started = time.time()

        for i in range(3):
            if i > 0:
                delay = 10
                info("  Waiting %ds before launching instance %d...", delay, i)
                time.sleep(delay)
            p, log_path, log_fh = _launch_pipeline(tmpdir, i, env)
            procs_info.append((p, log_fh, log_path, i))
            info("  [%d] PID %d started at t=%.0fs (log: %s)", i, p.pid, time.time() - started, log_path)

        all_ok = True
        for p, log_fh, log_path, i in procs_info:
            rc, elapsed = _wait_pipeline(p, log_fh, log_path, i, timeout=180)
            if rc != 0:
                err("  [%d] PID %d FAILED (exit=%d, %.1fs)", i, p.pid, rc, elapsed)
                _print_log_tail(log_path)
                all_ok = False
            else:
                info("  [%d] PID %d OK (exit=0, %.1fs)", i, p.pid, elapsed)

        info("")
        integrity_ok = _verify_shared_resources(resources)

        assert all_ok, "Not all pipeline instances succeeded"
        assert integrity_ok, "Shared resource integrity check failed"
        info("✓ A1 PASSED (%.0fs total)", time.time() - started)


# ═══════════════════════════════════════════════════════════════════════
# A2: Late join
# ═══════════════════════════════════════════════════════════════════════


@pytest.mark.timeout(300)
def test_late_join():
    """A2: P0 runs, P1 joins 30s later.

    Verifies that joining an in-progress pipeline works.
    """
    info("=" * 60)
    info("A2: Late join — P0 runs, P1 joins after 30s")
    info("=" * 60)

    with tempfile.TemporaryDirectory(prefix="concurrent_A2_") as tmpdir:
        resources = _setup_shared_resources(tmpdir)
        env = os.environ.copy()
        env["QUANTGPT_KB_DIR"] = resources["kb_dir"]
        env["QUANTGPT_MEM_LIMIT_GB"] = "6"

        started = time.time()

        # Launch P0
        p0, log0, fh0 = _launch_pipeline(tmpdir, 0, env)
        info("  [0] PID %d started at t=0s", p0.pid)

        # Wait 30s then launch P1
        info("  Waiting 30s before launching P1...")
        time.sleep(30)
        p1, log1, fh1 = _launch_pipeline(tmpdir, 1, env)
        info("  [1] PID %d started at t=%.0fs", p1.pid, time.time() - started)

        # Wait for both
        all_ok = True
        for p, fh, log_path, i in [
            (p0, fh0, log0, 0),
            (p1, fh1, log1, 1),
        ]:
            rc, elapsed = _wait_pipeline(p, fh, log_path, i, timeout=180)
            if rc != 0:
                err("  [%d] PID %d FAILED (exit=%d, %.1fs)", i, p.pid, rc, elapsed)
                _print_log_tail(log_path)
                all_ok = False
            else:
                info("  [%d] PID %d OK (exit=0, %.1fs)", i, p.pid, elapsed)

        info("")
        integrity_ok = _verify_shared_resources(resources)

        assert all_ok, "Not all pipeline instances succeeded"
        assert integrity_ok, "Shared resource integrity check failed"
        info("✓ A2 PASSED (%.0fs total)", time.time() - started)


# ═══════════════════════════════════════════════════════════════════════
# B1: ger.db stress — 8 workers (4W + 4R)
# ═══════════════════════════════════════════════════════════════════════


def _run_ger_stress(db_path: str, n_writers: int, n_readers: int, ops_per_worker: int, timeout: float) -> list[str]:
    """Run ger.db stress test with *n_writers* + *n_readers* workers.

    Returns list of error messages (empty = all passed).
    """
    create_test_ger_db(db_path)  # fresh DB

    ready_events = [Event() for _ in range(n_writers + n_readers)]
    done_events = [Event() for _ in range(n_writers + n_readers)]
    error_q = Queue()

    workers = []

    for i in range(n_writers):
        w = Process(
            target=_ger_writer_worker,
            args=(db_path, i, ops_per_worker, ready_events[i], done_events[i], error_q),
        )
        workers.append(w)

    for i in range(n_readers):
        w = Process(
            target=_ger_reader_worker,
            args=(db_path, i, ops_per_worker, ready_events[n_writers + i], done_events[n_writers + i], error_q),
        )
        workers.append(w)

    for w in workers:
        w.start()

    # Wait for all to be ready
    for ev in ready_events:
        ev.wait(timeout=10)

    # Wait for all to finish
    for w, ev in zip(workers, done_events):
        finished = ev.wait(timeout=timeout)
        if not finished:
            w.kill()
            w.join(timeout=2)
            error_q.put(("timeout", -1, f"worker did not finish in {timeout}s"))

    errors = []
    while not error_q.empty():
        errors.append(str(error_q.get_nowait()))

    for w in workers:
        w.join(timeout=2)

    # Check integrity after stress
    if not check_db_integrity(db_path):
        errors.append("DB integrity check failed after stress test")

    return errors


@pytest.mark.timeout(60)
def test_ger_stress_8():
    """B1: ger.db stress — 4 writers + 4 readers, 50 ops each."""
    info("=" * 60)
    info("B1: ger.db stress — 8 workers (4W + 4R × 50 ops)")
    info("=" * 60)

    with tempfile.TemporaryDirectory(prefix="stress_B1_") as tmpdir:
        db_path = os.path.join(tmpdir, "ger.db")
        errors = _run_ger_stress(db_path, n_writers=4, n_readers=4, ops_per_worker=50, timeout=30)

        if errors:
            for e in errors:
                err("  Error: %s", e)
            pytest.fail(f"{len(errors)} errors during ger.db stress test")
        else:
            info("✓ B1 PASSED — 8 workers completed with no errors")


@pytest.mark.timeout(90)
def test_ger_stress_16():
    """B2: ger.db stress — 8 writers + 8 readers, 50 ops each."""
    info("=" * 60)
    info("B2: ger.db high-stress — 16 workers (8W + 8R × 50 ops)")
    info("=" * 60)

    with tempfile.TemporaryDirectory(prefix="stress_B2_") as tmpdir:
        db_path = os.path.join(tmpdir, "ger.db")
        errors = _run_ger_stress(db_path, n_writers=8, n_readers=8, ops_per_worker=50, timeout=60)

        if errors:
            for e in errors:
                err("  Error: %s", e)
            pytest.fail(f"{len(errors)} errors during ger.db high-stress test")
        else:
            info("✓ B2 PASSED — 16 workers completed with no errors")


# ═══════════════════════════════════════════════════════════════════════
# C1: N=3 mock × 2 rounds (reproducibility)
# ═══════════════════════════════════════════════════════════════════════


def _run_mock_scenario(n: int, tmpdir: str, env: dict) -> bool:
    """Run N mock pipeline instances concurrently. Returns True if all OK."""
    procs = []
    for i in range(n):
        p, log_path, log_fh = _launch_pipeline(tmpdir, i, env)
        procs.append((p, log_fh, log_path, i))

    all_ok = True
    for p, log_fh, log_path, i in procs:
        rc, elapsed = _wait_pipeline(p, log_fh, log_path, i, timeout=180)
        if rc != 0:
            err("  [Round] [%d] PID %d FAILED (exit=%d, %.1fs)", i, p.pid, rc, elapsed)
            _print_log_tail(log_path)
            all_ok = False
        else:
            info("  [Round] [%d] PID %d OK (exit=0, %.1fs)", i, p.pid, elapsed)
    return all_ok


@pytest.mark.timeout(600)
def test_reproducibility():
    """C1: N=3 mock, repeated 2 rounds."""
    info("=" * 60)
    info("C1: Reproducibility — N=3 mock × 2 rounds")
    info("=" * 60)

    for round_idx in range(2):
        info("")
        info("── Round %d/2 ──", round_idx + 1)
        with tempfile.TemporaryDirectory(prefix=f"concurrent_C1_round{round_idx}_") as tmpdir:
            resources = _setup_shared_resources(tmpdir)
            env = os.environ.copy()
            env["QUANTGPT_KB_DIR"] = resources["kb_dir"]
            env["QUANTGPT_MEM_LIMIT_GB"] = "6"

            ok = _run_mock_scenario(3, tmpdir, env)
            integrity_ok = _verify_shared_resources(resources)

            if not ok:
                pytest.fail(f"Round {round_idx + 1}: pipeline failure")
            if not integrity_ok:
                pytest.fail(f"Round {round_idx + 1}: integrity failure")

            info("  Round %d PASSED", round_idx + 1)

    info("✓ C1 PASSED — both rounds completed successfully")


# ═══════════════════════════════════════════════════════════════════════
# D1: Kill one of 3 instances
# ═══════════════════════════════════════════════════════════════════════


@pytest.mark.timeout(300)
def test_kill_one_instance():
    """D1: 3 instances start, kill 1 after 30s, verify survivors.

    The killed instance should have no bearing on the surviving instances.
    """
    info("=" * 60)
    info("D1: Kill one — 3 instances, kill PID 1 after 30s")
    info("=" * 60)

    with tempfile.TemporaryDirectory(prefix="concurrent_D1_") as tmpdir:
        resources = _setup_shared_resources(tmpdir)
        env = os.environ.copy()
        env["QUANTGPT_KB_DIR"] = resources["kb_dir"]
        env["QUANTGPT_MEM_LIMIT_GB"] = "6"

        procs_info = []
        for i in range(3):
            p, log_path, log_fh = _launch_pipeline(tmpdir, i, env)
            procs_info.append((p, log_fh, log_path, i))
            info("  [%d] PID %d started", i, p.pid)

        # Wait 30s, then kill instance 1
        info("  Waiting 30s before killing instance 1...")
        time.sleep(30)

        p_kill = procs_info[1][0]
        kill_pid = p_kill.pid
        info("  KILLING instance 1 (PID %d)...", kill_pid)
        os.kill(kill_pid, signal.SIGKILL)
        p_kill.wait(timeout=5)
        info("  Instance 1 killed (exit=%d)", p_kill.returncode)

        # Wait for survivors (0 and 2)
        all_ok = True
        for idx in [0, 2]:
            p, log_fh, log_path, i = procs_info[idx]
            rc, elapsed = _wait_pipeline(p, log_fh, log_path, i, timeout=180)
            if rc != 0:
                err("  [%d] PID %d FAILED (exit=%d, %.1fs)", i, p.pid, rc, elapsed)
                _print_log_tail(log_path)
                all_ok = False
            else:
                info("  [%d] PID %d OK (exit=0, %.1fs)", i, p.pid, elapsed)

        # Verify resources are still intact despite the violent kill
        info("")
        info("  Checking resources after kill...")
        integrity_ok = _verify_shared_resources(resources)

        # The killed process should have failed non-zero
        # Survivors must have succeeded (0)
        assert all_ok, "Survivors should have completed successfully"
        assert integrity_ok, "Shared resource integrity check failed after kill"
        info("✓ D1 PASSED")


# ═══════════════════════════════════════════════════════════════════════
# Suite: run all
# ═══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # Allow running standalone (outside pytest)
    import pytest as _pytest
    sys.exit(_pytest.main([__file__, "-v", "--tb=short"]))
