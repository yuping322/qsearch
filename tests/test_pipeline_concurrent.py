"""Concurrent pipeline integration test — launches N real pipeline subprocesses.

Each instance gets its own auto-generated alpha_zoo_<ts>.db. All share
ger.db, hypothesis_zoo.db, checkpoints/, docs/knowledge/ (via QUANTGPT_KB_DIR
env var). Shared resources are protected by per-resource fcntl locks + WAL +
busy_timeout.

Usage:
    python tests/test_pipeline_concurrent.py              # default: N=2
    python tests/test_pipeline_concurrent.py --parallel 3  # N=3
    python tests/test_pipeline_concurrent.py --parallel 5  # N=5
    python tests/test_pipeline_concurrent.py --no-cleanup  # keep temp dir for inspection

This script is designed to be run directly (not via pytest) because it
exercises real OS-level subprocess spawning and takes significant wall time.
"""

import argparse
import logging
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s %(message)s",
)
logger = logging.getLogger("test_concurrent_pipeline")
info = logger.info
err = logger.error
warn = logger.warning

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PYTHON = os.environ.get(
    "QUANTGPT_PYTHON",
    "/Users/fengzhi/.pyenv/versions/3.12.0/bin/python3",
)

# Timeouts per scenario (seconds)
TIMEOUTS = {2: 120, 3: 180, 5: 300}


def _create_minimal_ger_db(path: str) -> None:
    """Create a minimal ger.db so the mock pipeline doesn't fail on startup."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    for ext in ("", "-wal", "-shm"):
        p = path + ext
        if os.path.exists(p):
            os.remove(p)
    conn = sqlite3.connect(path, timeout=10.0)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS rollout_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            expression TEXT NOT NULL,
            pool TEXT,
            score REAL,
            created_at TEXT DEFAULT (datetime('now'))
        )
    """)
    conn.commit()
    conn.close()


def _create_minimal_hypothesis_zoo_db(path: str) -> None:
    """Create a minimal hypothesis_zoo.db so the mock pipeline doesn't fail."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    for ext in ("", "-wal", "-shm"):
        p = path + ext
        if os.path.exists(p):
            os.remove(p)
    conn = sqlite3.connect(path, timeout=10.0)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS hypotheses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            expression TEXT,
            pool TEXT,
            score REAL
        )
    """)
    conn.commit()
    conn.close()


def _create_minimal_checkpoints_dir(path: str) -> None:
    """Create an empty checkpoints directory."""
    os.makedirs(path, exist_ok=True)


def _create_minimal_knowledge_dir(path: str) -> None:
    """Create minimal docs/knowledge with stub files so KnowledgeLoader works."""
    for sub in ("rules", "findings", "failures", "seeds"):
        os.makedirs(os.path.join(path, sub), exist_ok=True)
    # Write a stub seed file so SeedManager doesn't error
    seed_path = os.path.join(path, "seeds", "stub_seed.md")
    if not os.path.exists(seed_path):
        with open(seed_path, "w") as f:
            f.write("---\nexpression: rank(close / open - 1)\ndate: 2025-01-01\nsource: stub\n---\n")


def _check_db_readable(db_path: str) -> bool:
    """Check that a SQLite DB is readable and not corrupted."""
    try:
        conn = sqlite3.connect(db_path, timeout=5.0)
        conn.execute("SELECT 1")
        conn.execute("PRAGMA integrity_check").fetchall()
        conn.close()
        return True
    except Exception as exc:
        warn("DB integrity check failed for %s: %s", db_path, exc)
        return False


def _check_knowledge_dir(path: str) -> bool:
    """Check that knowledge directory is readable and has expected subdirs."""
    for sub in ("rules", "findings", "failures", "seeds"):
        subpath = os.path.join(path, sub)
        if not os.path.isdir(subpath):
            warn("Knowledge subdir missing: %s", subpath)
            return False
    return True


def _check_checkpoints_dir(path: str) -> bool:
    """Check that checkpoints directory is accessible."""
    return os.path.isdir(path)


def run_scenario(
    n: int,
    tmpdir: str,
    shared_ger_db: str,
    shared_hypothesis_db: str,
    shared_checkpoints: str,
    shared_knowledge: str,
    cleanup: bool,
) -> bool:
    """Launch *n* concurrent pipeline subprocesses and wait for all to finish.

    Returns True if ALL subprocesses exit with code 0.
    """
    info("=" * 72)
    info("SCENARIO N=%d — launching %d concurrent mock pipeline instances", n, n)
    info("=" * 72)
    info("  tmpdir:        %s", tmpdir)
    info("  ger.db:        %s", shared_ger_db)
    info("  hypothesis:    %s", shared_hypothesis_db)
    info("  checkpoints:   %s", shared_checkpoints)
    info("  knowledge:     %s", shared_knowledge)

    timeout = TIMEOUTS.get(n, 600)
    env = os.environ.copy()
    env["QUANTGPT_KB_DIR"] = shared_knowledge
    # Each instance auto-generates alpha_zoo_<ts>.db — no need to pass --db.
    # Prevent OOM by limiting memory per process.
    env["QUANTGPT_MEM_LIMIT_GB"] = "6"

    procs = []
    started_at = time.time()

    for i in range(n):
        log_path = os.path.join(tmpdir, f"pipeline_{i}.log")
        # Open log file for each subprocess
        log_fh = open(log_path, "w")
        p = subprocess.Popen(
            [PYTHON, "-u", "-m", "qsearch.pipeline.runner", "--mode", "mock"],
            cwd=tmpdir,
            env=env,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            # Don't pass preexec_fn, use subprocess groups
        )
        procs.append((p, log_fh, log_path))
        info("  [%d] PID %d started (log: %s)", i, p.pid, log_path)

    # Wait for all to finish
    all_ok = True
    for i, (p, log_fh, log_path) in enumerate(procs):
        try:
            p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            warn("  [%d] PID %d TIMEOUT after %ds — killing", i, p.pid, timeout)
            p.kill()
            p.wait(timeout=5)
            all_ok = False
        finally:
            log_fh.close()

        elapsed = time.time() - started_at
        if p.returncode != 0:
            err("  [%d] PID %d FAILED with exit code %d (%.1fs)", i, p.pid, p.returncode, elapsed)
            # Print last 30 lines of the log
            try:
                with open(log_path) as lf:
                    lines = lf.readlines()
                err("       Last 30 lines of %s:", log_path)
                for line in lines[-30:]:
                    err("       %s", line.rstrip())
            except Exception:
                pass
            all_ok = False
        else:
            info("  [%d] PID %d OK (exit=0, %.1fs)", i, p.pid, elapsed)

    info("")
    if all_ok:
        info("✓ N=%d: ALL %d instances exited with code 0 (%.1fs total)", n, n, time.time() - started_at)
    else:
        err("✗ N=%d: NOT all instances succeeded (%.1fs total)", n, time.time() - started_at)

    return all_ok


def main():
    parser = argparse.ArgumentParser(
        description="Concurrent pipeline integration test."
    )
    parser.add_argument(
        "--parallel", "-p",
        type=int,
        default=2,
        choices=[2, 3, 5],
        help="Number of concurrent pipeline instances (default: 2)",
    )
    parser.add_argument(
        "--no-cleanup",
        action="store_true",
        help="Keep temp directory after test for inspection",
    )
    args = parser.parse_args()

    n = args.parallel
    cleanup = not args.no_cleanup

    with tempfile.TemporaryDirectory(prefix="pipeline_concurrent_", delete=False) as tmpdir:
        tmpdir_path = tmpdir if cleanup else None
        # Set up shared resources
        shared_ger_db = os.path.join(tmpdir, "ger.db")
        shared_hypothesis_db = os.path.join(tmpdir, "hypothesis_zoo.db")
        shared_checkpoints = os.path.join(tmpdir, "checkpoints")
        shared_knowledge = os.path.join(tmpdir, "docs", "knowledge")

        info("Setting up shared resources in %s", tmpdir)
        _create_minimal_ger_db(shared_ger_db)
        _create_minimal_hypothesis_zoo_db(shared_hypothesis_db)
        _create_minimal_checkpoints_dir(shared_checkpoints)
        _create_minimal_knowledge_dir(shared_knowledge)

        success = run_scenario(
            n=n,
            tmpdir=tmpdir,
            shared_ger_db=shared_ger_db,
            shared_hypothesis_db=shared_hypothesis_db,
            shared_checkpoints=shared_checkpoints,
            shared_knowledge=shared_knowledge,
            cleanup=cleanup,
        )

        # Verify shared resources are still readable after concurrent access
        info("")
        info("Verifying shared resource integrity...")
        ger_ok = _check_db_readable(shared_ger_db)
        hyp_ok = _check_db_readable(shared_hypothesis_db)
        ckpt_ok = _check_checkpoints_dir(shared_checkpoints)
        kb_ok = _check_knowledge_dir(shared_knowledge)

        info("  ger.db integrity:            %s", "OK" if ger_ok else "FAIL")
        info("  hypothesis_zoo.db integrity: %s", "OK" if hyp_ok else "FAIL")
        info("  checkpoints/ accessible:     %s", "OK" if ckpt_ok else "FAIL")
        info("  docs/knowledge/ accessible:  %s", "OK" if kb_ok else "FAIL")

        all_ok = success and ger_ok and hyp_ok and ckpt_ok and kb_ok

        if cleanup:
            info("Cleaning up temp directory: %s", tmpdir)
        else:
            info("Temp directory preserved: %s", tmpdir)

        if all_ok:
            info("")
            info("=" * 72)
            info("ALL CHECKS PASSED for N=%d", n)
            info("=" * 72)
            sys.exit(0)
        else:
            err("")
            err("=" * 72)
            err("SOME CHECKS FAILED for N=%d", n)
            err("=" * 72)
            sys.exit(1)


if __name__ == "__main__":
    main()
