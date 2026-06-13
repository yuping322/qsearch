"""qsearch.routine._base — 共享基类与工具函数。

所有调度器（GovernorRoutine / EndToEndRoutine）共享的：
  - 路径常量
  - 信号处理
  - Phase timeout 上下文管理器
  - AlphaZoo 快照拷贝
  - 文件日志
  - 因子加载器（全局缓存）
  - State 持久化
  - Report 持久化
"""

from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
import shutil
import logging.handlers


class PhaseTimeoutError(Exception):
    """Raised when a phase exceeds its configured timeout."""
    pass


logger = logging.getLogger("routine")

# ── Paths ──────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

OUTPUT_DIR = REPO_ROOT / "output"
STATE_PATH = OUTPUT_DIR / "routine_state.json"

GOVERNOR_DB_PATH = REPO_ROOT / "strategies" / "governor.db"
ALPHA_ZOO_PATH = REPO_ROOT / "strategies" / "alpha_zoo.db"
FACTORS_MASTER_PATH = REPO_ROOT / "strategies" / "factors_master.yaml"
DATA_DIR = REPO_ROOT / "data"

DEFAULT_POOLS = ["hs300", "csi500", "csi1000", "csi2000", "sz50"]

THRESHOLDS = {
    "daily": timedelta(hours=20),
    "weekly": timedelta(days=6),
    "monthly": timedelta(days=25),
}

POOL_TOP_K = {
    "hs300": 100,
    "csi500": 150,
    "csi1000": 200,
    "csi2000": 300,
    "sz50": 50,
}

# ── Signal Handling ────────────────────────────────────────────────
_shutdown_requested = False


def _handle_signal(signum, frame):
    global _shutdown_requested
    signame = signal.Signals(signum).name
    logger.warning("Received %s — graceful shutdown after current phase", signame)
    _shutdown_requested = True


def _install_signal_handlers():
    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)


# ── AlphaZoo Snapshot ──────────────────────────────────────────────

def _copy_alpha_zoo_for_read(src_path: str) -> str | None:
    """Copy alpha_zoo.db to a snapshot in OUTPUT_DIR to avoid WAL lock contention."""
    if not os.path.exists(src_path):
        logger.warning("[AlphaZoo] Source not found: %s", src_path)
        return None
    try:
        ensure_output_dir()
        dst = OUTPUT_DIR / "alpha_zoo_snapshot.db"
        shutil.copy2(src_path, dst)
        logger.info("[AlphaZoo] Snapshot copied to %s", dst)
        return str(dst)
    except Exception as e:
        logger.warning("[AlphaZoo] Snapshot copy failed: %s", e)
        return None


# ── Phase Timeout ──────────────────────────────────────────────────

def _timeout_handler(signum, frame):
    """SIGALRM handler — raises PhaseTimeoutError."""
    raise PhaseTimeoutError("Phase timed out (signal %d)" % signum)


@contextmanager
def phase_timeout(seconds: int, phase_name: str = ""):
    """Phase-level timeout using SIGALRM. Falls back to no timeout on non-Unix."""
    if hasattr(signal, "SIGALRM"):
        old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
        signal.alarm(seconds)
        try:
            yield
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)
    else:
        yield


# ── File Logging ───────────────────────────────────────────────────

def _setup_file_logging(log_dir: str | Path, level=logging.INFO):
    """Add RotatingFileHandler for daemon mode logging."""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "routine.log"
    handler = logging.handlers.RotatingFileHandler(
        log_path, maxBytes=10_485_760, backupCount=7,
    )
    handler.setLevel(level)
    handler.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    ))
    logging.getLogger("routine").addHandler(handler)
    logger.info("File logging enabled: %s", log_path)
    return handler


# ═══════════════════════════════════════════════════════════════════
#  Factor Loader
# ═══════════════════════════════════════════════════════════════════

def load_factors(
    alpha_zoo_path: str = str(ALPHA_ZOO_PATH),
    governor_db_path: str = str(GOVERNOR_DB_PATH),
    factors_master_path: str = str(FACTORS_MASTER_PATH),
    cli_factors: list[str] | None = None,
    cli_factors_file: str | None = None,
    pool: str = "hs300",
    top_k: int | None = None,
) -> list[str]:
    """加载因子列表，按优先级: CLI > AlphaZoo > governor.db > factors_master.yaml。

    使用 3 次指数退避重试应对 SQLite 锁竞争。
    """
    if top_k is None:
        top_k = POOL_TOP_K.get(pool, 200)

    # Priority 0: CLI override
    if cli_factors:
        logger.info("[FactorLoader] Using CLI --factors (%d expressions)", len(cli_factors))
        return cli_factors

    if cli_factors_file and os.path.exists(cli_factors_file):
        with open(cli_factors_file) as f:
            factors = [line.strip() for line in f if line.strip() and not line.startswith("#")]
        if factors:
            logger.info("[FactorLoader] Using --factors-file (%d expressions)", len(factors))
            return factors

    # Priority 1: governor.db active_factors table (online system)
    try:
        from qsearch.governor.governor_db import GovernorDB
        from qsearch.governor.ingestion import ActiveFactorsManager

        db = GovernorDB(governor_db_path)
        db.init_schema()
        manager = ActiveFactorsManager(db)
        af_factors = manager.get_active_expressions(pool=pool)
        if af_factors:
            # Apply top_k limit: sort by offline_rank_ic descending
            if len(af_factors) > top_k:
                try:
                    all_factors = manager.list_factors(status="active", pool=pool, limit=5000)
                    all_factors.sort(key=lambda f: abs(f.get("offline_rank_ic", 0) or 0), reverse=True)
                    af_factors = [f["expression"] for f in all_factors[:top_k]]
                except Exception:
                    af_factors = af_factors[:top_k]
            logger.info(
                "[FactorLoader] Loaded %d factors from active_factors (pool=%s, top_k=%d)",
                len(af_factors), pool, top_k,
            )
            return af_factors
    except Exception as e:
        logger.warning("[FactorLoader] active_factors load failed: %s", e)

    # Priority 2: AlphaZoo top factors (3 retries with exponential backoff, snapshot read)
    try:
        from qsearch.engine.zoo import AlphaZoo

        if not hasattr(load_factors, "_zoo_snapshot"):
            load_factors._zoo_snapshot = _copy_alpha_zoo_for_read(alpha_zoo_path)
        snapshot_path = load_factors._zoo_snapshot
        zoo_path = snapshot_path or alpha_zoo_path

        zoo: AlphaZoo | None = None
        for attempt in range(3):
            try:
                zoo = AlphaZoo(db_path=zoo_path, readonly=False)
                break
            except Exception as _e:
                if attempt < 2:
                    delay = 2 * (2 ** attempt)
                    logger.warning(
                        "[FactorLoader] AlphaZoo attempt %d/3 failed: %s, retrying in %ds...",
                        attempt + 1, _e, delay,
                    )
                    time.sleep(delay)
                else:
                    raise

        zoo_factors = zoo.get_top_expressions(
            k=top_k, min_rank_ic=0.0, stock_pool=pool, sort_by="ic_ir",
        )
        if not zoo_factors:
            zoo_factors = zoo.get_top_expressions(
                k=top_k, min_rank_ic=0.0, stock_pool=None, sort_by="ic_ir",
            )
        if zoo_factors:
            logger.info("[FactorLoader] Loaded %d factors from AlphaZoo (pool=%s)", len(zoo_factors), pool)
            return zoo_factors
    except Exception as e:
        logger.warning("[FactorLoader] AlphaZoo load failed: %s", e)

    # Priority 2: governor.db momentum-tracked factors
    try:
        from qsearch.governor.governor_db import GovernorDB

        db = GovernorDB(governor_db_path)
        db.init_schema()
        mom_factors = db.get_all_latest_momentum(pool)
        if mom_factors:
            factors = [m["factor_expression"] for m in mom_factors]
            logger.info("[FactorLoader] Loaded %d factors from governor.db momentum (pool=%s)", len(factors), pool)
            return factors
    except Exception as e:
        logger.warning("[FactorLoader] governor.db load failed: %s", e)

    # Priority 3: factors_master.yaml
    try:
        import yaml

        with open(factors_master_path) as f:
            data = yaml.safe_load(f)

        factors = []
        for group in data.get("groups", []):
            for factor in group.get("factors", []):
                status = factor.get("_status", "pending")
                expr = factor.get("expr", "")
                if expr and status != "pending":
                    factors.append(expr)

        if factors:
            logger.info("[FactorLoader] Loaded %d factors from factors_master.yaml (excl. pending)", len(factors))
            return factors

        # Fallback: include pending too
        for group in data.get("groups", []):
            for factor in group.get("factors", []):
                expr = factor.get("expr", "")
                if expr:
                    factors.append(expr)
        logger.info("[FactorLoader] Loaded %d factors from factors_master.yaml (all)", len(factors))
        return factors
    except Exception as e:
        logger.warning("[FactorLoader] factors_master.yaml load failed: %s", e)

    # Priority 4: Hardcoded fallback
    fallback = [
        "rank(close / ts_mean(close, 20))",
        "rank(ts_delta(close, 10) / ts_std(returns, 20))",
        "rank(volume / adv20 * (close - open) / close)",
        "rank(ts_mean(returns, 5) / ts_std(returns, 20))",
    ]
    logger.info("[FactorLoader] Using hardcoded fallback (%d factors)", len(fallback))
    return fallback


# ═══════════════════════════════════════════════════════════════════
#  State Management
# ═══════════════════════════════════════════════════════════════════

def ensure_output_dir():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_state() -> dict:
    if STATE_PATH.exists():
        try:
            with open(STATE_PATH) as f:
                return json.load(f)
        except (json.JSONDecodeError, Exception):
            pass
    return {
        "last_daily": "", "last_weekly": "", "last_monthly": "",
        "last_governor_daily": "", "last_governor_weekly": "", "last_governor_monthly": "",
        "pool_states": {},
        "version": 3,
    }


def save_state(state: dict, pool_results: dict | None = None, prefix: str = ""):
    """Save state, optionally updating pool_states from results.

    Args:
        state: The state dict to save.
        pool_results: Optional results dict to extract pool/phase status from.
        prefix: Empty for e2e, "governor_" for governor-only runs.
    """
    ensure_output_dir()
    if pool_results:
        pool_states = state.setdefault("pool_states", {})
        for pool, pr in pool_results.get("pools", {}).items():
            if pool not in pool_states:
                pool_states[pool] = {}
            ps = pool_states[pool]
            ps["last_run"] = datetime.now().isoformat()
            for phase, data in pr.items():
                if isinstance(data, dict):
                    if "error" in data:
                        ps["%s%s_status" % (prefix, phase)] = "ERROR"
                    elif data.get("status") == "SKIPPED":
                        ps["%s%s_status" % (prefix, phase)] = "SKIPPED"
                    else:
                        ps["%s%s_status" % (prefix, phase)] = "OK"
    with open(STATE_PATH, "w") as f:
        json.dump(state, f, indent=2)
    logger.info("State saved to %s", STATE_PATH)


def save_report(report: dict, report_type: str):
    """Save report JSON to output directory.

    Args:
        report: The report dict.
        report_type: One of "daily", "weekly", "monthly",
                     "governor_daily", "governor_weekly", "governor_monthly",
                     "online_daily", "online_weekly".
    """
    ensure_output_dir()
    path = OUTPUT_DIR / ("routine_%s_report.json" % report_type)
    with open(path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    logger.info("Report saved to %s", path)


def _print_summary(results: dict):
    """打印简洁的结果摘要。"""
    rtype = results.get("type", "unknown")
    ts = results.get("timestamp", "")[:19]
    # Normalize online_* types for display
    if rtype.startswith("online_"):
        display_type = rtype.replace("online_", "online ")
    else:
        display_type = rtype
    summary = results.get("summary", {})

    print("")
    print("=" * 60)
    print("  %s Routine — %s" % (rtype.upper(), ts))
    print("  Status: %s  (%.1fs)" % (summary.get("status", "N/A"), summary.get("elapsed_seconds", 0)))
    print("=" * 60)

    for pool, pool_result in results.get("pools", {}).items():
        print("")
        print("  Pool: %s" % pool)
        # Check if pool_result is a flat online-style dict (has n_scored etc.)
        if isinstance(pool_result, dict) and "n_scored" in pool_result:
            # Online routine flat format
            if "error" in pool_result:
                print("    ERROR: %s" % pool_result["error"][:60])
            else:
                print("    %d scored, top=%.4f (%s)" % (
                    pool_result.get("n_scored", 0),
                    pool_result.get("top_score", 0),
                    pool_result.get("top_family", "")))
        else:
            for phase, data in pool_result.items():
                if isinstance(data, dict):
                    if "error" in data:
                        print("    %-15s ERROR: %s" % (phase, data["error"][:60]))
                    elif data.get("status") == "SKIPPED":
                        print("    %-15s SKIPPED: %s" % (phase, data.get("reason", "")[:60]))
                    elif "n_factors" in data:
                        print("    %-15s %d factors, %d alerts" % (
                            phase, data.get("n_factors", 0), data.get("n_decay_alerts", 0)))
                    elif "signal" in data:
                        sig = data.get("signal", {})
                        print("    %-15s signal=%s, conviction=%.3f" % (
                            phase, sig.get("status", "N/A"), data.get("conviction_score", 0)))
                    elif "n_orders" in data:
                        print("    %-15s %d orders, turnover=%.2f%%" % (
                            phase, data.get("n_orders", 0), data.get("turnover_rate", 0) * 100))
                    elif "total_factors" in data:
                        stages = data.get("by_stage", {})
                        print("    %-15s %d factors, stages=%s" % (
                            phase, data.get("total_factors", 0), stages))
                    elif "n_gaps" in data:
                        print("    %-15s %d coverage gaps" % (phase, data.get("n_gaps", 0)))
                    elif "n_factors_mapped" in data:
                        print("    %-15s %d mapped, %d permanent" % (
                            phase, data.get("n_factors_mapped", 0), data.get("n_permanent_factors", 0)))
                    elif "n_proposals" in data:
                        print("    %-15s %d proposals" % (phase, data.get("n_proposals", 0)))
                    else:
                        print("    %-15s %s" % (phase, json.dumps(data, default=str)[:80]))
                else:
                    print("    %-15s %s" % (phase, data))
