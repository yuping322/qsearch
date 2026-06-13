#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Online Routine Scheduler — 在线因子治理与组合执行例行调度器。

独立于 Governor Phase 1-4，聚焦在线系统的三个职责:
  1. 扫描 YAML 候选因子 (来自离线系统)
  2. 综合打分排序 (FactorSelector)
  3. 生成监控报告 (因子状态/IC/家族分布)

频率设计:
  每日: 扫描候选 + 打分排序 + 监控报告
  每周: 每日全部 + 全量因子状态快照 + 相关性分析

用法:
  python strategies/run_online_routine.py daily
  python strategies/run_online_routine.py weekly
  python strategies/run_online_routine.py auto
  python strategies/run_online_routine.py daemon
  python strategies/run_online_routine.py status
  python strategies/run_online_routine.py setup-cron
"""

from __future__ import annotations

import argparse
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


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("online_routine")


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
OUTPUT_DIR = REPO_ROOT / "output"
STATE_PATH = OUTPUT_DIR / "online_state.json"
GOVERNOR_DB_PATH = REPO_ROOT / "strategies" / "governor.db"

THRESHOLDS = {
    "daily": timedelta(hours=20),
    "weekly": timedelta(days=6),
}

DEFAULT_POOLS = ["hs300", "csi500", "csi1000", "csi2000"]


# Signal handling
_shutdown_requested = False


def _handle_signal(signum, frame):
    global _shutdown_requested
    signame = signal.Signals(signum).name
    logger.warning("Received %s — graceful shutdown", signame)
    _shutdown_requested = True


def _install_signal_handlers():
    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)


def ensure_output_dir():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_state() -> dict:
    if STATE_PATH.exists():
        try:
            with open(STATE_PATH) as f:
                return json.load(f)
        except (json.JSONDecodeError, Exception):
            pass
    return {"last_daily": "", "last_weekly": ""}


def save_state(state: dict):
    ensure_output_dir()
    with open(STATE_PATH, "w") as f:
        json.dump(state, f, indent=2)
    logger.info("State saved to %s", STATE_PATH)

class OnlineRoutine:
    """在线系统例行调度器 — 扫描候选 → 打分排序 → 监控报告。"""

    def __init__(
        self,
        governor_db_path: str | None = None,
        pools: list[str] | None = None,
        inventory_only: bool = False,
    ):
        self.governor_db_path = governor_db_path or str(GOVERNOR_DB_PATH)
        self.pools = pools or DEFAULT_POOLS
        self.inventory_only = inventory_only
        self._db = None
        self._manager = None

    def _init_db(self):
        if self._db is None:
            from qsearch.governor.governor_db import GovernorDB
            self._db = GovernorDB(self.governor_db_path)
            self._db.init_schema()
            # 确保 online schema 也存在
            self._db.init_online_schema()
            logger.info("[OnlineRoutine] DB initialized: %s", self.governor_db_path)

    def _get_manager(self):
        if self._manager is None:
            self._init_db()
            from qsearch.governor.ingestion import ActiveFactorsManager
            self._manager = ActiveFactorsManager(self._db)
        return self._manager

    # ── Step 1: 扫描候选因子 ──

    def scan_candidates(self, lookback_days: int = 7) -> list[dict]:
        """扫描 YAML 候选因子目录，发现新因子并加入 active_factors 表。"""
        manager = self._get_manager()
        new_factors = manager.scan_candidates(lookback_days=lookback_days)
        if new_factors:
            logger.info(
                "[Scan] %d new candidate factors added",
                len(new_factors),
            )
            for f in new_factors:
                warnings = []
                if f.get("correlation_warning"):
                    warnings.append("correlated")
                if f.get("family_full_warning"):
                    warnings.append("family_full")
                wstr = f" [{', '.join(warnings)}]" if warnings else ""
                logger.info(
                    "  + ID=%s  %s%s",
                    f.get("id", "?"), f.get("expression", "")[:60], wstr,
                )
        else:
            logger.info("[Scan] No new candidate factors found")
        return new_factors

    # ── Step 2: 综合打分排序 ──

    def score_factors(self, pool: str | None = None) -> list[dict]:
        """对 active 因子进行综合打分排序。"""
        manager = self._get_manager()
        from qsearch.governor.selection import FactorSelector as OnlineFactorSelector, SelectionConfig

        selector = OnlineFactorSelector(
            manager=manager,
            config=SelectionConfig(top_k=50),
        )
        source_theme_filter = "FACTOR_INVENTORY%" if self.inventory_only else None
        ranked = selector.score_and_rank(pool=pool, source_theme=source_theme_filter)

        if ranked:
            logger.info(
                "[Score] Pool=%s: %d factors scored, top=%.4f (%s)",
                pool or "all", len(ranked),
                ranked[0]["composite_score"], ranked[0]["family"],
            )
        else:
            logger.info("[Score] Pool=%s: no factors to score", pool or "all")

        return ranked

    # ── Step 3: 监控报告 ──

    def generate_report(self, pool: str | None = None, per_pool_results: dict[str, list[dict]] | None = None) -> dict:
        """生成在线系统监控报告，写入 governor.db 的监控表。

        Args:
            pool: 股票池 (None=全部)。如果提供了 per_pool_results 则忽略此参数。
            per_pool_results: 可选，已计算好的 per-pool 打分结果，
                              格式为 {pool_name: [scored_factors]}。
                              提供后不再重新打分。
        """
        manager = self._get_manager()
        if self.inventory_only:
            stats = manager.stats(source_theme_like="FACTOR_INVENTORY%")
        else:
            stats = manager.stats()

        # 获取打分结果 — 优先使用传入的 per_pool_results
        if per_pool_results:
            # 从各 pool 的 top 因子中 round-robin 合并去重
            seen_exprs: set[str] = set()
            all_top: list[dict] = []
            pool_names = list(per_pool_results.keys())
            max_rank = max(len(v) for v in per_pool_results.values())
            for rank_i in range(max_rank):
                for pname in pool_names:
                    pranked = per_pool_results[pname]
                    if rank_i < len(pranked):
                        r = pranked[rank_i]
                        expr_key = r.get("expression", "")[:80]
                        if expr_key not in seen_exprs:
                            seen_exprs.add(expr_key)
                            all_top.append(r)
            ranked = all_top[:20]
        else:
            ranked = self.score_factors(pool=pool)

        report = {
            "timestamp": datetime.now().isoformat(),
            "pool": pool or "all",
            "stats": stats,
            "top_factors": [
                {
                    "id": r["id"],
                    "expression": r["expression"][:60],
                    "family": r["family"],
                    "pool": r.get("pool", "unknown"),
                    "composite_score": r["composite_score"],
                    "alpha_score": r["alpha_score"],
                    "beta_score": r["beta_score"],
                    "gamma_score": r["gamma_score"],
                    "delta_score": r["delta_score"],
                    "reason": r["reason"],
                }
                for r in ranked[:20]
            ],
        }

        # 写入 DB (使用 monitoring_reports 表)
        self._save_report_to_db(report)

        # 同时写 JSON 文件
        ensure_output_dir()
        report_path = OUTPUT_DIR / "online_daily_report.json"
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2, default=str)
        logger.info("[Report] Saved to %s", report_path)

        return report

    def _save_report_to_db(self, report: dict):
        """将监控报告写入 governor.db。"""
        try:
            self._init_db()
            with self._db._get_conn() as conn:
                conn.execute(
                    """CREATE TABLE IF NOT EXISTS monitoring_reports (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        report_date TEXT NOT NULL,
                        report_type TEXT NOT NULL DEFAULT 'daily',
                        report_json TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        UNIQUE(report_date, report_type)
                    )"""
                )
                conn.execute(
                    """INSERT OR REPLACE INTO monitoring_reports
                       (report_date, report_type, report_json, created_at)
                       VALUES (?, ?, ?, ?)""",
                    (
                        datetime.now().strftime("%Y-%m-%d"),
                        "daily",
                        json.dumps(report, default=str),
                        datetime.now().isoformat(),
                    ),
                )
                conn.commit()
        except Exception as e:
            logger.warning("[Report] DB write failed: %s", e)

    # ── 每日例行 ──

    def run_daily(self) -> dict:
        """运行每日在线例行: 扫描候选 → 打分排序 → 监控报告。"""
        _install_signal_handlers()
        start_time = time.time()

        logger.info("=" * 60)
        logger.info("ONLINE DAILY ROUTINE START")
        logger.info("=" * 60)

        results: dict = {
            "type": "daily",
            "timestamp": datetime.now().isoformat(),
            "pools": {},
        }

        # Step 1: 扫描候选因子
        try:
            new_factors = self.scan_candidates()
            results["scan"] = {"new_factors": len(new_factors)}
        except Exception as e:
            logger.error("[Online] Scan failed: %s", e)
            results["scan"] = {"error": str(e)}

        if _shutdown_requested:
            results["summary"] = {"status": "SHUTDOWN"}
            return results

        # Step 2: 对每个池子打分
        for pool in self.pools:
            if _shutdown_requested:
                break
            try:
                ranked = self.score_factors(pool=pool)
                results["pools"][pool] = {
                    "n_scored": len(ranked),
                    "top_score": ranked[0]["composite_score"] if ranked else 0,
                    "top_family": ranked[0]["family"] if ranked else "",
                    "ranked": ranked,
                }
            except Exception as e:
                logger.error("[Online] Pool=%s score failed: %s", pool, e)
                results["pools"][pool] = {"error": str(e)}

        if _shutdown_requested:
            results["summary"] = {"status": "SHUTDOWN"}
            return results

        # Step 3: 生成监控报告（复用 per-pool 打分结果）
        try:
            per_pool = {}
            for pool in self.pools:
                pr = results.get("pools", {}).get(pool, {})
                if "error" not in pr and "ranked" in pr:
                    per_pool[pool] = pr["ranked"]
            report = self.generate_report(per_pool_results=per_pool if per_pool else None)
            results["report"] = {
                "total_factors": report["stats"]["total_factors"],
                "active_factors": report["stats"]["active_factors"],
                "top_score": report["top_factors"][0]["composite_score"] if report["top_factors"] else 0,
            }
        except Exception as e:
            logger.error("[Online] Report failed: %s", e)
            results["report"] = {"error": str(e)}

        elapsed = time.time() - start_time
        results["elapsed_seconds"] = round(elapsed, 1)

        # 汇总
        n_errors = sum(
            1 for v in results.get("pools", {}).values()
            if isinstance(v, dict) and "error" in v
        )
        results["summary"] = {
            "status": "PARTIAL" if n_errors > 0 else "OK",
            "n_pools": len(self.pools),
            "n_errors": n_errors,
            "elapsed_seconds": round(elapsed, 1),
        }

        logger.info("=" * 60)
        logger.info("ONLINE DAILY ROUTINE COMPLETE (%s, %.1fs)",
                     results["summary"]["status"], elapsed)
        logger.info("=" * 60)
        return results

    # ── 每周例行 ──

    def run_weekly(self) -> dict:
        """运行每周在线例行: 每日全部 + 全量快照 + 相关性分析。"""
        _install_signal_handlers()
        start_time = time.time()

        logger.info("=" * 60)
        logger.info("ONLINE WEEKLY ROUTINE START")
        logger.info("=" * 60)

        # 先跑每日流程
        results = self.run_daily()
        results["type"] = "weekly"

        if _shutdown_requested:
            return results

        # 额外: 全量因子状态快照
        try:
            manager = self._get_manager()
            if self.inventory_only:
                all_factors = manager.list_factors(limit=5000, source_theme="FACTOR_INVENTORY%")
            else:
                all_factors = manager.list_factors(limit=5000)
            snapshot = {
                "timestamp": datetime.now().isoformat(),
                "total": len(all_factors),
                "by_status": {},
                "by_family": {},
            }
            for f in all_factors:
                s = f.get("status", "unknown")
                snapshot["by_status"][s] = snapshot["by_status"].get(s, 0) + 1
                fam = f.get("family", "unknown")
                snapshot["by_family"][fam] = snapshot["by_family"].get(fam, 0) + 1

            ensure_output_dir()
            snap_path = OUTPUT_DIR / "online_weekly_snapshot.json"
            with open(snap_path, "w") as f:
                json.dump(snapshot, f, indent=2, default=str)
            results["snapshot"] = snapshot
            logger.info("[Weekly] Snapshot saved: %d factors", len(all_factors))
        except Exception as e:
            logger.error("[Weekly] Snapshot failed: %s", e)
            results["snapshot"] = {"error": str(e)}

        elapsed = time.time() - start_time
        results["elapsed_seconds"] = round(elapsed, 1)
        results["summary"]["elapsed_seconds"] = round(elapsed, 1)

        logger.info("=" * 60)
        logger.info("ONLINE WEEKLY ROUTINE COMPLETE (%.1fs)", elapsed)
        logger.info("=" * 60)
        return results

# ── CLI 命令 ──

def cmd_daily(args):
    routine = OnlineRoutine(
        governor_db_path=args.db_path,
        pools=args.pools.split(",") if args.pools else None,
        inventory_only=args.inventory,
    )
    results = routine.run_daily()
    state = load_state()
    state["last_daily"] = datetime.now().isoformat()
    save_state(state)
    _print_summary(results)
    return 0


def cmd_weekly(args):
    routine = OnlineRoutine(
        governor_db_path=args.db_path,
        pools=args.pools.split(",") if args.pools else None,
        inventory_only=args.inventory,
    )
    results = routine.run_weekly()
    state = load_state()
    state["last_weekly"] = datetime.now().isoformat()
    save_state(state)
    _print_summary(results)
    return 0


def cmd_auto(args):
    """自动运行所有到期的任务。"""
    state = load_state()
    now = datetime.now()
    changed = False

    routine = OnlineRoutine(
        governor_db_path=args.db_path,
        pools=args.pools.split(",") if args.pools else None,
        inventory_only=args.inventory,
    )

    daily = state.get("last_daily", "")
    if not daily or (now - datetime.fromisoformat(daily)) > THRESHOLDS["daily"]:
        logger.info("=== AUTO: Daily routine is due ===")
        results = routine.run_daily()
        state["last_daily"] = now.isoformat()
        changed = True
    else:
        logger.info("AUTO: Skipping daily (last run < 20h ago)")

    weekly = state.get("last_weekly", "")
    if not weekly or (now - datetime.fromisoformat(weekly)) > THRESHOLDS["weekly"]:
        logger.info("=== AUTO: Weekly routine is due ===")
        results = routine.run_weekly()
        state["last_weekly"] = now.isoformat()
        changed = True
    else:
        logger.info("AUTO: Skipping weekly (last run < 6 days ago)")

    if changed:
        save_state(state)
        logger.info("AUTO: Complete")
    else:
        logger.info("AUTO: Nothing due yet")
    return 0


def cmd_daemon(args):
    """持续守护模式。"""
    interval = args.interval
    logger.info("Daemon mode started (check interval: %ds)", interval)

    while True:
        try:
            cmd_auto(args)
        except KeyboardInterrupt:
            logger.info("Daemon stopped by user")
            break
        except Exception as e:
            logger.error("Daemon error: %s", e)

        if _shutdown_requested:
            break
        logger.info("Next check in %ds...", interval)
        time.sleep(interval)
    return 0


def cmd_status(args):
    """查看在线系统状态。"""
    state = load_state()
    now = datetime.now()

    print()
    print("=" * 60)
    print("  Online Routine Status")
    print("  %s" % now.strftime("%Y-%m-%d %H:%M:%S"))
    print("=" * 60)

    for freq in ["daily", "weekly"]:
        last = state.get("last_%s" % freq, "")
        if last:
            last_dt = datetime.fromisoformat(last)
            elapsed = now - last_dt
            due = elapsed > THRESHOLDS[freq]
            status = "DUE" if due else "OK"
            print("  %-10s last=%16s  elapsed=%dd %02dh  [%s]" % (
                freq, last_dt.strftime("%Y-%m-%d %H:%M"),
                elapsed.days, elapsed.seconds // 3600, status))
        else:
            print("  %-10s never run  [DUE]" % freq)

    # 查询 DB 统计
    db_exists = os.path.exists(args.db_path)
    print("  governor.db: %s" % ("EXISTS" if db_exists else "NOT FOUND"))
    if db_exists:
        try:
            from qsearch.governor.ingestion import ActiveFactorsManager
            from qsearch.governor.governor_db import GovernorDB
            db = GovernorDB(args.db_path)
            db.init_schema()
            db.init_online_schema()
            manager = ActiveFactorsManager(db)
            inventory_filter = getattr(args, 'inventory', False)
            if inventory_filter:
                stats = manager.stats(source_theme_like="FACTOR_INVENTORY%")
            else:
                stats = manager.stats()
            print()
            print("  Factor Stats%s:" % (" (FACTOR_INVENTORY only)" if inventory_filter else ""))
            print("    Total:     %d" % stats["total_factors"])
            print("    Active:    %d" % stats["active_factors"])
            print("    Exposures: %d days, %d total" % (
                stats["exposure_days"], stats["total_exposures"]))
            print()
            print("  By Status:")
            for s, c in stats.get("by_status", {}).items():
                print("    %-12s %d" % (s, c))
            print()
            print("  By Family:")
            for fam, c in stats.get("by_family", {}).items():
                print("    %-20s %d" % (fam, c))
        except Exception as e:
            print("  DB read error: %s" % e)

    return 0


def cmd_setup_cron(args):
    """生成 crontab 配置。"""
    scheduler_path = Path(__file__).resolve()
    python_path = sys.executable
    cron_lines = [
        "# Online Routine Scheduler - auto (9am daily)",
        "0 9 * * * %s %s auto >> %s/online_cron.log 2>&1" % (python_path, scheduler_path, OUTPUT_DIR),
    ]
    print()
    print("Crontab entries to add (run `crontab -e`):")
    print("-" * 50)
    print("\n".join(cron_lines))
    print("-" * 50)

    try:
        result = subprocess.run(
            ["crontab", "-l"], capture_output=True, text=True, timeout=5
        )
        existing = result.stdout
        if "Online Routine" in existing:
            print("[!] Cron entries already exist (found 'Online Routine' marker)")
        else:
            print("[*] No existing online cron found. Add the entry above.")
    except Exception:
        print("[*] Could not read crontab. Add the entry above manually.")
    return 0


def _print_summary(results: dict):
    """打印简洁的结果摘要。"""
    rtype = results.get("type", "unknown")
    ts = results.get("timestamp", "")[:19]
    summary = results.get("summary", {})

    print()
    print("=" * 60)
    print("  Online %s Routine — %s" % (rtype.upper(), ts))
    print("  Status: %s  (%.1fs)" % (summary.get("status", "N/A"), summary.get("elapsed_seconds", 0)))
    print("=" * 60)

    scan = results.get("scan", {})
    if "error" in scan:
        print("  Scan: ERROR - %s" % scan["error"][:60])
    else:
        print("  Scan: %d new factors" % scan.get("new_factors", 0))

    for pool, pr in results.get("pools", {}).items():
        if isinstance(pr, dict):
            if "error" in pr:
                print("  %-10s ERROR: %s" % (pool, pr["error"][:60]))
            else:
                print("  %-10s %d scored, top=%.4f (%s)" % (
                    pool, pr.get("n_scored", 0),
                    pr.get("top_score", 0), pr.get("top_family", "")))

    report = results.get("report", {})
    if "error" in report:
        print("  Report: ERROR - %s" % report["error"][:60])
    else:
        print("  Report: %d active, top=%.4f" % (
            report.get("active_factors", 0), report.get("top_score", 0)))

    snapshot = results.get("snapshot", {})
    if snapshot and "error" not in snapshot:
        print("  Snapshot: %d factors" % snapshot.get("total", 0))


# ── Argument Parser ──

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_online_routine",
        description="Online Routine Scheduler — 在线因子治理与组合执行例行调度器",
    )
    parser.add_argument("--db-path", default=str(GOVERNOR_DB_PATH), help="Governor database path")
    parser.add_argument("--pools", default=None, help="Comma-separated pool list (default: hs300,csi500,csi1000,csi2000)")
    parser.add_argument("--inventory", action="store_true", help="Only score FACTOR_INVENTORY factors (L1+L3)")

    sub = parser.add_subparsers(dest="command")

    p_daily = sub.add_parser("daily", help="Run daily routine (scan + score + report)")
    p_daily.set_defaults(func=cmd_daily)
    p_daily.add_argument("--db-path", default=argparse.SUPPRESS, help="Governor database path")
    p_daily.add_argument("--pools", default=argparse.SUPPRESS, help="Comma-separated pool list")
    p_daily.add_argument("--inventory", action="store_true", help="Only score FACTOR_INVENTORY factors (L1+L3)")

    p_weekly = sub.add_parser("weekly", help="Run weekly routine (daily + snapshot)")
    p_weekly.set_defaults(func=cmd_weekly)
    p_weekly.add_argument("--db-path", default=argparse.SUPPRESS, help="Governor database path")
    p_weekly.add_argument("--pools", default=argparse.SUPPRESS, help="Comma-separated pool list")
    p_weekly.add_argument("--inventory", action="store_true", help="Only score FACTOR_INVENTORY factors (L1+L3)")

    p_auto = sub.add_parser("auto", help="Auto-run all due tasks")
    p_auto.set_defaults(func=cmd_auto)
    p_auto.add_argument("--db-path", default=argparse.SUPPRESS, help="Governor database path")
    p_auto.add_argument("--pools", default=argparse.SUPPRESS, help="Comma-separated pool list")
    p_auto.add_argument("--inventory", action="store_true", help="Only score FACTOR_INVENTORY factors (L1+L3)")

    p_status = sub.add_parser("status", help="Show online routine status")
    p_status.set_defaults(func=cmd_status)
    p_status.add_argument("--db-path", default=argparse.SUPPRESS, help="Governor database path")
    p_status.add_argument("--pools", default=argparse.SUPPRESS, help="Comma-separated pool list")
    p_status.add_argument("--inventory", action="store_true", help="Show FACTOR_INVENTORY stats only")

    p_daemon = sub.add_parser("daemon", help="Continuous daemon mode")
    p_daemon.add_argument("--interval", type=int, default=1800, help="Check interval in seconds (default: 1800)")
    p_daemon.set_defaults(func=cmd_daemon)
    p_daemon.add_argument("--db-path", default=argparse.SUPPRESS, help="Governor database path")
    p_daemon.add_argument("--pools", default=argparse.SUPPRESS, help="Comma-separated pool list")

    p_cron = sub.add_parser("setup-cron", help="Generate crontab configuration")
    p_cron.set_defaults(func=cmd_setup_cron)
    p_cron.add_argument("--db-path", default=argparse.SUPPRESS, help="Governor database path")
    p_cron.add_argument("--pools", default=argparse.SUPPRESS, help="Comma-separated pool list")

    return parser


def main(argv: list[str] | None = None):
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit:
        return 1

    if args.command is None:
        parser.print_help()
        return 1

    if hasattr(args, "func"):
        return args.func(args)

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
