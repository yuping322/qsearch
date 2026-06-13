"""qsearch.routine._cli — 统一 CLI 入口。

子命令:
  daily               端到端每日 (Phase 2 + Phase 4 + Layer 7 + Layer 8)
  weekly              端到端每周 (daily + Lifecycle + Frontier)
  monthly             端到端每月 (weekly + Regime Atlas + Proposer)
  governor-daily      Governor 专用每日 (Phase 2 + Phase 4)
  governor-weekly     Governor 专用每周 (daily + Lifecycle + Frontier)
  governor-monthly    Governor 专用每月 (weekly + Regime Atlas + Proposer)
  online-daily        在线因子治理每日 (扫描候选 + 打分排序 + 监控报告)
  online-weekly       在线因子治理每周 (每日 + 全量快照)
  auto                自动检测到期任务
  status              查看运行状态
  daemon              守护模式
  setup-cron          生成 crontab
"""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from qsearch.routine._base import (
    REPO_ROOT, OUTPUT_DIR, STATE_PATH, GOVERNOR_DB_PATH, ALPHA_ZOO_PATH,
    DATA_DIR, THRESHOLDS, _install_signal_handlers, _setup_file_logging,
    load_state, save_state, save_report, _print_summary, logger,
)
from qsearch.routine._governor import GovernorRoutine
from qsearch.routine._e2e import EndToEndRoutine
from qsearch.routine._online import OnlineRoutine


# ═══════════════════════════════════════════════════════════════════
#  CLI 命令实现
# ═══════════════════════════════════════════════════════════════════

def _make_routine(args, e2e: bool = True):
    """创建调度器实例。"""
    cls = EndToEndRoutine if e2e else GovernorRoutine
    return cls(
        governor_db_path=args.db_path,
        alpha_zoo_path=args.zoo_path,
        data_dir=args.data_dir,
        pools=args.pools.split(",") if args.pools else None,
        factors=args.factors,
        factors_file=args.factors_file,
    )


def cmd_daily(args):
    """端到端每日 routine。"""
    _install_signal_handlers()
    routine = _make_routine(args, e2e=True)
    results = routine.run_daily()
    save_report(results, "daily")
    state = load_state()
    state["last_daily"] = datetime.now().isoformat()
    save_state(state, results)
    _print_summary(results)
    return 0


def cmd_weekly(args):
    """端到端每周 routine。"""
    _install_signal_handlers()
    routine = _make_routine(args, e2e=True)
    results = routine.run_weekly()
    save_report(results, "weekly")
    state = load_state()
    state["last_weekly"] = datetime.now().isoformat()
    save_state(state, results)
    _print_summary(results)
    return 0


def cmd_monthly(args):
    """端到端每月 routine。"""
    _install_signal_handlers()
    routine = _make_routine(args, e2e=True)
    results = routine.run_monthly()
    save_report(results, "monthly")
    state = load_state()
    state["last_monthly"] = datetime.now().isoformat()
    save_state(state, results)
    _print_summary(results)
    return 0


def cmd_governor_daily(args):
    """Governor 专用每日 routine。"""
    _install_signal_handlers()
    routine = _make_routine(args, e2e=False)
    results = routine.run_daily()
    save_report(results, "governor_daily")
    state = load_state()
    state["last_governor_daily"] = datetime.now().isoformat()
    save_state(state, results, prefix="governor_")
    _print_summary(results)
    return 0


def cmd_governor_weekly(args):
    """Governor 专用每周 routine。"""
    _install_signal_handlers()
    routine = _make_routine(args, e2e=False)
    results = routine.run_weekly()
    save_report(results, "governor_weekly")
    state = load_state()
    state["last_governor_weekly"] = datetime.now().isoformat()
    save_state(state, results, prefix="governor_")
    _print_summary(results)
    return 0


def cmd_governor_monthly(args):
    """Governor 专用每月 routine。"""
    _install_signal_handlers()
    routine = _make_routine(args, e2e=False)
    results = routine.run_monthly()
    save_report(results, "governor_monthly")
    state = load_state()
    state["last_governor_monthly"] = datetime.now().isoformat()
    save_state(state, results, prefix="governor_")
    _print_summary(results)
    return 0



def cmd_online_daily(args):
    """在线因子治理每日 routine。"""
    _install_signal_handlers()
    routine = OnlineRoutine(
        governor_db_path=args.db_path,
        pools=args.pools.split(",") if args.pools else None,
        inventory_only=args.inventory,
    )
    results = routine.run_daily()
    save_report(results, "online_daily")
    state = load_state()
    state["last_online_daily"] = datetime.now().isoformat()
    save_state(state, results)
    _print_summary(results)
    return 0


def cmd_online_weekly(args):
    """在线因子治理每周 routine。"""
    _install_signal_handlers()
    routine = OnlineRoutine(
        governor_db_path=args.db_path,
        pools=args.pools.split(",") if args.pools else None,
        inventory_only=args.inventory,
    )
    results = routine.run_weekly()
    save_report(results, "online_weekly")
    state = load_state()
    state["last_online_weekly"] = datetime.now().isoformat()
    save_state(state, results)
    _print_summary(results)
    return 0


def cmd_auto(args):
    """自动运行所有到期的任务。"""
    _install_signal_handlers()
    state = load_state()
    now = datetime.now()
    changed = False

    e2e_routine = _make_routine(args, e2e=True)
    gov_routine = _make_routine(args, e2e=False)

    online_routine = OnlineRoutine(
        governor_db_path=args.db_path,
        pools=args.pools.split(",") if args.pools else None,
        inventory_only=getattr(args, 'inventory', False),
    )

    # ── E2E checks ──
    daily = state.get("last_daily", "")
    if not daily or (now - datetime.fromisoformat(daily)) > THRESHOLDS["daily"]:
        logger.info("=== AUTO: E2E daily routine is due ===")
        results = e2e_routine.run_daily()
        save_report(results, "daily")
        state["last_daily"] = now.isoformat()
        changed = True
    else:
        logger.info("AUTO: Skipping e2e daily (last run < 20h ago)")

    weekly = state.get("last_weekly", "")
    if not weekly or (now - datetime.fromisoformat(weekly)) > THRESHOLDS["weekly"]:
        logger.info("=== AUTO: E2E weekly routine is due ===")
        results = e2e_routine.run_weekly()
        save_report(results, "weekly")
        state["last_weekly"] = now.isoformat()
        changed = True
    else:
        logger.info("AUTO: Skipping e2e weekly (last run < 6 days ago)")

    monthly = state.get("last_monthly", "")
    if not monthly or (now - datetime.fromisoformat(monthly)) > THRESHOLDS["monthly"]:
        logger.info("=== AUTO: E2E monthly routine is due ===")
        results = e2e_routine.run_monthly()
        save_report(results, "monthly")
        state["last_monthly"] = now.isoformat()
        changed = True
    else:
        logger.info("AUTO: Skipping e2e monthly (last run < 25 days ago)")

    # ── Governor-only checks ──
    gov_daily = state.get("last_governor_daily", "")
    if not gov_daily or (now - datetime.fromisoformat(gov_daily)) > THRESHOLDS["daily"]:
        logger.info("=== AUTO: Governor daily routine is due ===")
        results = gov_routine.run_daily()
        save_report(results, "governor_daily")
        state["last_governor_daily"] = now.isoformat()
        changed = True
    else:
        logger.info("AUTO: Skipping governor daily (last run < 20h ago)")

    gov_weekly = state.get("last_governor_weekly", "")
    if not gov_weekly or (now - datetime.fromisoformat(gov_weekly)) > THRESHOLDS["weekly"]:
        logger.info("=== AUTO: Governor weekly routine is due ===")
        results = gov_routine.run_weekly()
        save_report(results, "governor_weekly")
        state["last_governor_weekly"] = now.isoformat()
        changed = True
    else:
        logger.info("AUTO: Skipping governor weekly (last run < 6 days ago)")

    gov_monthly = state.get("last_governor_monthly", "")
    if not gov_monthly or (now - datetime.fromisoformat(gov_monthly)) > THRESHOLDS["monthly"]:
        logger.info("=== AUTO: Governor monthly routine is due ===")
        results = gov_routine.run_monthly()
        save_report(results, "governor_monthly")
        state["last_governor_monthly"] = now.isoformat()
        changed = True
    else:
        logger.info("AUTO: Skipping governor monthly (last run < 25 days ago)")


    # ── Online checks ──
    online_daily = state.get("last_online_daily", "")
    if not online_daily or (now - datetime.fromisoformat(online_daily)) > THRESHOLDS["daily"]:
        logger.info("=== AUTO: Online daily routine is due ===")
        results = online_routine.run_daily()
        save_report(results, "online_daily")
        state["last_online_daily"] = now.isoformat()
        changed = True
    else:
        logger.info("AUTO: Skipping online daily (last run < 20h ago)")

    online_weekly = state.get("last_online_weekly", "")
    if not online_weekly or (now - datetime.fromisoformat(online_weekly)) > THRESHOLDS["weekly"]:
        logger.info("=== AUTO: Online weekly routine is due ===")
        results = online_routine.run_weekly()
        save_report(results, "online_weekly")
        state["last_online_weekly"] = now.isoformat()
        changed = True
    else:
        logger.info("AUTO: Skipping online weekly (last run < 6 days ago)")

    if changed:
        save_state(state)
        logger.info("AUTO: Complete")
    else:
        logger.info("AUTO: Nothing due yet")
    return 0


def cmd_status(args):
    """查看例行程序状态。"""
    sys.path.insert(0, str(REPO_ROOT))
    state = load_state()
    now = datetime.now()

    print("")
    print("=" * 60)
    print("  Routine Status")
    print("  %s" % now.strftime("%Y-%m-%d %H:%M:%S"))
    print("=" * 60)

    # E2E status
    print("\n  ── E2E Routine ──")
    for freq in ["daily", "weekly", "monthly"]:
        last = state.get("last_%s" % freq, "")
        if last:
            last_dt = datetime.fromisoformat(last)
            elapsed = now - last_dt
            due = elapsed > THRESHOLDS[freq]
            status = "DUE" if due else "OK"
            print("    %-10s last=%16s  elapsed=%dd %02dh  [%s]" % (
                freq, last_dt.strftime("%Y-%m-%d %H:%M"),
                elapsed.days, elapsed.seconds // 3600, status))
        else:
            print("    %-10s never run  [DUE]" % freq)

    # Governor status
    print("\n  ── Governor Routine ──")
    for freq in ["daily", "weekly", "monthly"]:
        key = "last_governor_%s" % freq
        last = state.get(key, "")
        if last:
            last_dt = datetime.fromisoformat(last)
            elapsed = now - last_dt
            due = elapsed > THRESHOLDS[freq]
            status = "DUE" if due else "OK"
            print("    %-10s last=%16s  elapsed=%dd %02dh  [%s]" % (
                freq, last_dt.strftime("%Y-%m-%d %H:%M"),
                elapsed.days, elapsed.seconds // 3600, status))
        else:
            print("    %-10s never run  [DUE]" % freq)

    # DB status
    db_exists = os.path.exists(args.db_path)
    zoo_exists = os.path.exists(args.zoo_path)

    # Online status
    print("\n  ── Online Routine ──")
    for freq in ["daily", "weekly"]:
        key = "last_online_%s" % freq
        last = state.get(key, "")
        if last:
            last_dt = datetime.fromisoformat(last)
            elapsed = now - last_dt
            due = elapsed > THRESHOLDS[freq]
            status = "DUE" if due else "OK"
            print("    %-10s last=%16s  elapsed=%dd %02dh  [%s]" % (
                freq, last_dt.strftime("%Y-%m-%d %H:%M"),
                elapsed.days, elapsed.seconds // 3600, status))
        else:
            print("    %-10s never run  [DUE]" % freq)

    print("\n  governor.db: %s (%s)" % ("EXISTS" if db_exists else "NOT FOUND", args.db_path))
    print("  alpha_zoo.db: %s (%s)" % ("EXISTS" if zoo_exists else "NOT FOUND", args.zoo_path))

    if db_exists:
        try:
            from qsearch.governor.governor_db import GovernorDB
            db = GovernorDB(args.db_path)
            db.init_schema()
            conn = db._get_conn().__enter__()
            tables = conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            counts = {}
            for t in tables:
                name = t["name"]
                cnt = conn.execute("SELECT COUNT(*) as c FROM [%s]" % name).fetchone()["c"]
                counts[name] = cnt
            print("\n  DB Tables:")
            for name, cnt in sorted(counts.items()):
                print("    %-25s %d rows" % (name, cnt))
        except Exception as e:
            print("\n  DB read error: %s" % e)

    return 0


def cmd_daemon(args):
    """持续守护模式。"""
    _setup_file_logging(OUTPUT_DIR)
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

        logger.info("Next check in %ds...", interval)
        time.sleep(interval)


def cmd_setup_cron(args):
    """生成 crontab 配置。"""
    scheduler_path = Path(__file__).resolve()
    python_path = sys.executable
    cron_lines = [
        "# Routine Scheduler - auto (9am daily)",
        "0 9 * * * %s -m qsearch.routine auto >> %s/routine_cron.log 2>&1" % (python_path, OUTPUT_DIR),
    ]
    print("\nCrontab entries to add (run `crontab -e`):")
    print("-" * 50)
    print("\n".join(cron_lines))
    print("-" * 50)

    try:
        result = subprocess.run(
            ["crontab", "-l"], capture_output=True, text=True, timeout=5
        )
        existing = result.stdout
        if "Routine Scheduler" in existing:
            print("\n[!] Cron entries already exist (found 'Routine Scheduler' marker)")
        else:
            print("\n[*] No existing routine cron found. Add the entry above.")
    except Exception:
        print("\n[*] Could not read crontab. Add the entry above manually.")
    return 0


# ═══════════════════════════════════════════════════════════════════
#  Argument Parser
# ═══════════════════════════════════════════════════════════════════

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m qsearch.routine",
        description="QSearch Routine Scheduler — 端到端 / Governor 例行调度器",
    )
    parser.add_argument("--db-path", default=str(GOVERNOR_DB_PATH), help="Governor database path")
    parser.add_argument("--zoo-path", default=str(ALPHA_ZOO_PATH), help="AlphaZoo database path")
    parser.add_argument("--data-dir", default=str(DATA_DIR), help="Data directory")
    parser.add_argument("--pools", default=None, help="Comma-separated pool list (default: hs300,csi500,csi1000,csi2000)")
    parser.add_argument("--factors", nargs="*", help="Factor expressions (overrides auto-load)")
    parser.add_argument("--factors-file", help="File with factor expressions (one per line)")

    sub = parser.add_subparsers(dest="command")

    # E2E subcommands
    p = sub.add_parser("daily", help="端到端每日 (Phase 2 + Phase 4 + Layer 7 + Layer 8)")
    p.set_defaults(func=cmd_daily)

    p = sub.add_parser("weekly", help="端到端每周 (daily + Lifecycle + Frontier)")
    p.set_defaults(func=cmd_weekly)

    p = sub.add_parser("monthly", help="端到端每月 (weekly + Regime Atlas + Proposer)")
    p.set_defaults(func=cmd_monthly)

    # Governor-only subcommands
    p = sub.add_parser("governor-daily", help="Governor 专用每日 (Phase 2 + Phase 4)")
    p.set_defaults(func=cmd_governor_daily)

    p = sub.add_parser("governor-weekly", help="Governor 专用每周 (daily + Lifecycle + Frontier)")
    p.set_defaults(func=cmd_governor_weekly)

    p = sub.add_parser("governor-monthly", help="Governor 专用每月 (weekly + Regime Atlas + Proposer)")
    p.set_defaults(func=cmd_governor_monthly)

    # Shared subcommands
    p = sub.add_parser("auto", help="自动运行所有到期任务")
    p.set_defaults(func=cmd_auto)

    p = sub.add_parser("status", help="查看运行状态")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("daemon", help="持续守护模式")
    p.add_argument("--interval", type=int, default=1800, help="Check interval in seconds (default: 1800)")
    p.set_defaults(func=cmd_daemon)


    # Online subcommands
    p = sub.add_parser("online-daily", help="在线因子治理每日 (扫描候选 + 打分排序 + 监控报告)")
    p.set_defaults(func=cmd_online_daily)
    p.add_argument("--inventory", action="store_true", help="仅评估 FACTOR_INVENTORY 因子 (L1+L3)")

    p = sub.add_parser("online-weekly", help="在线因子治理每周 (每日 + 全量快照)")
    p.set_defaults(func=cmd_online_weekly)
    p.add_argument("--inventory", action="store_true", help="仅评估 FACTOR_INVENTORY 因子 (L1+L3)")

    p = sub.add_parser("setup-cron", help="生成 crontab 配置")
    p.set_defaults(func=cmd_setup_cron)

    return parser


def main(argv: list[str] = None):
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 1

    if hasattr(args, "func"):
        return args.func(args)

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
