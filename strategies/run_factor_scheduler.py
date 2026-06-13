#!/usr/bin/env python3
"""Factor Scheduler — 全自动因子健康调度器。

定时任务管道，覆盖日/周/月/季度四个频率:
  每日:  FactorMonitor.check_all()     → 健康状态 + 衰减预警
  每周:  因子衰减报告 + 相关性分析    → 关注列表推送
  每月:  全量 FactorUniverse.build()   → HTML/JSON 大盘更新
  每季:  全面重评估管线                 → pipeline.run()

用法:
  # 手动运行
  python strategies/run_factor_scheduler.py --daily
  python strategies/run_factor_scheduler.py --weekly
  python strategies/run_factor_scheduler.py --monthly
  python strategies/run_factor_scheduler.py --quarterly

  # 全自动（检测上次运行时间后决定执行批次）
  python strategies/run_factor_scheduler.py --auto

  # 持续守护模式
  python strategies/run_factor_scheduler.py --daemon

  # 设置 crontab
  python strategies/run_factor_scheduler.py --setup-cron

输出:
  output/scheduler_state.json  — 保存上次各频次运行时间
  output/monitor_report.json   — 每日健康报告
  output/decay_timeline.json   — 衰减时间线
  output/correlation_report.json — 每周相关性报告
  output/factor_universe.html  — 每月大盘
"""

import argparse
import json
import logging
import os
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("scheduler")

REPO_ROOT = Path(__file__).resolve().parent.parent
STATE_PATH = REPO_ROOT / "output" / "scheduler_state.json"
OUTPUT_DIR = REPO_ROOT / "output"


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
        "last_daily": "",
        "last_weekly": "",
        "last_monthly": "",
        "last_quarterly": "",
    }


def save_state(state: dict):
    ensure_output_dir()
    with open(STATE_PATH, "w") as f:
        json.dump(state, f, indent=2)
    logger.info(f"State saved to {STATE_PATH}")


def run_daily():
    """每日: 健康检查 + 衰减预警。"""
    logger.info("=" * 50)
    logger.info("RUNNING: Daily health check")
    logger.info("=" * 50)

    sys.path.insert(0, str(REPO_ROOT))
    from qsearch.strategy._monitor import FactorMonitor

    monitor = FactorMonitor(
        registry_path=str(OUTPUT_DIR / "factor_registry.json"),
        decay_output=str(OUTPUT_DIR / "decay_timeline.json"),
    )
    report = monitor.check_all()
    monitor.report(report)
    monitor.save_report(str(OUTPUT_DIR / "monitor_report.json"))
    logger.info(f"Daily check complete: {report.healthy} healthy, "
                f"{len(report.need_attention)} need attention")

    # Print actionable
    if report.need_attention:
        logger.warning(f"Factors needing attention ({len(report.need_attention)}):")
        for h in report.need_attention[:10]:
            logger.warning(f"  {h.name:<30s} {h.status:<10s} sharpe={h.sharpe:+.3f}")


def run_weekly():
    """每周: 衰减报告 + 相关性分析。"""
    logger.info("=" * 50)
    logger.info("RUNNING: Weekly analysis")
    logger.info("=" * 50)

    # First run daily
    run_daily()

    # Correlation analysis
    sys.path.insert(0, str(REPO_ROOT))
    from qsearch.strategy._correlation import FactorCorrelation

    fc = FactorCorrelation(
        registry_path=str(OUTPUT_DIR / "factor_registry.json"),
    )
    fc.build()
    fc.show_report(top_n=15)
    fc.save_report(str(OUTPUT_DIR / "correlation_report.json"))
    logger.info("Weekly correlation analysis complete")


def run_monthly():
    """每月: 全量 FactorUniverse 大盘更新。"""
    logger.info("=" * 50)
    logger.info("RUNNING: Monthly universe rebuild")
    logger.info("=" * 50)

    # First run weekly
    run_weekly()

    sys.path.insert(0, str(REPO_ROOT))
    from qsearch.strategy._universe import FactorUniverse

    u = FactorUniverse(
        registry_path=str(OUTPUT_DIR / "factor_registry.json"),
        master_yaml=str(REPO_ROOT / "strategies" / "factors_master.yaml"),
    )
    u.build()
    u.summary()
    u.export_html(str(OUTPUT_DIR / "factor_universe.html"))
    u.export_json(str(OUTPUT_DIR / "factor_universe.json"))
    logger.info("Monthly universe rebuild complete")


def run_quarterly():
    """每季: 全面重评估管线。"""
    logger.info("=" * 50)
    logger.info("RUNNING: Quarterly full re-evaluation pipeline")
    logger.info("=" * 50)

    # First run monthly
    run_monthly()

    # Run the dashboard pipeline
    sys.path.insert(0, str(REPO_ROOT))
    from qsearch.strategy._pipeline import MultiPoolPipeline
    from qsearch.strategy._pipeline import EvalConfig

    pipeline = MultiPoolPipeline()
    remaining_configs = [
        EvalConfig("csi1000", 5, "短期"),
        EvalConfig("csi1000", 20, "中期"),
        EvalConfig("csi1000", 60, "长期"),
        EvalConfig("sz50", 5, "短期"),
        EvalConfig("sz50", 20, "中期"),
        EvalConfig("sz50", 60, "长期"),
    ]
    pipeline.configure(remaining_configs)
    pipeline.discover(yaml_path=str(REPO_ROOT / "strategies" / "factors_master.yaml"))

    total_pending = sum(len(p) for p in pipeline.pending_map.values())
    logger.info(f"Pending evaluations: {total_pending}")
    if total_pending > 0:
        pipeline.run(fast_mode=False, force_oos=False, verbose=False)
        pipeline.report()
        pipeline.save_report(str(OUTPUT_DIR / "pipeline_quarterly_report.json"))
    logger.info("Quarterly pipeline complete")

def run_tier_pipeline():
    """运行 TierPipeline 四层因子晋升/降级管道。
    
    执行顺序:
      1. evaluate_pending()    — L4→L3 单 pool 快速评估
      2. promote_watch()       — L3→L2 跨池验证
      3. validate_candidate()  — L2→L1 regime + 时序验证
      4. check_decay_and_demote() — 衰减监控与自动降级
      5. clean_degenerate_factors() — 清理退化因子
      6. report()              — 打印分层报告
    """
    from qsearch.strategy._tier_pipeline import TierPipeline

    pipeline = TierPipeline()
    try:
        logger.info("=" * 60)
        logger.info("TIER PIPELINE START")
        logger.info("=" * 60)

        # Step 1: L4 -> L3
        logger.info("[Tier] Phase 1: evaluate_pending (L4→L3)")
        n_promoted_to_l3 = 0
        for pool in ["csi500", "hs300", "csi1000"]:
            result = pipeline.evaluate_pending(pool=pool, batch_size=20, fast_mode=True)
            n_promoted_to_l3 += len(result)
        logger.info("[Tier] Phase 1 complete: %d promoted to L3", n_promoted_to_l3)

        # Step 2: L3 -> L2 (cross-pool)
        logger.info("[Tier] Phase 2: promote_watch (L3→L2)")
        n_promoted_to_l2 = len(pipeline.promote_watch(fast_mode=True))
        logger.info("[Tier] Phase 2 complete: %d promoted to L2", n_promoted_to_l2)

        # Step 2b: also run on extended pools
        n_promoted_to_l2_ext = len(pipeline.promote_watch(
            pools=["csi2000", "sz50"], fast_mode=True))
        logger.info("[Tier] Phase 2b (extended pools): %d promoted to L2", n_promoted_to_l2_ext)

        # Step 3: L2 -> L1
        logger.info("[Tier] Phase 3: validate_candidate (L2→L1)")
        n_promoted_to_l1 = len(pipeline.validate_candidate())
        logger.info("[Tier] Phase 3 complete: %d promoted to L1", n_promoted_to_l1)

        # Step 4: decay check and demotion
        logger.info("[Tier] Phase 4: check_decay_and_demote")
        demotion_result = pipeline.check_decay_and_demote()
        for key, names in demotion_result.items():
            if names:
                logger.info("[Tier]   %s: %s", key, names)
        logger.info("[Tier] Phase 4 complete")

        # Step 5: clean degenerate factors
        logger.info("[Tier] Phase 5: clean_degenerate_factors")
        n_cleaned = pipeline.clean_degenerate_factors()
        logger.info("[Tier] Phase 5 complete: %d degenerate factors cleaned", n_cleaned)

        # Step 6: report
        logger.info("[Tier] Phase 6: report")
        report = pipeline.report()
        pipeline.save_report(str(OUTPUT_DIR / "tier_pipeline_report.json"))

        logger.info("=" * 60)
        logger.info("TIER PIPELINE COMPLETE")
        logger.info("=" * 60)
        return report
    finally:
        pipeline.close()





def run_auto():
    """自动运行所有到期的任务。"""
    state = load_state()
    now = datetime.now()
    changed = False

    daily = state.get("last_daily", "")
    if not daily or (now - datetime.fromisoformat(daily)) > timedelta(hours=20):
        run_daily()
        state["last_daily"] = now.isoformat()
        changed = True
    else:
        logger.info("Skipping daily (last run < 20h ago)")

    weekly = state.get("last_weekly", "")
    if not weekly or (now - datetime.fromisoformat(weekly)) > timedelta(days=6):
        run_weekly()
        state["last_weekly"] = now.isoformat()
        changed = True
    else:
        logger.info("Skipping weekly (last run < 6 days ago)")

    monthly = state.get("last_monthly", "")
    if not monthly or (now - datetime.fromisoformat(monthly)) > timedelta(days=25):
        run_monthly()
        state["last_monthly"] = now.isoformat()
        changed = True
    else:
        logger.info("Skipping monthly (last run < 25 days ago)")

    quarterly = state.get("last_quarterly", "")
    if not quarterly or (now - datetime.fromisoformat(quarterly)) > timedelta(days=80):
        run_quarterly()
        state["last_quarterly"] = now.isoformat()
        changed = True
    else:
        logger.info("Skipping quarterly (last run < 80 days ago)")

    if changed:
        save_state(state)
        logger.info("Auto run complete")
    else:
        logger.info("Nothing due yet")


def setup_cron():
    """设置 crontab 定时任务。"""
    scheduler_path = Path(__file__).resolve()
    python_path = sys.executable
    cron_lines = [
        f"# Factor Scheduler - daily health check",
        f"0 9 * * * {python_path} {scheduler_path} --auto >> {OUTPUT_DIR}/scheduler.log 2>&1",
        f"",
        f"# Factor Scheduler - weekly report (Sunday 10:00)",
        f"0 10 * * 0 {python_path} {scheduler_path} --weekly >> {OUTPUT_DIR}/scheduler.log 2>&1",
        f"",
        f"# Factor Scheduler - monthly rebuild (1st day 11:00)",
        f"0 11 1 * * {python_path} {scheduler_path} --monthly >> {OUTPUT_DIR}/scheduler.log 2>&1",
    ]
    print("\nCrontab entries to add (run `crontab -e`):")
    print("-" * 50)
    print("\n".join(cron_lines))
    print("-" * 50)

    # Optionally auto-add
    try:
        result = subprocess.run(
            ["crontab", "-l"],
            capture_output=True, text=True, timeout=5
        )
        existing = result.stdout
        if "Factor Scheduler" in existing:
            print("\n[!] Cron entries already exist (found 'Factor Scheduler' marker)")
        else:
            print("\n[*] No existing scheduler cron found. Add the entries above.")
    except Exception:
        print("\n[*] Could not read crontab. Add the entries above manually.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="因子调度器")
    parser.add_argument("--daily", action="store_true", help="每日健康检查")
    parser.add_argument("--weekly", action="store_true", help="每周分析")
    parser.add_argument("--monthly", action="store_true", help="每月大盘重建")
    parser.add_argument("--quarterly", action="store_true", help="全面重评估")
    parser.add_argument("--tier", action="store_true", help="TierPipeline 四层因子晋升/降级")
    parser.add_argument("--auto", action="store_true", help="自动运行所有到期任务")
    parser.add_argument("--setup-cron", action="store_true", help="生成 crontab 配置")
    parser.add_argument("--daemon", action="store_true", help="持续守护模式（每30分钟检查）")

    args = parser.parse_args()

    if args.setup_cron:
        setup_cron()
    elif args.daemon:
        import time
        logger.info("Daemon mode started (check interval: 30min)")
        while True:
            run_auto()
            time.sleep(1800)
    elif args.auto:
        run_auto()
    elif args.daily:
        run_daily()
    elif args.weekly:
        run_weekly()
    elif args.monthly:
        run_monthly()
    elif args.tier:
        run_tier_pipeline()
    elif args.quarterly:
        run_quarterly()
    else:
        # Default: run auto
        run_auto()
