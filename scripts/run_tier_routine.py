#!/usr/bin/env python3
"""Tier Routine Orchestrator — 因子分层日常/每周/每月运营管线

Usage:
    # 每日衰减检查
    python scripts/run_tier_routine.py daily [--pool hs300] [--db-path governor.db]
    
    # 每周批量评估 L4 → L3 → L2
    python scripts/run_tier_routine.py weekly [--pool csi500] [--batch-size 50] [--db-path governor.db]
    
    # 每月全面重评估 + 归档
    python scripts/run_tier_routine.py monthly [--pool hs300] [--db-path governor.db]
    
    # 查看当前状态简报
    python scripts/run_tier_routine.py status [--db-path governor.db]
"""

import argparse
import logging
import os
import sys
from datetime import datetime

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("tier_routine")


def _get_pipeline(db_path: str):
    """Get a TierPipeline instance."""
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from qsearch.strategy._tier_pipeline import TierPipeline
    return TierPipeline(db_path=db_path)


def cmd_daily(args):
    """每日运营：衰减检查 + 自动降级"""
    sep = "=" * 60
    print(f"\n{sep}")
    print(f"  Daily Tier Routine — {datetime.now().isoformat()}")
    print(f"{sep}\n")

    pipeline = _get_pipeline(args.db_path)

    # 1. 检查衰减并自动降级
    logger.info("Checking decay and demoting...")
    result = pipeline.check_decay_and_demote(pool=args.pool)

    total_demoted = sum(len(v) for v in result.values())
    if total_demoted > 0:
        print(f"\n  Demoted {total_demoted} factors:")
        for key, names in result.items():
            if names:
                print(f"    {key} ({len(names)}):")
                for name in names[:10]:
                    print(f"      - {name}")
                if len(names) > 10:
                    print(f"      ... and {len(names)-10} more")
    else:
        print("  No factors needed demotion today.")

    # 2. 打印当前分布
    summary = pipeline.get_tier_summary()
    print(f"\n  Current distribution:")
    for t in ["L1", "L2", "L3", "L4", "DEPRECATED"]:
        print(f"    {t}: {summary.get(t, 0)}")

    pipeline.close()
    print(f"\n{sep}")
    print(f"  Daily routine complete.")
    print(f"{sep}")
    return 0


def cmd_weekly(args):
    """每周运营：L4 批量评估 + L3→L2 晋升检查"""
    sep = "=" * 60
    print(f"\n{sep}")
    print(f"  Weekly Tier Routine — {datetime.now().isoformat()}")
    print(f"{sep}\n")

    pipeline = _get_pipeline(args.db_path)

    # Phase 1: 评估 L4 库存因子
    logger.info(f"Phase 1: Evaluating L4 factors on {args.pool} (batch={args.batch_size})...")
    promoted_l3 = pipeline.evaluate_pending(
        pool=args.pool,
        batch_size=args.batch_size,
        fast_mode=True,
    )
    print(f"\n  L4 → L3: {len(promoted_l3)} factors promoted")
    for name in promoted_l3[:10]:
        print(f"    + {name}")
    if len(promoted_l3) > 10:
        print(f"    ... and {len(promoted_l3)-10} more")

    # Phase 2: 跨池验证 L3→L2
    logger.info("Phase 2: Cross-pool validating L3 factors...")
    l3_count = len(pipeline.get_factors_by_tier("L3"))
    if l3_count > 0:
        promoted_l2 = pipeline.promote_watch(
            pools=args.pools.split(",") if args.pools else None,
            fast_mode=True,
        )
        print(f"\n  L3 → L2: {len(promoted_l2)} factors promoted")
        for name in promoted_l2[:10]:
            print(f"    + {name}")
        if len(promoted_l2) > 10:
            print(f"    ... and {len(promoted_l2)-10} more")
    else:
        print("  No L3 factors to promote.")

    # Phase 3: 打印当前分布
    summary = pipeline.get_tier_summary()
    print(f"\n  Updated distribution:")
    for t in ["L1", "L2", "L3", "L4", "DEPRECATED"]:
        print(f"    {t}: {summary.get(t, 0)}")

    pipeline.close()
    print(f"\n{sep}")
    print(f"  Weekly routine complete.")
    print(f"{sep}")
    return 0


def cmd_monthly(args):
    """每月运营：全面重新评估 L2 + 归档沉默 L3 + 清理退化因子"""
    sep = "=" * 60
    print(f"\n{sep}")
    print(f"  Monthly Tier Routine — {datetime.now().isoformat()}")
    print(f"{sep}\n")

    pipeline = _get_pipeline(args.db_path)

    # Phase 1: 时序验证 L2→L1
    logger.info("Phase 1: Validating L2 candidates for L1 promotion...")
    promoted_l1 = pipeline.validate_candidate(pool=args.pool)
    print(f"\n  L2 → L1: {len(promoted_l1)} factors promoted")
    for name in promoted_l1:
        print(f"    + {name}")

    # Phase 2: 清理退化因子（无有效 IC 数据的）
    logger.info("Phase 2: Cleaning degenerate factors...")
    removed = pipeline.clean_degenerate_factors(min_ic_days=30)
    print(f"\n  Degenerate factors removed: {removed}")

    # Phase 3: 检查 L3 沉默因子 → L4
    logger.info("Phase 3: Checking stale L3 factors...")
    result = pipeline.check_decay_and_demote(pool=args.pool)
    total_staled = len(result.get("demoted_l3_to_l4", []))
    print(f"\n  Stale L3 → L4: {total_staled} factors")

    # Phase 4: 打印完整报告
    print(f"\n  Final distribution:")
    summary = pipeline.get_tier_summary()
    for t in ["L1", "L2", "L3", "L4", "DEPRECATED"]:
        print(f"    {t}: {summary.get(t, 0)}")

    pipeline.close()
    print(f"\n{sep}")
    print(f"  Monthly routine complete.")
    print(f"{sep}")
    return 0


def cmd_status(args):
    """查看当前分层状态简报"""
    pipeline = _get_pipeline(args.db_path)
    pipeline.report()

    # 额外的 IC 统计数据
    report = pipeline.get_tier_summary_with_stats()
    print(f"\n  IC Statistics:")
    for tier in ["L1", "L2", "L3", "L4", "DEPRECATED"]:
        cnt = report.get(tier, 0)
        if cnt:
            ic_entries = report.get(f"{tier}_ic_entries", 0)
            mean_ic = report.get(f"{tier}_mean_ic", 0)
            mean_abs_ic = report.get(f"{tier}_mean_abs_ic", 0)
            print(f"    {tier}: {cnt} factors, {ic_entries} IC entries, mean_IC={mean_ic:+.6f}, mean_abs_IC={mean_abs_ic:.6f}")

    pipeline.close()
    return 0


def build_parser():
    parser = argparse.ArgumentParser(
        prog="run_tier_routine",
        description="因子分层日常/每周/每月运营管线",
    )
    parser.add_argument("--db-path", default="governor.db", help="Governor database path")

    sub = parser.add_subparsers(dest="command")

    daily = sub.add_parser("daily", help="每日衰减检查 + 自动降级")
    daily.add_argument("--pool", default="hs300", help="检查 pool")
    daily.set_defaults(func=cmd_daily)

    weekly = sub.add_parser("weekly", help="每周批量评估 L4→L3→L2")
    weekly.add_argument("--pool", default="csi500", help="评估 pool")
    weekly.add_argument("--batch-size", type=int, default=50, help="每批处理数量")
    weekly.add_argument("--pools", default="csi500,hs300,csi1000", help="跨池验证 pool 列表（逗号分隔）")
    weekly.set_defaults(func=cmd_weekly)

    monthly = sub.add_parser("monthly", help="每月全面重评估 + 归档")
    monthly.add_argument("--pool", default="hs300", help="验证 pool")
    monthly.set_defaults(func=cmd_monthly)

    status = sub.add_parser("status", help="查看当前分层状态")
    status.set_defaults(func=cmd_status)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return 1

    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
