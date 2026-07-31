#!/usr/bin/env python3
"""tier.py — 因子分层 CLI。

用法:
    python -m qsearch.cli tier <subcommand> [options]

子命令:
    summary             打印分层总览
    report              生成完整分层报告
    evaluate-pending    L4→L3 单 pool 快速评估
    promote-watch       L3→L2 跨池验证
    validate-candidate  L2→L1 regime + 时序验证
    check-decay         检查衰减并自动降级
    clean-degenerate    清理退化因子
    generate-report     生成 FACTOR_INVENTORY.md
"""

import argparse
import logging
import os
import sys

logger = logging.getLogger(__name__)


def summary(args):
    """打印分层总览。"""
    from qsearch.strategy._tier import DBTierQuery
    q = DBTierQuery(db_path=args.db_path)
    s = q.summary()
    print("=" * 60)
    print("  因子分层总览")
    print("=" * 60)
    for t in ["L1", "L2", "L3", "L4", "DEPRECATED"]:
        print(f"  {t:<12s}: {s.get(t, 0):>4}")
    print(f"  {'total':<12s}: {s['total']:>4}")
    q.close()


def report(args):
    """生成完整分层报告。"""
    from qsearch.strategy._tier_pipeline import TierPipeline
    p = TierPipeline(db_path=args.db_path)
    p.report()
    p.close()


def evaluate_pending(args):
    """L4→L3 单 pool 快速评估。"""
    from qsearch.strategy._tier_pipeline import TierPipeline
    p = TierPipeline(db_path=args.db_path)
    promoted = p.evaluate_pending(
        pool=args.pool, horizon=args.horizon,
        batch_size=args.batch_size, fast_mode=args.fast_mode,
    )
    logger.info(f"Promoted to L3: {len(promoted)}")
    for name in promoted[:20]:
        print(f"  {name}")
    if len(promoted) > 20:
        print(f"  ... and {len(promoted) - 20} more")
    p.close()


def promote_watch(args):
    """L3→L2 跨池验证。"""
    from qsearch.strategy._tier_pipeline import TierPipeline
    p = TierPipeline(db_path=args.db_path)
    pools = args.pools.split(",") if args.pools else None
    factor_ids = [int(x) for x in args.factor_ids.split(",")] if args.factor_ids else None
    promoted = p.promote_watch(
        pools=pools, fast_mode=args.fast_mode,
        factor_ids=factor_ids,
    )
    logger.info(f"Promoted to L2: {len(promoted)}")
    for name in promoted[:20]:
        print(f"  {name}")
    if len(promoted) > 20:
        print(f"  ... and {len(promoted) - 20} more")
    p.close()


def validate_candidate(args):
    """L2→L1 regime + 时序验证。"""
    from qsearch.strategy._tier_pipeline import TierPipeline
    p = TierPipeline(db_path=args.db_path)
    promoted = p.validate_candidate(pool=args.pool)
    logger.info(f"Promoted to L1: {len(promoted)}")
    for name in promoted[:20]:
        print(f"  {name}")
    p.close()


def check_decay(args):
    """检查衰减并自动降级。"""
    from qsearch.strategy._tier_pipeline import TierPipeline
    p = TierPipeline(db_path=args.db_path)
    result = p.check_decay_and_demote(pool=args.pool)
    print(f"  L1→L2 demoted: {len(result['demoted_l1_to_l2'])}")
    for name in result["demoted_l1_to_l2"][:10]:
        print(f"    {name}")
    print(f"  L2→L3 demoted: {len(result['demoted_l2_to_l3'])}")
    for name in result["demoted_l2_to_l3"][:10]:
        print(f"    {name}")
    print(f"  DEPRECATED: {len(result['demoted_to_deprecated'])}")
    for name in result["demoted_to_deprecated"][:10]:
        print(f"    {name}")
    p.close()


def clean_degenerate(args):
    """清理退化因子。"""
    from qsearch.strategy._tier_pipeline import TierPipeline
    p = TierPipeline(db_path=args.db_path)
    n = p.clean_degenerate_factors(min_ic_days=args.min_days)
    logger.info(f"Cleaned {n} degenerate factors")
    p.close()


def generate_report(args):
    """生成 FACTOR_INVENTORY.md。"""
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from scripts.generate_inventory_report import generate_report as gen
    output = gen(db_path=args.db_path, output_path=args.output)
    logger.info(f"Report generated: {output}")


def main():
    parser = argparse.ArgumentParser(description="因子分层 CLI")
    parser.add_argument("--db-path", default="governor.db", help="Governor database path")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")

    subparsers = parser.add_subparsers(dest="command", help="子命令")

    # summary
    subparsers.add_parser("summary", help="打印分层总览")

    # report
    subparsers.add_parser("report", help="生成完整分层报告")

    # evaluate-pending
    p_eval = subparsers.add_parser("evaluate-pending", help="L4→L3 评估")
    p_eval.add_argument("--pool", default="csi500")
    p_eval.add_argument("--horizon", type=int, default=5)
    p_eval.add_argument("--batch-size", type=int, default=50)
    p_eval.add_argument("--fast-mode", action="store_true", default=True)

    # promote-watch
    p_prom = subparsers.add_parser("promote-watch", help="L3→L2 跨池验证")
    p_prom.add_argument("--pools", default=None, help="逗号分隔的 pool 列表")
    p_prom.add_argument("--fast-mode", action="store_true", default=True)
    p_prom.add_argument("--factor-ids", default=None, help="逗号分隔的 factor_id 列表")

    # validate-candidate
    p_val = subparsers.add_parser("validate-candidate", help="L2→L1 验证")
    p_val.add_argument("--pool", default="hs300")

    # check-decay
    p_decay = subparsers.add_parser("check-decay", help="检查衰减并降级")
    p_decay.add_argument("--pool", default="hs300")

    # clean-degenerate
    p_clean = subparsers.add_parser("clean-degenerate", help="清理退化因子")
    p_clean.add_argument("--min-days", type=int, default=30)

    # generate-report
    p_report = subparsers.add_parser("generate-report", help="生成 FACTOR_INVENTORY.md")
    p_report.add_argument("--output", default="FACTOR_INVENTORY.md")

    args = parser.parse_args()

    if args.verbose:
        logging.basicConfig(level=logging.INFO)

    if args.command == "summary":
        summary(args)
    elif args.command == "report":
        report(args)
    elif args.command == "evaluate-pending":
        evaluate_pending(args)
    elif args.command == "promote-watch":
        promote_watch(args)
    elif args.command == "validate-candidate":
        validate_candidate(args)
    elif args.command == "check-decay":
        check_decay(args)
    elif args.command == "clean-degenerate":
        clean_degenerate(args)
    elif args.command == "generate-report":
        generate_report(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
