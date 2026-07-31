"""
main.py — Tier Pipeline CLI (delegates to governor/main.py)

统一 CLI 入口，所有 tier 子命令委托给 qsearch.governor.main。
用法与 qsearch.governor.main tier 子命令一致:

    python -m qsearch.pipeline.governor.main status
    python -m qsearch.pipeline.governor.main evaluate --pool csi500 --batch-size 50
    python -m qsearch.pipeline.governor.main promote --pools csi500,hs300,csi1000
    python -m qsearch.pipeline.governor.main validate --pool hs300
    python -m qsearch.pipeline.governor.main demote
    python -m qsearch.pipeline.governor.main rebuild [--dry-run]
    python -m qsearch.pipeline.governor.main report [--output FACTOR_INVENTORY.md]
    python -m qsearch.pipeline.governor.main routine <daily|weekly|monthly|status>
"""

import argparse
import logging
import os
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("tier_pipeline")


def cmd_status(args):
    from qsearch.strategy._tier_pipeline import TierPipeline
    pipeline = TierPipeline(db_path=args.db_path)
    pipeline.report()
    pipeline.close()
    return 0


def cmd_evaluate(args):
    from qsearch.strategy._tier_pipeline import TierPipeline
    pipeline = TierPipeline(db_path=args.db_path)
    promoted = pipeline.evaluate_pending(
        pool=args.pool,
        batch_size=args.batch_size,
        fast_mode=not args.full_eval,
    )
    print(f"\nPromoted to L3: {len(promoted)} factors")
    for name in promoted:
        print(f"  ✅ {name}")
    pipeline.close()
    return 0


def cmd_promote(args):
    from qsearch.strategy._tier_pipeline import TierPipeline
    pipeline = TierPipeline(db_path=args.db_path)
    pools = args.pools.split(",") if args.pools else None
    promoted = pipeline.promote_watch(pools=pools)
    print(f"\nPromoted to L2: {len(promoted)} factors")
    for name in promoted:
        print(f"  ✅ {name}")
    pipeline.close()
    return 0


def cmd_validate(args):
    from qsearch.strategy._tier_pipeline import TierPipeline
    pipeline = TierPipeline(db_path=args.db_path)
    promoted = pipeline.validate_candidate(pool=args.pool)
    print(f"\nPromoted to L1: {len(promoted)} factors")
    for name in promoted:
        print(f"  ✅ {name}")
    pipeline.close()
    return 0


def cmd_demote(args):
    from qsearch.strategy._tier_pipeline import TierPipeline
    pipeline = TierPipeline(db_path=args.db_path)
    result = pipeline.check_decay_and_demote(pool=args.pool)
    print(f"\nDemotion results:")
    for key, names in result.items():
        print(f"  {key}: {len(names)}")
        for name in names:
            print(f"    ⬇️  {name}")
    pipeline.close()
    return 0


def cmd_rebuild(args):
    """Rebuild all factor tiers from real momentum_entries data."""
    _root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    if _root not in sys.path:
        sys.path.insert(0, _root)
    from scripts.rebuild_tiers import rebuild
    result = rebuild(db_path=args.db_path, dry_run=args.dry_run)
    print(f"\nTier rebuild complete:")
    for tier, count in sorted(result.items()):
        print(f"  {tier}: {count}")
    return 0


def cmd_report(args):
    """Generate FACTOR_INVENTORY.md report."""
    _root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    if _root not in sys.path:
        sys.path.insert(0, _root)
    from scripts.generate_inventory_report import generate_report
    path = generate_report(db_path=args.db_path, output_path=args.output)
    print(f"Report saved to {path}")
    return 0


def cmd_routine(args):
    """Run daily/weekly/monthly tier routine."""
    from scripts.run_tier_routine import main as routine_main
    # Rebuild argv for run_tier_routine
    routine_argv = [sys.argv[0], "--db-path", args.db_path, args.routine_cmd]
    if args.routine_cmd == "weekly":
        routine_argv.extend(["--pool", args.pool, "--batch-size", str(args.batch_size), "--pools", args.pools])
    elif args.routine_cmd in ("daily", "monthly"):
        routine_argv.extend(["--pool", args.pool])
    sys.argv = routine_argv
    return routine_main()


def build_parser():
    parser = argparse.ArgumentParser(
        prog="tier-pipeline",
        description="四层因子分层评估管线",
    )
    parser.add_argument("--db-path", default="governor.db", help="Governor database path")

    sub = parser.add_subparsers(dest="command")

    # status
    s = sub.add_parser("status", help="查看分层状态")
    s.set_defaults(func=cmd_status)

    # evaluate
    e = sub.add_parser("evaluate", help="评估 L4 库存因子 → L3")
    e.add_argument("--pool", default="csi500", help="评估 pool")
    e.add_argument("--batch-size", type=int, default=50, help="每批处理数量")
    e.add_argument("--full-eval", action="store_true", help="完整评估（非快速模式）")
    e.set_defaults(func=cmd_evaluate)

    # promote
    p = sub.add_parser("promote", help="跨池验证 L3→L2")
    p.add_argument("--pools", default=None, help="逗号分隔的 pool 列表")
    p.set_defaults(func=cmd_promote)

    # validate
    v = sub.add_parser("validate", help="Regime+时序验证 L2→L1")
    v.add_argument("--pool", default="hs300", help="验证 pool")
    v.set_defaults(func=cmd_validate)

    # demote
    d = sub.add_parser("demote", help="检查衰减并自动降级")
    d.add_argument("--pool", default="hs300", help="检查 pool")
    d.set_defaults(func=cmd_demote)

    # rebuild
    r = sub.add_parser("rebuild", help="从 momentum_entries 重建因子分层")
    r.add_argument("--dry-run", action="store_true", help="仅预览，不写入数据库")
    r.set_defaults(func=cmd_rebuild)

    # report
    rp = sub.add_parser("report", help="生成 FACTOR_INVENTORY.md 库存报告")
    rp.add_argument("--output", default="FACTOR_INVENTORY.md", help="输出路径")
    rp.set_defaults(func=cmd_report)

    # routine
    rt = sub.add_parser("routine", help="运行日常/每周/每月运营管线")
    rt.add_argument("routine_cmd", choices=["daily", "weekly", "monthly", "status"],
                    help="运营管线子命令")
    rt.add_argument("--pool", default="csi500", help="目标 pool")
    rt.add_argument("--batch-size", type=int, default=50, help="批量大小")
    rt.add_argument("--pools", default="csi500,hs300,csi1000", help="跨池列表")
    rt.set_defaults(func=cmd_routine)

    return parser


def main(argv=None):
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
