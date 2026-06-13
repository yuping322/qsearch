"""
main.py — Tier Pipeline CLI

四层因子分层评估管线的命令行入口。
用法:
    python -m qsearch.pipeline.governor.main tier status
    python -m qsearch.pipeline.governor.main tier evaluate --pool csi500 --batch-size 50
    python -m qsearch.pipeline.governor.main tier promote --pools csi500,hs300,csi1000
    python -m qsearch.pipeline.governor.main tier validate --pool hs300
    python -m qsearch.pipeline.governor.main tier demote
"""

import argparse
import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("tier_pipeline")


def cmd_tier_status(args):
    from qsearch.strategy._tier_pipeline import TierPipeline
    pipeline = TierPipeline(db_path=args.db_path)
    pipeline.report()
    pipeline.close()
    return 0


def cmd_tier_evaluate(args):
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


def cmd_tier_promote(args):
    from qsearch.strategy._tier_pipeline import TierPipeline
    pipeline = TierPipeline(db_path=args.db_path)
    pools = args.pools.split(",") if args.pools else None
    promoted = pipeline.promote_watch(pools=pools)
    print(f"\nPromoted to L2: {len(promoted)} factors")
    for name in promoted:
        print(f"  ✅ {name}")
    pipeline.close()
    return 0


def cmd_tier_validate(args):
    from qsearch.strategy._tier_pipeline import TierPipeline
    pipeline = TierPipeline(db_path=args.db_path)
    promoted = pipeline.validate_candidate(pool=args.pool)
    print(f"\nPromoted to L1: {len(promoted)} factors")
    for name in promoted:
        print(f"  ✅ {name}")
    pipeline.close()
    return 0


def cmd_tier_demote(args):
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


def build_parser():
    parser = argparse.ArgumentParser(
        prog="tier-pipeline",
        description="四层因子分层评估管线",
    )
    parser.add_argument("--db-path", default="governor.db", help="Governor database path")

    sub = parser.add_subparsers(dest="command")

    # tier
    tier = sub.add_parser("tier", help="因子分层管理")
    tier_sub = tier.add_subparsers(dest="tier_cmd")

    # tier status
    ts = tier_sub.add_parser("status", help="查看分层状态")
    ts.set_defaults(func=cmd_tier_status)

    # tier evaluate
    te = tier_sub.add_parser("evaluate", help="评估 L4 库存因子")
    te.add_argument("--pool", default="csi500", help="评估 pool")
    te.add_argument("--batch-size", type=int, default=50, help="每批处理数量")
    te.add_argument("--full-eval", action="store_true", help="完整评估（非快速模式）")
    te.set_defaults(func=cmd_tier_evaluate)

    # tier promote
    tp = tier_sub.add_parser("promote", help="跨池验证 L3→L2")
    tp.add_argument("--pools", default=None, help="逗号分隔的 pool 列表")
    tp.set_defaults(func=cmd_tier_promote)

    # tier validate
    tv = tier_sub.add_parser("validate", help="Regime+时序验证 L2→L1")
    tv.add_argument("--pool", default="hs300", help="验证 pool")
    tv.set_defaults(func=cmd_tier_validate)

    # tier demote
    td = tier_sub.add_parser("demote", help="检查衰减并自动降级")
    td.add_argument("--pool", default="hs300", help="检查 pool")
    td.set_defaults(func=cmd_tier_demote)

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
