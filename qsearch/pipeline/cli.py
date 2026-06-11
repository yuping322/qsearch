#!/usr/bin/env python3
"""
QuantGPT Pipeline CLI — 统一入口

mine  — 挖掘（搜索/评估/分析计算）
merge — 合入主库
push  — 推送到云端

用法:
  python -m qsearch.pipeline.cli mine   formula --expr "rank(close)" --pool hs300
  python -m qsearch.pipeline.cli mine   hypothesis --spec spec.json
  python -m qsearch.pipeline.cli mine   ga --pool csi500
  python -m qsearch.pipeline.cli merge  db exp6.db minimal_v23.db
  python -m qsearch.pipeline.cli merge  seeds --dir runs/latest
  python -m qsearch.pipeline.cli push   top --k 10
  python -m qsearch.pipeline.cli push   daily
"""

import argparse
import logging
import os
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

logger = logging.getLogger("pipeline.cli")


def _setup_logging(level: str = "INFO"):
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )


# ═══════════════════════════════════════════════════════════════
#  共享参数
# ═══════════════════════════════════════════════════════════════

def add_shared(parser: argparse.ArgumentParser):
    parser.add_argument("--zoo", default="alpha_zoo.db", help="目标 alpha_zoo DB 路径")
    parser.add_argument("--log-level", default="INFO", help="日志级别")
    parser.add_argument("--pools", default="", help="股票池列表，逗号分隔 (如 hs300,csi500)")
    parser.add_argument("--horizons", default="", help="预测周期列表，逗号分隔 (如 5,10,20)")


def parse_pools(s: str) -> list[str]:
    return [p.strip() for p in s.split(",") if p.strip()] if s else []


def parse_horizons(s: str) -> list[int]:
    return [int(h.strip()) for h in s.split(",") if h.strip().isdigit()] if s else []


# ═══════════════════════════════════════════════════════════════
#  mine 子命令
# ═══════════════════════════════════════════════════════════════

def register_mine(sub: argparse.ArgumentParser):
    subs = sub.add_subparsers(dest="mine_cmd")

    # mine:formula — 单公式评估
    p = subs.add_parser("formula", help="评估单条因子公式并写 alpha_zoo")
    add_shared(p)
    p.add_argument("--expr", "-e", required=True, help="因子表达式")
    p.add_argument("--pool", default="hs300", help="股票池")
    p.add_argument("--horizon", type=int, default=5, help="预测周期")
    p.add_argument("--fast", action="store_true", help="快速模式(跳过 LLM/OOS)")
    p.set_defaults(func=cmd_mine_formula)

    # mine:hypothesis — 假设测试
    p = subs.add_parser("hypothesis", help="跑假设测试管线")
    add_shared(p)
    p.add_argument("--spec", default="", help="假设规格 JSON 路径")
    p.set_defaults(func=cmd_mine_hypothesis)

    # mine:ga — GA 搜索
    p = subs.add_parser("ga", help="GA 因子搜索")
    add_shared(p)
    p.add_argument("--pool", default="csi500", help="股票池 (csi500 / hs300)")
    p.add_argument("--population", type=int, default=200, help="种群大小")
    p.add_argument("--generations", type=int, default=30, help="进化代数")
    p.set_defaults(func=cmd_mine_ga)

    # mine:mcts — MCTS 搜索
    p = subs.add_parser("mcts", help="MCTS 因子搜索")
    add_shared(p)
    p.add_argument("--seed", required=True, help="种子表达式")
    p.add_argument("--pool", default="hs300", help="股票池")
    p.add_argument("--horizon", type=int, default=5, help="预测周期")
    p.add_argument("--iters", type=int, default=60, help="总迭代数")
    p.add_argument("--chunk", type=int, default=15, help="每块迭代数（断点续跑）")
    p.set_defaults(func=cmd_mine_mcts)

    # mine:seeds — 种子挖掘
    p = subs.add_parser("seeds", help="10jqka 种子挖掘回测")
    add_shared(p)
    p.add_argument("--dir", default="docs/knowledge/seeds", help="种子文件目录")
    p.set_defaults(func=cmd_mine_seeds)

    # mine:deepdive — 技术深度探索
    p = subs.add_parser("deepdive", help="基于 A 级种子做变体探索")
    add_shared(p)
    p.add_argument("--base-expr", help="基础表达式")
    p.add_argument("--pool", default="csi500", help="股票池")
    p.add_argument("--horizon", type=int, default=5, help="周期")
    p.set_defaults(func=cmd_mine_deepdive)

    # mine:unused — 未用字段发现
    p = subs.add_parser("unused", help="未用字段/新算子因子发现")
    add_shared(p)
    p.add_argument("--pool", default="hs300", help="股票池")
    p.set_defaults(func=cmd_mine_unused)

    # mine:oos — OOS 验证
    p = subs.add_parser("oos", help="OOS 二次验证")
    add_shared(p)
    p.add_argument("--seed-file", required=True, help="种子文件路径")
    p.add_argument("--pool", default="csi500", help="验证股票池")
    p.set_defaults(func=cmd_mine_oos)

    # mine:backtest — 快速回测
    p = subs.add_parser("backtest", help="快速回测单条表达式")
    add_shared(p)
    p.add_argument("--expr", "-e", required=True, help="因子表达式")
    p.add_argument("--pool", default="csi500", help="股票池")
    p.add_argument("--horizon", type=int, default=5, help="周期")
    p.set_defaults(func=cmd_mine_backtest)

    # mine:regime — 窗口分裂 IC
    p = subs.add_parser("regime", help="窗口分裂 IC 分析")
    add_shared(p)
    p.add_argument("--top", type=int, default=4, help="分析 top N 因子")
    p.add_argument("--kg-write", action="store_true", help="写回知识库")
    p.set_defaults(func=cmd_mine_regime)

    # mine:stats — zoo 统计分析
    p = subs.add_parser("stats", help="alpha_zoo 统计分析")
    add_shared(p)
    p.add_argument("--q4", action="store_true", help="运算符性能排名")
    p.add_argument("--q5", action="store_true", help="未用变量分析")
    p.set_defaults(func=cmd_mine_stats)


# ═══════════════════════════════════════════════════════════════
#  merge 子命令
# ═══════════════════════════════════════════════════════════════

def register_merge(sub: argparse.ArgumentParser):
    subs = sub.add_parsers(dest="merge_cmd")

    # merge:db — 合入新 DB
    p = subs.add_parser("db", help="合入挖掘产出的 DB → alpha_zoo")
    add_shared(p)
    p.add_argument("dbs", nargs="*", help="要合入的 DB 文件")
    p.add_argument("--all", action="store_true", help="扫描所有 .db 文件")
    p.add_argument("--exclude", nargs="*", default=[], help="排除的 DB 名")
    p.add_argument("--no-snapshot", action="store_true", help="不创建快照")
    p.set_defaults(func=cmd_merge_db)

    # merge:seeds — 合入种子 JSON
    p = subs.add_parser("seeds", help="合入 JSON 种子结果 → alpha_zoo")
    add_shared(p)
    p.add_argument("--dir", default="", help="种子结果目录")
    p.set_defaults(func=cmd_merge_seeds)

    # merge:calibrate — 校准 IC 回填
    p = subs.add_parser("calibrate", help="计算 calibrated_ic/ir 回填 alpha_zoo")
    add_shared(p)
    p.set_defaults(func=cmd_merge_calibrate)

    # merge:clean — 清理三阴因子
    p = subs.add_parser("clean", help="清理三阴因子 (rank_ic<0 ∧ sharpe<0 ∧ ic_ir<0)")
    add_shared(p)
    p.add_argument("--dry-run", action="store_true", help="只统计不删除")
    p.set_defaults(func=cmd_merge_clean)

    # merge:partition — 因子分区
    p = subs.add_parser("partition", help="将 alpha_zoo 分 5 个可用性池")
    add_shared(p)
    p.set_defaults(func=cmd_merge_partition)


# ═══════════════════════════════════════════════════════════════
#  push 子命令
# ═══════════════════════════════════════════════════════════════

def register_push(sub: argparse.ArgumentParser):
    subs = sub.add_parsers(dest="push_cmd")

    # push:top — 推送 top N
    p = subs.add_parser("top", help="推送 top N 因子到 QuantGPT Cloud")
    add_shared(p)
    p.add_argument("--k", type=int, default=10, help="推送数量")
    p.set_defaults(func=cmd_push_top)

    # push:daily — 每日全量推送
    p = subs.add_parser("daily", help="每日全量因子推送云端")
    add_shared(p)
    p.set_defaults(func=cmd_push_daily)

    # push:inverted — 负向取反推送
    p = subs.add_parser("inverted", help="推送负向因子（自动 -1 取反）")
    add_shared(p)
    p.add_argument("--pool", default="hs300", help="股票池")
    p.add_argument("--k", type=int, default=16, help="推送数量")
    p.set_defaults(func=cmd_push_inverted)

    # push:inventory — 云端清单
    p = subs.add_parser("inventory", help="拉取云端因子清单")
    add_shared(p)
    p.add_argument("--output", default="", help="输出路径")
    p.set_defaults(func=cmd_push_inventory)


# ═══════════════════════════════════════════════════════════════
#  mine 命令实现
# ═══════════════════════════════════════════════════════════════

def cmd_mine_formula(args):
    """评估单条公式并写入 alpha_zoo"""
    _setup_logging(args.log_level)
    logger.info(f"mine:formula — 评估表达式: {args.expr[:60]}  pool={args.pool} h={args.horizon}")

    from qsearch.data.provider import DataProvider
    from qsearch.engine.evaluator import Evaluator
    from qsearch.engine.zoo import AlphaZoo
    from qsearch.engine.llm.client import MockLLM

    zoo = AlphaZoo(args.zoo)
    provider = DataProvider()
    llm = MockLLM()

    evaluator = Evaluator(
        data_provider=provider,
        universe=args.pool,
        horizon=args.horizon,
        start_date="",
        end_date="",
        use_mock_fallback=True,
    )

    entry = evaluator.evaluate(
        formula=args.expr,
        zoo=zoo,
        llm_client=llm,
        stock_pool=args.pool,
        horizon=args.horizon,
        fast_mode=args.fast,
    )

    ric = entry.metrics.get("rank_ic", 0) or 0
    ir = entry.metrics.get("ic_ir", 0) or 0
    logger.info(f"  RankIC={ric:+.4f}  ICIR={ir:+.4f}")

    added = zoo.add(entry, force=False, bypass_dedup=False)
    if added:
        logger.info(f"  → 已写入 {args.zoo}")
    else:
        logger.info(f"  → 未通过 zoo gate（跳过）")

    try:
        zoo._conn.close()
    except Exception:
        pass


def cmd_mine_hypothesis(args):
    """跑假设测试管线"""
    _setup_logging(args.log_level)
    logger.info("mine:hypothesis")

    from scripts.hypothesis_test import main as hypothesis_main
    sys.argv = ["hypothesis_test.py"]
    if args.spec:
        sys.argv.extend(["--spec", args.spec])
    if args.pools:
        sys.argv.extend(["--pools", args.pools])
    if args.horizons:
        sys.argv.extend(["--horizons", args.horizons])
    sys.argv.extend(["--db", args.zoo])
    hypothesis_main()


def cmd_mine_ga(args):
    """GA 因子搜索"""
    _setup_logging(args.log_level)
    logger.info(f"mine:ga — pool={args.pool}  pop={args.population} gen={args.generations}")

    module_name = f"scripts.ga_search_{args.pool}"
    if args.pool == "csi500":
        from scripts.ga_search_csi500 import main as ga_main
    elif args.pool == "hs300":
        from scripts.ga_search_hs300 import main as ga_main
    else:
        logger.error(f"不支持的 pool: {args.pool}，使用 csi500 或 hs300")
        sys.exit(1)

    sys.argv = [f"ga_search_{args.pool}.py"]
    sys.argv.extend(["--population", str(args.population)])
    sys.argv.extend(["--generations", str(args.generations)])
    sys.argv.extend(["--db", args.zoo])
    ga_main()


def cmd_mine_mcts(args):
    """MCTS 因子搜索"""
    _setup_logging(args.log_level)
    logger.info(f"mine:mcts — seed={args.seed[:50]} pool={args.pool} h={args.horizon} iters={args.iters}")

    from scripts.safe_mcts import main as mcts_main
    sys.argv = ["safe_mcts.py"]
    sys.argv.extend(["--seed", args.seed])
    sys.argv.extend(["--pool", args.pool])
    sys.argv.extend(["--horizon", str(args.horizon)])
    sys.argv.extend(["--total-iters", str(args.iters)])
    sys.argv.extend(["--chunk-iters", str(args.chunk)])
    sys.argv.extend(["--db", args.zoo])
    mcts_main()


def cmd_mine_seeds(args):
    """种子挖掘"""
    _setup_logging(args.log_level)
    logger.info(f"mine:seeds — dir={args.dir}")

    from scripts.run_10jqka_mining import main as seeds_main
    sys.argv = ["run_10jqka_mining.py"]
    sys.argv.extend(["--dir", args.dir])
    if args.pools:
        sys.argv.extend(["--pools"] + parse_pools(args.pools))
    seeds_main()


def cmd_mine_deepdive(args):
    """技术深度探索"""
    _setup_logging(args.log_level)
    logger.info(f"mine:deepdive — base={args.base_expr} pool={args.pool}")

    from scripts.technical_deepdive import main as deepdive_main
    sys.argv = ["technical_deepdive.py"]
    if args.base_expr:
        sys.argv.extend(["--base-expr", args.base_expr])
    if args.pool:
        sys.argv.extend(["--pool", args.pool])
    if args.horizon:
        sys.argv.extend(["--horizon", str(args.horizon)])
    deepdive_main()


def cmd_mine_unused(args):
    """未用字段发现"""
    _setup_logging(args.log_level)
    logger.info(f"mine:unused — pool={args.pool}")

    from scripts.eval_unused_fields import main as unused_main
    sys.argv = ["eval_unused_fields.py"]
    sys.argv.extend(["--pools", args.pool])
    if args.zoo:
        sys.argv.extend(["--db", args.zoo])
    unused_main()


def cmd_mine_oos(args):
    """OOS 二次验证"""
    _setup_logging(args.log_level)
    logger.info(f"mine:oos — seed={args.seed_file} pool={args.pool}")

    from scripts.oos_validate import main as oos_main
    sys.argv = ["oos_validate.py"]
    sys.argv.extend(["--seed-file", args.seed_file])
    sys.argv.extend(["--pool", args.pool])
    oos_main()


def cmd_mine_backtest(args):
    """快速回测"""
    _setup_logging(args.log_level)
    logger.info(f"mine:backtest — {args.expr[:50]} pool={args.pool} h={args.horizon}")

    from scripts.quick_backtest_h1 import main as bt_main
    sys.argv = ["quick_backtest_h1.py"]
    sys.argv.extend(["--expr", args.expr])
    sys.argv.extend(["--pool", args.pool])
    sys.argv.extend(["--horizon", str(args.horizon)])
    bt_main()


def cmd_mine_regime(args):
    """窗口分裂 IC 分析"""
    _setup_logging(args.log_level)
    logger.info(f"mine:regime — top={args.top}")

    from scripts.regime_split import main as regime_main
    sys.argv = ["regime_split.py"]
    sys.argv.extend(["--top", str(args.top)])
    if args.kg_write:
        sys.argv.append("--kg-write")
    regime_main()


def cmd_mine_stats(args):
    """zoo 统计分析"""
    _setup_logging(args.log_level)
    logger.info("mine:stats")

    from scripts.analyze_alpha_zoo_stats import main as stats_main
    sys.argv = ["analyze_alpha_zoo_stats.py"]
    sys.argv.extend(["--db", args.zoo])
    if args.q4:
        sys.argv.append("--q4")
    if args.q5:
        sys.argv.append("--q5")
    stats_main()


# ═══════════════════════════════════════════════════════════════
#  merge 命令实现
# ═══════════════════════════════════════════════════════════════

def cmd_merge_db(args):
    """合入新 DB → alpha_zoo"""
    _setup_logging(args.log_level)
    logger.info("merge:db")

    from scripts.merge_to_zoo import main as merge_main
    sys.argv = ["merge_to_zoo.py"]
    sys.argv.extend(["--zoo", args.zoo])
    if args.all:
        sys.argv.append("--all")
    if args.exclude:
        sys.argv.extend(["--exclude"] + args.exclude)
    if args.no_snapshot:
        sys.argv.append("--no-snapshot")
    if args.dbs:
        sys.argv.extend(args.dbs)
    merge_main()


def cmd_merge_seeds(args):
    """合入种子 JSON → alpha_zoo"""
    _setup_logging(args.log_level)
    logger.info(f"merge:seeds — dir={args.dir}")

    from scripts.ingest_10jqka_to_zoo import main as ingest_main
    sys.argv = ["ingest_10jqka_to_zoo.py"]
    sys.argv.extend(["--db", args.zoo])
    if args.dir:
        sys.argv.extend(["--dir", args.dir])
    ingest_main()


def cmd_merge_calibrate(args):
    """校准 IC 回填"""
    _setup_logging(args.log_level)
    logger.info("merge:calibrate")

    from scripts.backfill_calibrated_ic import backfill
    backfill(args.zoo)


def cmd_merge_clean(args):
    """清理三阴因子"""
    _setup_logging(args.log_level)
    logger.info(f"merge:clean — dry_run={args.dry_run}")

    from scripts.cleanup_alpha_zoo import main as clean_main
    sys.argv = ["cleanup_alpha_zoo.py"]
    sys.argv.extend(["--db", args.zoo])
    if args.dry_run:
        sys.argv.append("--dry-run")
    clean_main()


def cmd_merge_partition(args):
    """因子分区"""
    _setup_logging(args.log_level)
    logger.info("merge:partition")

    from scripts.partition_local_factors import main as partition_main
    sys.argv = ["partition_local_factors.py"]
    sys.argv.extend(["--db", args.zoo])
    partition_main()


# ═══════════════════════════════════════════════════════════════
#  push 命令实现
# ═══════════════════════════════════════════════════════════════

def cmd_push_top(args):
    """推送 top N 到云端"""
    _setup_logging(args.log_level)
    logger.info(f"push:top — k={args.k}")

    from scripts.push_top_factors import main as push_main
    sys.argv = ["push_top_factors.py"]
    sys.argv.extend(["--k", str(args.k)])
    sys.argv.extend(["--db", args.zoo])
    push_main()


def cmd_push_daily(args):
    """每日全量推送"""
    _setup_logging(args.log_level)
    logger.info("push:daily")

    from scripts.daily_factor_push import main as daily_main
    sys.argv = ["daily_factor_push.py"]
    daily_main()


def cmd_push_inverted(args):
    """负向取反推送"""
    _setup_logging(args.log_level)
    logger.info(f"push:inverted — pool={args.pool} k={args.k}")

    from scripts.push_inverted_hs300 import main as inverted_main
    sys.argv = ["push_inverted_hs300.py"]
    sys.argv.extend(["--pool", args.pool])
    sys.argv.extend(["--k", str(args.k)])
    inverted_main()


def cmd_push_inventory(args):
    """云端清单"""
    _setup_logging(args.log_level)
    logger.info("push:inventory")

    from scripts.inventory_cloud_factors import main as inv_main
    sys.argv = ["inventory_cloud_factors.py"]
    argv.extend(["--db", args.zoo])
    if args.output:
        sys.argv.extend(["--output", args.output])
    inv_main()


# ═══════════════════════════════════════════════════════════════
#  主入口
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="QuantGPT Pipeline CLI — mine / merge / push",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    subs = parser.add_subparsers(dest="command", required=True)

    # mine
    p_mine = subs.add_parser("mine", help="挖掘：搜索/评估/分析计算")
    register_mine(p_mine)

    # merge
    p_merge = subs.add_parser("merge", help="合入：新库/种子 → alpha_zoo")
    register_merge(p_merge)

    # push
    p_push = subs.add_parser("push", help="推送：从主库推送到云端")
    register_push(p_push)

    args = parser.parse_args()

    # route to subcommand handler
    cmd_map = {
        "mine": "mine_cmd",
        "merge": "merge_cmd",
        "push": "push_cmd",
    }
    sub_cmd = getattr(args, cmd_map[args.command], None)
    if sub_cmd and hasattr(args, "func"):
        args.func(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
