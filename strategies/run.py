#!/usr/bin/env python3
"""QuantGPT 策略挖掘 CLI 入口。

用法:
  python strategies/run.py                          # 增量模式（只跑未评估的）
  python strategies/run.py --all                    # 全量重跑
  python strategies/run.py --new                    # 只跑全新因子
  python strategies/run.py --group skew_kurt        # 只跑某个主题
  python strategies/run.py --pool csi500 --horizon 5
  python strategies/run.py --diverse --max 10       # 跑完 + 精选
  python strategies/run.py --pipeline two-stage --s2-pool csi2000 --s2-horizon 20
  python strategies/run.py --report                 # 只看注册表
  python strategies/run.py --history v4L1           # 查因子历史
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from qsearch.strategy._config import MiningConfig
from qsearch.strategy._registry import FactorRegistry
from qsearch.strategy._runner import run_mining, run_pending, run_from_yaml
from qsearch.strategy._selector import screen_candidates, select_diverse
from qsearch.strategy._reporting import registry_summary, registry_history, export_yaml

YAML_PATH = os.path.join(os.path.dirname(__file__), "factors.yaml")


def cli():
    parser = argparse.ArgumentParser(
        description="QuantGPT 因子挖掘入口",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--all", action="store_true", help="全量重跑所有因子")
    parser.add_argument("--new", action="store_true", help="只跑全新因子（注册表中无任何记录）")
    parser.add_argument("--group", default=None, help="只运行指定主题组 (如 skew_kurt)")
    parser.add_argument("--pool", default="csi2000", help="股票池 (默认 csi2000)")
    parser.add_argument("--horizon", type=int, default=20, help="预测周期 (默认 20)")
    parser.add_argument("--name", default="run", help="本次运行名称")
    parser.add_argument("--diverse", action="store_true", help="评估后精选不相关组合")
    parser.add_argument("--max", type=int, default=10, dest="max_count", help="精选最大因子数 (默认 10)")
    parser.add_argument("--pipeline", choices=["simple", "two-stage"], default="simple", help="流水线模式")
    parser.add_argument("--s2-pool", default=None, help="两阶段模式的 Stage 2 pool (默认同 pool)")
    parser.add_argument("--s2-horizon", type=int, default=None, help="两阶段模式的 Stage 2 horizon")
    parser.add_argument("--report", action="store_true", help="仅查看注册表报告，不运行评估")
    parser.add_argument("--history", default=None, metavar="FACTOR_NAME", help="查看某个因子的所有历史")
    parser.add_argument("--pending", default=None, metavar="FILE",
                        help="从 Python 文件加载新因子列表（文件需定义 FACTORS 变量）")
    parser.add_argument("--generate-yaml", default=None, nargs="?", const="strategies/factors.yaml",
                        metavar="OUTPUT", help="从注册表导出 YAML（默认覆盖 strategies/factors.yaml）")
    parser.add_argument("--no-zoo", action="store_true", help="跳过写入 alpha_zoo")
    parser.add_argument("--no-registry", action="store_true", help="不使用注册表（全量跑）")
    parser.add_argument("--checkpoint", action="store_true", help="启用断点续跑")

    args = parser.parse_args()

    registry = FactorRegistry()

    # ── --generate-yaml ──
    if args.generate_yaml:
        export_yaml(registry, args.generate_yaml, merge_existing=YAML_PATH)
        return

    # ── 只看注册表 ──
    if args.report:
        registry_summary(registry)
        return
    if args.history:
        registry_history(registry, args.history)
        return

    # ── 构建配置 ──
    config = MiningConfig(
        name=args.name,
        pool=args.pool,
        horizon=args.horizon,
        checkpoint=args.checkpoint,
        write_to_zoo=not args.no_zoo,
        verbose=True,
    )

    # ── --pending 模式 ──
    if args.pending:
        if not os.path.exists(args.pending):
            print(f"  [Error] Pending file not found: {args.pending}")
            return
        pending_globals = {}
        exec(open(args.pending).read(), pending_globals)
        raw = pending_globals.get("FACTORS", [])
        if not raw:
            print(f"  [Error] Pending file must define FACTORS = [(name, expr), ...]")
            return
        print(f"\n  [Pending] 加载 {len(raw)} 个因子 from {args.pending}")
        results = run_mining(raw, config=config)
        for r in results:
            registry.update(r, config.pool, config.horizon, group=args.group or config.name)
        print(f"\n  Done! 可用 --generate-yaml 导出 YAML")
        return

    # ── 全量 / 增量 模式 ──
    if args.no_registry or args.all:
        # 全量：跳过注册表
        results = run_from_yaml(YAML_PATH, config=config, group=args.group)
    elif args.new:
        # 只跑全新因子：借用 pending 逻辑，但 registry 对所有 (pool, horizon) 检查
        from qsearch.strategy._loader import load_yaml
        factors = load_yaml(YAML_PATH, group=args.group)
        pending = [f for f in factors if not any(
            k.startswith(f"{f.name}@") for k in registry._entries
        )]
        if not pending:
            print(f"\n  无全新因子，注册表中已有全部 {len(factors)} 个因子记录。")
            return
        print(f"\n  全新因子: {len(pending)}/{len(factors)}")
        results = run_mining(pending, config=config)
        for r in results:
            registry.update(r, config.pool, config.horizon, group=args.group or "")
    else:
        # 增量（默认）：只跑当前 (pool, horizon) 未评估的
        results = run_from_yaml(YAML_PATH, config=config, group=args.group, registry=registry)

    # ── Pipeline 模式 ──
    if args.pipeline == "two-stage" and results:
        s2_pool = args.s2_pool or args.pool
        s2_horizon = args.s2_horizon or args.horizon
        candidates = screen_candidates([r.to_dict() for r in results], min_grade="B")
        s2_factors = [(r["name"], r["expression"]) for r in candidates]
        if s2_factors:
            print(f"\n  两阶段 Stage 2: {len(s2_factors)} 个 B+ 候选 → {s2_pool} h={s2_horizon}")
            s2_config = MiningConfig(
                name=f"{args.name}_s2", pool=s2_pool, horizon=s2_horizon,
                checkpoint=args.checkpoint, write_to_zoo=not args.no_zoo,
            )
            results = run_mining(s2_factors, config=s2_config)
            for r in results:
                registry.update(r, s2_config.pool, s2_config.horizon, group=args.group or "")

    # ── 精选 ──
    if args.diverse and results:
        dicts = [r.to_dict() for r in results]
        candidates = screen_candidates(dicts, min_grade="B")
        portfolio = select_diverse(candidates, max_count=args.max_count)
        print(f"\n  精选组合 ({len(portfolio)} 个不相关因子):")
        for i, r in enumerate(portfolio, 1):
            print(f"    {i:>2}. {r['name']:<24} sharpe={r['sharpe']:+.3f}  ic={r['rank_ic']:+.5f}  grade={r['grade']}")


if __name__ == "__main__":
    cli()
