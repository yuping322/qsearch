#!/usr/bin/env python3
"""Factor Master CLI — 因子大全管理入口。

用法:
  python strategies/run_master.py --report          # 打印因子大全报告
  python strategies/run_master.py --gap             # 缺口分析
  python strategies/run_master.py --export          # 导出 factors_master.yaml
  python strategies/run_master.py --pipeline        # 跑多池子管线
  python strategies/run_master.py --monitor         # 因子健康监控
  python strategies/run_master.py --full            # 全量: 报告+缺口+导出
"""

import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


def cmd_report():
    from qsearch.strategy._master import FactorCatalog
    catalog = FactorCatalog()
    catalog.discover().classify_all()
    catalog.print_report()
    return catalog


def cmd_gap(catalog=None):
    if catalog is None:
        catalog = FactorCatalog()
        catalog.discover().classify_all()
    gap = catalog.gap_analysis()
    suggestions = catalog.new_direction_analysis(gap)

    sep = "=" * 70
    print(f"\n{sep}")
    print(f"  Gap Analysis — 算子覆盖率")
    print(f"{sep}")
    ops = gap.get("operators", {})
    if "unused" in ops:
        print(f"  总算子: {ops['total']}  已使用: {ops['used']}  覆盖率: {ops['coverage_pct']}%")
        print(f"  未使用算子 ({len(ops['unused'])}):")
        for op in ops['unused']:
            print(f"    {op}")

    print(f"\n{sep}")
    print(f"  Gap Analysis — 字段覆盖率")
    print(f"{sep}")
    fields = gap.get("fields", {})
    if "unused" in fields:
        print(f"  总字段: {fields['total']}  已使用: {fields['used']}  覆盖率: {fields['coverage_pct']}%")
        print(f"  未使用字段 ({len(fields['unused'])}):")
        for field in fields['unused']:
            print(f"    {field}")
        if "fields_by_category" in gap:
            print(f"\n  分类字段覆盖率:")
            for cat, info in gap["fields_by_category"].items():
                print(f"    {cat:<15}: {info['used']}/{info['total']}  unused={info['unused']}")

    print(f"\n{sep}")
    print(f"  新挖方向建议 ({len(suggestions)} 条)")
    print(f"{sep}")
    for i, s in enumerate(suggestions, 1):
        marker = "***" if s["priority"] == "high" else ""
        print(f"  [{i}] [{s['priority'].upper()}] {s['reason']} {marker}")
        if "operator" in s:
            print(f"      示例: {s.get('example_template', '')}")
        if "field" in s:
            print(f"      示例: {s.get('example_template', '')}")

    return catalog


def cmd_export(catalog=None, output: str = "strategies/factors_master.yaml"):
    if catalog is None:
        catalog = FactorCatalog()
        catalog.discover().classify_all()
    path = catalog.export_master(output, include_all=True)
    print(f"\n  已导出: {path} ({catalog.statistics()['total_factors']} factors)")
    return catalog


def cmd_pipeline():
    from qsearch.strategy._pipeline import MultiPoolPipeline, EvalConfig
    pipeline = MultiPoolPipeline()
    pipeline.configure()
    pipeline.discover()

    print(f"\n  评测矩阵: {len(pipeline.eval_matrix)} configs")
    for ec in pipeline.eval_matrix:
        pending = pipeline.pending_map.get(ec.key, [])
        print(f"    {ec.key:<15} {ec.label:<6} pending={len(pending):>3}")

    print(f"\n  总因子数: {len(pipeline.factors)}")
    total_pending = sum(len(p) for p in pipeline.pending_map.values())
    print(f"  总待评估: {total_pending} (factors × configs)")

    if total_pending == 0:
        print("  ✅ 全部已评估，无需运行")
        if pipeline.all_results:
            pipeline.report()
    else:
        print(f"\n  是否运行管线? (y/n) ", end="")
        try:
            inp = input().strip().lower()
            if inp in ("y", "yes"):
                pipeline.run(fast_mode=True)
                pipeline.report()
        except (EOFError, KeyboardInterrupt):
            print("\n  跳过管线运行")

    return pipeline


def cmd_monitor():
    from qsearch.strategy._monitor import FactorMonitor
    monitor = FactorMonitor()
    report = monitor.check_all()
    FactorMonitor.report(report)
    return monitor, report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Factor Master CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--report", action="store_true", help="因子大全报告")
    parser.add_argument("--gap", action="store_true", help="缺口分析")
    parser.add_argument("--export", nargs="?", const="strategies/factors_master.yaml",
                        metavar="OUTPUT", help="导出 master YAML")
    parser.add_argument("--pipeline", action="store_true", help="多池子管线 (dry-run)")
    parser.add_argument("--run-pipeline", action="store_true", help="运行多池子管线")
    parser.add_argument("--monitor", action="store_true", help="因子健康监控")
    parser.add_argument("--full", action="store_true", help="全量: --report + --gap + --export")

    args = parser.parse_args()

    if args.full:
        print("\n" + "=" * 70)
        print("  FACTOR MASTER — 全量分析")
        print("=" * 70)
        catalog = cmd_report()
        cmd_gap(catalog)
        cmd_export(catalog, "strategies/factors_master.yaml")
        print("\n  ✅ 全量分析完成")
        sys.exit(0)

    if args.report:
        cmd_report()
    if args.gap:
        cmd_gap()
    if args.export:
        cmd_export(output=args.export)
    if args.pipeline:
        cmd_pipeline()
    if args.run_pipeline:
        pipeline = cmd_pipeline()
        if pipeline.all_results:
            pipeline.run(fast_mode=False)
            pipeline.report()
    if args.monitor:
        cmd_monitor()

    if not any([args.report, args.gap, args.export, args.pipeline, args.run_pipeline,
                args.monitor, args.full]):
        parser.print_help()
