#!/usr/bin/env python3
"""Factor Dashboard CLI — 因子大全一站式入口。

一键运行整个链条:
  1. 发现所有因子 + 分类
  2. 聚合评估注册表数据
  3. 跨池稳定性分析
  4. 监控健康检查
  5. 缺口分析 + 新方向建议
  6. 生成 HTML/JSON/CLI 报告

用法:
  python strategies/run_factor_dashboard.py                 # 全面打印 + HTML
  python strategies/run_factor_dashboard.py --summary       # 只看摘要
  python strategies/run_factor_dashboard.py --html          # 只生成 HTML
  python strategies/run_factor_dashboard.py --json          # 导出 JSON
  python strategies/run_factor_dashboard.py --watch         # 关注列表 + 衰减
  python strategies/run_factor_dashboard.py --pipeline      # 启动管线 (补 csi1000 + sz50)
"""

import argparse
import logging
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


def cmd_summary():
    from qsearch.strategy._universe import FactorUniverse
    u = FactorUniverse()
    u.build()
    u.summary()
    return u


def cmd_html(u=None, output="output/factor_universe.html"):
    if u is None:
        from qsearch.strategy._universe import FactorUniverse
        u = FactorUniverse()
        u.build()
    u.export_html(output)
    print(f"  HTML 报告: file://{os.path.abspath(output)}")
    return u


def cmd_json(u=None, output="output/factor_universe.json"):
    if u is None:
        from qsearch.strategy._universe import FactorUniverse
        u = FactorUniverse()
        u.build()
    u.export_json(output)
    return u


def cmd_watch():
    """关注列表 + 衰减预警。"""
    from qsearch.strategy._monitor import FactorMonitor
    from qsearch.strategy._universe import FactorUniverse

    u = FactorUniverse()
    u.build()

    monitor = FactorMonitor()
    report = monitor.check_all()
    FactorMonitor.report(report)

    print(f"\n{'='*70}")
    print(f"  可用因子 (全正+avg>=0.3): {len(u.report.usable_factors)}")
    print(f"{'='*70}")
    for i, e in enumerate(u.report.usable_factors[:20], 1):
        print(f"  {i:>2}. {e.name:<28s} avg={e.avg_sharpe:+.3f} min={e.min_sharpe:+.3f} "
              f"ic={e.avg_ic:+.5f} to={e.avg_turnover:.3f} style={e.style}")

    print(f"\n{'='*70}")
    print(f"  关注列表 (avg>=0.3 但有负值): {len(u.report.watchlist_factors)}")
    print(f"{'='*70}")
    for i, e in enumerate(u.report.watchlist_factors[:10], 1):
        sharpes = [c["sharpe"] for c in e.configs.values()]
        neg_configs = [(k, v) for k, v in e.configs.items() if v["sharpe"] < 0]
        neg_str = ", ".join(f"{k}={v['sharpe']:+.3f}" for k, v in neg_configs[:5])
        print(f"  {i:>2}. {e.name:<28s} avg={e.avg_sharpe:+.3f} min={e.min_sharpe:+.3f} "
              f"负值: {neg_str}")

    print(f"\n{'='*70}")
    print(f"  衰减需关注: {len(report.need_attention)}")
    print(f"{'='*70}")
    for h in report.need_attention[:10]:
        print(f"  {h.name:<28s} status={h.status:<10} sharpe={h.sharpe:+.3f} ic={h.rank_ic:+.5f}")


def cmd_pipeline():
    """启动管线补评估。"""
    print(f"\n{'='*70}")
    print(f"  管线评估启动 @ {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"{'='*70}")

    from qsearch.strategy._registry import FactorRegistry
    from qsearch.strategy._pipeline import MultiPoolPipeline

    # 只跑 csi1000 + sz50
    from qsearch.strategy._pipeline import EvalConfig
    remaining_configs = [
        EvalConfig("csi1000", 5, "短期"),
        EvalConfig("csi1000", 20, "中期"),
        EvalConfig("csi1000", 60, "长期"),
        EvalConfig("sz50", 5, "短期"),
        EvalConfig("sz50", 20, "中期"),
        EvalConfig("sz50", 60, "长期"),
    ]

    pipeline = MultiPoolPipeline()
    pipeline.configure(remaining_configs)
    pipeline.discover(yaml_path="strategies/factors_master.yaml")

    total_pending = sum(len(p) for p in pipeline.pending_map.values())
    print(f"\n  剩余待评估: {total_pending} (factors × configs)")
    for ec in pipeline.eval_matrix:
        pending = pipeline.pending_map.get(ec.key, [])
        print(f"    {ec.key:<15} {ec.label:<6} pending={len(pending):>3}")

    if total_pending == 0:
        print("  全部已评估!")
        pipeline.report()
        return

    pipeline.run(fast_mode=False, force_oos=False, verbose=True)
    pipeline.report()
    pipeline.save_report("output/pipeline_remaining_report.json")

    print(f"\n  管线完成! 现在运行因子大全更新:")
    cmd_html()
    cmd_json()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="因子大全一站式 CLI")
    parser.add_argument("--summary", action="store_true", help="打印摘要")
    parser.add_argument("--html", action="store_true", help="生成 HTML 报告")
    parser.add_argument("--json", action="store_true", help="导出 JSON")
    parser.add_argument("--watch", action="store_true", help="关注列表 + 衰减")
    parser.add_argument("--pipeline", action="store_true", help="管线补评估")
    parser.add_argument("--full", action="store_true", help="全量: summary + html + json + watch")

    args = parser.parse_args()

    if args.full or not any([args.summary, args.html, args.json, args.watch, args.pipeline]):
        args.summary = True
        args.html = True
        args.json = True

    u = None

    if args.pipeline:
        cmd_pipeline()
    else:
        if args.summary:
            u = cmd_summary()
        if args.html:
            cmd_html(u)
        if args.json:
            cmd_json(u)
        if args.watch:
            cmd_watch()
