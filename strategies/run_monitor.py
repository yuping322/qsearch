#!/usr/bin/env python3
"""Factor Monitor CLI — 定期健康检查 + 衰减预警 + 重新评估建议。

用法:
  python strategies/run_monitor.py                    # 打印健康报告
  python strategies/run_monitor.py --attention        # 只看需关注的因子
  python strategies/run_monitor.py --recommend        # 推荐重新评估
  python strategies/run_monitor.py --export           # 导出 JSON 报告
  python strategies/run_monitor.py --daemon --interval 3600  # 后台每3600s检查
"""

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

from qsearch.strategy._monitor import FactorMonitor
from qsearch.strategy._registry import FactorRegistry


def print_recommendations(monitor, registry):
    """打印重新评估推荐。"""
    from qsearch.strategy._master import FactorCatalog

    catalog = FactorCatalog()
    catalog.discover().classify_all()

    coverage = registry.coverage()
    by_name = {}
    for c in coverage:
        n = c["name"]
        if n not in by_name:
            by_name[n] = []
        by_name[n].append(c)

    print(f"\n{'='*70}")
    print(f"  重新评估推荐")
    print(f"{'='*70}")

    needs_refresh = []
    for name, entries in by_name.items():
        max_days = 0
        for e in entries:
            try:
                eval_dt = datetime.strptime(e["last_run"][:10], "%Y-%m-%d")
                days = (datetime.now() - eval_dt).days
                max_days = max(max_days, days)
            except (ValueError, IndexError):
                max_days = 999

        fd = catalog.factors.get(name)
        status = fd.status.value if fd else "unknown"
        avg_sharpe = sum(e["sharpe"] for e in entries) / max(len(entries), 1)

        if max_days > 30 or (status in ("active", "research") and avg_sharpe < 0.3):
            needs_refresh.append((name, status, avg_sharpe, max_days, len(entries)))

    needs_refresh.sort(key=lambda x: -x[3])

    if needs_refresh:
        print(f"\n  {'Name':<30s} {'Status':<12} {'AvgSharpe':>10} {'DaysAgo':>8} {'Configs':>7}")
        print(f"  {'-'*30} {'-'*12} {'-'*10} {'-'*8} {'-'*7}")
        for n, st, sh, days, cfg in needs_refresh[:30]:
            marker = " ***" if days > 60 else (" *" if days > 30 else "")
            print(f"  {n:<30s} {st:<12} {sh:>+10.3f} {days:>8d} {cfg:>7}{marker}")
    else:
        print("  (所有因子状态良好)")

    return needs_refresh


def run_daemon(interval: int = 3600, output_dir: str = "output"):
    """后台守护进程模式。"""
    os.makedirs(output_dir, exist_ok=True)
    print(f"  [Daemon] 启动监控, interval={interval}s, output={output_dir}")
    print(f"  [Daemon] 按 Ctrl+C 停止\n")

    while True:
        try:
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print(f"  [{now}] 运行健康检查...")

            monitor = FactorMonitor()
            report = monitor.check_all()
            FactorMonitor.report(report)
            report_path = os.path.join(output_dir, f"monitor_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
            monitor.save_report(report_path)

            registry = FactorRegistry()
            rec = print_recommendations(monitor, registry)
            rec_path = os.path.join(output_dir, f"refresh_rec_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
            with open(rec_path, "w") as f:
                json.dump([{"name": n, "status": s, "avg_sharpe": sh, "days_ago": d, "configs": c}
                           for n, s, sh, d, c in rec], f, indent=2)

            print(f"  [Daemon] 下次检查: {datetime.fromtimestamp(time.time() + interval).strftime('%H:%M:%S')}")
            print()

        except KeyboardInterrupt:
            print("\n  [Daemon] 已停止")
            break
        except Exception as e:
            print(f"  [Daemon] 错误: {e}")

        time.sleep(interval)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="因子健康监控")
    parser.add_argument("--attention", action="store_true", help="只看需关注的因子")
    parser.add_argument("--recommend", action="store_true", help="推荐重新评估")
    parser.add_argument("--export", type=str, nargs="?", const="output/monitor_report.json",
                        metavar="PATH", help="导出 JSON 报告")
    parser.add_argument("--daemon", action="store_true", help="后台守护进程")
    parser.add_argument("--interval", type=int, default=3600, help="检查间隔(秒)，默认3600")
    args = parser.parse_args()

    monitor = FactorMonitor()
    report = monitor.check_all()

    if args.attention or not any([args.recommend, args.export, args.daemon]):
        FactorMonitor.report(report)
        if report.need_attention:
            print(f"\n  ⚠️  共 {len(report.need_attention)} 个因子需要关注")
            print(f"  建议: python strategies/run_batch_pipeline.py --top-only --fast  # 重新评估")

    if args.recommend:
        registry = FactorRegistry()
        rec = print_recommendations(monitor, registry)

    if args.export:
        monitor.save_report(args.export)

    if args.daemon:
        run_daemon(args.interval, os.path.dirname(args.export or "output"))
