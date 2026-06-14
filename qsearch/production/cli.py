"""qsearch.production.cli — qsearch prod 子命令入口。

注册为 qsearch CLI 的 "prod" 子命令。
"""
import argparse
import sys
import os
from pathlib import Path

PRODUCTION_ROOT = Path(__file__).resolve().parent

# ── 子命令实现 ──

def cmd_init(args):
    """确认 QuantGPT 因子已迁移到 AlphaZoo/Governor。"""
    from qsearch.production.pipeline import check_migration_status
    status = check_migration_status()
    print()
    print("=" * 60)
    print("  QuantGPT 生产管线 — 初始化状态")
    print("=" * 60)
    print()
    for key, val in status.items():
        print(f"  {key}: {val}")
    print()
    if status.get("因子迁移", "").startswith("✓"):
        print("  ✅ 初始化完成 — 可以直接运行 weekly/monthly/daily")
    else:
        print("  ⚠ 因子未完全迁移，请运行:")
        print("     python3 strategies/migrate_quantgpt_factors.py")
    print()


def cmd_weekly(args):
    """周度选股：调用 qsearch EndToEndRoutine.run_weekly()。"""
    from qsearch.production.pipeline import run_pipeline
    result = run_pipeline("weekly", args)
    _print_result(result)


def cmd_monthly(args):
    """月度权重优化：调用 qsearch EndToEndRoutine.run_monthly()。"""
    from qsearch.production.pipeline import run_pipeline
    result = run_pipeline("monthly", args)
    _print_result(result)


def cmd_daily(args):
    """每日监控：调用 DailyOrchestrator。"""
    from qsearch.production.pipeline import run_pipeline
    result = run_pipeline("daily", args)
    _print_result(result)


def cmd_decay(args):
    """因子衰减检查。"""
    from qsearch.production.pipeline import run_pipeline
    result = run_pipeline("decay", args)
    _print_result(result)


def cmd_oos(args):
    """样本外验证。"""
    from qsearch.production.pipeline import run_pipeline
    result = run_pipeline("oos", args)
    _print_result(result)


def cmd_status(args):
    """管线状态检查。"""
    from qsearch.production.pipeline import pipeline_status
    status = pipeline_status()
    print()
    print("=" * 60)
    print("  QuantGPT 生产管线 — 状态")
    print("=" * 60)
    print()
    for key, val in status.items():
        icon = "✅" if val.get("ok") else ("⚠" if val.get("warning") else "❌")
        detail = val.get("detail", "")
        print(f"  {icon} {key}: {detail}")
    print()
    print("  调度建议:")
    print("    qsearch prod weekly   # 每周五收盘后")
    print("    qsearch prod monthly  # 每月1号")
    print("    qsearch prod daily    # 每日收盘后")
    print()


def _print_result(result):
    """通用结果打印。"""
    if result is None:
        print("  ⚠ 无返回结果")
        return
    if isinstance(result, dict):
        print()
        print(f"  Pipeline: {result.get('pipeline', '?')}")
        status = result.get("status", "?")
        icon = "✅" if status == "OK" else "⚠"
        print(f"  Status:   {icon} {status}")
        elapsed = result.get("elapsed_seconds")
        if elapsed is not None:
            print(f"  Elapsed:  {elapsed:.1f}s")
        # 打印关键指标
        for k, v in result.items():
            if k in ("pipeline", "status", "elapsed_seconds", "timestamp"):
                continue
            if isinstance(v, dict):
                sub = "; ".join(f"{sk}={sv}" for sk, sv in v.items() if not sk.startswith("_"))
                if sub:
                    print(f"  {k}: {sub}")
            else:
                print(f"  {k}: {v}")
        print()
    else:
        print(f"  Result: {result}")


# ── 参数解析器 ---

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qsearch prod",
        description="QuantGPT 生产管线适配层 — 复用 qsearch 已有能力",
    )

    # 全局参数
    parser.add_argument("--pools", default=None, help="股票池 (逗号分隔, 默认全量)")
    parser.add_argument("--db-path", default=None, help="Governor DB 路径")
    parser.add_argument("--zoo-path", default=None, help="AlphaZoo DB 路径")

    sub = parser.add_subparsers(dest="command")

    p = sub.add_parser("init", help="确认因子迁移状态")
    p.set_defaults(func=cmd_init)

    p = sub.add_parser("weekly", help="周度选股 (复用 EndToEndRoutine.run_weekly)")
    p.set_defaults(func=cmd_weekly)

    p = sub.add_parser("monthly", help="月度权重优化 (复用 EndToEndRoutine.run_monthly)")
    p.set_defaults(func=cmd_monthly)

    p = sub.add_parser("daily", help="每日监控 (复用 DailyOrchestrator)")
    p.set_defaults(func=cmd_daily)

    p = sub.add_parser("decay", help="因子衰减检查 (复用 DecayMonitor)")
    p.set_defaults(func=cmd_decay)

    p = sub.add_parser("oos", help="样本外验证 (复用 purged_walk_forward_cv)")
    p.set_defaults(func=cmd_oos)

    p = sub.add_parser("status", help="管线状态检查")
    p.set_defaults(func=cmd_status)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return 1

    if hasattr(args, "func"):
        return args.func(args)

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
