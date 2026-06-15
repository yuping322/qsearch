"""qsearch.production.cli — qsearch prod 子命令入口。

注册为 qsearch CLI 的 "prod" 子命令。
"""
import argparse
import sys

from qsearch.production.pipeline import (
    check_migration_status,
    pipeline_status,
    run_pipeline,
)


# ── 子命令实现 ──

def cmd_init(args):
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
        print("  ✅ 初始化完成 — 可以直接运行 weekly / oos")
    else:
        print("  ⚠ 因子未完全迁移")
    print()


def cmd_weekly(args):
    result = run_pipeline("weekly", args)
    _print_result(result)


def cmd_oos(args):
    result = run_pipeline("oos", args)
    _print_result(result)


def cmd_status(args):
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
    print("  命令:")
    print("    qsearch prod weekly           # 周度选股（真实因子值）")
    print("    qsearch prod oos              # 样本外验证")
    print()


def _print_result(result):
    if result is None:
        print("  ⚠ 无返回结果")
        return
    if isinstance(result, dict):
        s = result.get("status", "?")
        p = result.get("pipeline", "?")
        e = result.get("elapsed_seconds", 0)
        print(f"\n  Pipeline: {p}  Status: {s}  Elapsed: {e:.1f}s")
        # 额外的 key 信息
        for k, v in result.items():
            if k in ("pipeline", "status", "elapsed_seconds", "timestamp", "trade_date"):
                continue
            if isinstance(v, dict):
                items = "; ".join(f"{sk}={sv}" for sk, sv in v.items() if not isinstance(sv, (dict, list)))
                if items:
                    print(f"    {k}: {items}")
            elif isinstance(v, list):
                print(f"    {k}: {len(v)} items")
            else:
                print(f"    {k}: {v}")
        print()


# ── 参数解析器 ---

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qsearch prod",
        description="QuantGPT 生产管线 — 复用 qsearch 已有能力进行真实因子选股",
    )
    parser.add_argument("--pools", default=None, help="股票池 (逗号分隔, 默认 csi500,hs300)")

    sub = parser.add_subparsers(dest="command")

    p = sub.add_parser("init", help="确认因子迁移状态")
    p.set_defaults(func=cmd_init)

    p = sub.add_parser("weekly", help="周度选股 — 用 QuantGPT 16 个真实因子计算评分并选股")
    p.set_defaults(func=cmd_weekly)

    p = sub.add_parser("oos", help="样本外验证 — Purged Walk-Forward CV")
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
