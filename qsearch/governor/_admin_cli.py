"""Governor admin CLI — 因子管理命令行工具（原 qsearch.online.cli）

提供 active_factors 的增删改查和扫描功能。
"""
from __future__ import annotations

import argparse
import logging
import json
from typing import Any

logger = logging.getLogger(__name__)


def _get_manager(db_path: str | None = None) -> Any:
    from qsearch.governor.governor_db import GovernorDB
    from qsearch.governor.ingestion import ActiveFactorsManager

    db = GovernorDB(db_path)
    return ActiveFactorsManager(db)


def cmd_list(args):
    """列出因子（全部信息）。"""
    manager = _get_manager(args.db_path)
    factors = manager.list_factors(
        status=args.status,
        family=args.family,
        pool=args.pool,
        limit=args.limit,
    )
    if not factors:
        print("No factors found.")
        return
    print(f"\n{'ID':<6} {'Status':<12} {'Family':<20} {'Pool':<10} {'Expression'}")
    print("-" * 120)
    for f in factors:
        print(f"{f.get('id', ''):<6} {f.get('status', ''):<12} {str(f.get('family', '')):<20} {f.get('pool', ''):<10} {f.get('expression', '')[:60]}")
    print(f"\nTotal: {len(factors)} factors")


def cmd_update(args):
    """更新因子状态。"""
    manager = _get_manager(args.db_path)
    result = manager.update_status(
        factor_id=args.id,
        new_status=args.status,
        notes=args.notes,
    )
    if result:
        print(f"Factor {args.id} updated to {args.status}.")
    else:
        print(f"Factor {args.id} not found.")


def cmd_stats(args):
    """显示因子库统计。"""
    manager = _get_manager(args.db_path)
    stats = manager.stats()
    print()
    print("=" * 50)
    print("  Factor Database Statistics")
    print("=" * 50)
    for key, value in stats.items():
        if isinstance(value, dict):
            print(f"\n  {key}:")
            for k, v in value.items():
                print(f"    {k}: {v}")
        else:
            print(f"  {key}: {value}")
    print()


def cmd_show(args):
    """显示单个因子详情。"""
    manager = _get_manager(args.db_path)
    factor = manager.get_factor(factor_id=args.id)
    if not factor:
        print(f"Factor {args.id} not found.")
        return
    print()
    print("=" * 60)
    print(f"  Factor Detail: {args.id}")
    print("=" * 60)
    for key, value in factor.items():
        print(f"  {key}: {value}")
    print()


def cmd_scan(args):
    """扫描 YAML 候选因子。"""
    manager = _get_manager(args.db_path)
    new_factors = manager.scan_candidates(lookback_days=args.lookback)
    if new_factors:
        print(f"Added {len(new_factors)} new factors from candidates:")
        for f in new_factors:
            print(f"  - {f.get('expression', '')[:80]}")
    else:
        print("No new factors found.")


def build_parser() -> argparse.ArgumentParser:
    """构建 admin CLI 参数解析器。"""
    parser = argparse.ArgumentParser(description="Governor Admin CLI — 因子管理")
    parser.add_argument("--db-path", default=None, help="governor.db 路径")

    sub = parser.add_subparsers(dest="command")

    # list
    p_list = sub.add_parser("list", help="列出因子")
    p_list.add_argument("--status", default=None, help="按状态过滤")
    p_list.add_argument("--family", default=None, help="按家族过滤")
    p_list.add_argument("--pool", default=None, help="按池子过滤")
    p_list.add_argument("--limit", type=int, default=100, help="最大数量")
    p_list.set_defaults(func=cmd_list)

    # update
    p_update = sub.add_parser("update", help="更新因子状态")
    p_update.add_argument("id", help="因子 ID")
    p_update.add_argument("--status", required=True, help="新状态")
    p_update.add_argument("--notes", default=None, help="备注")
    p_update.set_defaults(func=cmd_update)

    # stats
    p_stats = sub.add_parser("stats", help="显示统计")
    p_stats.set_defaults(func=cmd_stats)

    # show
    p_show = sub.add_parser("show", help="显示因子详情")
    p_show.add_argument("id", help="因子 ID")
    p_show.set_defaults(func=cmd_show)

    # scan
    p_scan = sub.add_parser("scan", help="扫描 YAML 候选因子")
    p_scan.add_argument("--lookback", type=int, default=7, help="回看天数")
    p_scan.set_defaults(func=cmd_scan)

    return parser


def main(argv: list[str] | None = None) -> None:
    """Admin CLI 入口。"""
    parser = build_parser()
    args = parser.parse_args(argv)
    if hasattr(args, "func"):
        args.func(args)
    else:
        parser.print_help()
