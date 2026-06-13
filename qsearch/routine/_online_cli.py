"""cli.py — 在线系统 CLI 接口。

提供两个命令:
  list   — 列出所有因子（含状态/家族/池/得分等全部信息）
  update — 更新因子状态

用法:
  python -m qsearch.routine._online_cli list [--status active] [--family momentum] [--pool hs300]
  python -m qsearch.routine._online_cli update <id> --status inactive [--notes "..."]
  python -m qsearch.routine._online_cli stats
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
GOVERNOR_DB_PATH = REPO_ROOT / "strategies" / "governor.db"


def _get_manager(db_path: str | None = None) -> Any:
    """延迟加载 ActiveFactorsManager。"""
    from qsearch.governor.governor_db import GovernorDB
    from qsearch.governor.ingestion import ActiveFactorsManager

    path = db_path or str(GOVERNOR_DB_PATH)
    db = GovernorDB(path)
    db.init_schema()
    # 确保 online schema 也存在
    with db._get_conn() as conn:
        ActiveFactorsManager.init_schema(conn)
    return ActiveFactorsManager(db)


def cmd_list(args):
    """列出因子（全部信息）。"""
    manager = _get_manager(args.db_path)
    factors = manager.list_factors(
        status=args.status,
        family=args.family,
        pool=args.pool,
        limit=args.limit,
        offset=args.offset,
    )

    if not factors:
        print("No factors found.")
        return 0

    # 计算列宽
    id_w = max(len(str(f["id"])) for f in factors)
    id_w = max(id_w, 3)
    expr_w = 60
    fam_w = max(len(f.get("family", "")) for f in factors)
    fam_w = max(fam_w, 8)
    pool_w = max(len(f.get("pool", "")) for f in factors)
    pool_w = max(pool_w, 6)
    stat_w = max(len(f.get("status", "")) for f in factors)
    stat_w = max(stat_w, 7)
    ic_w = 8
    ir_w = 8

    header = (
        f"{'ID':>{id_w}}  {'Expression':<{expr_w}}  {'Family':<{fam_w}}  "
        f"{'Pool':<{pool_w}}  {'Status':<{stat_w}}  {'RankIC':>{ic_w}}  "
        f"{'IC_IR':>{ir_w}}  {'Score':>6}  {'Exposures':>9}"
    )
    sep = "-" * len(header)
    print(sep)
    print(header)
    print(sep)

    for f in factors:
        rid = f.get("offline_rank_ic", 0) or 0
        ir = f.get("offline_ic_ir", 0) or 0
        score = f.get("last_score", 0) or 0
        n_exp = f.get("n_exposure_days", 0) or 0
        expr = (f.get("expression", "") or "")[:expr_w]
        print(
            f"{f['id']:>{id_w}}  {expr:<{expr_w}}  "
            f"{f.get('family', ''):<{fam_w}}  "
            f"{f.get('pool', ''):<{pool_w}}  "
            f"{f.get('status', ''):<{stat_w}}  "
            f"{rid:>{ic_w}.4f}  {ir:>{ir_w}.4f}  "
            f"{score:>6.3f}  {n_exp:>9d}"
        )

    print(sep)
    print(f"Total: {len(factors)} factors")
    return 0


def cmd_update(args):
    """更新因子状态。"""
    manager = _get_manager(args.db_path)
    result = manager.update_status(
        factor_id=args.id,
        new_status=args.status,
        reviewed_by=args.by or "cli",
        human_notes=args.notes,
    )
    if result:
        print(f"Updated factor {args.id}: status={result.get('status')}")
    else:
        print(f"Factor {args.id} not found.")
        return 1
    return 0


def cmd_stats(args):
    """显示因子库统计。"""
    manager = _get_manager(args.db_path)
    stats = manager.stats()
    print()
    print("=" * 50)
    print("  Active Factors Stats")
    print("=" * 50)
    print(f"  Total factors:    {stats['total_factors']}")
    print(f"  Active factors:   {stats['active_factors']}")
    print(f"  Exposure days:    {stats['exposure_days']}")
    print(f"  Total exposures:  {stats['total_exposures']}")
    print()
    print("  By Status:")
    for s, c in stats.get("by_status", {}).items():
        print(f"    {s:<12} {c}")
    print()
    print("  By Family (top 10):")
    for i, (fam, c) in enumerate(
        sorted(stats.get("by_family", {}).items(), key=lambda x: -x[1])[:10]
    ):
        print(f"    {fam:<20} {c}")
    print()
    print("  By Pool:")
    for p, c in stats.get("by_pool", {}).items():
        print(f"    {p:<10} {c}")
    return 0


def cmd_show(args):
    """显示单个因子详情。"""
    manager = _get_manager(args.db_path)
    factor = manager.get_factor(factor_id=args.id)
    if not factor:
        print(f"Factor {args.id} not found.")
        return 1
    print()
    print("=" * 60)
    print(f"  Factor #{factor['id']}")
    print("=" * 60)
    for key, value in factor.items():
        if isinstance(value, str) and len(value) > 100:
            value = value[:100] + "..."
        print(f"  {key:<20} {value}")
    return 0


def cmd_scan(args):
    """扫描 YAML 候选因子。"""
    manager = _get_manager(args.db_path)
    new_factors = manager.scan_candidates(lookback_days=args.lookback)
    if new_factors:
        print(f"Added {len(new_factors)} new factors from candidates:")
        for f in new_factors:
            warnings = []
            if f.get("correlation_warning"):
                warnings.append("correlated")
            if f.get("family_full_warning"):
                warnings.append("family_full")
            wstr = f" [{', '.join(warnings)}]" if warnings else ""
            print(f"  ID={f.get('id', '?')}  {f.get('expression', '')[:60]}{wstr}")
    else:
        print("No new factors found.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qsearch-online",
        description="QSearch Online — 在线因子治理与组合执行系统 CLI",
    )
    parser.add_argument("--db-path", default=str(GOVERNOR_DB_PATH), help="Governor DB path")

    sub = parser.add_subparsers(dest="command")

    p_list = sub.add_parser("list", help="List all factors")
    p_list.add_argument("--status", help="Filter by status (active, inactive, paused, archived, rejected)")
    p_list.add_argument("--family", help="Filter by family")
    p_list.add_argument("--pool", help="Filter by pool (hs300, csi500, etc.)")
    p_list.add_argument("--limit", type=int, default=200, help="Max results")
    p_list.add_argument("--offset", type=int, default=0, help="Offset")
    p_list.set_defaults(func=cmd_list)
    p_list.add_argument("--db-path", default=None, help="Governor DB path")

    p_update = sub.add_parser("update", help="Update factor status")
    p_update.add_argument("id", type=int, help="Factor ID")
    p_update.add_argument("--status", required=True,
                          choices=["active", "inactive", "paused", "archived", "rejected"],
                          help="New status")
    p_update.add_argument("--by", default="cli", help="Reviewer name")
    p_update.add_argument("--notes", help="Human notes")
    p_update.set_defaults(func=cmd_update)
    p_update.add_argument("--db-path", default=None, help="Governor DB path")

    p_stats = sub.add_parser("stats", help="Show factor statistics")
    p_stats.set_defaults(func=cmd_stats)
    p_stats.add_argument("--db-path", default=None, help="Governor DB path")

    p_show = sub.add_parser("show", help="Show factor details")
    p_show.add_argument("id", type=int, help="Factor ID")
    p_show.set_defaults(func=cmd_show)
    p_show.add_argument("--db-path", default=None, help="Governor DB path")

    p_scan = sub.add_parser("scan", help="Scan YAML candidates directory")
    p_scan.add_argument("--lookback", type=int, default=7, help="Lookback days")
    p_scan.set_defaults(func=cmd_scan)
    p_scan.add_argument("--db-path", default=None, help="Governor DB path")

    return parser


def main(argv: list[str] | None = None):
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit:
        return 1

    if args.command is None:
        parser.print_help()
        return 1

    if hasattr(args, "func"):
        return args.func(args)

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
