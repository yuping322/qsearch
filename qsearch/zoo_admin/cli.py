"""CLI entry point: `python -m qsearch.zoo_admin <subcommand> [args]`.

Subcommands dispatch to the per-module cli_main_* functions. Each
subcommand preserves the legacy `scripts/<name>.py --flags` interface.
"""
from __future__ import annotations

import argparse
import logging
import sys

from qsearch.zoo_admin.analyze import cli_main_stats
from qsearch.zoo_admin.backfill import (
    cli_main_calibrated_ic,
    cli_main_cross_pool_v3,
    cli_main_wq_metrics,
)
from qsearch.zoo_admin.cleanup import cli_main_hypothesis, cli_main_junk
from qsearch.zoo_admin.ingest import (
    cli_main_backfill_10jqka,
    cli_main_batch,
    cli_main_from_10jqka,
    cli_main_from_ga,
    cli_main_from_v2,
    cli_main_hypothesis,
    cli_main_merge,
    cli_main_rebuild,
)
from qsearch.zoo_admin.partition import cli_main_pools
from qsearch.zoo_admin.push import (
    cli_main_daily,
    cli_main_inverted,
    cli_main_top,
)


SUBCOMMANDS = {
    "ingest": {
        "10jqka": (cli_main_from_10jqka, "Ingest 10jqka mining results JSON"),
        "10jqka-v2": (cli_main_from_v2, "Ingest 10jqka v2 OOS JSON"),
        "hypothesis": (cli_main_hypothesis, "Ingest a single hypothesis expression"),
        "batch": (cli_main_batch, "Batch ingest expressions from a file"),
        "ga": (cli_main_from_ga, "Run GA search and ingest results"),
        "merge": (cli_main_merge, "Merge another alpha_zoo.db into this one"),
        "rebuild": (cli_main_rebuild, "Re-evaluate all entries in this DB"),
        "backfill-10jqka": (cli_main_backfill_10jqka, "Backfill 10jqka expressions"),
    },
    "analyze": {
        "stats": (cli_main_stats, "Q4/Q5 statistics (operators, fields, unused vars)"),
    },
    "partition": {
        "pools": (cli_main_pools, "Build P1-P5 inventory + cloud cross-check"),
    },
    "cleanup": {
        "junk": (cli_main_junk, "Remove triple-negative factors"),
        "hypothesis": (cli_main_hypothesis, "Clean hypothesis_zoo.db (dedup + backfill)"),
    },
    "push": {
        "top": (cli_main_top, "Top-N factors by rank_ic"),
        "inverted": (cli_main_inverted, "Inverted hs300 P3 (-1 * negation)"),
        "daily": (cli_main_daily, "Daily refresh of uploadable factors"),
    },
    "backfill": {
        "calibrated_ic": (cli_main_calibrated_ic, "Backfill calibrated_ic / calibrated_ir"),
        "cross_pool_v3": (cli_main_cross_pool_v3, "Backfill cross-pool v3 validation"),
        "wq_metrics": (cli_main_wq_metrics, "Recompute WQ for A/B-grade factors"),
    },
}


def build_parser(add_help: bool = True) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m qsearch.zoo_admin",
        description="QuantGPT alpha_zoo.db unified ingestion + analysis CLI.",
        add_help=add_help,
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="verbose logging")
    sub = parser.add_subparsers(dest="command", required=True)

    for cmd, subs in SUBCOMMANDS.items():
        p = sub.add_parser(cmd, help=f"{cmd} subcommands")
        sub_p = p.add_subparsers(dest=f"{cmd}_cmd", required=True)
        for sub_name, (_, desc) in subs.items():
            sub_p.add_parser(sub_name, help=desc)

    sub.add_parser("stats", help="alpha_zoo.db full stats snapshot (CI gate)")

    return parser


def main(argv: list[str] | None = None) -> int:
    # Top-level help: print via the standard parser
    if argv is None:
        argv = sys.argv[1:]
    if not argv or argv[0] in ("-h", "--help"):
        build_parser().print_help()
        return 0

    # Custom dispatch: skip required-subparser check by using add_help=False,
    # then look up the handler and forward remaining args.
    parser = build_parser(add_help=False)
    args, remaining = parser.parse_known_args(argv)

    if not getattr(args, "command", None):
        build_parser().print_help()
        return 1

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    cmd = args.command
    if cmd == "stats":
        from qsearch.zoo_admin import ZooAdmin
        sub_parser = argparse.ArgumentParser()
        sub_parser.add_argument("--db", default="alpha_zoo.db")
        sub_args = sub_parser.parse_args(remaining)
        snap = ZooAdmin(db_path=sub_args.db).stats.snapshot()
        print(f"alpha_zoo.db total: {snap['total']}")
        print(f"  triple-negative: {snap['to_del']}")
        print(f"  P1 candidates:   {snap['p1_total']}")
        print(f"  push candidates: {snap['push_total']}")
        return 0

    sub_cmd = getattr(args, f"{cmd}_cmd", None)
    if sub_cmd is None or cmd not in SUBCOMMANDS or sub_cmd not in SUBCOMMANDS[cmd]:
        # Let argparse generate a proper error
        build_parser().parse_args(argv)
        return 1

    handler, _ = SUBCOMMANDS[cmd][sub_cmd]
    try:
        result = handler(remaining)
        return result or 0
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


def build_parser_public() -> argparse.ArgumentParser:
    """Public helper that re-creates the parser with normal help (for --help)."""
    return build_parser()  # noqa: F841 — kept for symmetry; main() handles help itself


if __name__ == "__main__":
    sys.exit(main())
