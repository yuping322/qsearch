#!/usr/bin/env python3
"""Horizon-aware batch launcher for themes_v10.json (14 medium/low-freq directions).

Groups themes by recommended horizon (h=15, 20, 30, 60) instead of forcing h=5,
and invokes run_parallel_search.py per horizon group.

Usage:
    python scripts/run_themes_v10_batches.py --batch 1 --pool csi500 --dry-run
    python scripts/run_themes_v10_batches.py --batch all --pool csi1000 --budget 40
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

TAG_RE = re.compile(r"^\[B(?P<batch>\d+)\]\[h=(?P<horizon>\d+)\]\s+")


def parse_theme_tag(name: str) -> tuple[int, int]:
    """Extract (batch, horizon) from a themes_v10 theme name."""
    m = TAG_RE.match(name)
    if not m:
        raise ValueError(f"Theme name missing [B<n>][h=<d>] prefix: {name!r}")
    return int(m.group("batch")), int(m.group("horizon"))


def group_themes(
    themes: list[dict],
    batch: str = "all",
) -> dict[int, list[dict]]:
    """Filter themes by batch ('1', '2', '3', or 'all') and group by horizon."""
    grouped: dict[int, list[dict]] = defaultdict(list)
    for item in themes:
        b, h = parse_theme_tag(item["name"])
        if batch != "all" and str(b) != str(batch):
            continue
        grouped[h].append(item)
    return dict(sorted(grouped.items()))


def build_commands(
    grouped: dict[int, list[dict]],
    *,
    pool: str,
    db_prefix: str,
    llm: str,
    mode: str,
    budget: int,
    tmp_dir: Path,
) -> list[tuple[int, Path, list[str]]]:
    """Materialize per-horizon JSON files and build run_parallel_search commands."""
    commands: list[tuple[int, Path, list[str]]] = []
    for horizon, items in grouped.items():
        theme_path = tmp_dir / f"themes_v10_h{horizon}.json"
        theme_path.write_text(
            json.dumps(items, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        db_path = f"{db_prefix}_{pool}_h{horizon}.db"
        cmd = [
            sys.executable,
            "run_parallel_search.py",
            "--pool",
            pool,
            "--horizon",
            str(horizon),
            "--db",
            db_path,
            "--llm",
            llm,
            "--mode",
            mode,
            "--theme-file",
            str(theme_path),
            "--budget",
            str(budget),
        ]
        commands.append((horizon, theme_path, cmd))
    return commands


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run themes_v10.json in horizon-grouped batches"
    )
    parser.add_argument(
        "--theme-file",
        default="themes_v10.json",
        help="Path to themes_v10.json",
    )
    parser.add_argument(
        "--batch",
        default="1",
        choices=["1", "2", "3", "all"],
        help="Which batch to run (1=quick wins, 2=light-derived, 3=deep event/flow, all)",
    )
    parser.add_argument(
        "--pool",
        default="csi500",
        help="Stock pool (hs300, csi500, csi1000, csi2000)",
    )
    parser.add_argument("--db-prefix", default="alpha_zoo_v10", help="SQLite DB prefix")
    parser.add_argument("--llm", default="deepseek", help="LLM provider")
    parser.add_argument("--mode", default="smart", help="Pipeline mode")
    parser.add_argument("--budget", type=int, default=30, help="MCTS budget per theme")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print grouped plan and commands without executing search",
    )
    args = parser.parse_args(argv)

    theme_file = Path(args.theme_file)
    themes = json.loads(theme_file.read_text(encoding="utf-8"))
    grouped = group_themes(themes, batch=args.batch)

    if not grouped:
        print(f"No themes matched batch={args.batch} in {theme_file}", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory(prefix="qsearch_v10_") as td:
        cmds = build_commands(
            grouped,
            pool=args.pool,
            db_prefix=args.db_prefix,
            llm=args.llm,
            mode=args.mode,
            budget=args.budget,
            tmp_dir=Path(td),
        )
        for horizon, _, cmd in cmds:
            names = [t["name"] for t in grouped[horizon]]
            print(f"[h={horizon:2d}] {len(names)} themes -> {' '.join(cmd)}")
            for n in names:
                print(f"   - {n}")
            if not args.dry_run:
                rc = subprocess.run(cmd, check=False).returncode
                if rc != 0:
                    print(f"Horizon h={horizon} failed with exit code {rc}", file=sys.stderr)
                    return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
