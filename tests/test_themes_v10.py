"""Validation suite for themes_v10.json and scripts/run_themes_v10_batches.py."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from qsearch.core.field_registry import validate_expression_fields
from qsearch.core.operators import OperatorRegistry

REPO_ROOT = Path(__file__).resolve().parents[1]
THEMES_V10_PATH = REPO_ROOT / "themes_v10.json"
BATCH_SCRIPT_PATH = REPO_ROOT / "scripts" / "run_themes_v10_batches.py"

EXPECTED_KEYS = {
    "name",
    "hypothesis",
    "target_operators",
    "target_dimensions",
    "seed_hints",
    "forbidden_patterns",
    "rationale",
}

FUNC_CALL_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(")


def _load_themes() -> list[dict]:
    return json.loads(THEMES_V10_PATH.read_text(encoding="utf-8"))


def _balanced_parens(expr: str) -> bool:
    depth = 0
    for ch in expr:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def test_themes_v10_count_and_exact_schema():
    themes = _load_themes()
    assert len(themes) == 14
    names = set()
    for item in themes:
        assert set(item.keys()) == EXPECTED_KEYS, f"Unexpected keys in {item.get('name')}"
        assert item["name"] not in names
        names.add(item["name"])
        assert len(item["seed_hints"]) >= 10
        assert len(set(item["seed_hints"])) == len(item["seed_hints"]), (
            f"Duplicate seed_hints in {item['name']}"
        )


def test_themes_v10_all_fields_registered():
    themes = _load_themes()
    unknown_report: list[str] = []
    for item in themes:
        for expr in item["seed_hints"]:
            unknown = validate_expression_fields(expr)
            if unknown:
                unknown_report.append(f"{item['name']} :: {expr} -> {sorted(unknown)}")
    assert not unknown_report, "Unregistered fields found:\n" + "\n".join(unknown_report)


def test_themes_v10_all_operators_and_syntax_valid():
    themes = _load_themes()
    all_ops = OperatorRegistry.all_ops()
    bad_ops: list[str] = []
    bad_syntax: list[str] = []
    for item in themes:
        for op in item["target_operators"]:
            if op not in all_ops:
                bad_ops.append(f"target_operator {op!r} in {item['name']}")
        for expr in item["seed_hints"]:
            if not _balanced_parens(expr):
                bad_syntax.append(f"unbalanced parens in {item['name']}: {expr}")
            for fn in FUNC_CALL_RE.findall(expr):
                if OperatorRegistry.get(fn) is None:
                    bad_ops.append(f"unknown op {fn!r} in {item['name']}: {expr}")
    assert not bad_ops, "\n".join(bad_ops)
    assert not bad_syntax, "\n".join(bad_syntax)


@pytest.mark.parametrize("batch", ["1", "2", "3", "all"])
def test_batch_launcher_dry_run(batch: str):
    proc = subprocess.run(
        [
            sys.executable,
            str(BATCH_SCRIPT_PATH),
            "--theme-file",
            str(THEMES_V10_PATH),
            "--batch",
            batch,
            "--pool",
            "csi500",
            "--dry-run",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "run_parallel_search.py" in proc.stdout
