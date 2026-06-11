"""Markdown / JSON / console renderers for zoo_admin reports.

Shared by analyze.py and partition.py. The original renderers lived in
scripts/analyze_alpha_zoo_stats.py:render_report and
scripts/partition_local_factors.py:render_cross_check_md; this module
extracts the building blocks (table, fmt helpers) so both can reuse them.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

# ═══════════════════════════════════════════════════════════════════════
# Number / text formatters
# ═══════════════════════════════════════════════════════════════════════


def fmt_int(v: Any) -> str:
    if v is None:
        return "—"
    try:
        return f"{int(v)}"
    except (ValueError, TypeError):
        return str(v)


def fmt_pct(v: Any, digits: int = 1) -> str:
    if v is None:
        return "—"
    try:
        return f"{100 * float(v):.{digits}f}%"
    except (ValueError, TypeError):
        return str(v)


def fmt_float(v: Any, digits: int = 4, sign: bool = False) -> str:
    if v is None:
        return "—"
    try:
        f = float(v)
        if sign:
            return f"{f:+.{digits}f}"
        return f"{f:.{digits}f}"
    except (ValueError, TypeError):
        return str(v)


def safe_json_list(s: Any) -> list:
    """Parse a JSON list stored in DB. Returns [] for None/empty/invalid."""
    if s is None or s == "" or s == "[]":
        return []
    if isinstance(s, list):
        return s
    try:
        v = json.loads(s)
        return v if isinstance(v, list) else []
    except (json.JSONDecodeError, TypeError):
        return []


# ═══════════════════════════════════════════════════════════════════════
# Markdown building blocks
# ═══════════════════════════════════════════════════════════════════════


def md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    """Build a markdown table. Returns "_(no data)_" if rows is empty."""
    if not rows:
        return "_(无数据)_\n"
    out = ["| " + " | ".join(headers) + " |"]
    out.append("| " + " | ".join("---" for _ in headers) + " |")
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out) + "\n"


def md_heading(text: str, level: int = 2) -> str:
    return f"\n{'#' * level} {text}\n"


def md_quote(text: str) -> str:
    return f"> {text}\n"


def md_kv(d: dict) -> str:
    """Render a dict as `key: value` lines (one per line)."""
    return "\n".join(f"- **{k}**: {v}" for k, v in d.items()) + "\n"


# ═══════════════════════════════════════════════════════════════════════
# Output dispatch
# ═══════════════════════════════════════════════════════════════════════


def write_report(content: str | dict, output: str | None, fmt: str = "md") -> str:
    """Write content to disk. Returns the path written.

    - `fmt="md"` or `fmt="json"`: writes file
    - `fmt="console"`: prints to stdout, returns "" (no file)
    - `output` is None and fmt is not "console": returns content unchanged
      (caller decides what to do — typically print or return)
    """
    if fmt == "console":
        if isinstance(content, dict):
            print(json.dumps(content, ensure_ascii=False, indent=2, default=str))
        else:
            print(content)
        return ""

    if output is None:
        return content if isinstance(content, str) else json.dumps(content, ensure_ascii=False, indent=2, default=str)

    p = Path(output)
    p.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "json":
        p.write_text(json.dumps(content, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    else:
        p.write_text(content if isinstance(content, str) else str(content), encoding="utf-8")
    return str(p)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
