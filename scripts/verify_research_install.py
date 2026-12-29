"""Verify PEP 610 installation receipts before passing provenance to QSearch."""

from __future__ import annotations

import json
import re
from importlib.metadata import distribution
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORE = "20244b48b6d54d43bb3f12a463eb6af726a792f8"
PROJECTS = {"quant-core", "quant-data-platform", "factor-compute", "factor-evaluation", "alpha-governor"}


def pinned_commits() -> dict[str, str]:
    pins = {}
    for name in ("requirements-research.txt", "requirements-qdata.txt"):
        for line in (ROOT / name).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or line == "-r requirements-qdata.txt":
                continue
            match = re.fullmatch(r"([a-z-]+) @ git\+https://github.com/yuping322/\1\.git@([a-f0-9]{40}|v2\.0\.0)", line)
            if not match or match[1] in pins:
                raise ValueError(f"Invalid or duplicate project pin in {name}")
            project, rev = match.groups()
            if rev == "v2.0.0" and project == "quant-core":
                rev = CORE
            if len(rev) != 40 or not rev.strip("0"):
                raise ValueError(f"Missing commit for {project}")
            pins[project] = rev
    if set(pins) != PROJECTS:
        raise ValueError("Incomplete research dependencies")
    return pins


def verified_environment() -> dict[str, str]:
    pins = pinned_commits()
    for project, expected in pins.items():
        receipt = json.loads(distribution(project).read_text("direct_url.json") or "{}")
        info = receipt.get("vcs_info", {})
        if info.get("vcs") != "git" or info.get("commit_id") != expected:
            raise ValueError(f"Installed revision for {project} does not match the research lock")
    return {
        f"QSEARCH_{project.upper().replace('-', '_')}_COMMIT": pins[project]
        for project in ("factor-compute", "factor-evaluation")
    }


if __name__ == "__main__":
    for key, value in verified_environment().items():
        print(f"{key}={value}")
