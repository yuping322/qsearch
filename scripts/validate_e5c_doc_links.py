"""Validate that the main E5c docs point to existing local files."""

from __future__ import annotations

from pathlib import Path
import re


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOC_DIR = PROJECT_ROOT / "docs"

TARGET_DOCS = [
    DOC_DIR / "beta_alpha_home.md",
    DOC_DIR / "beta_alpha_e5c_launchpad.md",
    DOC_DIR / "beta_alpha_e5c_handoff.md",
    DOC_DIR / "beta_alpha_e5c_runbook.md",
    DOC_DIR / "beta_alpha_e5c_config_note.md",
    DOC_DIR / "beta_alpha_e5c_validation_note.md",
]

LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")


def _resolve(link: str, source: Path) -> Path | None:
    if link.startswith("http://") or link.startswith("https://"):
        return None
    if link.startswith("#"):
        return None
    path = link.split("#", 1)[0]
    if path.startswith("../"):
        return (source.parent / path).resolve()
    if path.startswith("./"):
        return (source.parent / path).resolve()
    if path.startswith("/"):
        return (PROJECT_ROOT / path.lstrip("/")).resolve()
    return (source.parent / path).resolve()


def main() -> int:
    errors: list[str] = []
    for doc in TARGET_DOCS:
        if not doc.exists():
            errors.append(f"missing doc: {doc.relative_to(PROJECT_ROOT)}")
            continue
        text = doc.read_text(encoding="utf-8")
        for link in LINK_RE.findall(text):
            resolved = _resolve(link, doc)
            if resolved is None:
                continue
            if not resolved.exists():
                errors.append(f"broken link in {doc.relative_to(PROJECT_ROOT)} -> {link}")

    if errors:
        print("E5c doc link validation failed:")
        for err in errors:
            print(f"- {err}")
        return 1

    print(f"E5c doc link validation passed for {len(TARGET_DOCS)} docs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
