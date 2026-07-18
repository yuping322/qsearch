from __future__ import annotations

"""Workspace-owned paths for generated admission artifacts.

The package can be invoked from the repository root, the project directory, or
an installed console script.  Generated outputs must not depend on that cwd.
"""

from pathlib import Path


def workspace_root(project_root: Path) -> Path:
    """Return the qsearch workspace that owns ``short_alpha_admission_system``."""
    return project_root.resolve().parent


def canonical_output_root(project_root: Path) -> Path:
    return workspace_root(project_root) / "output" / "short_alpha_review"


def resolve_output_root(project_root: Path, configured: str | Path | None, *, kind: str = "runs") -> Path:
    """Resolve an output root against the workspace, never the current cwd.

    ``configured`` may be an absolute local path for an explicit test or
    recovery run.  Relative values are always workspace relative.
    """
    if configured is None:
        return canonical_output_root(project_root) / kind
    candidate = Path(configured).expanduser()
    if not candidate.is_absolute():
        candidate = workspace_root(project_root) / candidate
    return candidate.resolve()


def paper_root(project_root: Path) -> Path:
    return canonical_output_root(project_root) / "paper"


def data_release_root(project_root: Path) -> Path:
    return canonical_output_root(project_root) / "data_refresh"
