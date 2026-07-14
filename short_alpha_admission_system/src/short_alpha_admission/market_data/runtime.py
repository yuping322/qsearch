from __future__ import annotations

from pathlib import Path
from typing import Any

from .local_tushare import LocalTushareProvider


def local_provider_from_config(root: Path, project_root: Path, data_config: Any) -> LocalTushareProvider:
    """Build the project-owned provider from a runtime config.

    Both admission and paper runs use this function so a paper book cannot
    silently read a different cache or factor artifact than its review run.
    """
    data_root = Path(data_config.root).expanduser() if data_config.root else root
    if not data_root.is_absolute():
        data_root = (project_root / data_root).resolve()
    factor_cache_root = Path(data_config.factor_cache_root).expanduser() if data_config.factor_cache_root else None
    if factor_cache_root is not None and not factor_cache_root.is_absolute():
        factor_cache_root = (project_root / factor_cache_root).resolve()
    return LocalTushareProvider(data_root, strict=data_config.strict, factor_cache_root=factor_cache_root)
