"""从 YAML 加载因子列表。"""
from __future__ import annotations

from typing import Any

import yaml

from qsearch.strategy._config import FactorSpec, normalize_factors


def load_yaml(path: str, group: str | None = None) -> list[FactorSpec]:
    """从 YAML 文件加载因子列表。

    Args:
        path: YAML 文件路径
        group: 可选，只加载某个主题组的因子。None 则加载全部。

    Returns:
        list[FactorSpec]
    """
    with open(path) as f:
        data: dict[str, Any] = yaml.safe_load(f)

    all_factors: list[tuple[str, str, str]] = []
    groups = data.get("groups", [])

    for g in groups:
        gname = g.get("name", "")
        if group and gname != group:
            continue
        for factor in g.get("factors", []):
            all_factors.append((
                factor["name"],
                factor["expr"],
                gname,
            ))

    return normalize_factors(all_factors)


def list_groups(path: str) -> list[dict]:
    """列出 YAML 中的所有主题组信息。

    Returns:
        [{name, description, tags, count}, ...]
    """
    with open(path) as f:
        data = yaml.safe_load(f)
    return [
        {
            "name": g.get("name", ""),
            "description": g.get("description", ""),
            "tags": g.get("tags", []),
            "count": len(g.get("factors", [])),
        }
        for g in data.get("groups", [])
    ]
