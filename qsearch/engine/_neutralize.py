"""Factor neutralization — compatibility re-export of ``qsearch.lib._neutralize_core``.

Consolidated to eliminate duplicate neutralization code between
``qsearch.engine._neutralize`` and ``qsearch.lib._neutralize_core``.
"""

from __future__ import annotations

from qsearch.lib._neutralize_core import (
    _cap_neutralize_group,
    _detect_date_column,
    _flatten_groupby_result,
    _industry_neutralize_group,
    cap_neutralize,
    industry_neutralize,
    neutralize,
)

__all__ = [
    "cap_neutralize",
    "industry_neutralize",
    "neutralize",
    "_cap_neutralize_group",
    "_detect_date_column",
    "_flatten_groupby_result",
    "_industry_neutralize_group",
]
