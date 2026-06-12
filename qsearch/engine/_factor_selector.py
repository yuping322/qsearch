"""Factor selection utilities — diversity-based curation.

Lifts the Jaccard-diversity and family-cap selection logic from
scripts/bt_v20, bt_v21, bt_v22, and build_v26_aplus into reusable
qgrid.engine primitives.

Design contract:
    1. `select_diverse_jaccard()` — greedily select top-scoring
       candidates while maintaining low Jaccard overlap between
       their underlying field sets.
    2. `select_diverse_by_family()` — greedily select top-scoring
       candidates while capping the number selected per factor
       family.
    3. Both functions are pure — no DB access, no side effects.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)


@dataclass
class DiverseSelectConfig:
    """Configuration for diversity-based factor selection.

    Attributes:
        max_n: Maximum number of factors to select. Must be ≥ 1.
        score_key: Dict key used for ranking candidates.
                   Default "sharpe".
        score_descending: If True, higher score is better.
                          Default True.
    """

    max_n: int = 15
    score_key: str = "sharpe"
    score_descending: bool = True

    def __post_init__(self) -> None:
        if self.max_n < 1:
            raise ValueError(f"max_n must be ≥ 1, got {self.max_n}")


@dataclass
class JaccardConfig(DiverseSelectConfig):
    """Config for Jaccard-diversity selection.

    Attributes:
        jaccard_threshold: Maximum allowed Jaccard similarity
                           between the field sets of any two
                           selected candidates. Default 0.25.
        fields_key: Dict key containing the candidate's field set.
                    Default "fields" (expected as a set or list).
        max_per_fieldset: Maximum candidates to keep from each
                          identical field set before Jaccard
                          filtering. Default 2.
    """

    jaccard_threshold: float = 0.25
    fields_key: str = "fields"
    max_per_fieldset: int = 2

    def __post_init__(self) -> None:
        super().__post_init__()
        if not 0.0 <= self.jaccard_threshold <= 1.0:
            raise ValueError(
                f"jaccard_threshold must be in [0, 1], got {self.jaccard_threshold}"
            )
        if self.max_per_fieldset < 1:
            raise ValueError(
                f"max_per_fieldset must be ≥ 1, got {self.max_per_fieldset}"
            )


@dataclass
class FamilyCapConfig(DiverseSelectConfig):
    """Config for family-cap diversity selection.

    Attributes:
        max_per_family: Maximum number of candidates per family.
                        Default 4.
        families_key: Dict key containing the candidate's family
                      set. Default "families" (expected as a set
                      or list).
    """

    max_per_family: int = 4
    families_key: str = "families"

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.max_per_family < 1:
            raise ValueError(
                f"max_per_family must be ≥ 1, got {self.max_per_family}"
            )


def _jaccard(a: set, b: set) -> float:
    """Compute Jaccard similarity between two sets."""
    if not a and not b:
        return 1.0  # Both empty → identical
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union > 0 else 0.0


def select_diverse_jaccard(
    candidates: list[dict[str, Any]],
    config: Optional[JaccardConfig] = None,
) -> list[dict[str, Any]]:
    """Select diverse candidates using Jaccard similarity on field sets.

    Algorithm (from bt_v20):
        1. Group candidates by their exact field set.
        2. From each group, keep the top `max_per_fieldset` by score.
        3. Sort all kept candidates by score descending.
        4. Greedily walk the list: add a candidate if its Jaccard
           similarity with *every* already-selected candidate's field
           set is ≤ `jaccard_threshold`.

    Args:
        candidates: List of factor dicts. Each dict must contain:
                    - `config.fields_key` (set/list of field names)
                    - `config.score_key` (numeric score)
        config: JaccardConfig. If None, uses defaults.

    Returns:
        List of selected factor dicts (a shallow-copied subset of
        the input).

    Example:
        >>> cands = [
        ...     {"expr": "close/volume", "fields": {"close", "volume"}, "sharpe": 1.5},
        ...     {"expr": "open/close", "fields": {"open", "close"}, "sharpe": 1.4},
        ... ]
        >>> selected = select_diverse_jaccard(cands)
    """
    cfg = config or JaccardConfig()

    if not candidates:
        return []

    # Step 1: group by exact field set
    groups: dict[frozenset, list[dict[str, Any]]] = defaultdict(list)
    for c in candidates:
        fields = c.get(cfg.fields_key, set())
        if isinstance(fields, (list, tuple)):
            fields = set(fields)
        groups[frozenset(fields)].append(c)

    # Step 2: keep top max_per_fieldset from each group
    kept: list[dict[str, Any]] = []
    for _fs_key, grp in groups.items():
        grp_sorted = sorted(
            grp,
            key=lambda x: x.get(cfg.score_key, 0.0),
            reverse=cfg.score_descending,
        )
        kept.extend(grp_sorted[: cfg.max_per_fieldset])

    # Step 3: sort all kept candidates by score
    kept.sort(
        key=lambda x: x.get(cfg.score_key, 0.0),
        reverse=cfg.score_descending,
    )

    # Step 4: greedy Jaccard filter
    final: list[dict[str, Any]] = []
    seen_fieldsets: list[set] = []
    for c in kept:
        if len(final) >= cfg.max_n:
            break
        fields = set(c.get(cfg.fields_key, set()))
        overlap = False
        for sf in seen_fieldsets:
            if _jaccard(fields, sf) > cfg.jaccard_threshold:
                overlap = True
                break
        if not overlap:
            final.append(dict(c))
            seen_fieldsets.append(fields)

    return final


def select_diverse_by_family(
    candidates: list[dict[str, Any]],
    config: Optional[FamilyCapConfig] = None,
) -> list[dict[str, Any]]:
    """Select diverse candidates by capping per-family count.

    Algorithm (from bt_v21):
        1. Sort candidates by score descending.
        2. Greedily walk the list: add a candidate only if *all*
           of its families have not yet reached `max_per_family`.
        3. Stop when `max_n` candidates are selected.

    Args:
        candidates: List of factor dicts. Each dict must contain:
                    - `config.families_key` (set/list of family names)
                    - `config.score_key` (numeric score)
        config: FamilyCapConfig. If None, uses defaults.

    Returns:
        List of selected factor dicts.

    Example:
        >>> cands = [
        ...     {"expr": "close/volume", "families": {"price"}, "sharpe": 1.5},
        ...     {"expr": "open/close", "families": {"price"}, "sharpe": 1.4},
        ... ]
        >>> selected = select_diverse_by_family(cands)
    """
    cfg = config or FamilyCapConfig()

    if not candidates:
        return []

    sorted_cands = sorted(
        candidates,
        key=lambda x: x.get(cfg.score_key, 0.0),
        reverse=cfg.score_descending,
    )

    family_counts: dict[str, int] = defaultdict(int)
    final: list[dict[str, Any]] = []

    for c in sorted_cands:
        if len(final) >= cfg.max_n:
            break
        families = c.get(cfg.families_key, {"other"})
        if isinstance(families, (list, tuple)):
            families = set(families)
        elif isinstance(families, str):
            families = {families}

        if all(family_counts[f] < cfg.max_per_family for f in families):
            for f in families:
                family_counts[f] += 1
            final.append(dict(c))

    return final
