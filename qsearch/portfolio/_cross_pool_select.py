"""Cross-pool factor selection.

Lifts the cross-pool enrichment logic from scripts/backtest_v51_crosspool_weekly
into a reusable qgrid.portfolio primitive.

Design contract:
    1. `cross_pool_select()` takes a dict mapping pool_name → list of
       factor dicts, and enriches smaller/lower-coverage pools with
       high-quality factors from larger pools.
    2. Deduplication is by a configurable key (default "expression").
    3. Per-family caps prevent concentration in a single factor family.
    4. The function is pure — no DB access, no side effects.

Typical usage:
    >>> pool_factors = {
    ...     "csi500":  [...],
    ...     "csi1000": [...],
    ...     "hs300":   [...],
    ...     "sz50":    [...],
    ... }
    >>> selected = cross_pool_select(pool_factors, target_pool="sz50")
    >>> # selected contains sz50's own factors + enriched from csi1000
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)


@dataclass
class CrossPoolSelectConfig:
    """Configuration for cross-pool factor selection.

    Attributes:
        donor_pools: List of pool names to borrow from, in priority
                     order. Default: ["csi1000", "csi2000"].
        min_factors: Minimum number of factors required for a pool.
                     If the target pool has fewer than this after
                     deduplication, enrichment is triggered.
        max_per_family: Maximum number of factors per family in the
                        final selection. Default 3.
        dedup_key: Key in the factor dict used for deduplication.
                   Default "expression".
        score_key: Key in the factor dict used for ranking within a
                   family. Default "sharpe".
        score_descending: If True, higher score is better. Default True.
    """

    donor_pools: list[str] = field(default_factory=lambda: ["csi1000", "csi2000"])
    min_factors: int = 8
    max_per_family: int = 3
    dedup_key: str = "expression"
    score_key: str = "sharpe"
    score_descending: bool = True

    def __post_init__(self) -> None:
        if self.min_factors < 1:
            raise ValueError(f"min_factors must be ≥ 1, got {self.min_factors}")
        if self.max_per_family < 1:
            raise ValueError(f"max_per_family must be ≥ 1, got {self.max_per_family}")
        if not self.donor_pools:
            raise ValueError("donor_pools must be non-empty")


@dataclass
class CrossPoolSelectResult:
    """Result of a cross-pool factor selection.

    Attributes:
        selected: List of selected factor dicts for the target pool.
        n_own: Number of factors from the target pool itself.
        n_borrowed: Number of factors borrowed from donor pools.
        family_breakdown: Dict mapping family name → count.
        config: The CrossPoolSelectConfig used.
    """

    selected: list[dict[str, Any]]
    n_own: int
    n_borrowed: int
    family_breakdown: dict[str, int]
    config: CrossPoolSelectConfig

    def summary_dict(self) -> dict:
        """Return summary as a flat dict (for logging / JSON)."""
        return {
            "n_selected": len(self.selected),
            "n_own": self.n_own,
            "n_borrowed": self.n_borrowed,
            "family_breakdown": self.family_breakdown,
        }


def cross_pool_select(
    pool_factors: dict[str, list[dict[str, Any]]],
    target_pool: str,
    config: Optional[CrossPoolSelectConfig] = None,
) -> CrossPoolSelectResult:
    """Select factors for a target pool, enriching from donor pools.

    The algorithm:
        1. Start with the target pool's own factors.
        2. If len(own) < config.min_factors, borrow from donor pools
           in priority order until min_factors is met or donors are
           exhausted.
        3. Deduplicate by `config.dedup_key`.
        4. Group by family and cap at `config.max_per_family` per
           family, keeping the highest-scoring factors.

    Args:
        pool_factors: Dict mapping pool_name → list of factor dicts.
                      Each factor dict must contain at least the keys
                      specified by `dedup_key` and `score_key`.
        target_pool: The pool to select factors for.
        config: CrossPoolSelectConfig. If None, uses defaults.

    Returns:
        CrossPoolSelectResult.

    Raises:
        ValueError: If target_pool is not in pool_factors, or if
                    config validation fails.

    Example:
        >>> pool_factors = {
        ...     "csi500": [{"expression": "close", "family": "price", "sharpe": 1.5}],
        ...     "csi1000": [{"expression": "volume", "family": "volume", "sharpe": 2.0}],
        ... }
        >>> result = cross_pool_select(pool_factors, target_pool="csi500")
        >>> print(result.summary_dict())
    """
    cfg = config or CrossPoolSelectConfig()

    if target_pool not in pool_factors:
        raise ValueError(f"target_pool {target_pool!r} not found in pool_factors")

    own = list(pool_factors[target_pool])
    seen: set[str] = set()
    selected: list[dict[str, Any]] = []
    n_own = 0
    n_borrowed = 0

    # Helper: add factors from a source list, tracking provenance
    def _add_from(source: list[dict[str, Any]], is_own: bool) -> None:
        nonlocal n_own, n_borrowed
        for f in source:
            key = str(f.get(cfg.dedup_key, ""))
            if not key or key in seen:
                continue
            seen.add(key)
            selected.append(dict(f))
            if is_own:
                n_own += 1
            else:
                n_borrowed += 1

    # Step 1: own factors first
    _add_from(own, is_own=True)

    # Step 2: borrow from donor pools if needed
    if len(selected) < cfg.min_factors:
        for donor in cfg.donor_pools:
            if donor == target_pool:
                continue
            donor_factors = pool_factors.get(donor, [])
            if not donor_factors:
                continue
            _add_from(donor_factors, is_own=False)
            if len(selected) >= cfg.min_factors:
                break

    # Step 3: per-family cap
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for f in selected:
        fam = str(f.get("family", "unknown"))
        by_family[fam].append(f)

    final_selected: list[dict[str, Any]] = []
    family_breakdown: dict[str, int] = {}
    for fam, flist in by_family.items():
        flist.sort(
            key=lambda x: x.get(cfg.score_key, 0.0),
            reverse=cfg.score_descending,
        )
        capped = flist[: cfg.max_per_family]
        final_selected.extend(capped)
        family_breakdown[fam] = len(capped)

    # Preserve overall ranking: sort final list by score descending
    final_selected.sort(
        key=lambda x: x.get(cfg.score_key, 0.0),
        reverse=cfg.score_descending,
    )

    return CrossPoolSelectResult(
        selected=final_selected,
        n_own=n_own,
        n_borrowed=n_borrowed,
        family_breakdown=family_breakdown,
        config=cfg,
    )
