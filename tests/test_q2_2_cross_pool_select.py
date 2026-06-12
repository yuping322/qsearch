"""P-R-Q2.2 — Comprehensive tests for qgrid.portfolio.cross_pool_select.

Lifts the cross-pool enrichment logic from scripts/backtest_v51_crosspool_weekly
into a reusable qgrid.portfolio primitive. Tests cover:
    1. Own-pool-only selection (no enrichment needed)
    2. Cross-pool enrichment (borrow from donor pools)
    3. Deduplication by expression key
    4. Per-family cap
    5. Config validation
    6. Edge cases (empty pools, missing target pool)
"""

from __future__ import annotations

import pytest


# ────────────────────────────────────────────────────────────────────
# Synthetic data helpers
# ────────────────────────────────────────────────────────────────────


def _make_factor(expression: str, family: str, sharpe: float) -> dict:
    return {"expression": expression, "family": family, "sharpe": sharpe}


# ────────────────────────────────────────────────────────────────────
# Unit tests: config validation
# ────────────────────────────────────────────────────────────────────


def test_cross_pool_config_rejects_invalid_min_factors():
    from qsearch.portfolio import CrossPoolSelectConfig
    with pytest.raises(ValueError, match="min_factors"):
        CrossPoolSelectConfig(min_factors=0)


def test_cross_pool_config_rejects_invalid_max_per_family():
    from qsearch.portfolio import CrossPoolSelectConfig
    with pytest.raises(ValueError, match="max_per_family"):
        CrossPoolSelectConfig(max_per_family=0)


def test_cross_pool_config_rejects_empty_donor_pools():
    from qsearch.portfolio import CrossPoolSelectConfig
    with pytest.raises(ValueError, match="donor_pools"):
        CrossPoolSelectConfig(donor_pools=[])


def test_cross_pool_config_accepts_valid_values():
    from qsearch.portfolio import CrossPoolSelectConfig
    cfg = CrossPoolSelectConfig(min_factors=5, max_per_family=2)
    assert cfg.min_factors == 5
    assert cfg.max_per_family == 2


# ────────────────────────────────────────────────────────────────────
# Unit tests: basic selection
# ────────────────────────────────────────────────────────────────────


def test_cross_pool_own_pool_sufficient_no_borrow():
    """When the target pool has enough factors, no borrowing occurs."""
    from qsearch.portfolio import cross_pool_select, CrossPoolSelectConfig
    pool_factors = {
        "csi500": [_make_factor(f"f{i}", f"family_{i % 4}", 1.5 + i * 0.1) for i in range(10)],
        "csi1000": [_make_factor(f"g{i}", "volume", 2.0) for i in range(5)],
    }
    cfg = CrossPoolSelectConfig(max_per_family=10)
    result = cross_pool_select(pool_factors, target_pool="csi500", config=cfg)
    assert result.n_own == 10
    assert result.n_borrowed == 0
    assert len(result.selected) == 10


def test_cross_pool_borrows_when_own_pool_insufficient():
    """When the target pool has fewer than min_factors, borrow
    from donor pools.
    """
    from qsearch.portfolio import cross_pool_select, CrossPoolSelectConfig
    pool_factors = {
        "sz50": [_make_factor("f1", "price", 1.5)],
        "csi1000": [
            _make_factor("g1", "volume", 2.0),
            _make_factor("g2", "volume", 1.8),
            _make_factor("g3", "momentum", 2.2),
        ],
    }
    cfg = CrossPoolSelectConfig(min_factors=3, donor_pools=["csi1000"], max_per_family=10)
    result = cross_pool_select(pool_factors, target_pool="sz50", config=cfg)
    assert result.n_own == 1
    # All 3 donor factors are borrowed (own=1 + borrowed=3 = 4 ≥ min_factors=3)
    assert result.n_borrowed == 3
    assert len(result.selected) == 4


def test_cross_pool_does_not_borrow_when_sufficient():
    """When own pool meets min_factors, donor pools are ignored."""
    from qsearch.portfolio import cross_pool_select, CrossPoolSelectConfig
    pool_factors = {
        "csi500": [_make_factor(f"f{i}", f"family_{i % 4}", 1.5) for i in range(10)],
        "csi1000": [_make_factor(f"g{i}", "volume", 2.0) for i in range(10)],
    }
    cfg = CrossPoolSelectConfig(min_factors=5, donor_pools=["csi1000"], max_per_family=10)
    result = cross_pool_select(pool_factors, target_pool="csi500", config=cfg)
    assert result.n_borrowed == 0
    assert len(result.selected) == 10


# ────────────────────────────────────────────────────────────────────
# Unit tests: deduplication
# ────────────────────────────────────────────────────────────────────


def test_cross_pool_deduplicates_by_expression():
    """If a factor expression appears in both target and donor pools,
    only the target pool's copy is kept.
    """
    from qsearch.portfolio import cross_pool_select, CrossPoolSelectConfig
    pool_factors = {
        "sz50": [_make_factor("shared_expr", "price", 1.5)],
        "csi1000": [
            _make_factor("shared_expr", "price", 2.5),  # same expression
            _make_factor("unique", "volume", 2.0),
        ],
    }
    cfg = CrossPoolSelectConfig(min_factors=2, donor_pools=["csi1000"])
    result = cross_pool_select(pool_factors, target_pool="sz50", config=cfg)
    # Only 2 unique expressions: shared_expr + unique
    assert len(result.selected) == 2
    # shared_expr should come from sz50 (own pool processed first)
    sharpe_values = [f["sharpe"] for f in result.selected]
    assert 1.5 in sharpe_values
    assert 2.5 not in sharpe_values


# ────────────────────────────────────────────────────────────────────
# Unit tests: per-family cap
# ────────────────────────────────────────────────────────────────────


def test_cross_pool_per_family_cap():
    """With max_per_family=2, no family should contribute more than
    2 factors to the final selection.
    """
    from qsearch.portfolio import cross_pool_select, CrossPoolSelectConfig
    pool_factors = {
        "csi500": [
            _make_factor("f1", "price", 1.5),
            _make_factor("f2", "price", 1.4),
            _make_factor("f3", "price", 1.3),
            _make_factor("f4", "price", 1.2),
            _make_factor("v1", "volume", 2.0),
        ],
    }
    cfg = CrossPoolSelectConfig(min_factors=1, max_per_family=2)
    result = cross_pool_select(pool_factors, target_pool="csi500", config=cfg)
    # price family capped at 2, volume family has 1
    assert len(result.selected) == 3
    assert result.family_breakdown.get("price") == 2
    assert result.family_breakdown.get("volume") == 1


def test_cross_pool_per_family_cap_keeps_highest_score():
    """When capping a family, the highest-scoring factors should be
    retained.
    """
    from qsearch.portfolio import cross_pool_select, CrossPoolSelectConfig
    pool_factors = {
        "csi500": [
            _make_factor("f1", "price", 1.5),
            _make_factor("f2", "price", 2.5),  # highest
            _make_factor("f3", "price", 0.5),  # lowest
        ],
    }
    cfg = CrossPoolSelectConfig(min_factors=1, max_per_family=2)
    result = cross_pool_select(pool_factors, target_pool="csi500", config=cfg)
    expressions = {f["expression"] for f in result.selected}
    assert "f2" in expressions
    assert "f1" in expressions
    assert "f3" not in expressions


# ────────────────────────────────────────────────────────────────────
# Unit tests: ranking
# ────────────────────────────────────────────────────────────────────


def test_cross_pool_final_list_sorted_by_score_descending():
    """The final selected list should be sorted by score descending."""
    from qsearch.portfolio import cross_pool_select
    pool_factors = {
        "csi500": [
            _make_factor("low", "price", 1.0),
            _make_factor("high", "price", 3.0),
            _make_factor("mid", "price", 2.0),
        ],
    }
    result = cross_pool_select(pool_factors, target_pool="csi500")
    sharpe_values = [f["sharpe"] for f in result.selected]
    assert sharpe_values == [3.0, 2.0, 1.0]


# ────────────────────────────────────────────────────────────────────
# Unit tests: edge cases
# ────────────────────────────────────────────────────────────────────


def test_cross_pool_missing_target_raises():
    from qsearch.portfolio import cross_pool_select
    with pytest.raises(ValueError, match="target_pool"):
        cross_pool_select({}, target_pool="csi500")


def test_cross_pool_empty_target_borrows_all():
    """If target pool has 0 factors, all selected factors are borrowed."""
    from qsearch.portfolio import cross_pool_select, CrossPoolSelectConfig
    pool_factors = {
        "sz50": [],
        "csi1000": [
            _make_factor("g1", "volume", 2.0),
            _make_factor("g2", "momentum", 1.8),
        ],
    }
    cfg = CrossPoolSelectConfig(min_factors=1, donor_pools=["csi1000"])
    result = cross_pool_select(pool_factors, target_pool="sz50", config=cfg)
    assert result.n_own == 0
    assert result.n_borrowed == 2
    assert len(result.selected) == 2


def test_cross_pool_donor_pool_missing_skips_gracefully():
    """If a donor pool is not in pool_factors, it is silently skipped."""
    from qsearch.portfolio import cross_pool_select, CrossPoolSelectConfig
    pool_factors = {
        "sz50": [_make_factor("f1", "price", 1.5)],
        "csi1000": [_make_factor("g1", "volume", 2.0)],
    }
    cfg = CrossPoolSelectConfig(min_factors=2, donor_pools=["csi2000", "csi1000"])
    result = cross_pool_select(pool_factors, target_pool="sz50", config=cfg)
    # csi2000 is missing → skipped, then csi1000 provides g1
    assert result.n_borrowed == 1
    assert len(result.selected) == 2


# ────────────────────────────────────────────────────────────────────
# Unit tests: summary_dict
# ────────────────────────────────────────────────────────────────────


def test_cross_pool_summary_dict_contains_expected_keys():
    from qsearch.portfolio import cross_pool_select
    pool_factors = {
        "csi500": [_make_factor("f1", "price", 1.5)],
    }
    result = cross_pool_select(pool_factors, target_pool="csi500")
    s = result.summary_dict()
    expected = {"n_selected", "n_own", "n_borrowed", "family_breakdown"}
    assert set(s.keys()) == expected


# ────────────────────────────────────────────────────────────────────
# Unit tests: custom dedup_key / score_key
# ────────────────────────────────────────────────────────────────────


def test_cross_pool_custom_dedup_key():
    """Use a custom key for deduplication."""
    from qsearch.portfolio import cross_pool_select, CrossPoolSelectConfig
    pool_factors = {
        "csi500": [{"id": "a", "family": "price", "score": 1.5}],
        "csi1000": [{"id": "a", "family": "volume", "score": 2.0}],
    }
    cfg = CrossPoolSelectConfig(min_factors=1, dedup_key="id", score_key="score")
    result = cross_pool_select(pool_factors, target_pool="csi500", config=cfg)
    assert len(result.selected) == 1
    assert result.selected[0]["id"] == "a"


def test_cross_pool_custom_score_key_ascending():
    """Use a custom score key with ascending order (lower is better)."""
    from qsearch.portfolio import cross_pool_select, CrossPoolSelectConfig
    pool_factors = {
        "csi500": [
            {"expression": "high", "family": "price", "turnover": 0.5},
            {"expression": "low", "family": "price", "turnover": 0.1},
        ],
    }
    cfg = CrossPoolSelectConfig(
        min_factors=1, score_key="turnover", score_descending=False
    )
    result = cross_pool_select(pool_factors, target_pool="csi500", config=cfg)
    # Lower turnover is better → low comes first
    to_values = [f["turnover"] for f in result.selected]
    assert to_values == [0.1, 0.5]
