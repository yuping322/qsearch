"""P-R-Q4.3 — Comprehensive tests for qgrid.engine.factor_selector.

Lifts the diversity-based selection logic from scripts/bt_v20 (Jaccard)
and bt_v21 (family cap) into reusable qgrid.engine primitives. Tests cover:
    1. Jaccard-diversity selection
    2. Family-cap selection
    3. Config validation
    4. Edge cases (empty candidates, all same family, identical fields)
"""

from __future__ import annotations

import pytest


def _make_candidate(expression: str, fields: set[str], families: set[str], sharpe: float) -> dict:
    return {"expression": expression, "fields": fields, "families": families, "sharpe": sharpe}


# ────────────────────────────────────────────────────────────────────
# Unit tests: config validation
# ────────────────────────────────────────────────────────────────────


def test_jaccard_config_rejects_invalid_max_n():
    from qsearch.engine import JaccardConfig
    with pytest.raises(ValueError, match="max_n"):
        JaccardConfig(max_n=0)


def test_jaccard_config_rejects_invalid_threshold():
    from qsearch.engine import JaccardConfig
    with pytest.raises(ValueError, match="jaccard_threshold"):
        JaccardConfig(jaccard_threshold=1.5)


def test_family_cap_config_rejects_invalid_max_per_family():
    from qsearch.engine import FamilyCapConfig
    with pytest.raises(ValueError, match="max_per_family"):
        FamilyCapConfig(max_per_family=0)


# ────────────────────────────────────────────────────────────────────
# Unit tests: select_diverse_jaccard
# ────────────────────────────────────────────────────────────────────


def test_jaccard_empty_candidates_returns_empty():
    from qsearch.engine import select_diverse_jaccard
    assert select_diverse_jaccard([]) == []


def test_jaccard_selects_all_when_no_overlap():
    """When all candidates have disjoint field sets, all are selected."""
    from qsearch.engine import select_diverse_jaccard
    cands = [
        _make_candidate("a", {"close"}, {"price"}, 1.5),
        _make_candidate("b", {"volume"}, {"volume"}, 1.4),
        _make_candidate("c", {"roe"}, {"fundamental"}, 1.3),
    ]
    result = select_diverse_jaccard(cands)
    assert len(result) == 3


def test_jaccard_rejects_high_overlap():
    """When two candidates share > threshold fields, only the higher-
    scoring one is selected.
    """
    from qsearch.engine import select_diverse_jaccard, JaccardConfig
    cands = [
        _make_candidate("a", {"close", "volume", "high"}, {"price"}, 1.5),
        _make_candidate("b", {"close", "volume", "low"}, {"price"}, 1.4),
    ]
    # Jaccard = 2/4 = 0.5 > threshold 0.25 → b rejected
    cfg = JaccardConfig(jaccard_threshold=0.25, max_n=10)
    result = select_diverse_jaccard(cands, config=cfg)
    assert len(result) == 1
    assert result[0]["expression"] == "a"


def test_jaccard_accepts_low_overlap():
    """When Jaccard similarity is below threshold, both are kept."""
    from qsearch.engine import select_diverse_jaccard, JaccardConfig
    cands = [
        _make_candidate("a", {"close", "volume", "high", "low"}, {"price"}, 1.5),
        _make_candidate("b", {"close", "roe", "eps"}, {"fundamental"}, 1.4),
    ]
    # Jaccard = 1/6 ≈ 0.167 < threshold 0.25 → both kept
    cfg = JaccardConfig(jaccard_threshold=0.25, max_n=10)
    result = select_diverse_jaccard(cands, config=cfg)
    assert len(result) == 2


def test_jaccard_max_per_fieldset_limits_group():
    """With max_per_fieldset=1, only the top-scoring candidate from
    each identical field set is kept.
    """
    from qsearch.engine import select_diverse_jaccard, JaccardConfig
    cands = [
        _make_candidate("a1", {"close", "volume"}, {"price"}, 1.5),
        _make_candidate("a2", {"close", "volume"}, {"price"}, 1.4),
        _make_candidate("a3", {"close", "volume"}, {"price"}, 1.3),
    ]
    cfg = JaccardConfig(max_per_fieldset=1, max_n=10)
    result = select_diverse_jaccard(cands, config=cfg)
    assert len(result) == 1
    assert result[0]["expression"] == "a1"


def test_jaccard_respects_max_n():
    """Even with no overlap, selection stops at max_n."""
    from qsearch.engine import select_diverse_jaccard, JaccardConfig
    cands = [
        _make_candidate(f"c{i}", {f"f{i}"}, {"fam"}, float(i))
        for i in range(20)
    ]
    cfg = JaccardConfig(max_n=5)
    result = select_diverse_jaccard(cands, config=cfg)
    assert len(result) == 5


def test_jaccard_returns_shallow_copies():
    """Returned dicts should be independent copies."""
    from qsearch.engine import select_diverse_jaccard
    cands = [_make_candidate("a", {"close"}, {"price"}, 1.5)]
    result = select_diverse_jaccard(cands)
    result[0]["sharpe"] = 999.0
    assert cands[0]["sharpe"] == 1.5


# ────────────────────────────────────────────────────────────────────
# Unit tests: select_diverse_by_family
# ────────────────────────────────────────────────────────────────────


def test_family_cap_empty_candidates_returns_empty():
    from qsearch.engine import select_diverse_by_family
    assert select_diverse_by_family([]) == []


def test_family_cap_selects_all_when_families_diverse():
    """When each candidate is from a different family, all are selected."""
    from qsearch.engine import select_diverse_by_family
    cands = [
        _make_candidate("a", {"close"}, {"price"}, 1.5),
        _make_candidate("b", {"volume"}, {"volume"}, 1.4),
        _make_candidate("c", {"roe"}, {"fundamental"}, 1.3),
    ]
    result = select_diverse_by_family(cands)
    assert len(result) == 3


def test_family_cap_limits_same_family():
    """When max_per_family=2, only 2 candidates from the same family
    are kept.
    """
    from qsearch.engine import select_diverse_by_family, FamilyCapConfig
    cands = [
        _make_candidate("a1", {"close"}, {"price"}, 1.5),
        _make_candidate("a2", {"high"}, {"price"}, 1.4),
        _make_candidate("a3", {"low"}, {"price"}, 1.3),
        _make_candidate("a4", {"open"}, {"price"}, 1.2),
    ]
    cfg = FamilyCapConfig(max_per_family=2, max_n=10)
    result = select_diverse_by_family(cands, config=cfg)
    assert len(result) == 2
    assert result[0]["expression"] == "a1"
    assert result[1]["expression"] == "a2"


def test_family_cap_keeps_highest_score_within_family():
    """When capping, the highest-scoring candidates per family are kept."""
    from qsearch.engine import select_diverse_by_family, FamilyCapConfig
    cands = [
        _make_candidate("low", {"close"}, {"price"}, 1.0),
        _make_candidate("high", {"high"}, {"price"}, 2.0),
        _make_candidate("mid", {"low"}, {"price"}, 1.5),
    ]
    cfg = FamilyCapConfig(max_per_family=2, max_n=10)
    result = select_diverse_by_family(cands, config=cfg)
    expressions = [c["expression"] for c in result]
    assert "high" in expressions
    assert "mid" in expressions
    assert "low" not in expressions


def test_family_cap_multi_family_candidate_counts_all():
    """A candidate belonging to multiple families increments the count
    for *all* of its families.
    """
    from qsearch.engine import select_diverse_by_family, FamilyCapConfig
    cands = [
        _make_candidate("a", {"close", "volume"}, {"price", "volume"}, 1.5),
        _make_candidate("b", {"close", "roe"}, {"price", "fundamental"}, 1.4),
        _make_candidate("c", {"close", "eps"}, {"price", "fundamental"}, 1.3),
    ]
    cfg = FamilyCapConfig(max_per_family=2, max_n=10)
    result = select_diverse_by_family(cands, config=cfg)
    # a is selected (price=1, volume=1)
    # b is selected (price=2, fundamental=1)
    # c: price would become 3 > 2 → rejected
    assert len(result) == 2
    assert result[0]["expression"] == "a"
    assert result[1]["expression"] == "b"


def test_family_cap_respects_max_n():
    """Even with diverse families, selection stops at max_n."""
    from qsearch.engine import select_diverse_by_family, FamilyCapConfig
    cands = [
        _make_candidate(f"c{i}", {f"f{i}"}, {f"fam{i}"}, float(i))
        for i in range(20)
    ]
    cfg = FamilyCapConfig(max_n=5)
    result = select_diverse_by_family(cands, config=cfg)
    assert len(result) == 5


def test_family_cap_single_family_string():
    """A string family value should be treated as a single family."""
    from qsearch.engine import select_diverse_by_family, FamilyCapConfig
    cands = [
        {"expression": "a", "families": "price", "sharpe": 1.5},
        {"expression": "b", "families": "price", "sharpe": 1.4},
    ]
    cfg = FamilyCapConfig(max_per_family=1, max_n=10)
    result = select_diverse_by_family(cands, config=cfg)
    assert len(result) == 1
    assert result[0]["expression"] == "a"


def test_family_cap_returns_shallow_copies():
    """Returned dicts should be independent copies."""
    from qsearch.engine import select_diverse_by_family
    cands = [_make_candidate("a", {"close"}, {"price"}, 1.5)]
    result = select_diverse_by_family(cands)
    result[0]["sharpe"] = 999.0
    assert cands[0]["sharpe"] == 1.5
