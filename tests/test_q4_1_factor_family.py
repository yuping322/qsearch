"""P-R-Q4.1 — Tests for qgrid.engine.factor_family.

Lifts the FIELD_FAMILIES + classify_fields logic from scripts/bt_v17
into a reusable qgrid.engine primitive.
"""

from __future__ import annotations

import pytest


def test_classify_single_field():
    from qsearch.engine import classify_fields
    assert classify_fields("close") == {"price"}
    assert classify_fields("volume") == {"volume", "liquidity"}
    # "roe" matches quality (exact "roe"); "roe_q" is NOT a substring of "roe"
    assert classify_fields("roe") == {"quality"}


def test_classify_multiple_fields():
    from qsearch.engine import classify_fields
    result = classify_fields({"close", "volume", "roe"})
    assert "price" in result
    assert "volume" in result
    assert "quality" in result


def test_classify_unknown_field_returns_other():
    from qsearch.engine import classify_fields
    assert classify_fields({"xyz123", "abc"}) == {"other"}


def test_classify_expression_extracts_tokens():
    from qsearch.engine import classify_expression
    result = classify_expression("ts_corr(close, volume, 20)")
    assert "price" in result
    assert "volume" in result


def test_classify_expression_with_multiple_families():
    from qsearch.engine import classify_expression
    result = classify_expression("(close - open) / volume * roe")
    assert "price" in result
    assert "volume" in result
    assert "quality" in result


def test_field_families_is_non_empty_dict():
    from qsearch.engine import FIELD_FAMILIES
    assert isinstance(FIELD_FAMILIES, dict)
    assert len(FIELD_FAMILIES) > 0
    for fam, members in FIELD_FAMILIES.items():
        assert isinstance(fam, str)
        assert isinstance(members, set)
        assert len(members) > 0
