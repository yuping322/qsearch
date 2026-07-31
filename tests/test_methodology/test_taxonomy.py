"""Tests for FactorTaxonomy."""
from __future__ import annotations

import pytest
from qsearch.methodology.taxonomy import FactorTaxonomy, FactorCategory, ResearchDirection


class TestFactorTaxonomy:
    """Test the FactorTaxonomy class."""

    def test_create_default_has_55_directions(self):
        tax = FactorTaxonomy.create_default()
        assert len(tax._directions) == 55, f"Expected 55 directions, got {len(tax._directions)}"

    def test_create_default_has_all_categories(self):
        tax = FactorTaxonomy.create_default()
        categories = set()
        for d in tax._directions.values():
            categories.add(d.category)
        # 14 of 15 categories are used; liquidity is defined but unused
        assert len(categories) >= 14, f"Expected >=14 categories, got {len(categories)}"
        # Verify all 15 enum values exist
        assert len(FactorCategory) == 15

    def test_active_count(self):
        tax = FactorTaxonomy.create_default()
        active = tax.list_active()
        assert len(active) == 21, f"Expected 21 active, got {len(active)}"

    def test_evidence_level_counts(self):
        tax = FactorTaxonomy.create_default()
        for level in range(1, 6):
            count = len([d for d in tax._directions.values() if d.evidence_level == level])
            assert count > 0, f"Expected at least 1 direction at evidence level {level}"

    def test_list_by_evidence(self):
        tax = FactorTaxonomy.create_default()
        high_evidence = tax.list_by_evidence(4)
        assert len(high_evidence) >= 20, f"Expected >=20 directions with evidence>=4, got {len(high_evidence)}"

    def test_list_by_category(self):
        tax = FactorTaxonomy.create_default()
        vol_dirs = tax.list_by_category(FactorCategory.VOLATILITY)
        assert len(vol_dirs) >= 5, f"Expected >=5 volatility directions, got {len(vol_dirs)}"

    def test_get_existing(self):
        tax = FactorTaxonomy.create_default()
        d = tax.get("52周高点效应")
        assert d is not None
        assert d.evidence_level == 5
        assert d.category == FactorCategory.PRICE_MOMENTUM

    def test_get_nonexistent(self):
        tax = FactorTaxonomy.create_default()
        assert tax.get("nonexistent") is None

    def test_register_new(self):
        tax = FactorTaxonomy()
        d = ResearchDirection(
            name="test_direction",
            category=FactorCategory.COMPOSITE,
            core_hypothesis="Test hypothesis",
            evidence_level=3,
        )
        tax.register(d)
        assert tax.get("test_direction") is d

    def test_max_orthogonal_factors(self):
        tax = FactorTaxonomy.create_default()
        assert tax.max_orthogonal_factors(FactorCategory.FUNDAMENTAL) == 4
        assert tax.max_orthogonal_factors(FactorCategory.CROSS_ASSET) == 5
        assert tax.max_orthogonal_factors(FactorCategory.VWAP) == 1

    def test_total_orthogonal_capacity(self):
        tax = FactorTaxonomy.create_default()
        capacity = tax.total_orthogonal_capacity()
        assert capacity == 35, f"Expected 35, got {capacity}"

    def test_category_meta_all_present(self):
        tax = FactorTaxonomy.create_default()
        for cat in FactorCategory:
            meta = tax.CATEGORY_META.get(cat)
            assert meta is not None, f"Missing CATEGORY_META for {cat}"
            assert "description" in meta
            assert "max_orthogonal_factors" in meta

    def test_status_distribution(self):
        tax = FactorTaxonomy.create_default()
        statuses = {}
        for d in tax._directions.values():
            statuses[d.status] = statuses.get(d.status, 0) + 1
        assert statuses.get("active", 0) == 21
        assert statuses.get("observation", 0) == 22
        assert statuses.get("disabled", 0) == 12

    def test_evidence_5_directions_have_sharpe(self):
        tax = FactorTaxonomy.create_default()
        for d in tax._directions.values():
            if d.evidence_level == 5:
                assert d.sharpe_range != (0.0, 0.0), f"E5 direction {d.name} missing sharpe_range"

    def test_register_duplicate_overwrites(self):
        tax = FactorTaxonomy()
        d1 = ResearchDirection(name="dup", category=FactorCategory.COMPOSITE, core_hypothesis="first", evidence_level=3)
        d2 = ResearchDirection(name="dup", category=FactorCategory.VOLATILITY, core_hypothesis="second", evidence_level=5)
        tax.register(d1)
        tax.register(d2)
        assert tax.get("dup").evidence_level == 5
        assert tax.get("dup").category == FactorCategory.VOLATILITY

    def test_list_by_category_empty(self):
        tax = FactorTaxonomy()
        assert tax.list_by_category(FactorCategory.COMPOSITE) == []

    def test_list_by_evidence_empty(self):
        tax = FactorTaxonomy()
        assert tax.list_by_evidence(5) == []

    def test_list_active_empty(self):
        tax = FactorTaxonomy()
        assert tax.list_active() == []

    def test_evidence_5_count(self):
        tax = FactorTaxonomy.create_default()
        e5 = [d for d in tax._directions.values() if d.evidence_level == 5]
        assert len(e5) == 6, f"Expected 6 E5 directions, got {len(e5)}"

    def test_evidence_1_count(self):
        tax = FactorTaxonomy.create_default()
        e1 = [d for d in tax._directions.values() if d.evidence_level == 1]
        assert len(e1) == 9, f"Expected 9 E1 directions, got {len(e1)}"
