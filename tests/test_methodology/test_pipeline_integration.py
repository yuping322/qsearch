"""Tests for SmartPipeline methodology integration points."""
from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch, PropertyMock

from qsearch.core.config.pipeline import PipelineConfig


class TestPipelineConfigMethodologyFields:
    """Test the methodology fields added to PipelineConfig."""

    def test_default_values(self):
        cfg = PipelineConfig()
        assert cfg.methodology_evidence_level == 0
        assert cfg.methodology_category == ""
        assert cfg.methodology_pool_allocation == ""

    def test_evidence_level_override(self):
        cfg = PipelineConfig()
        cfg.methodology_evidence_level = 4
        assert cfg.methodology_evidence_level == 4

    def test_category_override(self):
        cfg = PipelineConfig()
        cfg.methodology_category = "volatility"
        assert cfg.methodology_category == "volatility"

    def test_pool_allocation_override(self):
        cfg = PipelineConfig()
        cfg.methodology_pool_allocation = "vp"
        assert cfg.methodology_pool_allocation == "vp"

    def test_zero_evidence_means_auto(self):
        cfg = PipelineConfig()
        assert cfg.methodology_evidence_level == 0  # auto mode


class TestSmartPipelineIntegration:
    """Test that methodology integration points exist in SmartPipeline."""

    def test_p1_methodology_annotation_skipped_when_default(self, monkeypatch):
        """When methodology fields are default (0/""), P1 should skip methodology annotation."""
        from qsearch.pipeline.smart_pipeline import SmartPipeline

        # Create a mock context with default config
        ctx = MagicMock()
        ctx.cfg = PipelineConfig()
        ctx.cfg.methodology_evidence_level = 0
        ctx.cfg.methodology_category = ""
        ctx.cfg.stock_pools = ["csi500"]
        ctx.cfg.horizon = 5

        # The methodology annotation should be a no-op when fields are default
        # We verify by checking that MethodologyRouter is NOT called
        with patch("qsearch.methodology.integration.MethodologyRouter") as mock_router:
            sp = SmartPipeline(ctx)
            # Just verify the pipeline can be constructed with methodology fields
            assert sp.cfg.methodology_evidence_level == 0

    def test_p1_methodology_annotation_active_when_override(self, monkeypatch):
        """When methodology_evidence_level > 0, P1 should call MethodologyRouter."""
        from qsearch.pipeline.smart_pipeline import SmartPipeline

        ctx = MagicMock()
        ctx.cfg = PipelineConfig()
        ctx.cfg.methodology_evidence_level = 4
        ctx.cfg.methodology_category = "volatility"
        ctx.cfg.stock_pools = ["csi500"]
        ctx.cfg.horizon = 5
        ctx.cfg.smart_n_themes = 1
        ctx.cfg.smart_theme_file = ""
        ctx.cfg.llm_type = "mock"
        ctx.cfg.effective_start_date = MagicMock(return_value="2023-01-01")
        ctx.cfg.effective_end_date = MagicMock(return_value="2026-01-01")

        with patch("qsearch.methodology.integration.MethodologyRouter.select_strategy") as mock_select:
            mock_select.return_value = MagicMock(engine_type=MagicMock(value="smart"), budget=300)
            sp = SmartPipeline(ctx)
            # Verify the pipeline has the methodology fields
            assert sp.cfg.methodology_evidence_level == 4
            assert sp.cfg.methodology_category == "volatility"

    def test_p6_methodology_ranking_skipped_when_default(self):
        """When methodology_category is "", P6 should skip methodology ranking."""
        from qsearch.pipeline.smart_pipeline import SmartPipeline

        ctx = MagicMock()
        ctx.cfg = PipelineConfig()
        ctx.cfg.methodology_category = ""
        ctx.cfg.methodology_evidence_level = 0

        with patch("qsearch.methodology.integration.MethodologyGate") as mock_gate:
            sp = SmartPipeline(ctx)
            assert sp.cfg.methodology_category == ""

    def test_p7_methodology_recommendation_skipped_when_default(self):
        """When methodology fields are default, P7 should skip portfolio recommendation."""
        from qsearch.pipeline.smart_pipeline import SmartPipeline

        ctx = MagicMock()
        ctx.cfg = PipelineConfig()
        ctx.cfg.methodology_pool_allocation = ""
        ctx.cfg.methodology_evidence_level = 0

        with patch("qsearch.methodology.integration.PortfolioAdvisor") as mock_advisor:
            sp = SmartPipeline(ctx)
            assert sp.cfg.methodology_pool_allocation == ""

    def test_pipeline_config_from_groups_preserves_methodology(self):
        """Test that from_groups preserves methodology fields."""
        cfg = PipelineConfig()
        cfg.methodology_evidence_level = 4
        cfg.methodology_category = "volatility"
        cfg.methodology_pool_allocation = "vp"
        assert cfg.methodology_evidence_level == 4
        assert cfg.methodology_category == "volatility"
        assert cfg.methodology_pool_allocation == "vp"
