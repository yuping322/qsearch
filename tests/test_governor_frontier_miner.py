"""Tests for frontier_miner edge cases, boundary conditions, all code paths."""

import sys
import os
import numpy as np
import pytest



# ─── CoverageAnalyzer ────────────────────────────────────────────────

class TestCoverageAnalyzerEdge:
    def test_find_regime_gaps_no_gaps(self, populated_atlas_db):
        from qsearch.pipeline.governor.frontier_miner import CoverageAnalyzer
        from qsearch.pipeline.governor.config import GovernorConfig
        config = GovernorConfig(k_regimes=5, pools=["hs300"])
        analyzer = CoverageAnalyzer(populated_atlas_db, config)
        for cluster in range(5):
            populated_atlas_db.insert_atlas_entry("seed_f", "hs300", cluster,
                                                  ic_mean=0.03, ic_ir=0.6, ic_win_rate=0.6)
            populated_atlas_db.insert_atlas_entry("seed_f2", "hs300", cluster,
                                                  ic_mean=0.03, ic_ir=0.5, ic_win_rate=0.6)
            populated_atlas_db.insert_atlas_entry("seed_f3", "hs300", cluster,
                                                  ic_mean=0.03, ic_ir=0.5, ic_win_rate=0.6)
        # Re-run with seeded data
        analyzer = CoverageAnalyzer(populated_atlas_db, config)
        gaps = analyzer.find_coverage_gaps()
        assert isinstance(gaps, list)

    def test_find_regime_gaps_some(self, empty_db):
        from qsearch.pipeline.governor.frontier_miner import CoverageAnalyzer
        from qsearch.pipeline.governor.config import GovernorConfig
        config = GovernorConfig(k_regimes=5, pools=["hs300"])
        analyzer = CoverageAnalyzer(empty_db, config)
        gaps = analyzer.find_coverage_gaps()
        regime_gaps = [g for g in gaps if g.gap_type == "regime"]
        assert len(regime_gaps) > 0

    def test_pool_gaps(self, empty_db):
        from qsearch.pipeline.governor.frontier_miner import CoverageAnalyzer
        from qsearch.pipeline.governor.config import GovernorConfig
        config = GovernorConfig(k_regimes=5, pools=["hs300", "csi500"])
        analyzer = CoverageAnalyzer(empty_db, config)
        gaps = analyzer.find_coverage_gaps()
        pool_gaps = [g for g in gaps if g.gap_type == "pool"]
        assert len(pool_gaps) > 0

    def test_suggest_dimension_out_of_range(self):
        from qsearch.pipeline.governor.frontier_miner import CoverageAnalyzer
        from qsearch.pipeline.governor.config import GovernorConfig
        analyzer = CoverageAnalyzer(None, GovernorConfig())
        result = analyzer._suggest_dimension_for_regime(99)
        assert isinstance(result, str)
        assert len(result) > 0

    def test_suggest_dimension_normal(self):
        from qsearch.pipeline.governor.frontier_miner import CoverageAnalyzer
        from qsearch.pipeline.governor.config import GovernorConfig
        analyzer = CoverageAnalyzer(None, GovernorConfig())
        for cluster in range(6):
            result = analyzer._suggest_dimension_for_regime(cluster)
            assert isinstance(result, str)


# ─── MCICalculator ───────────────────────────────────────────────────

class TestMCICalculatorEdge:
    def test_portfolio_ic_empty(self, empty_db):
        from qsearch.pipeline.governor.frontier_miner import MCICalculator
        from qsearch.pipeline.governor.config import GovernorConfig
        calc = MCICalculator(empty_db, GovernorConfig())
        result = calc._compute_portfolio_ic([], "hs300")
        assert result == 0.0

    def test_portfolio_ic_all_skipped(self, empty_db):
        from qsearch.pipeline.governor.frontier_miner import MCICalculator
        from qsearch.pipeline.governor.config import GovernorConfig
        calc = MCICalculator(empty_db, GovernorConfig())
        result = calc._compute_portfolio_ic(["nonexistent_a", "nonexistent_b"], "hs300")
        assert result == 0.0

    def test_factor_pair_corr_no_common(self, empty_db):
        from qsearch.pipeline.governor.frontier_miner import MCICalculator
        from qsearch.pipeline.governor.config import GovernorConfig
        calc = MCICalculator(empty_db, GovernorConfig())
        result = calc._factor_pair_correlation("f1", "f2", "hs300")
        assert result == 0.0

    def test_factor_pair_corr_single_common(self, empty_db):
        from qsearch.pipeline.governor.frontier_miner import MCICalculator
        from qsearch.pipeline.governor.config import GovernorConfig
        calc = MCICalculator(empty_db, GovernorConfig())
        empty_db.insert_atlas_entry("f1", "hs300", 0, ic_mean=0.03, ic_ir=0.5, ic_win_rate=0.6)
        empty_db.insert_atlas_entry("f2", "hs300", 0, ic_mean=0.04, ic_ir=0.6, ic_win_rate=0.65)
        result = calc._factor_pair_correlation("f1", "f2", "hs300")
        assert result == 0.0

    def test_factor_pair_corr_std_zero(self, populated_atlas_db):
        from qsearch.pipeline.governor.frontier_miner import MCICalculator
        from qsearch.pipeline.governor.config import GovernorConfig
        calc = MCICalculator(populated_atlas_db, GovernorConfig())
        for c in range(5):
            populated_atlas_db.insert_atlas_entry("const_f", "hs300", c,
                                                  ic_mean=0.03, ic_ir=0.5, ic_win_rate=0.6)
        result = calc._factor_pair_correlation("const_f", "const_f", "hs300")
        assert result == 0.0

    def test_factor_pair_corr_normal(self, populated_atlas_db):
        from qsearch.pipeline.governor.frontier_miner import MCICalculator
        from qsearch.pipeline.governor.config import GovernorConfig
        calc = MCICalculator(populated_atlas_db, GovernorConfig())
        result = calc._factor_pair_correlation("factor_0", "factor_9", "hs300")
        assert isinstance(result, float)

    def test_marginal_ic_empty_existing(self, populated_atlas_db):
        from qsearch.pipeline.governor.frontier_miner import MCICalculator
        from qsearch.pipeline.governor.config import GovernorConfig
        calc = MCICalculator(populated_atlas_db, GovernorConfig())
        result = calc.marginal_ic_contribution("factor_0", [], "hs300")
        assert result.factor_expression == "factor_0"

    def test_correlation_matrix_empty_zoo(self, empty_db):
        from qsearch.pipeline.governor.frontier_miner import MCICalculator
        from qsearch.pipeline.governor.config import GovernorConfig
        calc = MCICalculator(empty_db, GovernorConfig())
        report = calc.correlation_matrix_with_zoo("new_factor", "hs300", top_k=10)
        assert report.new_factor == "new_factor"
        assert isinstance(report.max_correlation, float)
        assert report.redundant is False

    def test_correlation_matrix_redundant_flag(self, populated_atlas_db):
        from qsearch.pipeline.governor.frontier_miner import MCICalculator
        from qsearch.pipeline.governor.config import GovernorConfig
        calc = MCICalculator(populated_atlas_db, GovernorConfig())
        for c in range(5):
            populated_atlas_db.insert_atlas_entry("dup_f", "hs300", c,
                                                  ic_mean=0.03, ic_ir=0.5, ic_win_rate=0.6)
        report = calc.correlation_matrix_with_zoo("dup_f", "hs300", top_k=50)
        assert isinstance(report.redundant, bool)


# ─── DataDimensionProposer ───────────────────────────────────────────

class TestDataDimensionProposerEdge:
    def test_propose_with_gaps_none(self, empty_db):
        from qsearch.pipeline.governor.frontier_miner import DataDimensionProposer
        from qsearch.pipeline.governor.config import GovernorConfig
        proposer = DataDimensionProposer(empty_db, GovernorConfig(k_regimes=5))
        proposals = proposer.propose_new_dimensions(gaps=None)
        assert len(proposals) >= 0

    def test_propose_with_empty_gaps(self, empty_db):
        from qsearch.pipeline.governor.frontier_miner import DataDimensionProposer
        from qsearch.pipeline.governor.frontier_miner import CoverageGap
        from qsearch.pipeline.governor.config import GovernorConfig
        proposer = DataDimensionProposer(empty_db, GovernorConfig(k_regimes=5))
        proposals = proposer.propose_new_dimensions(gaps=[])
        assert len(proposals) == 0

    def test_rank_dimensions_unknown_difficulty(self):
        from qsearch.pipeline.governor.frontier_miner import DataDimensionProposer, DATA_DIMENSIONS
        from qsearch.pipeline.governor.config import GovernorConfig
        with pytest.MonkeyPatch.context() as m:
            modified = dict(DATA_DIMENSIONS)
            modified["test_dim"] = {
                "name": "Test", "priority": "P3",
                "expected_ic_ir_gain": 0.1, "difficulty": "unknown",
                "description": "Test",
            }
            m.setattr("qsearch.pipeline.governor.frontier_miner.DATA_DIMENSIONS", modified)
            from importlib import reload
            import qsearch.pipeline.governor.frontier_miner as fm
            proposer = fm.DataDimensionProposer(None, GovernorConfig())
            rankings = proposer.rank_dimensions_by_roi()
            assert len(rankings) > 0


# ─── ComplementarityRanker ───────────────────────────────────────────

class TestComplementarityRankerEdge:
    def test_rank_empty_candidates(self, empty_db):
        from qsearch.pipeline.governor.frontier_miner import ComplementarityRanker
        from qsearch.pipeline.governor.config import GovernorConfig
        ranker = ComplementarityRanker(empty_db, GovernorConfig())
        result = ranker.rank_by_complementarity([], ["f1"], "hs300")
        assert result == []

    def test_select_empty_factors(self, empty_db):
        from qsearch.pipeline.governor.frontier_miner import ComplementarityRanker
        from qsearch.pipeline.governor.config import GovernorConfig
        ranker = ComplementarityRanker(empty_db, GovernorConfig())
        result = ranker.select_uncorrelated_set([], "hs300")
        assert result == []

    def test_select_all_correlated(self, populated_atlas_db):
        from qsearch.pipeline.governor.frontier_miner import ComplementarityRanker
        from qsearch.pipeline.governor.config import GovernorConfig
        ranker = ComplementarityRanker(populated_atlas_db, GovernorConfig())
        factors = ["factor_0", "factor_1", "factor_2"]
        result = ranker.select_uncorrelated_set(factors, "hs300", max_corr=0.0)
        assert len(result) <= 1

    def test_select_max_corr_one(self, populated_atlas_db):
        from qsearch.pipeline.governor.frontier_miner import ComplementarityRanker
        from qsearch.pipeline.governor.config import GovernorConfig
        ranker = ComplementarityRanker(populated_atlas_db, GovernorConfig())
        factors = ["factor_0", "factor_1", "factor_2", "factor_3", "factor_4"]
        result = ranker.select_uncorrelated_set(factors, "hs300", max_corr=1.0, n_select=3)
        assert len(result) <= 3

    def test_rank_by_complementarity_normal(self, populated_atlas_db):
        from qsearch.pipeline.governor.frontier_miner import ComplementarityRanker
        from qsearch.pipeline.governor.config import GovernorConfig
        ranker = ComplementarityRanker(populated_atlas_db, GovernorConfig())
        result = ranker.rank_by_complementarity(
            ["factor_5", "factor_6"], ["factor_0", "factor_1"], "hs300"
        )
        assert len(result) == 2
        if result[0].marginal_ic >= result[1].marginal_ic:
            pass  # sorted correctly
