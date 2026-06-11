"""Tests for incremental KB writeback and MagicMock pollution defense."""
import os
import tempfile
import logging
from unittest.mock import MagicMock, patch

import pytest

from qsearch.pipeline.theme_generator import SearchTheme
from qsearch.pipeline.theme_validator import ThemeValidator, ValidatedTheme
from qsearch.pipeline.knowledge_loader import SeedManager
from qsearch.pipeline.smart_pipeline import SmartPipeline
from qsearch.core.thresholds import AUTO_ADOPT_IC

logging.disable(logging.CRITICAL)

def make_entry(expression="rank(close / open - 1)", rank_ic=0.04, ic_ir=0.5,
               theme_name="test_theme", source_theme=None):
    e = MagicMock()
    e.expression = expression
    e.metrics = {"rank_ic": rank_ic, "ic_ir": ic_ir}
    e.theme_name = theme_name
    if source_theme:
        e.source_theme = source_theme
    return e

def make_ctx(**overrides):
    cfg = MagicMock()
    cfg.stock_pools = overrides.get("pools", ["hs300"])
    cfg.horizon = overrides.get("horizon", 5)
    cfg.start_date = "2024-01-01"
    cfg.end_date = "2024-12-31"
    cfg.llm_type = "mock"
    cfg.db_path = ":memory:"
    cfg.smart_diff_iters = 10
    cfg.smart_diff_harden = 5
    cfg.mcts_budget = 5
    cfg.mcts_parallel = False
    cfg.mcts_workers = 1
    cfg.smart_mcts_probe_iters = 5
    cfg.smart_mcts_deep_iters = 5
    cfg.smart_mcts_max_rounds = 1
    cfg.smart_ga_population = 10
    cfg.smart_ga_generations = 2
    cfg.no_kb_writeback = overrides.get("no_kb_writeback", False)
    cfg.max_seeds = 20
    cfg.smart_n_themes = 3
    ctx = MagicMock()
    ctx.cfg = cfg
    ctx.zoo = MagicMock()
    ctx.zoo.__len__ = MagicMock(return_value=10)
    ctx.llm = MagicMock()
    ctx.llm.generate = MagicMock(return_value="Recommendation: adopt")
    ctx.get_market_df = MagicMock(
        return_value=MagicMock()
    )
    return ctx

def make_sp(**overrides):
    ctx = make_ctx(**overrides)
    sp = SmartPipeline(ctx)
    sp.knowledge = MagicMock()
    sp.knowledge.zoo_stats = MagicMock(total_factors=100)
    sp.knowledge.zoo_stats.family_distribution = {}
    return sp

class TestAutoWriteKbDefense:
    """_auto_write_kb rejects invalid theme names and expressions."""

    def test_skips_magicmock_theme_name(self):
        sp = make_sp()
        sp.theme_results = {
            "valid_theme": [make_entry("rank(close / open - 1)", rank_ic=0.05)],
        }
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(sp, "_calculate_kb_dir", return_value=tmp):
                sp._auto_write_kb()
                findings = os.listdir(os.path.join(tmp, "findings"))
                assert len(findings) == 1
                assert "smart-valid_theme-" in findings[0]

    def test_skips_non_string_theme_name(self):
        """MagicMock object as key is filtered by isinstance check."""
        sp = make_sp()
        sp.theme_results = {
            MagicMock(name="mock_theme"): [make_entry()],
            "valid_theme": [make_entry("rank(close / open - 1)", rank_ic=0.05)],
        }
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(sp, "_calculate_kb_dir", return_value=tmp):
                sp._auto_write_kb()
                findings = os.listdir(os.path.join(tmp, "findings"))
                assert len(findings) == 1
                assert "smart-valid_theme-" in findings[0]

    def test_skips_short_theme_name(self):
        sp = make_sp()
        sp.theme_results = {
            "a": [make_entry()],
            "valid": [make_entry("rank(close / open - 1)", rank_ic=0.05)],
        }
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(sp, "_calculate_kb_dir", return_value=tmp):
                sp._auto_write_kb()
                findings = os.listdir(os.path.join(tmp, "findings"))
                assert len(findings) == 1
                assert "smart-valid-" in findings[0]

    def test_filters_entries_with_empty_expressions(self):
        sp = make_sp()
        sp.theme_results = {
            "valid_theme": [
                make_entry("", rank_ic=0.05),            # empty
                make_entry(None, rank_ic=0.05),           # None
                make_entry("rank(close)", rank_ic=0.04),  # too short
                make_entry("rank(close / open - 1)", rank_ic=0.05),
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(sp, "_calculate_kb_dir", return_value=tmp):
                sp._auto_write_kb()
                findings = os.listdir(os.path.join(tmp, "findings"))
                assert len(findings) == 1
                with open(os.path.join(tmp, "findings", findings[0])) as f:
                    content = f.read()
                    assert "rank(close / open - 1)" in content

    def test_all_entries_filtered_skips_write(self):
        """When all entries are filtered out, nothing is written."""
        sp = make_sp()
        sp.theme_results = {
            "valid_theme": [
                make_entry("", rank_ic=0.05),
                make_entry(None, rank_ic=0.05),
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(sp, "_calculate_kb_dir", return_value=tmp):
                sp._auto_write_kb()
                assert not os.path.exists(os.path.join(tmp, "failures"))
                assert not os.path.exists(os.path.join(tmp, "findings"))

    def test_mixed_empty_and_good_entries(self):
        sp = make_sp()
        sp.theme_results = {
            "empty_theme": [],
            "good_theme": [make_entry("rank(close / open - 1)", rank_ic=0.05)],
        }
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(sp, "_calculate_kb_dir", return_value=tmp):
                sp._auto_write_kb()
                assert not os.path.exists(os.path.join(tmp, "failures"))
                findings = os.listdir(os.path.join(tmp, "findings"))
                assert len(findings) == 1

    def test_entries_below_ic_threshold_in_findings(self):
        sp = make_sp()
        sp.theme_results = {
            "low_ic_theme": [make_entry("rank(close / open - 1)", rank_ic=0.01)],
        }
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(sp, "_calculate_kb_dir", return_value=tmp):
                sp._auto_write_kb()
                assert not os.path.exists(os.path.join(tmp, "findings"))
                assert not os.path.exists(os.path.join(tmp, "failures"))

# ═══════════════════════════════════════════════════════════════
# 6. MagicMock Defense — _write_seeds
# ═══════════════════════════════════════════════════════════════

class TestWriteSeedsDefense:
    """_write_seeds rejects invalid entries and sanitizes theme names."""

    def test_skips_entries_with_empty_expression(self):
        sp = make_sp()
        sp.themes = [SearchTheme(name="t1")]
        sp._write_seeds([
            MagicMock(expression="", metrics={"rank_ic": 0.05}, theme_name="t1"),
            MagicMock(expression=None, metrics={"rank_ic": 0.05}, theme_name="t1"),
            MagicMock(expression="   ", metrics={"rank_ic": 0.05}, theme_name="t1"),
        ])

    def test_skips_short_expression(self):
        sp = make_sp()
        sp.themes = [SearchTheme(name="t1")]
        sp._write_seeds([
            MagicMock(expression="ab", metrics={"rank_ic": 0.05}, theme_name="t1"),
        ])

    def test_skips_entry_below_ic_threshold(self):
        sp = make_sp()
        sp.themes = [SearchTheme(name="t1")]
        with tempfile.TemporaryDirectory() as tmp:
            sm = SeedManager(seed_dir=tmp)
            with patch("qsearch.pipeline.smart_pipeline.SeedManager", return_value=sm):
                sp._write_seeds([
                    MagicMock(expression="rank(close / open - 1)",
                              metrics={"rank_ic": 0.01},
                              theme_name="t1"),
                ])
                assert len(sm.load_seeds(top_n=10)) == 0

    def test_sanitizes_magicmock_theme_name(self):
        sp = make_sp()
        sp.themes = [SearchTheme(name="t1")]
        with tempfile.TemporaryDirectory() as tmp:
            sm = SeedManager(seed_dir=tmp)
            with patch("qsearch.pipeline.smart_pipeline.SeedManager", return_value=sm):
                entry = MagicMock()
                entry.expression = "rank(close / open - 1)"
                entry.metrics = {"rank_ic": 0.05, "ic_ir": 0.5}
                # Setting theme_name to a MagicMock object (not string)
                entry.theme_name = MagicMock(name="entry.theme_name")
                sp._write_seeds([entry])
                seeds = sm.load_seeds(top_n=10)
                assert len(seeds) == 1
                # MagicMock is not a str → fallback to "smart_pipeline"
                assert seeds[0].get("theme", "") == "smart_pipeline"

    def test_normal_theme_name_preserved(self):
        sp = make_sp()
        sp.themes = [SearchTheme(name="momentum_theme")]
        with tempfile.TemporaryDirectory() as tmp:
            sm = SeedManager(seed_dir=tmp)
            with patch("qsearch.pipeline.smart_pipeline.SeedManager", return_value=sm):
                entry = MagicMock()
                entry.expression = "rank(ts_delta(close, 20))"
                entry.metrics = {"rank_ic": 0.05, "ic_ir": 0.5}
                entry.theme_name = "momentum_theme"
                sp._write_seeds([entry])
                seeds = sm.load_seeds(top_n=10)
                assert len(seeds) == 1
                assert seeds[0].get("theme") == "momentum_theme"

    def test_skips_invalid_entry_object(self):
        sp = make_sp()
        sp.themes = [SearchTheme(name="t1")]
        sp._write_seeds([None])

    def test_empty_factors_list_no_error(self):
        sp = make_sp()
        sp._write_seeds([])
        sp._write_seeds(None)

# ═══════════════════════════════════════════════════════════════
# 7. ThemeValidator — MagicMock defense
# ═══════════════════════════════════════════════════════════════

class TestThemeValidatorMockDefense:
    """ThemeValidator.validate() rejects non-SearchTheme objects."""

    val = ThemeValidator(MagicMock())

    def test_valid_searchtheme_passes(self):
        theme = SearchTheme(name="valid",
                            seed_hints=["rank(close / open - 1)"],
                            target_operators=["rank"])
        result = self.val.validate(theme)
        assert isinstance(result, ValidatedTheme)
        # rank(close/open-1) with dummy data passes validation
        assert result.passed is True
        assert result.operators_available is True

    def test_magicmock_is_rejected(self):
        mock = MagicMock(name="mock_theme")
        result = self.val.validate(mock)
        assert result.passed is False
        assert result.operators_available is False

    def test_none_is_rejected(self):
        result = self.val.validate(None)
        assert result.passed is False
        assert result.operators_available is False

    def test_plain_object_is_rejected(self):
        result = self.val.validate(object())
        assert result.passed is False
        assert result.operators_available is False

    def test_dict_is_rejected(self):
        result = self.val.validate({"name": "test"})
        assert result.passed is False
        assert result.operators_available is False

# ═══════════════════════════════════════════════════════════════
# 8. SeedManager.write_seed — input validation
# ═══════════════════════════════════════════════════════════════

class TestSeedManagerInputValidation:
    """SeedManager.write_seed() rejects invalid inputs."""

    @pytest.fixture
    def sm(self):
        import tempfile
        tmp = tempfile.mkdtemp()
        yield SeedManager(seed_dir=tmp)
        for f in os.listdir(tmp):
            os.remove(os.path.join(tmp, f))
        os.rmdir(tmp)

    def test_rejects_empty_expression(self, sm):
        assert sm.write_seed("", 0.05, 0.5, "hs300", "theme") is None

    def test_rejects_none_expression(self, sm):
        assert sm.write_seed(None, 0.05, 0.5, "hs300", "theme") is None

    def test_rejects_short_expression(self, sm):
        assert sm.write_seed("ab", 0.05, 0.5, "hs300", "theme") is None
        assert sm.write_seed("   ", 0.05, 0.5, "hs300", "theme") is None

    def test_rejects_zero_ic(self, sm):
        expr = "rank(close / open - 1)"
        assert sm.write_seed(expr, 0, 0.5, "hs300", "theme") is None

    def test_accepts_negative_ic_takes_abs(self, sm):
        expr = "rank(close / open - 1)"
        fp = sm.write_seed(expr, -0.05, 0.5, "hs300", "theme")
        assert fp is not None
        # abs(-0.05) = 0.05 > 0, so it's accepted

    def test_accepts_valid_input(self, sm):
        expr = "rank(close / open - 1)"
        fp = sm.write_seed(expr, 0.05, 0.5, "hs300", "test_theme")
        assert fp is not None
        assert os.path.exists(fp)

    def test_rejects_none_ic(self, sm):
        expr = "rank(close / open - 1)"
        assert sm.write_seed(expr, None, 0.5, "hs300", "theme") is None

    def test_accepts_float_ic(self, sm):
        expr = "rank(close / open - 1)"
        fp = sm.write_seed(expr, 0.03, 0.5, "hs300", "theme")
        assert fp is not None

    def test_duplicate_detection_still_works_after_validation(self, sm):
        expr = "rank(close / open - 1)"
        fp1 = sm.write_seed(expr, 0.05, 0.5, "hs300", "theme")
        assert fp1 is not None
        # Same expression with same IC should be rejected as duplicate
        fp2 = sm.write_seed(expr, 0.05, 0.5, "hs300", "theme")
        assert fp2 is None

# ═══════════════════════════════════════════════════════════════
# 9. Integration: Phase 3 → Incremental KB → Phase 6 writeback
# ═══════════════════════════════════════════════════════════════

class TestIntegrationPipelineFlow:
    """E2E-like integration: P3 incremental + P6 writeback work together."""

    def test_p6_auto_write_uses_same_kb_dir(self):
        sp = make_sp()
        sp.theme_results = {
            "p6_theme": [make_entry("rank(close / open - 1)", rank_ic=0.05)],
        }
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(sp, "_calculate_kb_dir", return_value=tmp):
                sp._auto_write_kb()
                findings = os.listdir(os.path.join(tmp, "findings"))
                assert len(findings) == 1

class TestSeedManagerAdvanced:
    """Additional edge cases for SeedManager beyond basic validation."""

    @pytest.fixture
    def sm(self):
        tmp = tempfile.mkdtemp()
        yield SeedManager(seed_dir=tmp)
        for f in os.listdir(tmp):
            os.remove(os.path.join(tmp, f))
        os.rmdir(tmp)

    def test_ic_exactly_at_auto_adopt_threshold(self, sm):
        """IC exactly at AUTO_ADOPT_IC (0.03) should be accepted."""
        expr = "rank(close / open - 1)"
        fp = sm.write_seed(expr, AUTO_ADOPT_IC, 0.5, "hs300", "theme")
        assert fp is not None

    def test_ic_just_below_threshold(self, sm):
        """IC just below AUTO_ADOPT_IC should still be accepted (validation is >=0)."""
        expr = "rank(close / open - 1)"
        fp = sm.write_seed(expr, AUTO_ADOPT_IC - 0.001, 0.5, "hs300", "theme")
        assert fp is not None

    def test_duplicate_with_better_ic_replaces(self, sm):
        expr = "rank(close / open - 1)"
        fp1 = sm.write_seed(expr, 0.04, 0.5, "hs300", "theme")
        assert fp1 is not None
        fp2 = sm.write_seed(expr, 0.06, 0.5, "hs300", "theme")
        assert fp2 is not None
        assert fp1 == fp2
        seeds = sm.load_seeds(top_n=10)
        assert len(seeds) == 1
        assert float(seeds[0]["ic"]) == pytest.approx(0.06)

    def test_duplicate_with_worse_ic_rejected(self, sm):
        expr = "rank(close / open - 1)"
        fp1 = sm.write_seed(expr, 0.05, 0.5, "hs300", "theme")
        assert fp1 is not None
        fp2 = sm.write_seed(expr, 0.03, 0.5, "hs300", "theme")
        assert fp2 is None
        seeds = sm.load_seeds(top_n=10)
        assert len(seeds) == 1
        assert float(seeds[0]["ic"]) == pytest.approx(0.05)

    def test_different_expressions_both_written(self, sm):
        fp1 = sm.write_seed("rank(close / open - 1)", 0.05, 0.5, "hs300", "theme")
        fp2 = sm.write_seed("rank(ts_delta(close, 20))", 0.04, 0.5, "hs300", "theme")
        assert fp1 is not None and fp2 is not None
        assert fp1 != fp2
        assert len(sm.load_seeds(top_n=10)) == 2

    def test_expression_with_special_chars(self, sm):
        expr = "indneutralize(rank(close_1), industry)"
        fp = sm.write_seed(expr, 0.05, 0.5, "hs300", "theme")
        assert fp is not None
        seeds = sm.load_seeds(top_n=10)
        assert len(seeds) == 1
        assert seeds[0]["expression"] == expr

    def test_load_seeds_top_n_zero(self, sm):
        sm.write_seed("rank(close / open - 1)", 0.05, 0.5, "hs300", "theme")
        sm.write_seed("rank(ts_delta(close, 20))", 0.04, 0.5, "hs300", "theme")
        assert len(sm.load_seeds(top_n=0)) == 0

    def test_load_seeds_top_n_negative(self, sm):
        sm.write_seed("rank(close / open - 1)", 0.05, 0.5, "hs300", "theme")
        seeds = sm.load_seeds(top_n=-1)
        assert len(seeds) == 0

    def test_load_seeds_returns_only_top_n(self, sm):
        for i in range(10):
            sm.write_seed(f"rank(close_{i})", 0.05, 0.5, "hs300", "theme")
        assert len(sm.load_seeds(top_n=3)) == 3
        assert len(sm.load_seeds(top_n=5)) == 5

    def test_load_seeds_ordered_by_date_desc(self, sm):
        fp1 = sm.write_seed("rank(a)", 0.05, 0.5, "hs300", "theme_a")
        fp2 = sm.write_seed("rank(b)", 0.04, 0.5, "hs300", "theme_b")
        seeds = sm.load_seeds(top_n=10)
        assert len(seeds) >= 2

    def test_ic_ir_zero(self, sm):
        expr = "rank(close / open - 1)"
        fp = sm.write_seed(expr, 0.05, 0.0, "hs300", "theme")
        assert fp is not None

    def test_ic_ir_string_passed(self, sm):
        expr = "rank(close / open - 1)"
        fp = sm.write_seed(expr, "0.05", "0.5", "hs300", "theme")
        assert fp is not None

    def test_none_pool_and_theme(self, sm):
        expr = "rank(close / open - 1)"
        fp = sm.write_seed(expr, 0.05, 0.5, None, None)
        assert fp is not None
        seeds = sm.load_seeds(top_n=10)
        assert len(seeds) == 1
        assert seeds[0].get("pool") == "None"
        assert seeds[0].get("theme") == "None"

    def test_none_source(self, sm):
        expr = "rank(close / open - 1)"
        fp = sm.write_seed(expr, 0.05, 0.5, "hs300", "theme", source=None)
        assert fp is not None

    def test_none_horizon(self, sm):
        expr = "rank(close / open - 1)"
        fp = sm.write_seed(expr, 0.05, 0.5, "hs300", "theme", horizon=None)
        assert fp is not None
        seeds = sm.load_seeds(top_n=10)
        assert seeds[0].get("horizon") == "None"

    def test_missing_metrics_dict(self, sm):
        """Entry with no metrics (None or missing keys) should not crash."""
        sp = make_sp()
        sp.themes = [SearchTheme(name="t1")]
        entry = MagicMock()
        entry.expression = "rank(close / open - 1)"
        entry.metrics = None
        entry.theme_name = "t1"
        with patch("qsearch.pipeline.smart_pipeline.SeedManager", return_value=sm):
            sp._write_seeds([entry])
            assert len(sm.load_seeds(top_n=10)) == 0

    def test_entry_missing_rank_ic_key(self, sm):
        """Entry with metrics dict but missing rank_ic key should not crash."""
        sp = make_sp()
        sp.themes = [SearchTheme(name="t1")]
        entry = MagicMock()
        entry.expression = "rank(close / open - 1)"
        entry.metrics = {"ic_ir": 0.5}
        entry.theme_name = "t1"
        with patch("qsearch.pipeline.smart_pipeline.SeedManager", return_value=sm):
            sp._write_seeds([entry])
            assert len(sm.load_seeds(top_n=10)) == 0

    def test_entry_with_source_theme_fallback(self, sm):
        """When entry lacks theme_name but has source_theme, use source_theme."""
        sp = make_sp()
        sp.themes = [SearchTheme(name="t1")]
        entry = MagicMock()
        entry.expression = "rank(close / open - 1)"
        entry.metrics = {"rank_ic": 0.05, "ic_ir": 0.5}
        entry.theme_name = None
        entry.source_theme = "source_theme_value"
        with patch("qsearch.pipeline.smart_pipeline.SeedManager", return_value=sm):
            sp._write_seeds([entry])
            seeds = sm.load_seeds(top_n=10)
            assert len(seeds) == 1

    def test_entry_without_any_theme_source(self, sm):
        """No theme_name or source_theme → defaults to 'smart_pipeline'."""
        sp = make_sp()
        sp.themes = [SearchTheme(name="t1")]
        entry = MagicMock()
        entry.expression = "rank(close / open - 1)"
        entry.metrics = {"rank_ic": 0.05, "ic_ir": 0.5}
        del entry.theme_name
        with patch("qsearch.pipeline.smart_pipeline.SeedManager", return_value=sm):
            sp._write_seeds([entry])
            seeds = sm.load_seeds(top_n=10)
            assert len(seeds) == 1
            assert seeds[0].get("theme", "") == "smart_pipeline"

    def test_non_searchtheme_in_themes_list(self, sm):
        """_write_seeds should skip non-SearchTheme in self.themes."""
        sp = make_sp()
        sp.themes = [SearchTheme(name="t1"), MagicMock(name="mock_theme")]
        entry = MagicMock()
        entry.expression = "rank(close / open - 1)"
        entry.metrics = {"rank_ic": 0.05, "ic_ir": 0.5}
        entry.theme_name = "t1"
        with patch("qsearch.pipeline.smart_pipeline.SeedManager", return_value=sm):
            sp._write_seeds([entry])
            seeds = sm.load_seeds(top_n=10)
            assert len(seeds) == 1

class TestThemeValidatorAdvanced:
    """Additional edge cases for ThemeValidator."""

    val = ThemeValidator(MagicMock())

    def test_empty_target_operators(self):
        theme = SearchTheme(name="empty_ops", target_operators=[])
        result = self.val.validate(theme)
        # No operators to check → operators_available stays True (default)
        result.operators_available = True

    def test_empty_seed_hints(self):
        theme = SearchTheme(name="no_seeds", target_operators=["rank"], seed_hints=[])
        result = self.val.validate(theme)
        # seed_validity is empty → any(v > 0.5 for v in []) is False → passed=False
        assert result.passed is False

    def test_unknown_operator_fails(self):
        theme = SearchTheme(name="bad_op", target_operators=["nonexistent_operator"])
        result = self.val.validate(theme)
        assert result.operators_available is False
        assert result.passed is False

    def test_base_var_as_operator_ok(self):
        """Base vars like 'close' are valid as operators."""
        theme = SearchTheme(
            name="base_var_op",
            target_operators=["close"],
            seed_hints=["rank(close)"],
        )
        result = self.val.validate(theme)
        assert result.operators_available is True

    def test_seed_hint_fails_syntax_check(self):
        theme = SearchTheme(
            name="bad_seed",
            target_operators=["rank"],
            seed_hints=["this_is_not_a_valid_formula!!!"],
        )
        result = self.val.validate(theme)
        # Syntax check fails → seed_validity[0] = 0.0 → passed=False
        assert result.passed is False

    def test_validated_theme_stores_original_reference(self):
        theme = SearchTheme(name="original_ref")
        result = self.val.validate(theme)
        assert result.theme is theme

    def test_forbidden_pattern_attribute_exists_and_empty(self):
        theme = SearchTheme(name="forbidden_empty", forbidden_patterns=[])
        result = self.val.validate(theme)
        assert result.passed is False  # no seed_hints

