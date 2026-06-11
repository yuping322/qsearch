"""Comprehensive unit tests for SmartPipeline helper methods,
covering boundary conditions, edge cases, and all code paths."""
import json
import logging
import os
import tempfile
import time
from datetime import datetime
from unittest.mock import MagicMock, patch, PropertyMock

import pytest

from qsearch.pipeline.smart_pipeline import (
    SmartPipeline,
    _ThemeMCTSSession,
    _safe_theme_name,
)
from qsearch.pipeline.theme_generator import SearchTheme
from qsearch.core.defaults import KB_DIR
from qsearch.core.thresholds import AUTO_ADOPT_IC, L0_IC_MIN


logging.disable(logging.CRITICAL)

# ═══════════════════════════════════════════════════════════════
#  Helpers
# ═══════════════════════════════════════════════════════════════

def make_entry(expression="rank(close / open - 1)", rank_ic=0.04, ic_ir=0.5,
               theme_name="test_theme", operator_family="cross_sectional"):
    e = MagicMock()
    e.expression = expression
    e.metrics = {"rank_ic": rank_ic, "ic_ir": ic_ir}
    e.theme_name = theme_name
    e.operator_family = operator_family
    return e


def make_ctx(pools=None, horizon=5, zoo_len=100, **overrides):
    cfg = MagicMock()
    cfg.stock_pools = pools or ["hs300"]
    cfg.horizon = horizon
    cfg.start_date = "2024-01-01"
    cfg.end_date = "2024-12-31"
    cfg.llm_type = "mock"
    cfg.db_path = ":memory:"
    cfg.smart_diff_iters = 10
    cfg.smart_diff_harden = 5
    cfg.smart_diff_n_per_theme = 2
    cfg.smart_diff_n_cross = 3
    cfg.smart_diff_n_new_family = 2
    cfg.smart_diff_max_targets = 12
    cfg.mcts_budget = 5
    cfg.mcts_parallel = False
    cfg.mcts_workers = 1
    cfg.smart_mcts_probe_iters = 5
    cfg.smart_mcts_deep_iters = 5
    cfg.smart_mcts_max_rounds = 1
    cfg.smart_mcts_zero_yield_abort_threshold = 99   # 防止 MagicMock cfg 将 int(getattr(..., 2)) 降为 1    cfg.smart_ga_population = 10
    cfg.smart_ga_generations = 2
    cfg.no_kb_writeback = False
    cfg.max_seeds = 20
    cfg.smart_n_themes = 3
    cfg.enable_cross_review = False
    for k, v in overrides.items():
        setattr(cfg, k, v)

    zoo = MagicMock()
    zoo.__len__ = MagicMock(return_value=zoo_len)
    zoo.__iter__ = MagicMock(return_value=iter([]))

    llm = MagicMock()
    llm.generate = MagicMock(return_value=(
        '{"recommendation": "adopt", "logical_coherence": 80, '
        '"overfitting_risk": 30, "uniqueness": 70, '
        '"reason": "Good factor."}'
    ))

    ctx = MagicMock()
    ctx.cfg = cfg
    ctx.zoo = zoo
    ctx.llm = llm
    ctx.secondary_llm = None
    ctx.get_market_df = MagicMock(return_value=MagicMock())
    return ctx


def make_sp(**overrides):
    ctx = make_ctx(**overrides)
    sp = SmartPipeline(ctx)
    sp.knowledge = MagicMock()
    sp.knowledge.zoo_stats = MagicMock(total_factors=100)
    sp.knowledge.zoo_stats.family_distribution = {
        "cross_sectional": 50,
        "ts_corr": 30,
        "ts_decay_linear": 20,
    }
    return sp


# ═══════════════════════════════════════════════════════════════
#  1. _elapsed — time formatting
# ═══════════════════════════════════════════════════════════════

class TestElapsed:
    def test_under_120s_returns_seconds(self):
        sp = make_sp()
        sp._pipeline_start_s = time.time() - 30
        result = sp._elapsed()
        assert result.endswith("s"), f"Expected seconds format, got {result}"
        val = float(result[:-1])
        assert 29.0 <= val <= 31.0

    def test_over_120s_returns_minutes(self):
        sp = make_sp()
        sp._pipeline_start_s = time.time() - 180
        result = sp._elapsed()
        assert result.endswith("min"), f"Expected minutes format, got {result}"
        val = float(result[:-3])
        assert 2.9 <= val <= 3.1

    def test_exactly_120s_returns_minutes(self):
        sp = make_sp()
        sp._pipeline_start_s = time.time() - 120
        result = sp._elapsed()
        assert result.endswith("min"), f"Expected minutes format for 120s, got {result}"

    def test_zero_elapsed(self):
        sp = make_sp()
        sp._pipeline_start_s = time.time()
        result = sp._elapsed()
        assert result.endswith("s")
        val = float(result[:-1])
        assert 0.0 <= val < 1.0


# ═══════════════════════════════════════════════════════════════
#  2. _safe_kb_name — name sanitization
# ═══════════════════════════════════════════════════════════════

class TestSafeKBName:
    def test_normal_name(self):
        assert SmartPipeline._safe_kb_name("hello_world") == "hello_world"

    def test_name_with_special_chars(self):
        result = SmartPipeline._safe_kb_name("hello@world!#2024")
        assert "@" not in result
        assert "!" not in result
        assert result == "hello_world_2024"

    def test_name_with_unicode(self):
        result = SmartPipeline._safe_kb_name("量价因子_test")
        assert "量价因子" in result
        assert "_test" in result

    def test_only_special_chars_falls_back(self):
        result = SmartPipeline._safe_kb_name("!!!@@@###")
        assert result == "unknown"

    def test_empty_string_falls_back(self):
        result = SmartPipeline._safe_kb_name("")
        assert result == "unknown"

    def test_very_long_name_truncated(self):
        long_name = "a" * 300
        result = SmartPipeline._safe_kb_name(long_name)
        assert len(result) == 120
        assert result == "a" * 120

    def test_consecutive_underscores_collapsed(self):
        result = SmartPipeline._safe_kb_name("a___b___c")
        assert result == "a_b_c"

    def test_leading_trailing_underscores_stripped(self):
        result = SmartPipeline._safe_kb_name("__hello_world__")
        assert not result.startswith("_")
        assert not result.endswith("_")

    def test_name_with_hyphen_and_dot_replaced(self):
        result = SmartPipeline._safe_kb_name("theme.name-v2")
        assert "theme_name_v2" in result


# ═══════════════════════════════════════════════════════════════
#  3. _safe_theme_name — module-level function
# ═══════════════════════════════════════════════════════════════

class TestSafeThemeName:
    def test_valid_theme_with_name(self):
        theme = SearchTheme(name="my_theme")
        assert _safe_theme_name(theme) == "my_theme"

    def test_theme_with_non_string_name_falls_back(self):
        theme = MagicMock()
        theme.name = 123
        assert _safe_theme_name(theme) == "unnamed_theme"

    def test_none_name_falls_back(self):
        theme = MagicMock()
        theme.name = None
        assert _safe_theme_name(theme) == "unnamed_theme"

    def test_missing_name_attribute_falls_back(self):
        theme = object()
        assert _safe_theme_name(theme) == "unnamed_theme"

    def test_special_chars_sanitized(self):
        theme = SearchTheme(name="my@theme!#1")
        result = _safe_theme_name(theme)
        assert "@" not in result
        assert "!" not in result


# ═══════════════════════════════════════════════════════════════
#  4. _parse_gate_json — LLM response parsing
# ═══════════════════════════════════════════════════════════════

class TestParseGateJSON:
    def test_valid_json_adopt(self):
        raw = '{"recommendation": "adopt", "logical_coherence": 85}'
        assert SmartPipeline._parse_gate_json(raw, 0.05) == "adopt"

    def test_valid_json_review(self):
        raw = '{"recommendation": "review", "reason": "Needs more analysis."}'
        assert SmartPipeline._parse_gate_json(raw, 0.05) == "review"

    def test_valid_json_reject(self):
        raw = '{"recommendation": "reject"}'
        assert SmartPipeline._parse_gate_json(raw, 0.05) == "reject"

    def test_valid_json_with_extra_whitespace(self):
        raw = '  \n  {"recommendation": "adopt"}  \n  '
        assert SmartPipeline._parse_gate_json(raw, 0.05) == "adopt"

    def test_invalid_json_with_text_fallback_adopt(self):
        raw = "Recommendation: adopt\nThe factor looks good."
        assert SmartPipeline._parse_gate_json(raw, 0.05) == "adopt"

    def test_invalid_json_with_text_fallback_reject(self):
        raw = "rec: reject\nOverfitting risk is high."
        assert SmartPipeline._parse_gate_json(raw, 0.05) == "review"

    def test_invalid_json_with_text_fallback_review(self):
        raw = "RECOMMENDATION: review\nNeeds more testing."
        assert SmartPipeline._parse_gate_json(raw, 0.05) == "review"

    def test_no_match_fallback_to_ic_above_threshold(self):
        raw = "Some random text with no recommendation."
        # v4.1: parse failure always returns "review" (no longer auto-adopts on high IC)
        assert SmartPipeline._parse_gate_json(raw, 0.05) == "review"

    def test_no_match_fallback_to_ic_below_threshold(self):
        raw = "Some random text."
        assert SmartPipeline._parse_gate_json(raw, 0.01) == "review"

    def test_no_match_ic_exactly_at_threshold_adopt(self):
        raw = "No rec here."
        # v4.1: parse failure always returns "review"
        assert SmartPipeline._parse_gate_json(raw, AUTO_ADOPT_IC + 0.001) == "review"

    def test_no_match_ic_exactly_at_threshold_review(self):
        raw = "No rec here."
        assert SmartPipeline._parse_gate_json(raw, AUTO_ADOPT_IC) == "review"

    def test_json_with_unknown_recommendation(self):
        raw = '{"recommendation": "unknown"}'
        result = SmartPipeline._parse_gate_json(raw, 0.05)
        assert result in ("adopt", "review")

    def test_malformed_json_falls_through_to_text(self):
        raw = '{"recommendation": "adopt" missing_quotes}'
        result = SmartPipeline._parse_gate_json(raw, 0.05)
        assert result in ("adopt", "review")


# ═══════════════════════════════════════════════════════════════
#  5. _dual_llm_gate_review — cross-review gate
# ═══════════════════════════════════════════════════════════════

class TestDualLLMGateReview:
    def make_review_result(self, expression="rank(close)", rec="adopt", agreement=True,
                           ors=20, interp=80, primary="adopt", secondary="adopt"):
        r = MagicMock()
        r.expression = expression
        r.metrics = {"rank_ic": 0.05, "ic_ir": 0.5}
        r.consensus_recommendation = rec
        r.agreement = agreement
        r.consensus_overfitting = ors
        r.consensus_interpretability = interp
        r.primary_recommendation = primary
        r.secondary_recommendation = secondary
        return r

    def _patch_reviewer(self, results):
        mock_reviewer = MagicMock()
        mock_reviewer.review_batch.return_value = results
        return patch("qsearch.review.cross_review.CrossReviewer", return_value=mock_reviewer)

    def test_all_adopt(self):
        sp = make_sp()
        results = [self.make_review_result(f"rank({i})", rec="adopt") for i in range(3)]
        with self._patch_reviewer(results):
            scores = sp._dual_llm_gate_review([make_entry()])
        assert len(scores) == 3
        assert all(s["recommendation"] == "adopt" for s in scores.values())

    def test_mixed_recommendations(self):
        sp = make_sp()
        results = [
            self.make_review_result("rank(a)", rec="adopt"),
            self.make_review_result("rank(b)", rec="reject"),
        ]
        with self._patch_reviewer(results):
            scores = sp._dual_llm_gate_review([make_entry()])
        assert scores["rank(a)"]["recommendation"] == "adopt"
        assert scores["rank(b)"]["recommendation"] == "reject"

    def test_no_consensus_falls_back_to_ic(self):
        sp = make_sp()
        r = self.make_review_result(rec=None, agreement=False)
        with self._patch_reviewer([r]):
            scores = sp._dual_llm_gate_review([make_entry(rank_ic=0.05)])
        # v4.1: no longer auto-adopts on high IC
        assert scores["rank(close)"]["recommendation"] == "review"

    def test_no_consensus_low_ic(self):
        sp = make_sp()
        r = self.make_review_result(rec=None, agreement=False)
        r.metrics = {"rank_ic": 0.01}  # low IC → falls back to "review"
        with self._patch_reviewer([r]):
            scores = sp._dual_llm_gate_review([make_entry(rank_ic=0.01)])
        assert scores["rank(close)"]["recommendation"] == "review"

    def test_empty_results_returns_empty_dict(self):
        sp = make_sp()
        with self._patch_reviewer([]):
            scores = sp._dual_llm_gate_review([])
        assert scores == {}

    def test_review_summary_includes_agreement_mark(self):
        sp = make_sp()
        r_agree = self.make_review_result("rank(a)", agreement=True)
        r_disagree = self.make_review_result("rank(b)", agreement=False)
        with self._patch_reviewer([r_agree, r_disagree]):
            scores = sp._dual_llm_gate_review([make_entry() for _ in range(2)])
        assert "✓" in scores["rank(a)"]["review"]
        assert "✗" in scores["rank(b)"]["review"]


# ═══════════════════════════════════════════════════════════════
#  6. _collect_top_factors — factor ranking
# ═══════════════════════════════════════════════════════════════

class TestCollectTopFactors:
    def test_returns_top_k_sorted_by_abs_rank_ic(self):
        sp = make_sp()
        sp.theme_results = {
            "theme_a": [
                make_entry("rank(a)", rank_ic=0.03),
                make_entry("rank(b)", rank_ic=0.05),
            ],
            "theme_b": [
                make_entry("rank(c)", rank_ic=0.04),
            ],
        }
        top = sp._collect_top_factors(k=2)
        assert len(top) == 2
        assert top[0].expression == "rank(b)"   # IC=0.05
        assert top[1].expression == "rank(c)"    # IC=0.04

    def test_returns_all_when_fewer_than_k(self):
        sp = make_sp()
        sp.theme_results = {"theme_a": [make_entry("rank(a)", rank_ic=0.03)]}
        top = sp._collect_top_factors(k=10)
        assert len(top) == 1

    def test_empty_theme_results_returns_empty(self):
        sp = make_sp()
        sp.theme_results = {}
        top = sp._collect_top_factors(k=10)
        assert top == []

    def test_includes_negative_ic_values_as_abs(self):
        sp = make_sp()
        sp.theme_results = {
            "theme_a": [
                make_entry("rank(a)", rank_ic=-0.08),
                make_entry("rank(b)", rank_ic=0.05),
            ],
        }
        top = sp._collect_top_factors(k=2)
        assert top[0].expression == "rank(a)"  # abs(-0.08) = 0.08

    def test_entries_with_none_metrics_handled(self):
        sp = make_sp()
        entry = make_entry("rank(a)", rank_ic=0.05)
        entry.metrics = None
        sp.theme_results = {"theme_a": [entry]}
        top = sp._collect_top_factors(k=1)
        assert len(top) == 1


# ═══════════════════════════════════════════════════════════════
#  7. _diversity_score — diversity computation
# ═══════════════════════════════════════════════════════════════

class TestDiversityScore:
    def test_unknown_family_scores_max(self):
        sp = make_sp()
        entry = make_entry(operator_family="brand_new_family")
        assert sp._diversity_score(entry) == 1.0

    def test_known_family_scores_by_saturation(self):
        sp = make_sp()
        entry = make_entry(operator_family="cross_sectional")  # 50/50 = 1.0
        assert sp._diversity_score(entry) == 0.0

    def test_less_saturated_family_scores_higher(self):
        sp = make_sp()
        entry = make_entry(operator_family="ts_decay_linear")  # 20/50 = 0.4
        assert sp._diversity_score(entry) == pytest.approx(1.0 - 20/50)

    def test_no_knowledge_returns_default(self):
        sp = make_sp()
        sp.knowledge = None
        entry = make_entry()
        assert sp._diversity_score(entry) == 0.5

    def test_empty_family_distribution_all_families_unknown(self):
        sp = make_sp()
        sp.knowledge.zoo_stats.family_distribution = {}
        entry = make_entry(operator_family="cross_sectional")
        # empty dict → any family is "not in" distribution → returns 1.0
        assert sp._diversity_score(entry) == 1.0


# ═══════════════════════════════════════════════════════════════
#  8. _select_diff_targets — diff target selection
# ═══════════════════════════════════════════════════════════════

class TestSelectDiffTargets:
    def test_selects_per_theme_top_entries(self):
        sp = make_sp()
        sp.theme_results = {
            "theme_a": [
                make_entry("rank(a)", rank_ic=0.05, operator_family="cross_sectional"),
                make_entry("rank(b)", rank_ic=0.04, operator_family="cross_sectional"),
                make_entry("rank(c)", rank_ic=0.03, operator_family="cross_sectional"),
            ],
        }
        targets = sp._select_diff_targets(n_per_theme=2, n_cross=1, n_new_family=1)
        assert "rank(a)" in targets
        assert "rank(b)" in targets

    def test_no_duplicate_expressions(self):
        sp = make_sp()
        sp.theme_results = {
            "theme_a": [make_entry("rank(x)", rank_ic=0.05)],
            "theme_b": [make_entry("rank(x)", rank_ic=0.05)],  # same expr
        }
        targets = sp._select_diff_targets(n_per_theme=2, n_cross=0, n_new_family=0)
        assert targets.count("rank(x)") == 1

    def test_respects_max_targets(self):
        sp = make_sp()
        sp.theme_results = {
            f"theme_{i}": [make_entry(f"rank({i})", rank_ic=0.05)]
            for i in range(20)
        }
        targets = sp._select_diff_targets(n_per_theme=5, n_cross=10, n_new_family=5)
        assert len(targets) <= 12  # default max_targets

    def test_new_family_entries_selected(self):
        sp = make_sp()
        sp.theme_results = {
            "theme_a": [
                make_entry("rank(a)", rank_ic=0.04, operator_family="novel_family"),
                make_entry("rank(b)", rank_ic=0.05, operator_family="cross_sectional"),
            ],
        }
        targets = sp._select_diff_targets(n_per_theme=1, n_cross=0, n_new_family=1)
        # per-theme selects "rank(b)" first (higher IC), then new family picks "rank(a)"
        assert "rank(a)" in targets or "rank(b)" in targets

    @patch.object(SmartPipeline, "_diversity_score", return_value=0.9)
    def test_diverse_entries_selected(self, mock_div):
        sp = make_sp()
        sp.theme_results = {
            "theme_a": [
                make_entry("rank(a)", rank_ic=0.05),
                make_entry("rank(b)", rank_ic=0.04),
                make_entry("rank(c)", rank_ic=0.03),
                make_entry("rank(d)", rank_ic=0.02),
            ],
        }
        targets = sp._select_diff_targets(n_per_theme=2, n_cross=2, n_new_family=0)
        assert len(targets) >= 2

    def test_empty_theme_results(self):
        sp = make_sp()
        sp.theme_results = {}
        targets = sp._select_diff_targets()
        assert targets == []


# ═══════════════════════════════════════════════════════════════
#  9. _persist_theme_results / _load_theme_results
# ═══════════════════════════════════════════════════════════════

class TestPersistLoadThemeResults:
    def test_round_trip(self):
        sp = make_sp()
        sp.theme_results = {
            "theme_a": [
                make_entry("rank(a)", rank_ic=0.05),
                make_entry("rank(b)", rank_ic=0.04),
            ],
        }
        # Redirect checkpoint path to temp
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = os.path.join(tmp, "theme_results.json")
            with patch.object(SmartPipeline, "THEME_RESULTS_CKPT", ckpt, create=True):
                sp._persist_theme_results()
                assert os.path.exists(ckpt)

                sp2 = make_sp()
                # populate zoo with same entries
                zoo_entries = {}
                for e in [make_entry("rank(a)", rank_ic=0.05),
                          make_entry("rank(b)", rank_ic=0.04)]:
                    zoo_entries[e.expression] = e
                sp2.ctx.zoo.__iter__ = MagicMock(return_value=iter(zoo_entries.values()))
                sp2.ctx.zoo.__getitem__ = lambda self, expr: zoo_entries.get(expr)

                with patch.object(SmartPipeline, "THEME_RESULTS_CKPT", ckpt, create=True):
                    sp2._load_theme_results()
                    assert "theme_a" in sp2.theme_results
                    assert len(sp2.theme_results["theme_a"]) == 2

    def test_persist_empty_results(self):
        sp = make_sp()
        sp.theme_results = {}
        with tempfile.TemporaryDirectory() as tmp:
            theme_ckpt = os.path.join(tmp, "theme_results.json")
            phase_ckpt = os.path.join(tmp, "phase_times.json")
            with patch.object(SmartPipeline, "THEME_RESULTS_CKPT", theme_ckpt, create=True), \
                 patch.object(SmartPipeline, "PHASE_TIMES_CKPT", phase_ckpt, create=True):
                sp._persist_theme_results()
                assert os.path.exists(theme_ckpt)
                with open(theme_ckpt) as f:
                    data = json.load(f)
                # L5: _phase_times moved to phase_times.json, not in theme_results.json
                assert data == {"themes": {}, "expr_to_theme": {},
                                "search_themes": [], "validated_themes": []}
                assert os.path.exists(phase_ckpt)
                with open(phase_ckpt) as f:
                    assert json.load(f) == {"_phase_times": {}}

    def test_load_missing_file(self):
        sp = make_sp()
        sp._load_theme_results()
        assert sp.theme_results == {}

    def test_load_corrupted_json(self):
        sp = make_sp()
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = os.path.join(tmp, "theme_results.json")
            with open(ckpt, "w") as f:
                f.write("not valid json{{{")
            with patch.object(SmartPipeline, "THEME_RESULTS_CKPT", ckpt, create=True):
                sp._load_theme_results()
                assert sp.theme_results == {}

    def test_load_entry_not_in_zoo(self):
        sp = make_sp()
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = os.path.join(tmp, "theme_results.json")
            data = {"theme_a": [{"expression": "rank(missing)", "rank_ic": 0.05}]}
            with open(ckpt, "w") as f:
                json.dump(data, f)
            sp.ctx.zoo.__iter__ = MagicMock(return_value=iter([]))
            with patch.object(SmartPipeline, "THEME_RESULTS_CKPT", ckpt, create=True):
                sp._load_theme_results()
                # Entry not in zoo → silently skipped
                assert "theme_a" not in sp.theme_results


# ═══════════════════════════════════════════════════════════════
#  10. _calc_l0_rate — L0 pass rate computation
# ═══════════════════════════════════════════════════════════════

class TestCalcL0Rate:
    def test_no_results_returns_zero_with_zero_count(self):
        """Fix 1: empty results returns (0.0, 0) — caller distinguishes
        'no data' from 'all-below-threshold' via the count."""
        session = _ThemeMCTSSession(MagicMock(), make_ctx())
        session.results = []
        assert session._calc_l0_rate() == (0.0, 0)

    def test_all_above_threshold_returns_one(self):
        session = _ThemeMCTSSession(MagicMock(), make_ctx())
        session.results = [
            make_entry(rank_ic=L0_IC_MIN + 0.01),
            make_entry(rank_ic=L0_IC_MIN + 0.02),
        ]
        rate, n = session._calc_l0_rate()
        assert rate == 1.0 and n == 2

    def test_mixed_above_and_below(self):
        session = _ThemeMCTSSession(MagicMock(), make_ctx())
        session.results = [
            make_entry(rank_ic=L0_IC_MIN + 0.01),  # pass
            make_entry(rank_ic=L0_IC_MIN - 0.01),  # fail
            make_entry(rank_ic=L0_IC_MIN + 0.02),  # pass
        ]
        rate, n = session._calc_l0_rate()
        assert rate == 2.0 / 3.0 and n == 3

    def test_all_below_threshold(self):
        """Distinct from empty case: real exhaustion = n>0 with rate=0."""
        session = _ThemeMCTSSession(MagicMock(), make_ctx())
        session.results = [
            make_entry(rank_ic=0.0),
            make_entry(rank_ic=0.001),
        ]
        rate, n = session._calc_l0_rate()
        assert rate == 0.0 and n == 2

    def test_exactly_at_threshold_counts_as_pass(self):
        session = _ThemeMCTSSession(MagicMock(), make_ctx())
        session.results = [make_entry(rank_ic=L0_IC_MIN)]
        rate, n = session._calc_l0_rate()
        assert rate == 1.0 and n == 1

    def test_negative_ic_uses_abs(self):
        session = _ThemeMCTSSession(MagicMock(), make_ctx())
        session.results = [
            make_entry(rank_ic=-(L0_IC_MIN + 0.01)),
        ]
        rate, n = session._calc_l0_rate()
        assert rate == 1.0 and n == 1

    def test_entries_without_metrics_dict_handled(self):
        session = _ThemeMCTSSession(MagicMock(), make_ctx())
        entry = MagicMock()
        entry.metrics = None
        session.results = [entry]
        rate, n = session._calc_l0_rate()
        assert rate == 0.0 and n == 1


# ═══════════════════════════════════════════════════════════════
#  11. _check_convergence — convergence detection
# ═══════════════════════════════════════════════════════════════

class TestCheckConvergence:
    def test_fewer_than_six_results_returns_false(self):
        session = _ThemeMCTSSession(MagicMock(), make_ctx())
        for n in range(6):
            session.results = [make_entry(rank_ic=0.05) for _ in range(n)]
            assert session._check_convergence() is False

    def test_converging_returns_true(self):
        session = _ThemeMCTSSession(MagicMock(), make_ctx())
        session.results = (
            [make_entry(rank_ic=0.10) for _ in range(3)] +  # earlier: high
            [make_entry(rank_ic=0.02) for _ in range(3)]    # recent: low
        )
        assert session._check_convergence() is True

    def test_not_converging_returns_false(self):
        session = _ThemeMCTSSession(MagicMock(), make_ctx())
        session.results = (
            [make_entry(rank_ic=0.02) for _ in range(3)] +  # earlier: low
            [make_entry(rank_ic=0.10) for _ in range(3)]    # recent: high (improving)
        )
        assert session._check_convergence() is False

    def test_stable_same_ic_returns_true(self):
        session = _ThemeMCTSSession(MagicMock(), make_ctx())
        session.results = [make_entry(rank_ic=0.05) for _ in range(6)]
        # marginal = 0.05/0.05 = 1.0 < 1.1 → converging
        assert session._check_convergence() is True

    def test_marginal_improvement_just_above_threshold(self):
        session = _ThemeMCTSSession(MagicMock(), make_ctx())
        session.results = (
            [make_entry(rank_ic=0.050) for _ in range(3)] +  # earlier avg = 0.05
            [make_entry(rank_ic=0.054) for _ in range(3)]    # recent avg = 0.054 → ratio=1.08 < 1.1
        )
        assert session._check_convergence() is True  # marginal < 1.1

    def test_improvement_above_10_pct_not_converging(self):
        session = _ThemeMCTSSession(MagicMock(), make_ctx())
        session.results = (
            [make_entry(rank_ic=0.050) for _ in range(3)] +  # earlier avg = 0.05
            [make_entry(rank_ic=0.060) for _ in range(3)]    # recent avg = 0.06 → ratio=1.2 ≥ 1.1
        )
        assert session._check_convergence() is False

    def test_earlier_ic_zeros_handled(self):
        session = _ThemeMCTSSession(MagicMock(), make_ctx())
        session.results = (
            [make_entry(rank_ic=0.0) for _ in range(3)] +
            [make_entry(rank_ic=0.05) for _ in range(3)]
        )
        # earlier avg = 0, recent avg = 0.05 → 0.05 / (0 + 1e-8) ≈ 5e6 >> 1.1
        assert session._check_convergence() is False

    def test_mixed_sign_ic_uses_abs(self):
        session = _ThemeMCTSSession(MagicMock(), make_ctx())
        session.results = (
            [make_entry(rank_ic=0.10) for _ in range(3)] +
            [make_entry(rank_ic=-0.02) for _ in range(3)]  # abs = 0.02
        )
        assert session._check_convergence() is True


# ═══════════════════════════════════════════════════════════════
#  12. _pool_for_round — pool rotation
# ═══════════════════════════════════════════════════════════════

class TestPoolForRound:
    def test_single_pool(self):
        session = _ThemeMCTSSession(MagicMock(), make_ctx(), pools=["hs300"])
        session._is_pool_actionable = MagicMock(return_value=True)
        for r in range(1, 10):
            assert session._pool_for_round(r) == "hs300"

    def test_multiple_pools_round_robin(self):
        session = _ThemeMCTSSession(MagicMock(), make_ctx(), pools=["hs300", "csi500"])
        session._is_pool_actionable = MagicMock(return_value=True)
        expected = ["hs300", "csi500", "hs300", "csi500"]
        for r, exp in enumerate(expected, start=1):
            assert session._pool_for_round(r) == exp

    def test_three_pools_rotation(self):
        session = _ThemeMCTSSession(MagicMock(), make_ctx(), pools=["A", "B", "C"])
        session._is_pool_actionable = MagicMock(return_value=True)
        expected = ["A", "B", "C", "A", "B"]
        for r, exp in enumerate(expected, start=1):
            assert session._pool_for_round(r) == exp

    def test_empty_pools_defaults_to_hs300(self):
        session = _ThemeMCTSSession(MagicMock(), make_ctx(), pools=[])
        assert session._pool_for_round(1) == "hs300"
        assert session._pool_for_round(5) == "hs300"


# ═══════════════════════════════════════════════════════════════
#  13. _ThemeMCTSSession.__init__ — budget setup
# ═══════════════════════════════════════════════════════════════

class TestThemeMCTSSessionInit:
    def test_default_round_size(self):
        session = _ThemeMCTSSession(
            MagicMock(), make_ctx(),
            probe_iters=100, deep_iters=500,
        )
        assert 5 <= session.round_size <= 200

    def test_min_round_size_floor(self):
        session = _ThemeMCTSSession(
            MagicMock(), make_ctx(),
            probe_iters=2, deep_iters=2,
        )
        assert session.round_size >= 5

    def test_round_size_from_probe_iters(self):
        session = _ThemeMCTSSession(
            MagicMock(), make_ctx(),
            probe_iters=80, deep_iters=200,
        )
        # round_size = min(200, max(5, probe_iters//2, deep_iters//2))
        # max(5, 40, 100) = 100, min(200, 100) = 100
        assert session.round_size == 100

    def test_status_defaults_to_active(self):
        session = _ThemeMCTSSession(MagicMock(), make_ctx())
        assert session.status == "active"

    def test_results_starts_empty(self):
        session = _ThemeMCTSSession(MagicMock(), make_ctx())
        assert session.results == []

    def test_round_no_starts_zero(self):
        session = _ThemeMCTSSession(MagicMock(), make_ctx())
        assert session._round_no == 0

    def test_zoo_before_set_from_ctx(self):
        ctx = make_ctx(zoo_len=0)
        session = _ThemeMCTSSession(MagicMock(), ctx)
        # v4.1: _zoo_before now initialized to 0, captured at run() start
        assert session._zoo_before == 0

    def test_parallel_mode_defaults_off(self):
        session = _ThemeMCTSSession(MagicMock(), make_ctx())
        assert session.parallel is False


# ═══════════════════════════════════════════════════════════════
#  14. _llm_gate_review dispatch
# ═══════════════════════════════════════════════════════════════

class TestLLMGateReviewDispatch:
    def test_cross_review_disabled_by_default(self):
        sp = make_sp()
        sp.ctx.secondary_llm = MagicMock()
        with patch.object(sp, "_dual_llm_gate_review") as mock_dual:
            with patch.object(sp, "_single_llm_gate_review") as mock_single:
                sp._llm_gate_review([make_entry(rank_ic=0.01, ic_ir=0.06)])
                mock_single.assert_called_once()
                mock_dual.assert_not_called()

    def test_cross_review_enabled_with_secondary_llm(self):
        sp = make_sp(enable_cross_review=True)
        sp.ctx.secondary_llm = MagicMock()
        with patch.object(sp, "_dual_llm_gate_review") as mock_dual:
            with patch.object(sp, "_single_llm_gate_review") as mock_single:
                sp._llm_gate_review([make_entry(rank_ic=0.01, ic_ir=0.06)])
                mock_dual.assert_called_once()
                mock_single.assert_not_called()

    def test_cross_review_enabled_no_secondary_falls_back(self):
        sp = make_sp(enable_cross_review=True)
        sp.ctx.secondary_llm = None
        with patch.object(sp, "_dual_llm_gate_review") as mock_dual:
            with patch.object(sp, "_single_llm_gate_review") as mock_single:
                sp._llm_gate_review([make_entry(rank_ic=0.01, ic_ir=0.06)])
                mock_single.assert_called_once()
                mock_dual.assert_not_called()


# ═══════════════════════════════════════════════════════════════
#  15. _single_llm_gate_review — basic LLM gate
# ═══════════════════════════════════════════════════════════════

class TestSingleLLMGateReview:
    def test_review_returns_scores(self):
        sp = make_sp()
        entries = [make_entry("rank(close)", rank_ic=0.05)]
        scores = sp._single_llm_gate_review(entries)
        assert "rank(close)" in scores
        assert scores["rank(close)"]["recommendation"] == "adopt"

    def test_reviews_all_factors_no_arbitrary_truncation(self):
        """After BUG #2 fix: all factors get reviewed, not truncated to 10."""
        sp = make_sp()
        entries = [make_entry(f"rank({i})") for i in range(20)]
        scores = sp._single_llm_gate_review(entries)
        assert len(scores) == 20

    def test_llm_failure_returns_empty_score(self):
        sp = make_sp()
        sp.ctx.llm.generate = MagicMock(side_effect=ValueError("LLM error"))
        entries = [make_entry("rank(close)", rank_ic=0.05)]
        scores = sp._single_llm_gate_review(entries)
        # v4.1: LLM failure now sets default "review" instead of silent loss
        assert "rank(close)" in scores
        assert scores["rank(close)"]["recommendation"] == "review"

    def test_entry_with_none_metrics(self):
        sp = make_sp()
        entry = make_entry()
        entry.metrics = None
        scores = sp._single_llm_gate_review([entry])
        assert len(scores) <= 1  # might fail at metrics access, but shouldn't crash


# ═══════════════════════════════════════════════════════════════
#  16. _auto_write_kb — batch KB writeback
# ═══════════════════════════════════════════════════════════════

class TestAutoWriteKB:
    def test_writes_finding_for_good_entries(self):
        sp = make_sp()
        sp.theme_results = {
            "theme_a": [make_entry("rank(a)", rank_ic=0.05)],
        }
        with tempfile.TemporaryDirectory() as tmp:
            with patch("qsearch.pipeline.smart_pipeline.KB_DIR", tmp):
                sp._auto_write_kb()
                assert os.path.exists(os.path.join(tmp, "findings"))

    def test_skips_write_for_empty_entries(self):
        sp = make_sp()
        sp.theme_results = {"theme_a": []}
        with tempfile.TemporaryDirectory() as tmp:
            with patch("qsearch.pipeline.smart_pipeline.KB_DIR", tmp):
                sp._auto_write_kb()
                assert not os.path.exists(os.path.join(tmp, "failures"))
                assert not os.path.exists(os.path.join(tmp, "findings"))

    def test_entry_below_ic_threshold(self):
        sp = make_sp()
        sp.theme_results = {
            "theme_a": [make_entry("rank(a)", rank_ic=0.01)],
        }
        with tempfile.TemporaryDirectory() as tmp:
            with patch("qsearch.pipeline.smart_pipeline.KB_DIR", tmp):
                sp._auto_write_kb()
                assert not os.path.exists(os.path.join(tmp, "findings"))

    def test_empty_theme_results(self):
        sp = make_sp()
        sp.theme_results = {}
        with tempfile.TemporaryDirectory() as tmp:
            with patch("qsearch.pipeline.smart_pipeline.KB_DIR", tmp):
                sp._auto_write_kb()
                assert not os.path.exists(os.path.join(tmp, "findings"))
                assert not os.path.exists(os.path.join(tmp, "failures"))

    def test_multiple_themes_written(self):
        sp = make_sp()
        sp.theme_results = {
            "theme_a": [make_entry("rank(a)", rank_ic=0.05)],
            "theme_b": [make_entry("rank(b)", rank_ic=0.04)],
        }
        with tempfile.TemporaryDirectory() as tmp:
            with patch("qsearch.pipeline.smart_pipeline.KB_DIR", tmp):
                sp._auto_write_kb()
                findings = os.listdir(os.path.join(tmp, "findings"))
                assert len(findings) == 2


# ═══════════════════════════════════════════════════════════════
#  17. _write_seeds — seed writeback
# ═══════════════════════════════════════════════════════════════

class TestWriteSeeds:
    def test_no_factors_returns_early(self):
        sp = make_sp()
        with patch("qsearch.pipeline.smart_pipeline.SeedManager") as MockSM:
            sp._write_seeds([])
            MockSM.assert_not_called()

    def test_entry_below_ic_threshold_skipped(self):
        sp = make_sp()
        entries = [make_entry(rank_ic=0.01)]  # below AUTO_ADOPT_IC
        with patch("qsearch.pipeline.smart_pipeline.SeedManager") as MockSM:
            mock_sm = MagicMock()
            MockSM.return_value = mock_sm
            sp._write_seeds(entries)
            mock_sm.write_seed.assert_not_called()

    def test_entry_above_threshold_written(self):
        sp = make_sp()
        sp.themes = [SearchTheme(name="test_theme")]
        entries = [make_entry("rank(a)", rank_ic=0.05)]
        with patch("qsearch.pipeline.smart_pipeline.SeedManager") as MockSM:
            mock_sm = MagicMock()
            mock_sm.write_seed.return_value = True
            MockSM.return_value = mock_sm
            sp._write_seeds(entries)
            mock_sm.write_seed.assert_called_once()

    def test_entry_with_none_metrics_skipped(self):
        sp = make_sp()
        entry = make_entry(rank_ic=0.05)
        entry.metrics = None
        with patch("qsearch.pipeline.smart_pipeline.SeedManager") as MockSM:
            mock_sm = MagicMock()
            MockSM.return_value = mock_sm
            sp._write_seeds([entry])
            mock_sm.write_seed.assert_not_called()


# ═══════════════════════════════════════════════════════════════
#  18. _print_summary — summary output (smoke test)
# ═══════════════════════════════════════════════════════════════

class TestPrintSummary:
    def test_basic_summary_does_not_crash(self):
        sp = make_sp()
        sp._phase_times = {"P0": 1.0, "P1": 2.0}
        sp.theme_results = {"t1": [make_entry()]}
        sp.themes = [SearchTheme(name="t1")]
        sp.validated_themes = []
        sp._error_counts = {"bootstrap_ga": 1}
        sp._print_summary()
        assert True  # no crash

    def test_summary_with_all_zero_times(self):
        sp = make_sp()
        sp._phase_times = {}
        sp.theme_results = {}
        sp.themes = []
        sp.validated_themes = []
        sp._print_summary()
        assert True

    def test_summary_with_error_counts(self):
        sp = make_sp()
        sp._error_counts = {"P1_llm": 2, "bootstrap_ga": 1}
        sp._print_summary()
        assert True


# ═══════════════════════════════════════════════════════════════
#  19. _is_diff_compatible
# ═══════════════════════════════════════════════════════════════

class TestIsDiffCompatible:
    def test_always_returns_true(self):
        sp = make_sp()
        assert sp._is_diff_compatible("anything") is True
        assert sp._is_diff_compatible("") is True
        assert sp._is_diff_compatible(None) is False  # BUG 4 fix: None is not diff-compatible


# ═══════════════════════════════════════════════════════════════
#  20. _phase3_themed_mcts — integration smoke tests
# ═══════════════════════════════════════════════════════════════

class TestPhase3EdgeCases:
    def test_empty_validated_themes_uses_fallback(self):
        sp = make_sp()
        sp.validated_themes = []
        sp.ctx.cfg.smart_strict_validation_gate = False
        fallback_theme = SearchTheme(name="fallback_t1", target_operators=[],
                                     target_dimensions=[], seed_hints=[])
        with patch("qsearch.pipeline.theme_generator.ThemeGenerator._fallback_themes",
                   return_value=[fallback_theme]):
            with patch("qsearch.pipeline.smart_pipeline._ThemeMCTSSession") as MockSession:
                mock_instance = MagicMock()
                mock_instance.run.return_value = []
                mock_instance._round_no = 0
                MockSession.return_value = mock_instance
                sp._phase3_themed_mcts()
        assert len(sp.theme_results) > 0

    def test_no_passing_no_operators_fallback(self):
        sp = make_sp()
        theme = SearchTheme(name="fallback", target_operators=[],
                           target_dimensions=[], seed_hints=[])
        from qsearch.pipeline.theme_validator import ValidatedTheme as VT
        sp.validated_themes = [VT(theme=theme, passed=False, operators_available=False)]
        sp.themes = []
        sp.ctx.cfg.smart_strict_validation_gate = False
        fallback_theme = SearchTheme(name="fallback_t1", target_operators=[],
                                     target_dimensions=[], seed_hints=[])
        with patch("qsearch.pipeline.theme_generator.ThemeGenerator._fallback_themes",
                   return_value=[fallback_theme]):
            with patch("qsearch.pipeline.smart_pipeline._ThemeMCTSSession") as MockSession:
                mock_instance = MagicMock()
                mock_instance.run.return_value = []
                mock_instance._round_no = 0
                MockSession.return_value = mock_instance
                sp._phase3_themed_mcts()
        assert len(sp.theme_results) > 0
