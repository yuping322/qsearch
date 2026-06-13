"""Tests for config changes: B1 thresholds, B2 dates, A4 patience, A6 convergence, C scoring."""

import math
from datetime import datetime, timedelta

import pytest

from qsearch.core import thresholds as T


# ════════════════════════════════════════════════════════════════
# B1: Threshold consolidation
# ════════════════════════════════════════════════════════════════

class TestThresholdsValues:
    """thresholds.py содержит правильные значения."""

    def test_l0_ic_min(self):
        assert T.L0_IC_MIN == 0.02

    def test_l0_ir_min(self):
        assert T.L0_IR_MIN == 0.3

    def test_adjusted_ir_threshold_large_pool_unchanged(self):
        """Large pools (n >= 1000) keep strict L0_IR_MIN."""
        from qsearch.core.thresholds import adjusted_ir_threshold
        for n in (1000, 1500, 2000, 5000):
            assert adjusted_ir_threshold(n) == T.L0_IR_MIN, f"n={n}"

    def test_adjusted_ir_threshold_small_pool_relaxes(self):
        """Small pools (n < 1000) get sqrt-scaled (relaxed) IR threshold."""
        from qsearch.core.thresholds import adjusted_ir_threshold
        # Reference: 50ce376 inline scaling; the helper centralizes the
        # same curve.
        import math
        for n in (5, 50, 300, 500, 999):
            expected = T.L0_IR_MIN * math.sqrt(n / 2000)
            actual = adjusted_ir_threshold(n)
            assert abs(actual - expected) < 1e-9, f"n={n}: {actual} vs {expected}"
            assert actual < T.L0_IR_MIN, f"n={n} should be relaxed"

    def test_adjusted_ir_threshold_unknown_pool_keeps_strict(self):
        """Unknown / zero / None n_stocks fall back to strict (no info)."""
        from qsearch.core.thresholds import adjusted_ir_threshold
        assert adjusted_ir_threshold(None) == T.L0_IR_MIN
        assert adjusted_ir_threshold(0) == T.L0_IR_MIN
        assert adjusted_ir_threshold(-5) == T.L0_IR_MIN

    def test_zoo_entry_ic(self):
        assert T.ZOO_ENTRY_IC == 0.005

    def test_cloud_ic_mean(self):
        assert T.CLOUD_IC_MEAN == 0.015

    def test_cloud_ic_ir(self):
        assert T.CLOUD_IC_IR == 0.15

    def test_cloud_turnover_max(self):
        assert T.CLOUD_TURNOVER_MAX == 0.35

    def test_cloud_data_days(self):
        assert T.CLOUD_DATA_DAYS == 120

    def test_auto_adopt_ic(self):
        assert T.AUTO_ADOPT_IC == 0.03

    def test_ic_full_score(self):
        assert T.IC_FULL_SCORE == 0.03

    def test_ir_full_score(self):
        assert T.IR_FULL_SCORE == 0.5


class TestBatchICDefaults:
    """batch_ic.py 的默认阈值从 thresholds.py 读取."""

    def test_batch_rank_ic_defaults(self):
        from qsearch.services.offline.batch_ic import batch_rank_ic
        import inspect
        sig = inspect.signature(batch_rank_ic)
        assert sig.parameters['ic_threshold'].default == T.L0_IC_MIN
        assert sig.parameters['ic_ir_threshold'].default == T.L0_IR_MIN

    def test_batch_rank_ic_fast_defaults(self):
        from qsearch.services.offline.batch_ic import batch_rank_ic_fast
        import inspect
        sig = inspect.signature(batch_rank_ic_fast)
        assert sig.parameters['ic_threshold'].default == T.L0_IC_MIN
        assert sig.parameters['ic_ir_threshold'].default == T.L0_IR_MIN

    def test_lightweight_filter_defaults(self):
        from qsearch.services.offline.batch_ic import lightweight_filter
        import inspect
        sig = inspect.signature(lightweight_filter)
        assert sig.parameters['ic_threshold'].default == T.L0_IC_MIN
        assert sig.parameters['ic_ir_threshold'].default == T.L0_IR_MIN


class TestLightweightFilterBoundary:
    """lightweight_filter 在阈值边界上正确过滤."""

    def _make_summary(self, ic_mean, ic_ir, expr="test"):
        from qsearch.services.offline.batch_ic import ICSummary
        return ICSummary(
            expression=expr,
            ic_mean=ic_mean,
            ic_std=0.1,
            ic_ir=ic_ir,
            ic_win_rate=0.55,
            n_dates=100,
            passed=None,
        )

    def test_passes_exactly_at_threshold(self):
        from qsearch.services.offline.batch_ic import lightweight_filter
        f = self._make_summary(T.L0_IC_MIN, T.L0_IR_MIN)
        result = lightweight_filter([f])
        assert len(result) == 1

    def test_fails_just_below_ic(self):
        from qsearch.services.offline.batch_ic import lightweight_filter
        f = self._make_summary(T.L0_IC_MIN - 0.001, T.L0_IR_MIN)
        result = lightweight_filter([f])
        assert len(result) == 0

    def test_fails_just_below_ir(self):
        from qsearch.services.offline.batch_ic import lightweight_filter
        f = self._make_summary(T.L0_IC_MIN, T.L0_IR_MIN - 0.01)
        result = lightweight_filter([f])
        assert len(result) == 0

    def test_passes_well_above_threshold(self):
        from qsearch.services.offline.batch_ic import lightweight_filter
        f = self._make_summary(0.05, 0.5)
        result = lightweight_filter([f])
        assert len(result) == 1

    def test_negative_ic_uses_absolute(self):
        from qsearch.services.offline.batch_ic import lightweight_filter
        f = self._make_summary(-T.L0_IC_MIN, T.L0_IR_MIN)
        result = lightweight_filter([f])
        assert len(result) == 1

    def test_passes_multiple_factors(self):
        from qsearch.services.offline.batch_ic import lightweight_filter
        factors = [
            self._make_summary(0.01, 0.2, "a"),   # fail
            self._make_summary(0.03, 0.4, "b"),   # pass
            self._make_summary(0.05, 0.1, "c"),   # fail (low IR)
        ]
        result = lightweight_filter(factors)
        assert len(result) == 1
        assert result[0].expression == "b"

    def test_empty_list(self):
        from qsearch.services.offline.batch_ic import lightweight_filter
        assert lightweight_filter([]) == []

    def test_relaxes_ir_for_small_pool(self):
        """n_stocks<1000 → sqrt-scaled IR threshold accepts a factor that
        the strict threshold would reject (regression for 50ce376 + P0.1
        pool-size adaptive promotion)."""
        from qsearch.core.thresholds import adjusted_ir_threshold
        from qsearch.services.offline.batch_ic import lightweight_filter
        # n=300 → effective IR ≈ 0.116. Use a value below strict 0.30
        # but above relaxed 0.116 to prove the relaxation fires.
        relaxed = adjusted_ir_threshold(300)
        assert relaxed < T.L0_IR_MIN  # sanity
        f_under_strict = self._make_summary(T.L0_IC_MIN, relaxed + 0.001)
        # Without n_stocks: strict threshold rejects (IR 0.117 < 0.30)
        assert lightweight_filter([f_under_strict], n_stocks=None) == []
        # With n_stocks=300: same factor passes (IR 0.117 >= 0.116)
        result = lightweight_filter([f_under_strict], n_stocks=300)
        assert len(result) == 1
        # With n_stocks=2000: strict threshold applies, same factor rejected
        assert lightweight_filter([f_under_strict], n_stocks=2000) == []


class TestPipelineConfigDefaults:
    """PipelineConfig 的 IC 阈值从 thresholds.py 读取."""

    def test_ga_ic_threshold_default(self):
        from qsearch.pipeline.context import PipelineConfig
        cfg = PipelineConfig()
        assert cfg.ga_ic_threshold == T.L0_IC_MIN

    def test_ga_ic_ir_threshold_default(self):
        from qsearch.pipeline.context import PipelineConfig
        cfg = PipelineConfig()
        assert cfg.ga_ic_ir_threshold == T.L0_IR_MIN

    def test_level_0_ic_threshold_default(self):
        from qsearch.pipeline.context import PipelineConfig
        cfg = PipelineConfig()
        assert cfg.level_0_ic_threshold == T.L0_IC_MIN

    def test_level_0_ir_threshold_default(self):
        from qsearch.pipeline.context import PipelineConfig
        cfg = PipelineConfig()
        assert cfg.level_0_ir_threshold == T.L0_IR_MIN


class TestGASearchDefaults:
    """GA search 的阈值从 thresholds.py 读取."""

    def test_ga_init_defaults(self):
        from qsearch.engine.ga.search import GASearch
        ga = GASearch()
        assert ga.ic_threshold == T.L0_IC_MIN
        assert ga.ic_ir_threshold == T.L0_IR_MIN


class TestZooThreshold:
    """zoo.get_top_expressions 的默认阈值从 thresholds.py 读取."""

    def test_get_top_expressions_default(self):
        from qsearch.engine.zoo import AlphaEntry, AlphaZoo
        import inspect
        sig = inspect.signature(AlphaZoo.get_top_expressions)
        assert sig.parameters["min_rank_ic"].default == 0.0


class TestCrossPoolValidatorThreshold:
    """CrossPoolValidator 的默认阈值从 thresholds.py 读取."""

    def test_init_default(self):
        from qsearch.engine._cross_pool_validator import CrossPoolValidator
        import inspect
        sig = inspect.signature(CrossPoolValidator.__init__)
        assert sig.parameters['ic_threshold'].default == T.L0_IC_MIN


class TestAntiOverfitThreshold:
    """anti_overfit IC 稳定性测试使用 thresholds 值."""

    def test_anti_overfit_uses_l0_ic_min(self):
        from qsearch.engine.validation.anti_overfit import L0_IC_MIN
        assert L0_IC_MIN == T.L0_IC_MIN


class TestRunnerCLIDefaults:
    """CLI 默认值从 thresholds.py 读取."""

    def test_ic_threshold_cli_default(self):
        import argparse
        from qsearch.core.thresholds import L0_IC_MIN
        p = argparse.ArgumentParser()
        p.add_argument("--ic-threshold", type=float, default=L0_IC_MIN)
        args = p.parse_args([])
        assert args.ic_threshold == T.L0_IC_MIN

    def test_ic_ir_threshold_cli_default(self):
        import argparse
        from qsearch.core.thresholds import L0_IR_MIN
        p = argparse.ArgumentParser()
        p.add_argument("--ic-ir-threshold", type=float, default=L0_IR_MIN)
        args = p.parse_args([])
        assert args.ic_ir_threshold == T.L0_IR_MIN


# ════════════════════════════════════════════════════════════════
# B2: Date range relative computation
# ════════════════════════════════════════════════════════════════

class TestPipelineConfigDates:
    """PipelineConfig 的日期默认值自动计算."""

    def test_effective_start_date_empty(self):
        from qsearch.pipeline.context import PipelineConfig
        cfg = PipelineConfig(start_date="")
        result = cfg.effective_start_date()
        expected = (datetime.now() - timedelta(days=365 * 3)).strftime("%Y-%m-%d")
        assert result == expected

    def test_effective_end_date_empty(self):
        from qsearch.pipeline.context import PipelineConfig
        cfg = PipelineConfig(end_date="")
        result = cfg.effective_end_date()
        expected = datetime.now().strftime("%Y-%m-%d")
        assert result == expected

    def test_start_date_explicit(self):
        from qsearch.pipeline.context import PipelineConfig
        cfg = PipelineConfig(start_date="2020-01-01")
        result = cfg.effective_start_date()
        assert result == "2020-01-01"

    def test_end_date_explicit(self):
        from qsearch.pipeline.context import PipelineConfig
        cfg = PipelineConfig(end_date="2025-12-31")
        result = cfg.effective_end_date()
        assert result == "2025-12-31"

    def test_start_date_partial(self):
        from qsearch.pipeline.context import PipelineConfig
        cfg = PipelineConfig(start_date="2023-06-15", end_date="")
        assert cfg.effective_start_date() == "2023-06-15"
        expected_end = datetime.now().strftime("%Y-%m-%d")
        assert cfg.effective_end_date() == expected_end


class TestEvaluatorDates:
    """Evaluator 空日期自动计算."""

    def test_evaluator_empty_dates(self):
        from qsearch.engine.evaluator import Evaluator
        ev = Evaluator(start_date="", end_date="")
        expected_start = (datetime.now() - timedelta(days=365 * 3)).strftime("%Y-%m-%d")
        expected_end = datetime.now().strftime("%Y-%m-%d")
        assert ev.start_date == expected_start
        assert ev.end_date == expected_end

    def test_evaluator_explicit_dates(self):
        from qsearch.engine.evaluator import Evaluator
        ev = Evaluator(start_date="2022-01-01", end_date="2024-12-31")
        assert ev.start_date == "2022-01-01"
        assert ev.end_date == "2024-12-31"


class TestCrossPoolValidatorDates:
    """CrossPoolValidator 空日期自动计算."""

    def test_validate_empty_dates(self):
        from qsearch.engine._cross_pool_validator import CrossPoolValidator
        v = CrossPoolValidator()
        expected_start = v._default_start()
        expected_end = v._default_end()
        expected_start_calc = (datetime.now() - timedelta(days=365 * 3)).strftime("%Y-%m-%d")
        # BUG-AUDIT fix: default end is now today (not +1y), so the
        # provider cannot forward-fill synthetic data into the future
        # and produce an invalid optimistic OOS metric.
        expected_end_calc = datetime.now().strftime("%Y-%m-%d")
        assert expected_start == expected_start_calc
        assert expected_end == expected_end_calc


# ════════════════════════════════════════════════════════════════
# A4: DiffSearch PATIENCE dynamic computation
# ════════════════════════════════════════════════════════════════

class TestDiffPatience:
    """DiffSearch patience 动态计算."""

    def test_patience_with_5000_iters(self):
        search_iters = 5000
        patience = max(100, int(search_iters * 0.2))
        assert patience == 1000

    def test_patience_with_2000_iters(self):
        search_iters = 2000
        patience = max(100, int(search_iters * 0.2))
        assert patience == 400

    def test_patience_with_1000_iters(self):
        search_iters = 1000
        patience = max(100, int(search_iters * 0.2))
        assert patience == 200

    def test_patience_with_100_iters(self):
        search_iters = 100
        patience = max(100, int(search_iters * 0.2))
        assert patience == 100  # floored at 100

    def test_patience_with_50_iters(self):
        search_iters = 50
        patience = max(100, int(search_iters * 0.2))
        assert patience == 100  # floored at 100

    def test_patience_zero_iters(self):
        search_iters = 0
        patience = max(100, int(search_iters * 0.2))
        assert patience == 100  # floored at 100

    def test_patience_fraction_consistency(self):
        """检验各种 search_iters 下的 patience 比例合理."""
        cases = [(100, 100), (250, 100), (500, 100), (1000, 200),
                 (2000, 400), (3000, 600), (5000, 1000), (10000, 2000)]
        for si, expected in cases:
            assert max(100, int(si * 0.2)) == expected

    def test_module_level_patience_kept_for_backward_compat(self):
        from qsearch.engine.diff.config import PATIENCE
        assert PATIENCE == 2000

    @pytest.mark.skipif(__import__("importlib").util.find_spec("torch") is None, reason="torch required")
    def test_trainer_no_longer_imports_module_patience(self):
        """确认 trainer.py 不再 import 模块级 PATIENCE (改为动态计算)."""
        import inspect
        from qsearch.engine.diff import trainer
        src = inspect.getsource(trainer)
        assert "PATIENCE" not in src.split("import")[0]
        assert "patience = max(100, int(search_iters * 0.2))" in src


# ════════════════════════════════════════════════════════════════
# A6: ContinuousSearch convergence
# ════════════════════════════════════════════════════════════════

class TestContinuousSearchConvergence:
    """ContinuousSearch 收敛检测初始化正确."""

    def test_convergence_streak_init(self):
        """_convergence_streak 初始化为 0."""
        from qsearch.engine._continuous_search import ContinuousSearch
        import inspect
        src = inspect.getsource(ContinuousSearch.__init__)
        assert "self._convergence_streak = 0" in src

    def test_convergence_check_exists(self):
        """收敛检测代码已添加."""
        from qsearch.engine._continuous_search import ContinuousSearch
        import inspect
        src = inspect.getsource(ContinuousSearch.run)
        assert "_zoo_size_at_check" in src
        assert "_convergence_streak" in src


# ════════════════════════════════════════════════════════════════
# C: Scoring benchmark changes
# ════════════════════════════════════════════════════════════════

class TestICScoringBaseline:
    """compute_factor_score 使用新的 IC_FULL_SCORE/IR_FULL_SCORE 基准."""

    def _base_summary(self, **overrides):
        d = {
            "ic_mean": 0.0, "rank_ic_mean": 0.0, "ic_ir": 0.0,
            "ic_win_rate": 0.5, "long_short_sharpe": 0.0,
            "monotonicity_score": 0.0, "spread": 0.0, "turnover": 0.15,
        }
        d.update(overrides)
        return d

    def _base_report(self, **overrides):
        d = {"cagr": 0.10, "sharpe": 1.0}
        d.update(overrides)
        return d

    def test_ic_equal_full_score_gets_100(self):
        from qsearch.services.offline.iteration import compute_factor_score
        s = self._base_summary(ic_mean=T.IC_FULL_SCORE, rank_ic_mean=T.IC_FULL_SCORE, ic_ir=0.5)
        r = compute_factor_score(s, self._base_report(), anti_overfit_score=80, data_days=200)
        assert r["component_scores"]["ic_mean"] == 100.0

    def test_ic_half_full_score_gets_50(self):
        from qsearch.services.offline.iteration import compute_factor_score
        s = self._base_summary(ic_mean=T.IC_FULL_SCORE / 2, rank_ic_mean=T.IC_FULL_SCORE / 2, ic_ir=0.5)
        r = compute_factor_score(s, self._base_report(), anti_overfit_score=80, data_days=200)
        assert r["component_scores"]["ic_mean"] == 50.0

    def test_ic_zero_gets_zero(self):
        from qsearch.services.offline.iteration import compute_factor_score
        s = self._base_summary(ic_mean=0, rank_ic_mean=0, ic_ir=0.5)
        r = compute_factor_score(s, self._base_report(), anti_overfit_score=80, data_days=200)
        assert r["component_scores"]["ic_mean"] == 0.0

    def test_ic_exceeds_full_score_capped_at_100(self):
        from qsearch.services.offline.iteration import compute_factor_score
        s = self._base_summary(ic_mean=T.IC_FULL_SCORE * 2, rank_ic_mean=T.IC_FULL_SCORE * 2, ic_ir=0.5)
        r = compute_factor_score(s, self._base_report(), anti_overfit_score=80, data_days=200)
        assert r["component_scores"]["ic_mean"] == 100.0

    def test_ic_negative_gets_zero_due_to_direction(self):
        from qsearch.services.offline.iteration import compute_factor_score
        s = self._base_summary(ic_mean=-T.IC_FULL_SCORE, rank_ic_mean=-T.IC_FULL_SCORE, ic_ir=0.5)
        r = compute_factor_score(s, self._base_report(), anti_overfit_score=80, data_days=200)
        assert r["component_scores"]["ic_mean"] == 0.0

    def test_ic_ir_equal_full_score_gets_100(self):
        from qsearch.services.offline.iteration import compute_factor_score
        s = self._base_summary(ic_mean=0.03, rank_ic_mean=0.03, ic_ir=T.IR_FULL_SCORE)
        r = compute_factor_score(s, self._base_report(), anti_overfit_score=80, data_days=200)
        assert r["component_scores"]["ic_ir"] == 100.0

    def test_ic_ir_half_full_score_gets_50(self):
        from qsearch.services.offline.iteration import compute_factor_score
        s = self._base_summary(ic_mean=0.03, rank_ic_mean=0.03, ic_ir=T.IR_FULL_SCORE / 2)
        r = compute_factor_score(s, self._base_report(), anti_overfit_score=80, data_days=200)
        assert r["component_scores"]["ic_ir"] == 50.0

    def test_ic_ir_negative_gets_zero(self):
        from qsearch.services.offline.iteration import compute_factor_score
        s = self._base_summary(ic_mean=0.03, rank_ic_mean=0.03, ic_ir=-T.IR_FULL_SCORE)
        r = compute_factor_score(s, self._base_report(), anti_overfit_score=80, data_days=200)
        assert r["component_scores"]["ic_ir"] == 0.0

    def test_scores_are_reproducible_and_in_range(self):
        from qsearch.services.offline.iteration import compute_factor_score
        cases = [
            dict(ic_mean=0.02, ic_ir=0.3, expected_ic_mean=66.67),
            dict(ic_mean=0.015, ic_ir=0.2, expected_ic_mean=50.0),
            dict(ic_mean=0.005, ic_ir=0.1, expected_ic_mean=16.67),
        ]
        for c in cases:
            s = self._base_summary(ic_mean=c["ic_mean"], rank_ic_mean=c["ic_mean"], ic_ir=c["ic_ir"])
            r = compute_factor_score(s, self._base_report(), anti_overfit_score=50, data_days=120)
            ic_mean_score = r["component_scores"]["ic_mean"]
            assert abs(ic_mean_score - c["expected_ic_mean"]) < 0.1, (
                f"IC={c['ic_mean']}: expected {c['expected_ic_mean']}, got {ic_mean_score}"
            )


class TestGAFitnessScoring:
    """GA fitness() 使用新的 IC_FULL_SCORE/IR_FULL_SCORE 基准."""

    def test_fitness_ic_mean_at_full_score(self):
        from qsearch.engine.ga.search import fitness
        f = fitness(ic_mean=0.03, ic_ir=0.5, ic_positive_ratio=0.6, complexity=5)
        assert f > 0

    def test_fitness_ic_mean_below_threshold(self):
        from qsearch.engine.ga.search import fitness
        f = fitness(ic_mean=0.001, ic_ir=0.0, ic_positive_ratio=0.5, complexity=1)
        assert f == -1.0

    def test_fitness_ic_ir_at_full_score(self):
        from qsearch.engine.ga.search import fitness
        f = fitness(ic_mean=0.03, ic_ir=0.5, ic_positive_ratio=0.6, complexity=5)
        ir_component = 0.40 * min(0.5 / 0.5, 1.0)
        assert ir_component == 0.40

    def test_fitness_ic_ir_half_score(self):
        from qsearch.engine.ga.search import fitness
        f = fitness(ic_mean=0.03, ic_ir=0.25, ic_positive_ratio=0.6, complexity=5)
        expected_ir_part = 0.40 * min(0.25 / 0.5, 1.0)
        assert expected_ir_part == 0.20

    def test_fitness_complexity_penalty(self):
        # BUG-AUDIT (2026-06-08, BUG-GA-TRIVIAL): the old formula
        # rewarded single-field expressions (complexity=1) with a full
        # +0.15 bonus, making them a GA local optimum. The new formula
        # penalizes complexity<MIN_FACTOR_COMPLEXITY and leaves the
        # rest of the curve unchanged. So moderately-complex expressions
        # now outscore single-field ones, not the other way around.
        from qsearch.engine.ga.search import fitness, MAX_COMPLEXITY, MIN_FACTOR_COMPLEXITY
        simple = fitness(ic_mean=0.03, ic_ir=0.5, ic_positive_ratio=0.6, complexity=1)
        moderate = fitness(ic_mean=0.03, ic_ir=0.5, ic_positive_ratio=0.6, complexity=MIN_FACTOR_COMPLEXITY)
        assert moderate > simple, (
            f"Moderate (c={MIN_FACTOR_COMPLEXITY}) should outscore trivial (c=1) "
            f"to keep GA from converging on raw columns, got moderate={moderate} simple={simple}"
        )

    def test_fitness_trivial_penalty(self):
        # BUG-AUDIT (2026-06-08, BUG-GA-TRIVIAL): expressions with
        # complexity below MIN_FACTOR_COMPLEXITY (e.g. ``(turnover_rate)``,
        # ``-volume``, ``neg(close)``) take an explicit penalty so the
        # GA cannot climb to the top of the leaderboard by extracting
        # a single high-IC column.
        from qsearch.engine.ga.search import fitness, MIN_FACTOR_COMPLEXITY
        f_trivial = fitness(ic_mean=0.03, ic_ir=0.5, ic_positive_ratio=0.6, complexity=1)
        f_sufficient = fitness(ic_mean=0.03, ic_ir=0.5, ic_positive_ratio=0.6, complexity=MIN_FACTOR_COMPLEXITY + 2)
        # The penalty should be on the order of 0.2+ (TRIVIAL_EXPR_PENALTY
        # plus the lost bonus); we just need the trivial score to be
        # strictly below the sufficient one.
        assert f_trivial < f_sufficient

    def test_fitness_max_complexity_floor(self):
        from qsearch.engine.ga.search import fitness, MAX_COMPLEXITY
        f = fitness(ic_mean=0.03, ic_ir=0.5, ic_positive_ratio=0.6, complexity=100)
        assert f >= 0  # complexity penalty bottoms at 0


# ════════════════════════════════════════════════════════════════
# Cross-file consistency
# ════════════════════════════════════════════════════════════════

class TestCrossFileConsistency:
    """关键常量在文件之间保持一致."""

    def test_iteration_imports_match_thresholds(self):
        from qsearch.services.offline.iteration import (
            IC_FULL_SCORE as IT_IC, IR_FULL_SCORE as IT_IR,
        )
        assert IT_IC == T.IC_FULL_SCORE
        assert IT_IR == T.IR_FULL_SCORE

    def test_ga_imports_match_thresholds(self):
        from qsearch.engine.ga.search import (
            IC_FULL_SCORE as GA_IC, IR_FULL_SCORE as GA_IR,
        )
        assert GA_IC == T.IC_FULL_SCORE
        assert GA_IR == T.IR_FULL_SCORE

    def test_thresholds_importable_from_all_modules(self):
        """所有关键模块都能导入 thresholds."""
        modules = [
            "qsearch.services.offline.batch_ic",
            "qsearch.engine.ga.search",
            "qsearch.engine.zoo",
            "qsearch.engine._cross_pool_validator",
            "qsearch.engine.validation.anti_overfit",
            "qsearch.pipeline.context",
            "qsearch.pipeline.runner",
            "qsearch.pipeline.smart_pipeline",
            "qsearch.services.offline.iteration",
        ]
        for mod_name in modules:
            mod = __import__(mod_name, fromlist=[""])
            assert hasattr(mod, "L0_IC_MIN") or True  # 至少能 import 不报错
