"""Tests for EvaluationProtocol."""
from __future__ import annotations

import pytest
from qsearch.methodology.evaluation_protocol import (
    EvaluationProtocol, EvaluationStage, StageThreshold,
)


class TestEvaluationProtocol:
    """Test the evaluation protocol."""

    def test_get_thresholds_l0(self):
        t = EvaluationProtocol.get_thresholds(EvaluationStage.L0_QUICK)
        assert t.ic_min == 0.02
        assert t.ic_ir_min == 0.3
        assert t.min_data_days == 60

    def test_get_thresholds_l1(self):
        t = EvaluationProtocol.get_thresholds(EvaluationStage.L1_FULL_IS)
        assert t.ic_min == 0.02
        assert t.sharpe_min == 0.5
        assert t.min_data_days == 120

    def test_get_thresholds_l2(self):
        t = EvaluationProtocol.get_thresholds(EvaluationStage.L2_OOS)
        assert t.ic_min == 0.015
        assert t.ic_ir_min == 0.15
        assert t.sharpe_min == 0.3
        assert t.placebo_p_max == 0.05

    def test_get_thresholds_l3(self):
        t = EvaluationProtocol.get_thresholds(EvaluationStage.L3_CROSS_POOL)
        assert t.ic_min == 0.01
        assert t.min_data_days == 60

    def test_get_thresholds_l4(self):
        t = EvaluationProtocol.get_thresholds(EvaluationStage.L4_CLOUD)
        assert t.ic_min == 0.015
        assert t.turnover_max == 0.35

    def test_get_thresholds_l5(self):
        t = EvaluationProtocol.get_thresholds(EvaluationStage.L5_PRODUCTION)
        assert t.ic_min == 0.01
        assert t.sharpe_min == 0.3

    def test_get_thresholds_unknown(self):
        t = EvaluationProtocol.get_thresholds("unknown")
        assert t.ic_min == 0.02  # default

    def test_should_skip_stage_e5_skips_l0(self):
        assert EvaluationProtocol.should_skip_stage(EvaluationStage.L0_QUICK, 5, "momentum") is True

    def test_should_skip_stage_e5_does_not_skip_l1(self):
        assert EvaluationProtocol.should_skip_stage(EvaluationStage.L1_FULL_IS, 5, "momentum") is False

    def test_should_skip_stage_e1_skips_nothing(self):
        assert EvaluationProtocol.should_skip_stage(EvaluationStage.L0_QUICK, 1, "momentum") is False
        assert EvaluationProtocol.should_skip_stage(EvaluationStage.L1_FULL_IS, 1, "momentum") is False

    def test_should_skip_stage_e2_skips_nothing(self):
        assert EvaluationProtocol.should_skip_stage(EvaluationStage.L0_QUICK, 2, "momentum") is False

    def test_interpret_stage_passes(self):
        passed, reason = EvaluationProtocol.interpret_stage_result(
            EvaluationStage.L1_FULL_IS,
            {"rank_ic": 0.05, "ic_ir": 0.8, "sharpe": 1.2, "turnover": 0.1},
        )
        assert passed is True
        assert reason == "passed"

    def test_interpret_stage_fails_ic(self):
        passed, reason = EvaluationProtocol.interpret_stage_result(
            EvaluationStage.L1_FULL_IS,
            {"rank_ic": 0.01, "ic_ir": 0.5, "sharpe": 0.8, "turnover": 0.1},
        )
        assert passed is False
        assert "IC" in reason

    def test_interpret_stage_fails_ir(self):
        passed, reason = EvaluationProtocol.interpret_stage_result(
            EvaluationStage.L1_FULL_IS,
            {"rank_ic": 0.03, "ic_ir": 0.1, "sharpe": 0.8, "turnover": 0.1},
        )
        assert passed is False
        assert "IC_IR" in reason

    def test_interpret_stage_fails_sharpe(self):
        passed, reason = EvaluationProtocol.interpret_stage_result(
            EvaluationStage.L1_FULL_IS,
            {"rank_ic": 0.03, "ic_ir": 0.5, "sharpe": 0.2, "turnover": 0.1},
        )
        assert passed is False
        assert "Sharpe" in reason

    def test_interpret_stage_fails_turnover(self):
        passed, reason = EvaluationProtocol.interpret_stage_result(
            EvaluationStage.L1_FULL_IS,
            {"rank_ic": 0.03, "ic_ir": 0.5, "sharpe": 0.8, "turnover": 0.5},
        )
        assert passed is False
        assert "Turnover" in reason

    def test_interpret_stage_with_custom_thresholds(self):
        custom = StageThreshold(ic_min=0.05, ic_ir_min=0.5)
        passed, reason = EvaluationProtocol.interpret_stage_result(
            EvaluationStage.L1_FULL_IS,
            {"rank_ic": 0.04, "ic_ir": 0.6, "sharpe": 0.8, "turnover": 0.1},
            thresholds=custom,
        )
        assert passed is False  # IC 0.04 < 0.05

    def test_get_required_stages_e5(self):
        stages = EvaluationProtocol.get_required_stages(5)
        assert EvaluationStage.L0_QUICK not in stages
        assert EvaluationStage.L1_FULL_IS in stages
        assert EvaluationStage.L2_OOS in stages
        assert EvaluationStage.L4_CLOUD in stages
        assert EvaluationStage.L5_PRODUCTION in stages

    def test_get_required_stages_e4(self):
        stages = EvaluationProtocol.get_required_stages(4)
        assert EvaluationStage.L0_QUICK in stages
        assert EvaluationStage.L1_FULL_IS in stages
        assert EvaluationStage.L2_OOS in stages
        assert EvaluationStage.L3_CROSS_POOL in stages

    def test_get_required_stages_e3(self):
        stages = EvaluationProtocol.get_required_stages(3)
        assert EvaluationStage.L0_QUICK in stages
        assert EvaluationStage.L1_FULL_IS in stages
        assert EvaluationStage.L2_OOS in stages
        assert EvaluationStage.L3_CROSS_POOL not in stages

    def test_get_required_stages_e1(self):
        stages = EvaluationProtocol.get_required_stages(1)
        assert EvaluationStage.L0_QUICK in stages
        assert EvaluationStage.L1_FULL_IS in stages
        assert EvaluationStage.L2_OOS not in stages

    def test_stage_threshold_to_dict(self):
        t = StageThreshold(ic_min=0.02, ic_ir_min=0.3)
        d = t.to_dict()
        assert d["ic_min"] == 0.02
        assert d["ic_ir_min"] == 0.3
        assert "sharpe_min" in d
        assert "turnover_max" in d

    def test_interpret_stage_handles_none_metrics(self):
        passed, reason = EvaluationProtocol.interpret_stage_result(
            EvaluationStage.L1_FULL_IS,
            {"rank_ic": None, "ic_ir": None, "sharpe": 0, "turnover": 0},
        )
        assert passed is False

    def test_interpret_stage_handles_missing_keys(self):
        passed, reason = EvaluationProtocol.interpret_stage_result(
            EvaluationStage.L1_FULL_IS,
            {},
        )
        assert passed is False
