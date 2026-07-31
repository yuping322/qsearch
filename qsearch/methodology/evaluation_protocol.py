"""Evaluation protocol — formal multi-stage evaluation pipeline.

Formalizes the evaluation stages (L0 → L1 → L2 → Cloud OOS → Production)
that every factor must pass through, with stage-specific thresholds,
gates, and decision rules.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class EvaluationStage(Enum):
    """Stages of the evaluation pipeline, in order."""
    L0_QUICK = "l0_quick"           # Lightweight IC pre-filter
    L1_FULL_IS = "l1_full_is"       # Full in-sample evaluation
    L2_OOS = "l2_oos"               # Out-of-sample validation
    L3_CROSS_POOL = "l3_cross_pool" # Cross-pool robustness
    L4_CLOUD = "l4_cloud"           # Cloud platform validation
    L5_PRODUCTION = "l5_production" # Live production monitoring


@dataclass
class StageThreshold:
    """Thresholds for a single evaluation stage."""
    ic_min: float = 0.02
    ic_ir_min: float = 0.3
    sharpe_min: float = 0.5
    turnover_max: float = 0.35
    min_data_days: int = 120
    half_life_min: int = 10
    half_life_max: int = 365
    placebo_p_max: float = 0.05

    def to_dict(self) -> dict[str, Any]:
        return {
            "ic_min": self.ic_min,
            "ic_ir_min": self.ic_ir_min,
            "sharpe_min": self.sharpe_min,
            "turnover_max": self.turnover_max,
            "min_data_days": self.min_data_days,
            "half_life_min": self.half_life_min,
            "half_life_max": self.half_life_max,
            "placebo_p_max": self.placebo_p_max,
        }


class EvaluationProtocol:
    """Formal multi-stage evaluation protocol.

    Every factor passes through stages in order. If it fails a stage,
    it can either be rejected or demoted to observation status.
    """

    # Default thresholds for each stage
    STAGE_THRESHOLDS: dict[EvaluationStage, StageThreshold] = {
        EvaluationStage.L0_QUICK: StageThreshold(
            ic_min=0.02,
            ic_ir_min=0.3,
            min_data_days=60,
        ),
        EvaluationStage.L1_FULL_IS: StageThreshold(
            ic_min=0.02,
            ic_ir_min=0.3,
            sharpe_min=0.5,
            min_data_days=120,
        ),
        EvaluationStage.L2_OOS: StageThreshold(
            ic_min=0.015,
            ic_ir_min=0.15,
            sharpe_min=0.3,
            min_data_days=120,
            half_life_min=10,
            half_life_max=365,
            placebo_p_max=0.05,
        ),
        EvaluationStage.L3_CROSS_POOL: StageThreshold(
            ic_min=0.01,
            ic_ir_min=0.1,
            min_data_days=60,
        ),
        EvaluationStage.L4_CLOUD: StageThreshold(
            ic_min=0.015,
            ic_ir_min=0.15,
            turnover_max=0.35,
            min_data_days=120,
        ),
        EvaluationStage.L5_PRODUCTION: StageThreshold(
            ic_min=0.01,
            ic_ir_min=0.1,
            sharpe_min=0.3,
            turnover_max=0.35,
        ),
    }

    @staticmethod
    def get_thresholds(stage: EvaluationStage) -> StageThreshold:
        """Get the thresholds for a given stage."""
        return EvaluationProtocol.STAGE_THRESHOLDS.get(stage, StageThreshold())

    @staticmethod
    def should_skip_stage(
        stage: EvaluationStage,
        evidence_level: int,
        category_name: str,
    ) -> bool:
        """Determine whether a stage can be skipped for a given direction.

        High-evidence directions can skip early stages.
        Low-evidence directions must pass all stages.
        """
        if evidence_level >= 5:
            # Proven directions skip L0, go straight to L1
            return stage == EvaluationStage.L0_QUICK
        if evidence_level <= 2:
            # Speculative directions must pass all stages
            return False
        return False

    @staticmethod
    def interpret_stage_result(
        stage: EvaluationStage,
        metrics: dict[str, Any],
        thresholds: StageThreshold | None = None,
    ) -> tuple[bool, str]:
        """Evaluate metrics against stage thresholds.

        Returns:
            (passed: bool, reason: str)
        """
        if thresholds is None:
            thresholds = EvaluationProtocol.get_thresholds(stage)

        rank_ic = abs(metrics.get("rank_ic", 0) or 0)
        ic_ir = abs(metrics.get("ic_ir", 0) or 0)
        sharpe = metrics.get("sharpe", 0) or 0
        turnover = metrics.get("turnover", 0) or 0

        if rank_ic < thresholds.ic_min:
            return False, f"IC {rank_ic:.4f} < {thresholds.ic_min}"
        if ic_ir < thresholds.ic_ir_min:
            return False, f"IC_IR {ic_ir:.4f} < {thresholds.ic_ir_min}"
        if sharpe < thresholds.sharpe_min:
            return False, f"Sharpe {sharpe:.4f} < {thresholds.sharpe_min}"
        if turnover > thresholds.turnover_max:
            return False, f"Turnover {turnover:.4f} > {thresholds.turnover_max}"

        return True, "passed"

    @staticmethod
    def get_required_stages(evidence_level: int) -> list[EvaluationStage]:
        """Return the list of stages required for a given evidence level."""
        if evidence_level >= 5:
            return [
                EvaluationStage.L1_FULL_IS,
                EvaluationStage.L2_OOS,
                EvaluationStage.L4_CLOUD,
                EvaluationStage.L5_PRODUCTION,
            ]
        elif evidence_level >= 4:
            return [
                EvaluationStage.L0_QUICK,
                EvaluationStage.L1_FULL_IS,
                EvaluationStage.L2_OOS,
                EvaluationStage.L3_CROSS_POOL,
            ]
        elif evidence_level >= 3:
            return [
                EvaluationStage.L0_QUICK,
                EvaluationStage.L1_FULL_IS,
                EvaluationStage.L2_OOS,
            ]
        else:
            return [
                EvaluationStage.L0_QUICK,
                EvaluationStage.L1_FULL_IS,
            ]
