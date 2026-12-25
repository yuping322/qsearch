"""Single source of truth for QSearch v2 mining modes and profiles.

Separates unconditional all-weather factor discovery (``MAIN_POOL``) from
regime-specialist conditional discovery (``CONDITIONAL_REGIME``), sparse event
gates (``GATE_ONLY`` / ``ENTRY_OVERLAY``), and right-tail high-attack discovery.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

from qsearch.core.regime import normalize_target_regimes

MiningMode = Literal["unconditional", "conditional_regime", "event_gate", "high_attack"]
TargetRoute = Literal["MAIN_POOL", "CONDITIONAL_REGIME", "GATE_ONLY", "ENTRY_OVERLAY"]

VALID_MINING_MODES: tuple[MiningMode, ...] = (
    "unconditional",
    "conditional_regime",
    "event_gate",
    "high_attack",
)


@dataclass(frozen=True)
class MiningProfile:
    """Immutable configuration controlling search fitness, LLM prompt, and admission route."""

    mode: MiningMode
    target_route: TargetRoute
    target_regimes: tuple[str, ...] = ()
    horizons: tuple[int, ...] = (5, 10, 20)
    primary_horizon: int = 20
    min_coverage: float = 0.70
    min_icir: float = 0.45
    conditional_target_icir_min: float = 0.65
    conditional_interaction_tstat_min: float = 2.50
    conditional_off_regime_floor_ic: float = -0.040
    conditional_min_active_days: int = 250
    conditional_min_episodes: int = 4
    description: str = ""

    def __post_init__(self) -> None:
        if self.mode not in VALID_MINING_MODES:
            raise ValueError(f"mode must be one of {VALID_MINING_MODES}, got {self.mode!r}")
        if self.mode == "conditional_regime":
            cleaned = normalize_target_regimes(self.target_regimes)
            object.__setattr__(self, "target_regimes", cleaned)
        elif self.target_regimes:
            object.__setattr__(self, "target_regimes", normalize_target_regimes(self.target_regimes))
        if not self.horizons or any(h < 1 for h in self.horizons):
            raise ValueError(f"horizons must be positive ints, got {self.horizons!r}")
        if self.primary_horizon < 1:
            raise ValueError(f"primary_horizon must be >= 1, got {self.primary_horizon!r}")

    @property
    def is_conditional(self) -> bool:
        return self.mode == "conditional_regime"

    def profile_id(self) -> str:
        if self.target_regimes:
            return f"{self.mode}:{'+'.join(self.target_regimes)}"
        return self.mode


def unconditional_profile(**overrides: Any) -> MiningProfile:
    base = MiningProfile(
        mode="unconditional",
        target_route="MAIN_POOL",
        horizons=(5, 10, 20),
        primary_horizon=20,
        min_coverage=0.70,
        min_icir=0.45,
        description="All-weather cross-sectional alpha targeting factor-evaluation MAIN_POOL.",
    )
    return replace(base, **overrides) if overrides else base


def conditional_regime_profile(
    target_regimes: Sequence[str],
    **overrides: Any,
) -> MiningProfile:
    cleaned = normalize_target_regimes(target_regimes)
    base = MiningProfile(
        mode="conditional_regime",
        target_route="CONDITIONAL_REGIME",
        target_regimes=cleaned,
        horizons=(5, 10, 20),
        primary_horizon=5,
        min_coverage=0.50,
        min_icir=0.0,
        description=(
            f"Regime-specialist alpha active in {list(cleaned)} targeting "
            "alpha-governor C1-C6 CONDITIONAL_REGIME admission."
        ),
    )
    return replace(base, **overrides) if overrides else base


def event_gate_profile(**overrides: Any) -> MiningProfile:
    base = MiningProfile(
        mode="event_gate",
        target_route="GATE_ONLY",
        horizons=(5, 10, 20),
        primary_horizon=20,
        min_coverage=0.05,
        min_icir=0.25,
        description="Sparse event / downside-avoidance filter targeting GATE_ONLY route.",
    )
    return replace(base, **overrides) if overrides else base


def high_attack_profile(**overrides: Any) -> MiningProfile:
    base = MiningProfile(
        mode="high_attack",
        target_route="MAIN_POOL",
        horizons=(5, 10, 20),
        primary_horizon=10,
        min_coverage=0.01,
        min_icir=0.20,
        description="Right-tail high-attack barbell factor discovery profile.",
    )
    return replace(base, **overrides) if overrides else base


def resolve_mining_profile(
    mode: MiningMode,
    target_regimes: Sequence[str] = (),
    **overrides: Any,
) -> MiningProfile:
    if mode == "unconditional":
        return unconditional_profile(**overrides)
    if mode == "conditional_regime":
        return conditional_regime_profile(target_regimes, **overrides)
    if mode == "event_gate":
        return event_gate_profile(**overrides)
    if mode == "high_attack":
        return high_attack_profile(**overrides)
    raise ValueError(f"Unsupported mining mode: {mode!r}. Valid: {VALID_MINING_MODES}")


__all__ = [
    "MiningMode",
    "MiningProfile",
    "TargetRoute",
    "VALID_MINING_MODES",
    "conditional_regime_profile",
    "event_gate_profile",
    "high_attack_profile",
    "resolve_mining_profile",
    "unconditional_profile",
]
