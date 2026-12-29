"""Configuration for automated QSearch v2 DeepSeek + GA routine mining."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from qsearch.core.mining_mode import VALID_MINING_MODES, MiningMode
from qsearch.core.regime import normalize_target_regimes


@dataclass(frozen=True)
class MiningRoutineConfig:
    """Declarative configuration for unattended scheduled or manual mining runs."""

    modes: tuple[MiningMode, ...] = ("unconditional", "conditional_regime")
    target_regimes: tuple[tuple[str, ...], ...] = (("RISK_ON",), ("RISK_OFF", "STRESS"))
    universe: str = "all_a"
    start_date: str = ""
    end_date: str = ""
    qdata_root: str | None = None
    alt_overlay_config: str | None = None
    llm_provider: str = "deepseek"  # "deepseek" | "mock" | "none"
    llm_model: str = "deepseek-chat"
    llm_budget_calls: int = 12
    llm_candidates_per_mode: int = 8
    ga_population: int = 24
    ga_generations: int = 5
    horizon: int = 5
    holdout_sessions: int = 0
    output_dir: str = "artifacts/routine"
    memory_path: str | None = None
    cumulative_manifest_path: str | None = None
    max_iterations: int = 1
    dead_end_zero_yield_limit: int = 2
    max_attempts_per_direction: int = 5
    auto_propose_directions: bool = True
    persist_memory: bool = True
    zoo_db_path: str | None = None
    seed: int = 42
    dry_run: bool = False
    extra_meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if type(self.holdout_sessions) is not int or self.holdout_sessions < 0:
            raise ValueError("holdout_sessions requires a non-negative integer")
        if self.holdout_sessions and (self.max_iterations != 1 or self.alt_overlay_config or
            len(self.modes) != 1 or (self.modes[0] == "conditional_regime" and len(self.target_regimes) > 1)):
            raise ValueError("holdout requires one profile, one iteration and no pre-screened overlay")
        if not self.modes:
            raise ValueError("MiningRoutineConfig.modes must be non-empty.")
        for m in self.modes:
            if m not in VALID_MINING_MODES:
                raise ValueError(f"Unsupported mining mode {m!r}; valid: {VALID_MINING_MODES}")
        cleaned_buckets: list[tuple[str, ...]] = []
        for bucket in self.target_regimes:
            if bucket:
                cleaned_buckets.append(normalize_target_regimes(bucket))
        object.__setattr__(self, "target_regimes", tuple(cleaned_buckets))
        if self.llm_provider not in ("deepseek", "mock", "none"):
            raise ValueError(f"llm_provider must be 'deepseek', 'mock', or 'none'; got {self.llm_provider!r}")
        if self.llm_budget_calls < 0:
            raise ValueError(f"llm_budget_calls must be >= 0, got {self.llm_budget_calls}")
        if self.ga_population < 4:
            raise ValueError(f"ga_population must be >= 4, got {self.ga_population}")
        if self.ga_generations < 1:
            raise ValueError(f"ga_generations must be >= 1, got {self.ga_generations}")
        if self.max_iterations < 1:
            raise ValueError(f"max_iterations must be >= 1, got {self.max_iterations}")
        if self.dead_end_zero_yield_limit < 1:
            raise ValueError(f"dead_end_zero_yield_limit must be >= 1, got {self.dead_end_zero_yield_limit}")
        if self.max_attempts_per_direction < 1:
            raise ValueError(f"max_attempts_per_direction must be >= 1, got {self.max_attempts_per_direction}")

    @classmethod
    def from_file(cls, path: str | Path) -> MiningRoutineConfig:
        p = Path(path)
        raw_text = p.read_text(encoding="utf-8")
        if p.suffix.lower() in (".yaml", ".yml"):
            import yaml

            data = yaml.safe_load(raw_text) or {}
        else:
            data = json.loads(raw_text)
        if not isinstance(data, dict):
            raise ValueError(f"Routine config must be a mapping, got {type(data).__name__}")
        kwargs = dict(data)
        if "modes" in kwargs:
            kwargs["modes"] = tuple(kwargs["modes"])
        if "target_regimes" in kwargs:
            kwargs["target_regimes"] = tuple(tuple(b) for b in kwargs["target_regimes"])
        return cls(**kwargs)


__all__ = ["MiningRoutineConfig"]
