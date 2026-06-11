"""Experiment config — moved from quantgpt.experiments.config."""
from dataclasses import dataclass, field


@dataclass
class ExperimentConfig:
    name: str = ""
    universe: str = "small_scale"
    start_date: str = "2024-01-01"
    end_date: str = "2025-12-31"
    horizon: int = 5
    n_repeats: int = 3
    seeds: list[int] = field(default_factory=lambda: [42, 123, 456])
    budget: int = 200
    llm_type: str = "mock"
    fast: bool = False
    db_path: str = ":memory:"
    seed_expressions: list[str] = field(default_factory=list)

    @property
    def llm_label(self) -> str:
        return {"mock": "MockLLM", "deepseek": "DeepSeek", "openai": "GPT-4o"}.get(self.llm_type, self.llm_type)

    @property
    def n_expressions(self) -> int:
        return 20 if self.fast else 100

    @property
    def n_search_iters(self) -> int:
        return 5 if self.fast else self.budget

    @property
    def n_seeds(self) -> int:
        return 2 if self.fast else 6

    @property
    def n_repeats_actual(self) -> int:
        return 1 if self.fast else self.n_repeats
