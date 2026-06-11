"""Core config package — unified *Config dataclass registry."""
from alpha_engine.core.config.search import MCTSConfig, SearchSpaceConfig
from alpha_engine.core.config.pipeline import (
    PipelineMCTSConfig,
    GAConfig,
    SmartConfig,
    LLMConfig,
    LLMAgentConfig,
    GateConfig,
    DataConfig,
    PipelineConfig,
)
from alpha_engine.core.config.diff import DiffSearchConfig
from alpha_engine.core.config.miner import MinerConfig
from alpha_engine.core.config.governor import GovernorConfig
from alpha_engine.core.config.wq import ExperimentConfig

__all__ = [
    "MCTSConfig",
    "PipelineMCTSConfig",
    "GAConfig",
    "SmartConfig",
    "LLMConfig",
    "LLMAgentConfig",
    "GateConfig",
    "DataConfig",
    "PipelineConfig",
    "DiffSearchConfig",
    "MinerConfig",
    "GovernorConfig",
    "SearchSpaceConfig",
    "ExperimentConfig",
]
