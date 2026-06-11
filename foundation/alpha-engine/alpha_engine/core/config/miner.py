"""Miner config — moved from quantgpt.services.miner."""
from dataclasses import dataclass


@dataclass
class MinerConfig:
    kb_path: str = "data/miner_kb.db"
    max_rounds: int = -1
    sleep_seconds: float = 2.0
    min_score_threshold: float = 35.0
    universe: str = "csi500"
    start_date: str = "2024-01-01"
    end_date: str = "2025-12-31"
    n_history_rounds: int = 20
    insight_interval: int = 5
    dedup_retry: int = 3
    dedup_similarity_threshold: float = 0.80
    deepseek_model: str = ""
    report_dir: str = "reports"
    batch_size: int = 3
    pool_size: int = 2
