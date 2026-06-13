"""Governor config — canonical home for GovernorConfig.

Used by `qsearch.governor` (CLI entry: `factor-governor`).
"""
from dataclasses import dataclass, field


@dataclass
class GovernorConfig:
    pools: list = field(default_factory=lambda: ["hs300", "csi500", "csi1000", "csi2000", "sz50"])
    rolling_window: int = 60
    long_window: int = 120
    k_regimes: int = 12
    holding_period: int = 5

    min_ic_ir: float = 0.5
    min_win_rate: float = 0.6
    min_ic: float = 0.02
    min_conviction: float = 0.2

    max_pairwise_corr: float = 0.3
    top_k_factors: int = 20
    n_stocks_signal: int = 20

    ic_velocity_weight: float = 0.3
    regime_alignment_weight: float = 0.3
    ic_sharpe_weight: float = 0.2
    break_penalty_weight: float = 0.2

    decay_threshold: float = -0.001
    cusum_alpha: float = 0.01
    velocity_threshold: float = 0.0

    min_daily_amount: float = 20_000_000
    max_position_pct_adv: float = 0.05

    min_observation_days: int = 30
    min_regime_samples: int = 20

    db_path: str = "governor.db"
    zoo_path: str = "alpha_zoo.db"
    data_dir: str = "data"

    # PoisonGuard: IC volatility threshold for HIGH_IC_VOL check
    # sz50 (megacap, 50 stocks) has naturally higher IC vol → relaxed threshold
    max_ic_vol: float = 0.1
    pool_ic_vol_threshold: dict = field(
        default_factory=lambda: {"sz50": 0.25}
    )
