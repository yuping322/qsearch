"""Search engine configs — MCTS (FormulaMCTS) and GA search space."""
from dataclasses import dataclass, field
from typing import Any, Callable, Optional


@dataclass
class MCTSConfig:
    """MCTS 超参数 (参考 AlphaJungle 论文)"""
    max_children: int = 3
    max_depth: int = 7
    c_param: float = 1.0
    t_dimension: float = 1.0
    fsa_threshold: float = 0.85
    fsa_window: int = 200
    corr_filter_ratio: float = 0.5
    max_correction_retries: int = 5
    budget_increment: int = 1
    effectiveness_threshold: float = 0.008
    is_probe_phase: bool = False
    max_workers: int = 8  # Parallel eval workers — raised from 3 to 8 after confirming M1 Max 10-core CPU handles it without OOM
    probe_effectiveness_threshold: float = 0.005  # more lenient for exploration
    max_total_iterations: int = 2000
    exploration_ratio: float = 0.2
    c_param_max: float = 3.0
    stagnation_escalation: bool = True
    stagnation_patience: int = 15
    enable_wide_parameter_sweep: bool = True
    param_sweep_max_combos: int = 20
    family_balancer: Any = None
    on_iteration_callback: Optional[Callable] = None
    max_hours: float = 0.0
    enable_diff_optimize: bool = False
    cross_theme_penalty: float = 0.0
    cross_theme_corr_threshold: float = 0.85
    diff_search_iters: int = 2000
    diff_harden_iters: int = 1500
    diff_update_threshold: float = 0.8
    theme: Any = None
    enable_global_fsa_prescreen: bool = True
    enable_global_fsa_in_local_check: bool = False
    prime_fsa_from_zoo: bool = True
    prime_fsa_count: int = 20
    enable_quick_prescreen: bool = True

@dataclass
class SearchSpaceConfig:
    """Configure which operators / base factors / windows the GA search uses.

    Each field defaults to ``None``, meaning the search uses the module-level
    grammar lists defined below.  Setting a field to an explicit list overrides
    the default for that dimension; setting it to an empty list disables the
    dimension entirely.
    """
    unary_ops: Optional[list[str]] = None
    binary_ops: Optional[list[str]] = None
    ts_ops: Optional[list[str]] = None
    ts_dual_ops: Optional[list[str]] = None
    base_factors: Optional[list[str]] = None
    windows: Optional[list[int]] = None

