"""High-Attack Barbell Right-Tail Evaluation Profile & Admission Gate for QSearch.

Replaces defensive full-cross-section RankIC / Sharpe-first filtering with
Top-10/Top-20 net-of-cost long-only CAGR, Sortino, Payoff Ratio, Right-Tail
Hit Rate, 2x-cost & T+2-lag survival, and low correlation to defensive core.
"""

from __future__ import annotations

from dataclasses import dataclass, field


FALSIFIED_DEAD_ENDS: frozenset[str] = frozenset({
    "naive_limit_up_chasing",
    "naive_industry_breadth_rotation",
    "hard_top3_industry_filter",
    "pure_10d_price_volume_chasing",
    "l1_order_size_money_flow",
    "trailing_peg_ratio",
    "dragon_tiger_net_buy_chasing",
    "block_trade_premium_chasing",
    "fulla_smallcap_gdhs_extrapolation",
    "post_unlock_rebound_9y",
    # Batch 5 falsified dead-ends (Dec 2026 Full-A 5,280 + 9Y Multi-Cycle)
    "cb_cross_market_attack",
    "industry_breadth_thrust_breakout",
    "leader_spillover_ps_chase",
    "orderbook_capex_750pool_artifact",
    "pure_capex_ocf_accel_mom",
})


@dataclass(frozen=True)
class HighAttackThresholds:
    """Single source of truth for High-Attack Right-Tail factor admission."""

    min_top10_cagr: float = 0.15         # >= 15% net CAGR (9Y) or >= 25% (Full-A bull/structural)
    min_sortino: float = 0.45            # Penalize downside vol only, never upside surges
    max_mdd_floor: float = -0.60         # Anti-blowup guardrail only (NOT an optimization target)
    min_payoff_ratio: float = 1.35       # Avg win / avg loss >= 1.35x (target >= 1.5x)
    max_corr_vs_defensive: float = 0.55  # Daily return corr vs CSI 300 Low-Vol < 0.55
    min_2x_cost_cagr: float = 0.08       # Must remain solidly positive at 2x bilateral cost (70bp)
    min_t2_lag_cagr: float = 0.05        # Must survive T+2 execution lag
    max_single_industry_cap: float = 0.40  # Loose cap (35%-50%), never mandatory neutralization


@dataclass(frozen=True)
class HighAttackMetrics:
    factor_name: str
    top10_cagr: float
    sortino: float
    mdd: float
    payoff_ratio: float
    corr_defensive: float
    cagr_2x_cost: float
    cagr_t2_lag: float
    top20_cagr: float = 0.0
    hit20_rate: float = 0.0
    dead_end_tag: str | None = None


@dataclass(frozen=True)
class HighAttackGateResult:
    passed: bool
    score: float
    failed_rules: tuple[str, ...] = field(default_factory=tuple)


def evaluate_high_attack_gate(
    metrics: HighAttackMetrics,
    thresholds: HighAttackThresholds = HighAttackThresholds(),
) -> HighAttackGateResult:
    """Evaluate a candidate factor under the High-Attack Right-Tail Gate."""
    failures: list[str] = []

    if metrics.dead_end_tag and metrics.dead_end_tag in FALSIFIED_DEAD_ENDS:
        failures.append(f"falsified_dead_end:{metrics.dead_end_tag}")
    if metrics.top10_cagr < thresholds.min_top10_cagr:
        failures.append(f"top10_cagr<{thresholds.min_top10_cagr:.0%}")
    if metrics.sortino < thresholds.min_sortino:
        failures.append(f"sortino<{thresholds.min_sortino:.2f}")
    if metrics.mdd < thresholds.max_mdd_floor:
        failures.append(f"mdd<{thresholds.max_mdd_floor:.0%}")
    if metrics.payoff_ratio < thresholds.min_payoff_ratio:
        failures.append(f"payoff<{thresholds.min_payoff_ratio:.2f}")
    if metrics.corr_defensive >= thresholds.max_corr_vs_defensive:
        failures.append(f"corr_defensive>={thresholds.max_corr_vs_defensive:.2f}")
    if metrics.cagr_2x_cost < thresholds.min_2x_cost_cagr:
        failures.append(f"2x_cost_cagr<{thresholds.min_2x_cost_cagr:.0%}")
    if metrics.cagr_t2_lag < thresholds.min_t2_lag_cagr:
        failures.append(f"t2_lag_cagr<{thresholds.min_t2_lag_cagr:.0%}")

    # Primary ranking score: CAGR-led + Sortino + Payoff + Hit20 (zero Sharpe/low-vol penalty)
    composite_score = (
        0.45 * metrics.top10_cagr
        + 0.25 * (metrics.sortino * 0.25)
        + 0.20 * (max(metrics.payoff_ratio - 1.0, 0.0) * 0.25)
        + 0.10 * metrics.hit20_rate
    )
    return HighAttackGateResult(
        passed=len(failures) == 0,
        score=round(float(composite_score), 6),
        failed_rules=tuple(failures),
    )
