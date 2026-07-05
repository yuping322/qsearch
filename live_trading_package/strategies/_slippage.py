"""Slippage estimation for A-share trading."""

import numpy as np

def estimate_slippage_bps(
    adv_percentile: float = 0.5,
    is_small_cap: bool = False,
    is_limit_up_direction: bool = False,
    trade_size_pct_of_adv: float = 0.01,
) -> float:
    """Estimate slippage in basis points (bps).
    
    Args:
        adv_percentile: ADV percentile (0-1). Higher = more liquid.
        is_small_cap: True for CSI1000 stocks.
        is_limit_up_direction: True if buying a stock that hit limit up.
        trade_size_pct_of_adv: Trade size as fraction of daily volume.
    
    Returns:
        Estimated slippage in bps (e.g., 20 = 0.20%).
    """
    base = 10.0  # min 10 bps
    if adv_percentile >= 0.9:
        liquid_factor = 0.5
    elif adv_percentile >= 0.7:
        liquid_factor = 1.0
    elif adv_percentile >= 0.5:
        liquid_factor = 1.5
    elif adv_percentile >= 0.3:
        liquid_factor = 2.5
    else:
        liquid_factor = 4.0
    if is_small_cap:
        liquid_factor *= 1.3
    if is_limit_up_direction:
        liquid_factor *= 3.0
    size_factor = 1.0 + np.log1p(trade_size_pct_of_adv * 10)
    return base * liquid_factor * size_factor


def estimate_total_cost_bps(
    slippage_bps: float,
    commission_bps: float = 3.0,
    stamp_tax_bps: float = 1.0,
    is_buy: bool = True,
) -> float:
    """Total cost including slippage and transaction costs."""
    total = slippage_bps + commission_bps
    if not is_buy:
        total += stamp_tax_bps
    return total


def compute_adv_percentile(adv_value: float, all_adv_values: list[float]) -> float:
    if not all_adv_values or adv_value <= 0:
        return 0.5
    return sum(1 for a in all_adv_values if a <= adv_value) / len(all_adv_values)


def round_trip_cost_bps(
    adv_percentile: float = 0.5,
    is_small_cap: bool = False,
    is_limit_up_direction: bool = False,
) -> float:
    """Total round-trip cost (buy + sell) in bps."""
    buy = estimate_total_cost_bps(
        estimate_slippage_bps(adv_percentile, is_small_cap, is_limit_up_direction),
        is_buy=True,
    )
    sell = estimate_total_cost_bps(
        estimate_slippage_bps(adv_percentile, is_small_cap, False),
        is_buy=False,
    )
    return buy + sell
