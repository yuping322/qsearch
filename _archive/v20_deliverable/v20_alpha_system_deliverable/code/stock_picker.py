"""
V20+ Alpha System — Stock Picker

Given factor values for a target date, produces z-score composites
across 6 directions and selects top-N stocks with per-direction attribution.
"""

import pandas as pd
import numpy as np

from config import DIR_ORDER, DIR_NAMES


def pick_stocks(
    factor_df: pd.DataFrame,
    price_df: pd.DataFrame,
    target_date: pd.Timestamp,
    n_picks: int = 20,
) -> pd.DataFrame:
    """Select top-N stocks on a given date using multi-direction z-score composite.

    Args:
        factor_df: MultiIndex (trade_date, stock_code) DataFrame of factor values.
        price_df: DataFrame with at least trade_date, stock_code, close columns.
        target_date: The rebalance date.
        n_picks: Number of stocks to select.

    Returns:
        DataFrame with columns: rank, stock_code, price, composite_score,
        and per-direction scores (d1-d6).
    """
    if target_date not in factor_df.index.get_level_values("trade_date"):
        raise ValueError(f"Target date {target_date.date()} not in factor data")

    xs = factor_df.xs(target_date, level="trade_date")

    # Z-score each factor cross-sectionally
    zs = pd.DataFrame(index=xs.index)
    for col in xs.columns:
        vals = xs[col].dropna()
        if len(vals) > 5:
            zs[col] = (vals - vals.mean()) / (vals.std() + 1e-10)

    # Composite per direction
    dir_scores = {}
    for pfx in DIR_ORDER:
        dcols = [c for c in zs.columns if c.startswith(pfx)]
        if dcols:
            dir_scores[pfx] = zs[dcols].mean(axis=1)
    dir_df = pd.DataFrame(dir_scores)
    composite = dir_df.mean(axis=1)

    # Get latest prices
    latest = price_df[price_df["trade_date"] == target_date].set_index("stock_code")

    top = composite.nlargest(n_picks)
    rows = []
    for rank_i, (sc, val) in enumerate(top.items(), 1):
        price = latest.loc[sc, "close"] if sc in latest.index else None
        d_vals = {p: dir_df.loc[sc, p] if sc in dir_df.index else 0 for p in DIR_ORDER}
        rows.append({
            "rank": rank_i,
            "stock_code": sc,
            "price": price,
            "composite": val,
            **{f"dir_{p}": d_vals[p] for p in DIR_ORDER},
        })

    result = pd.DataFrame(rows)

    # Add the target date for reference
    result["date"] = str(target_date.date())

    return result


def print_picks(picks: pd.DataFrame):
    """Pretty-print stock picks table."""
    print(f"  {'Rank':>4s} {'Code':>10s} {'Price':>8s} {'Comp':>7s}", end="")
    for p in DIR_ORDER:
        print(f" {DIR_NAMES[p]:>7s}", end="")
    print()
    print(f"  {'-' * (8 + 12 * len(DIR_ORDER))}")
    for _, r in picks.iterrows():
        price_s = f"\u00a5{r['price']:.2f}" if pd.notna(r['price']) else "N/A"
        print(f"  {r['rank']:4d} {r['stock_code']:>10s} {price_s:>8s} {r['composite']:>+7.2f}", end="")
        for p in DIR_ORDER:
            print(f" {r[f'dir_{p}']:>+7.2f}", end="")
        print()
