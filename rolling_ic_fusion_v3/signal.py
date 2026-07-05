#!/usr/bin/env python3
"""实时信号生成 — 每日选股推荐

从已计算好的因子 + 最新滚动IC权重 → 给出当前调仓日的持仓推荐。
"""
import numpy as np
import pandas as pd
import json, os, time
from typing import Optional, Dict, List

import config
from factor_engine import compute_all_factors
from ic_engine import (
    compute_daily_rank_ic, compute_rolling_ic,
    compute_weights_history, compute_composite_score,
)


def compute_latest_signals(
    df: pd.DataFrame,
    mf_df: Optional[pd.DataFrame] = None,
    factor_keys: Optional[List[str]] = None,
    ic_window: int = 30,
    ic_min_periods: int = 20,
    ic_method: str = "rolling",
    weight_method: str = "positive",
    smooth_alpha: float = 0.80,
    top_n: int = 50,
    ic_history: Optional[pd.DataFrame] = None,
    fwd_ret_col: str = "fwd_ret_5",
) -> Dict:
    """计算最新调仓日的选股推荐

    返回:
    {
        "as_of_date": "2026-06-22",
        "weights": {f7: 0.25, f15: 0.15, ...},
        "top_picks": [
            {"stock_code": "sh.600000", "rank": 1, ...},
            ...
        ],
        "ic_summary": [...],
    }
    """
    if factor_keys is None:
        factor_keys = config.active_factor_keys()
    factor_names = [config.FACTOR_DEFS[k]["name"] for k in factor_keys]
    factor_raw_cols = [f"{n}_raw" for n in factor_names]
    factor_z_cols = [f"{n}_zscore" for n in factor_names]

    # 如果还没有因子, 先计算
    if factor_raw_cols[0] not in df.columns:
        df = compute_all_factors(df, moneyflow_df=mf_df, factor_keys=factor_keys)

    all_dates = sorted(df["trade_date"].unique())
    latest_date = all_dates[-1]

    # IC计算
    if ic_history is None:
        daily_ic = compute_daily_rank_ic(
            df, factor_raw_cols, forward_ret_col=fwd_ret_col)
        rolling_ic = compute_rolling_ic(
            daily_ic, window=ic_window, min_periods=ic_min_periods, method=ic_method)
    else:
        rolling_ic = ic_history

    # 找最新可用的IC行
    if pd.Timestamp(latest_date) in rolling_ic.index:
        latest_ic = rolling_ic.loc[pd.Timestamp(latest_date)]
    else:
        avail = rolling_ic.index[rolling_ic.index <= pd.Timestamp(latest_date)]
        if len(avail) == 0:
            raise ValueError("无可用IC数据")
        latest_ic = rolling_ic.loc[avail[-1]]

    # 权重
    from ic_engine import compute_weights
    w = compute_weights(latest_ic, method=weight_method, min_weight=config.MIN_WEIGHT)
    weights = {factor_names[i]: round(float(w[i]), 4) for i in range(len(factor_names))}

    # 选股
    today = df[df["trade_date"] == latest_date].copy()
    if len(today) == 0:
        raise ValueError(f"无{latest_date}数据")

    today["composite"] = compute_composite_score(
        today, factor_z_cols, w)
    today = today.sort_values("composite", ascending=False)

    top = today.head(top_n)
    picks = []
    for i, (_, row) in enumerate(top.iterrows()):
        picks.append({
            "rank": i + 1,
            "stock_code": row["stock_code"],
            "composite_score": round(float(row["composite"]), 4),
        })

    # 行业分布
    sector_dist = {}
    if "sector" in top.columns:
        sector_dist = top["sector"].value_counts().head(10).to_dict()

    return {
        "as_of_date": str(latest_date.date()),
        "n_stocks_in_pool": len(today),
        "factor_weights": weights,
        "top_picks": picks,
        "sector_distribution": {str(k): int(v) for k, v in sector_dist.items()},
        "weights_note": "权重由滚动30日Rank IC决定: IC>0给正权重, IC≤0归零",
    }


def print_signals(signals: Dict):
    """打印信号"""
    print(f"\n{'=' * 60}")
    print(f"  Daily Signal — As of {signals['as_of_date']}")
    print(f"{'=' * 60}")
    print(f"  股票池: {signals['n_stocks_in_pool']}只")
    print(f"\n  因子权重:")
    for n, w in sorted(signals["factor_weights"].items(), key=lambda x: -x[1]):
        print(f"    {n:<12s} {w:.4f}")
    print(f"\n  Top 20 picks:")
    for pick in signals["top_picks"][:20]:
        print(f"    #{pick['rank']:<3d} {pick['stock_code']:<15s} score={pick['composite_score']:.4f}")

    if signals.get("sector_distribution"):
        print(f"\n  行业分布 (Top 10):")
        for sec, cnt in sorted(signals["sector_distribution"].items(), key=lambda x: -x[1])[:10]:
            print(f"    {sec:<20s} {cnt}")
    print(f"\n  {signals['weights_note']}")
    print(f"{'=' * 60}")


def save_signals(signals: Dict):
    """保存信号到JSON"""
    path = os.path.join(config.OUTPUT_DIR, "latest_signal.json")
    json.dump(signals, open(path, "w"), indent=2, ensure_ascii=False, default=str)
    print(f"[保存信号] → {path}")
    return path
