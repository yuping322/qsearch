#!/usr/bin/env python3
"""Historical Online Simulation — 构造历史数据，逐日回放在线系统。

对每个历史交易日:
  1. 加载截至该日的市场数据 (walk-forward)
  2. 计算因子信号 (compute_factor_signals)
  3. 推导市场制度 (derive_market_regime)
  4. 运行在线例行 (扫描候选 → 打分排序 → 报告)

用法:
  python strategies/historical_online_sim.py --start 2024-06-01 --end 2024-07-01
  python strategies/historical_online_sim.py --quick  # 快速测试: 5个交易日
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("historical_online_sim")

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

DATA_DIR = REPO_ROOT / "data"
STOCKS_DIR = DATA_DIR / "stocks"
INDEX_DIR = DATA_DIR / "index"


# ══════════════════════════════════════════════════════════════════
# Data Loading
# ══════════════════════════════════════════════════════════════════

def load_stock_data(
    stock_codes: list[str] | None = None,
    max_stocks: int = 500,
    start_date: str = "2020-01-01",
    end_date: str = "2026-01-01",
) -> pd.DataFrame:
    """Load stock data for a universe of stocks."""
    import glob

    if stock_codes:
        paths = [STOCKS_DIR / f"{c}.parquet" for c in stock_codes]
    else:
        all_stocks = sorted(glob.glob(str(STOCKS_DIR / "*.parquet")))
        all_stocks = [s for s in all_stocks if "_index" not in s]
        paths = all_stocks[:max_stocks]

    dfs = []
    for p in paths:
        try:
            df = pd.read_parquet(p)
            df = df[
                (df["trade_date"] >= start_date) & (df["trade_date"] <= end_date)
            ]
            if len(df) > 0:
                dfs.append(df)
        except Exception as e:
            logger.warning(f"Failed to load {p}: {e}")

    if not dfs:
        logger.error("No stock data loaded!")
        return pd.DataFrame()

    combined = pd.concat(dfs, ignore_index=True)
    combined["trade_date"] = pd.to_datetime(combined["trade_date"])
    combined = combined.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)

    if "returns" not in combined.columns:
        combined["returns"] = combined.groupby("stock_code")["close"].pct_change()

    logger.info(
        "Loaded %d stocks, %d dates, %d rows",
        combined["stock_code"].nunique(),
        combined["trade_date"].nunique(),
        len(combined),
    )
    return combined


def load_index_data(name: str = "sh000300") -> pd.DataFrame:
    """Load index data."""
    path = INDEX_DIR / f"{name}.parquet"
    if not path.exists():
        logger.warning(f"Index data not found: {path}")
        return pd.DataFrame()
    df = pd.read_parquet(path)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df = df.sort_values("trade_date").reset_index(drop=True)
    if "returns" not in df.columns or df["returns"].isna().all():
        df["returns"] = df["close"].pct_change().fillna(0)
    return df


# ══════════════════════════════════════════════════════════════════
# Factor Templates (simplified)
# ══════════════════════════════════════════════════════════════════

DEFAULT_TEMPLATES = [
    {
        "id": "mom_20d",
        "name": "20日动量",
        "category": "trend",
        "expression": "rank(close / ts_mean(close, 20))",
        "signal_description": "价格动量 — 收盘价与20日均线之比",
    },
    {
        "id": "vol_ratio",
        "name": "成交量比率",
        "category": "liquidity",
        "expression": "rank(volume / ts_mean(volume, 20))",
        "signal_description": "成交量比率 — 当日成交量与20日均量之比",
    },
    {
        "id": "volatility_20d",
        "name": "20日波动率",
        "category": "volatility",
        "expression": "rank(ts_std(returns, 20))",
        "signal_description": "波动率 — 20日收益率标准差",
    },
    {
        "id": "reversal_5d",
        "name": "5日反转",
        "category": "trend",
        "expression": "rank(-1 * ts_sum(returns, 5))",
        "signal_description": "短期反转 — 过去5日累计收益的负值",
    },
    {
        "id": "turnover_ratio",
        "name": "换手率",
        "category": "liquidity",
        "expression": "rank(turnover_rate)",
        "signal_description": "换手率因子",
    },
]


# ══════════════════════════════════════════════════════════════════
# Historical Simulation
# ══════════════════════════════════════════════════════════════════

class HistoricalOnlineSim:
    """逐日回放在线系统 — 每个交易日 walk-forward 模拟。"""

    def __init__(
        self,
        full_market_df: pd.DataFrame,
        index_data: dict[str, pd.DataFrame],
        templates: list[dict] | None = None,
        pools: list[str] | None = None,
    ):
        self.full_market_df = full_market_df
        self.index_data = index_data
        self.templates = templates or DEFAULT_TEMPLATES
        self.pools = pools or ["hs300", "csi500", "csi1000", "csi2000"]
        self.results: list[dict] = []
        self.errors: list[dict] = []

    def run_date(self, date: pd.Timestamp) -> dict:
        """Run the online system for a single date (walk-forward)."""
        result = {
            "date": date.strftime("%Y-%m-%d"),
            "signals": [],
            "regime": {},
            "status": "ok",
            "errors": [],
        }

        # Filter market data up to this date (walk-forward)
        market_df = self.full_market_df[
            self.full_market_df["trade_date"] <= date
        ].copy()

        # Need at least 70 trading days for time-series operators
        if len(market_df["trade_date"].unique()) < 70:
            result["status"] = "skipped"
            result["errors"].append("insufficient history")
            return result

        # 1. Compute factor signals
        try:
            from qsearch.services.online.signals import compute_factor_signals

            signals = compute_factor_signals(market_df, self.templates)
            result["signals"] = [
                {
                    "factor_id": s.factor_id,
                    "factor_name": s.factor_name,
                    "category": s.category,
                    "direction": s.direction,
                    "dispersion": s.dispersion,
                    "signal_strength": s.signal_strength,
                    "percentile_20d": s.percentile_20d,
                    "zscore_20d": s.zscore_20d,
                }
                for s in signals
            ]
        except Exception as e:
            logger.error(f"Signal computation failed for {date}: {e}")
            result["errors"].append(f"signals: {e}")
            result["status"] = "error"

        # 2. Derive market regime
        try:
            from qsearch.services.online.regime import derive_market_regime

            index_changes = {}
            for pool in self.pools:
                idx_map = {
                    "hs300": "sh000300",
                    "csi500": "sh000905",
                    "csi1000": "sh000852",
                }
                idx_name = idx_map.get(pool, "sh000300")
                idx_df = self.index_data.get(idx_name)
                if idx_df is not None and not idx_df.empty:
                    idx_filtered = idx_df[idx_df["trade_date"] <= date]
                    if len(idx_filtered) >= 2:
                        change = (
                            idx_filtered["close"].iloc[-1]
                            / idx_filtered["close"].iloc[-2]
                            - 1
                        ) * 100
                        index_changes[f"{pool}_change"] = change

            factor_signals_list = []
            for s in result["signals"]:
                fs = type(
                    "obj",
                    (object,),
                    {
                        "factor_id": s["factor_id"],
                        "factor_name": s["factor_name"],
                        "category": s["category"],
                        "direction": s["direction"],
                        "dispersion": s["dispersion"],
                        "signal_strength": s["signal_strength"],
                        "percentile_20d": s["percentile_20d"],
                    },
                )()
                factor_signals_list.append(fs)

            regime = derive_market_regime(factor_signals_list, index_changes)
            result["regime"] = {
                k: v for k, v in regime.items() if k != "price_regime"
            }
        except Exception as e:
            logger.error(f"Regime derivation failed for {date}: {e}")
            result["errors"].append(f"regime: {e}")
            result["status"] = "error"

        return result

    def run(self, start_date: str, end_date: str) -> list[dict]:
        """Run simulation for date range."""
        all_dates = sorted(self.full_market_df["trade_date"].unique())
        dates = [d for d in all_dates if start_date <= d.strftime("%Y-%m-%d") <= end_date]

        logger.info(
            "Running historical simulation: %s to %s (%d trading days)",
            start_date,
            end_date,
            len(dates),
        )

        for i, date in enumerate(dates):
            t0 = time.time()
            result = self.run_date(date)
            elapsed = time.time() - t0
            result["elapsed"] = round(elapsed, 2)
            self.results.append(result)

            if result["status"] == "error":
                self.errors.append(result)

            if (i + 1) % 10 == 0 or i == 0 or i == len(dates) - 1:
                logger.info(
                    "  [%d/%d] %s: %d signals, regime=%s, errors=%d (%.2fs)",
                    i + 1,
                    len(dates),
                    date.strftime("%Y-%m-%d"),
                    len(result["signals"]),
                    result["regime"].get("regime", "N/A"),
                    len(result["errors"]),
                    elapsed,
                )

        logger.info(
            "Simulation complete: %d days, %d errors",
            len(self.results),
            len(self.errors),
        )
        return self.results

    def summary(self) -> dict:
        """Generate summary statistics."""
        if not self.results:
            return {}

        regimes = {}
        for r in self.results:
            reg = r["regime"].get("regime", "unknown")
            regimes[reg] = regimes.get(reg, 0) + 1

        signal_directions = {}
        for r in self.results:
            for s in r["signals"]:
                d = s["direction"]
                signal_directions[d] = signal_directions.get(d, 0) + 1

        return {
            "n_days": len(self.results),
            "n_errors": len(self.errors),
            "regime_distribution": regimes,
            "signal_direction_distribution": signal_directions,
            "avg_signals_per_day": (
                sum(len(r["signals"]) for r in self.results) / len(self.results)
                if self.results
                else 0
            ),
        }


# ══════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Historical Online Simulation")
    parser.add_argument("--start", default="2024-06-01", help="Start date")
    parser.add_argument("--end", default="2024-07-01", help="End date")
    parser.add_argument("--pools", default="hs300,csi500", help="Comma-separated pools")
    parser.add_argument("--max-stocks", type=int, default=300, help="Max stocks to load")
    parser.add_argument("--quick", action="store_true", help="Quick test (5 days)")
    parser.add_argument("--output", default="output/historical_sim_results.json", help="Output path")
    args = parser.parse_args()

    if args.quick:
        args.start = "2024-06-24"
        args.end = "2024-06-28"
        args.max_stocks = 100

    pools = args.pools.split(",")

    # Load all stock data upfront
    logger.info("Loading stock data...")
    full_market_df = load_stock_data(
        max_stocks=args.max_stocks,
        start_date="2020-01-01",
        end_date=args.end,
    )
    if full_market_df.empty:
        logger.error("No market data loaded. Exiting.")
        return 1

    # Load index data
    logger.info("Loading index data...")
    index_data = {}
    for pool in pools:
        idx_map = {"hs300": "sh000300", "csi500": "sh000905", "csi1000": "sh000852"}
        idx_name = idx_map.get(pool, "sh000300")
        index_data[idx_name] = load_index_data(idx_name)

    # Run simulation
    sim = HistoricalOnlineSim(
        full_market_df=full_market_df,
        index_data=index_data,
        pools=pools,
    )
    results = sim.run(args.start, args.end)

    # Summary
    summary = sim.summary()
    print("\n" + "=" * 60)
    print("  HISTORICAL ONLINE SIMULATION SUMMARY")
    print("=" * 60)
    print(f"  Period: {args.start} to {args.end}")
    print(f"  Trading days: {summary.get('n_days', 0)}")
    print(f"  Errors: {summary.get('n_errors', 0)}")
    print(f"  Avg signals/day: {summary.get('avg_signals_per_day', 0):.1f}")
    print(f"\n  Regime distribution:")
    for reg, count in sorted(summary.get("regime_distribution", {}).items()):
        print(f"    {reg}: {count}")
    print(f"\n  Signal direction distribution:")
    for d, count in sorted(summary.get("signal_direction_distribution", {}).items()):
        print(f"    {d}: {count}")

    # Save results
    output_path = REPO_ROOT / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(
            {
                "summary": summary,
                "results": [
                    {k: v for k, v in r.items() if k != "errors" or v}
                    for r in results
                ],
            },
            f,
            indent=2,
            default=str,
        )
    logger.info("Results saved to %s", output_path)

    return 0 if summary.get("n_errors", 0) == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
