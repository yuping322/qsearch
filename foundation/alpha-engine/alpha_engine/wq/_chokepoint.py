"""WQ BRAIN scoring chokepoint — single entry point for pipeline integration.

The two pipeline write paths (pipeline.io.write_ic_results_to_zoo and
write_entries_to_zoo) call compute_wq_full_brain() before zoo.add() so
that every factor entering the zoo has its WQ BRAIN-equivalent fitness
populated. This replaces the previous "validate.py runs as a separate
post-hoc batch" pattern — the L0/l0_only batch path that didn't go
through services.backtest.wq_simulate() now gets WQ scoring too.

Design notes:
  * compute_wq_full_brain() returns a dict that maps 1:1 to the 8 core
    wq_* columns in alpha_zoo (wq_status, wq_sharpe, wq_fitness,
    wq_turnover, wq_returns, wq_max_weight, wq_rating, wq_submittable).
  * apply_wq_to_entry() is the single place that takes a wq_result
    dict and writes it onto an AlphaEntry — both the direct attributes
    (wq_status, wq_sharpe) and the metrics dict keys. Called from
    pipeline/io.py; zoo.add() then persists via _save_to_db.
  * No network calls. All math is local (wq_simulate is a pure local
    BRAIN-equivalent simulator).
  * Failures return an empty dict (zeros + 'Needs Improvement') so the
    pipeline can keep moving on bad expressions.
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from alpha_engine.wq.simulate import wq_simulate

if TYPE_CHECKING:
    from alpha_engine.engine.evaluator import Evaluator

logger = logging.getLogger(__name__)


# ── Defaults ────────────────────────────────────────────────────────
TRADING_DAYS_PER_YEAR_DEFAULT = 252
REBALANCE_FREQ_DAYS_DEFAULT = 21  # monthly rebalance (matches BRAIN)


def _empty_wq_result() -> dict:
    """Zero-valued WQ result for failure / no-data paths.

    Matches the 8 core alpha_zoo wq_* columns plus a wq_status JSON
    snapshot. Used as a safe default when evaluate_to_dataframe()
    returns None or wq_simulate() runs on insufficient rebal dates.
    """
    return {
        "wq_status": json.dumps({"error": "no_data", "submittable": False}),
        "wq_sharpe": 0.0,
        "wq_fitness": 0.0,
        "wq_turnover": 0.0,
        "wq_returns": 0.0,
        "wq_max_weight": 0.0,
        "wq_rating": "Needs Improvement",
        "wq_submittable": 0,
    }


def _build_rebalance_dates(dates: list, freq_days: int) -> list:
    """Pick a sorted list of rebalance dates from the unique date set.

    Mirrors BRAIN's monthly rebalance: every Nth unique date in the
    work_df. The first date is included so we don't waste the warm-up
    period.
    """
    if not dates:
        return []
    sorted_dates = sorted(dates)
    if len(sorted_dates) <= freq_days:
        return sorted_dates
    # Take the first, then every freq_days-th. This yields ~21-day
    # spacing which matches BRAIN's monthly cadence (252/12 ≈ 21).
    return [sorted_dates[i] for i in range(0, len(sorted_dates), freq_days)]


def compute_wq_full_brain(
    expression: str,
    evaluator: "Evaluator | None",
    pool: str = "",
    horizon: int = 5,
    trading_days_per_year: int = TRADING_DAYS_PER_YEAR_DEFAULT,
    rebalance_freq_days: int = REBALANCE_FREQ_DAYS_DEFAULT,
) -> dict:
    """Compute the full BRAIN-equivalent WQ score for one expression.

    Pipeline chokepoint: every factor that flows through
    pipeline.io.write_ic_results_to_zoo or write_entries_to_zoo
    passes through this function. The result is a dict with 8 keys
    that map 1:1 to the wq_* columns in alpha_zoo.

    Args:
        expression: Raw alpha expression string (e.g. "rank(ts_mean(close, 20))").
        evaluator: An Evaluator instance with evaluate_to_dataframe().
            If None, returns the empty result (zeros) — caller is
            expected to skip persistence in that case.
        pool: Stock pool name (currently unused by the simulator, but
            kept for forward-compat with pool-specific rebalance
            schedules).
        horizon: Forward-return horizon. Used only when calling
            evaluator.evaluate_to_dataframe() so the daily_ret and
            factor_value columns reflect the right lookback.
        trading_days_per_year: 252 for A-shares.
        rebalance_freq_days: Spacing between rebalance dates (default
            21 = monthly).

    Returns:
        Dict with keys: wq_status, wq_sharpe, wq_fitness, wq_turnover,
        wq_returns, wq_max_weight, wq_rating, wq_submittable.
        On failure (bad expression, no data, <2 rebal dates), returns
        the empty result.
    """
    if evaluator is None:
        return _empty_wq_result()

    if not expression or not isinstance(expression, str):
        return _empty_wq_result()

    try:
        work_df = evaluator.evaluate_to_dataframe(expression, horizon=horizon)
    except Exception as e:
        logger.debug("[wq-chokepoint] evaluate_to_dataframe failed for %.60s: %s",
                     expression, e)
        return _empty_wq_result()

    if work_df is None or work_df.empty:
        return _empty_wq_result()

    if not {"trade_date", "stock_code", "factor_value", "daily_ret"}.issubset(
        work_df.columns
    ):
        logger.debug("[wq-chokepoint] work_df missing required columns for %.60s",
                     expression)
        return _empty_wq_result()

    # Drop rows where factor_value is NaN — wq_simulate can't construct
    # weights from NaNs and will just produce zero output.
    work_df = work_df.dropna(subset=["factor_value", "daily_ret"])
    if work_df.empty:
        return _empty_wq_result()

    rebalance_dates = _build_rebalance_dates(
        list(work_df["trade_date"].unique()), rebalance_freq_days
    )

    try:
        result = wq_simulate(
            work_df[["trade_date", "stock_code", "factor_value", "daily_ret"]],
            rebalance_dates,
            trading_days_per_year=trading_days_per_year,
        )
    except Exception as e:
        logger.debug("[wq-chokepoint] wq_simulate failed for %.60s: %s",
                     expression, e)
        return _empty_wq_result()

    # Pack into the 8-column shape. The wq_status field is a JSON
    # snapshot of the full dict (sub_universe, is_tests, etc.) so
    # downstream consumers can introspect without re-running.
    return {
        "wq_status": json.dumps({
            "wq_sharpe": result.get("wq_sharpe", 0.0),
            "wq_fitness": result.get("wq_fitness", 0.0),
            "wq_turnover": result.get("wq_turnover", 0.0),
            "wq_returns": result.get("wq_returns", 0.0),
            "wq_max_weight": result.get("wq_max_weight", 0.0),
            "wq_rating": result.get("wq_rating", ""),
            "submittable": bool(result.get("submittable", False)),
            "margin_bps": result.get("margin_bps", 0.0),
            "sub_universe": result.get("sub_universe", {}),
            "wq_is_tests": result.get("wq_is_tests", {}),
        }, ensure_ascii=False),
        "wq_sharpe": float(result.get("wq_sharpe", 0.0)),
        "wq_fitness": float(result.get("wq_fitness", 0.0)),
        "wq_turnover": float(result.get("wq_turnover", 0.0)),
        "wq_returns": float(result.get("wq_returns", 0.0)),
        "wq_max_weight": float(result.get("wq_max_weight", 0.0)),
        "wq_rating": str(result.get("wq_rating", "Needs Improvement")),
        "wq_submittable": 1 if result.get("submittable", False) else 0,
    }


def apply_wq_to_entry(entry: Any, wq_result: dict) -> None:
    """Write a wq_result dict onto an AlphaEntry in place.

    Single chokepoint for "given a WQ result, populate the entry":
    sets the two direct attributes (wq_status, wq_sharpe) and the six
    metric-dict keys that map to the alpha_zoo wq_* columns. The next
    zoo.add() call will persist all 8 columns.

    Args:
        entry: An AlphaEntry (or any object with .wq_status, .wq_sharpe
            attributes and a .metrics dict). Mutated in place.
        wq_result: Output of compute_wq_full_brain() — must have the
            8 keys (wq_status, wq_sharpe, wq_fitness, wq_turnover,
            wq_returns, wq_max_weight, wq_rating, wq_submittable).
    """
    if entry is None or wq_result is None:
        return
    # Direct attrs (AlphaEntry dataclass declares these)
    entry.wq_status = wq_result.get("wq_status", "") or ""
    entry.wq_sharpe = float(wq_result.get("wq_sharpe", 0.0) or 0.0)
    # Metrics-dict keys (alpha_zoo columns wq_fitness/turnover/...)
    m = getattr(entry, "metrics", None)
    if m is None:
        return
    m["wq_fitness"] = float(wq_result.get("wq_fitness", 0.0) or 0.0)
    m["wq_turnover"] = float(wq_result.get("wq_turnover", 0.0) or 0.0)
    m["wq_returns"] = float(wq_result.get("wq_returns", 0.0) or 0.0)
    m["wq_max_weight"] = float(wq_result.get("wq_max_weight", 0.0) or 0.0)
    m["wq_rating"] = str(wq_result.get("wq_rating", "Needs Improvement") or "Needs Improvement")
    m["wq_submittable"] = int(wq_result.get("wq_submittable", 0) or 0)
