"""Factor comparison API routes."""

import logging
import math

from fastapi import APIRouter, Depends, HTTPException

from qsearch.infra.auth import get_current_user
from qsearch.infra.models import User
from qsearch.core.schemas import fetch_market_data, CompareFactorsRequest, CompareFactorItem
from qsearch.core.schemas.a_share import _validate_universe_as as validate_universe_value
from qsearch.core.schemas.common import validate_date_format

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["comparison"])


def _safe_float(v, default=0.0):
    """Convert value to JSON-safe float (replace NaN/Inf with default)."""
    try:
        f = float(v)
        if math.isnan(f) or math.isinf(f):
            return default
        return round(f, 6)
    except (TypeError, ValueError):
        return default


@router.post("/compare-factors", summary="多因子对比分析")
async def compare_factors(
    req: CompareFactorsRequest,
    user: User = Depends(get_current_user),
):
    """对比多个因子的回测表现。

    返回各因子的核心指标 + 相关性矩阵 + Top组逐日累计收益序列。
    """
    from qsearch.services.online.composite import compute_factor_correlation
    from qsearch.infra.task_executor import _run_backtest_in_process, get_executor

    # 1. Fetch data once
    try:
        market_df, stock_codes = fetch_market_data(req.universe, req.start_date, req.end_date)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # Enrich with fundamentals if any factor uses fundamental vars
    from qsearch.data.fundamentals import detect_fundamental_vars, enrich_market_data
    all_fund_vars: set[str] = set()
    for f in req.factors:
        all_fund_vars |= detect_fundamental_vars(f.expression)
    if all_fund_vars:
        market_df = enrich_market_data(market_df, all_fund_vars, stock_codes, req.start_date, req.end_date)

    # 2. Run backtest for each factor
    results = []
    for f in req.factors:
        label = f.name or f.expression[:40]
        try:
            executor = get_executor()
            future = executor.submit_cpu_work(
                _run_backtest_in_process, market_df, f.expression, req.n_groups, req.holding_period,
            )
            bt = future.result(timeout=300)
            # Extract top-group cumulative returns as list
            cum_ret = (1 + bt["strategy_returns"]).cumprod()
            cum_ret_list = [
                {"date": str(d.date()) if hasattr(d, "date") else str(d)[:10], "value": _safe_float(v)}
                for d, v in cum_ret.items()
            ]

            results.append({
                "expression": f.expression,
                "label": label,
                "status": "success",
                "metrics": {
                    "sharpe": _safe_float(bt.get("top_group_sharpe", 0)),
                    "ls_sharpe": _safe_float(bt.get("long_short_sharpe", 0)),
                    "annual_return": _safe_float(bt.get("long_short_annual", 0)),
                    "monotonicity": _safe_float(bt.get("monotonicity_score", 0)),
                    "spread": _safe_float(bt.get("spread", 0)),
                    "ic_mean": _safe_float(bt.get("ic_mean", 0)),
                    "rank_ic_mean": _safe_float(bt.get("rank_ic_mean", 0)),
                    "ic_ir": _safe_float(bt.get("ic_ir", 0)),
                    "turnover": _safe_float(bt.get("turnover", 0)),
                },
                "cumulative_returns": cum_ret_list,
            })
        except Exception as e:
            logger.warning(f"Compare factor failed: {f.expression}: {e}")
            results.append({
                "expression": f.expression,
                "label": label,
                "status": "failed",
                "error": str(e),
            })

    # 3. Compute factor correlation
    # BUG-AUDIT (2026-06-05): ``CompareFactorItem`` exposes ``name`` (not
    # ``label``) — the previous code referenced ``f.label`` which would
    # raise AttributeError on every compare-factors request once the
    # backtest loop completed. Pin to ``f.name``.
    valid_factors = [
        {"expression": f.expression, "label": f.name or f.expression[:40]}
        for f in req.factors
    ]
    correlation = None
    try:
        correlation = compute_factor_correlation(market_df, valid_factors)
    except Exception as e:
        logger.warning(f"Factor correlation failed: {e}")

    return {
        "factors": results,
        "correlation": correlation,
        "params": {
            "universe": req.universe,
            "start_date": req.start_date,
            "end_date": req.end_date,
            "n_groups": req.n_groups,
            "holding_period": req.holding_period,
        },
    }
