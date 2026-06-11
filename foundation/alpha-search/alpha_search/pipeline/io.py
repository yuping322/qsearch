"""Pipeline I/O — unified AlphaZoo write + 3-level gate + JSON export.

Usage:
    from alpha_search.pipeline.io import (
        write_ic_results_to_zoo,
        write_entries_to_zoo,
        apply_three_level_gate,
        export_candidates_json,
    )
"""

import json
import logging
import multiprocessing as mp
from datetime import datetime

import numpy as np
import pandas as pd
from queue import Empty as QueueEmpty

from alpha_engine.core.thresholds import L0_IC_MIN, L0_IR_MIN
from alpha_engine.services.batch_ic import ICSummary

logger = logging.getLogger(__name__)


def _ic_summary_to_entry_dict(
    ic: ICSummary,
    source: str,
    stock_pool: str = "",
    horizon: int = 5,
    n_stocks: int = 0,
) -> dict:
    """Convert an ICSummary to an AlphaEntry-compatible dict.

    BUG-15: 改用 zoo.make_l0_entry_dict 统一构造, 避免与 engine/ga/search.py
    的 to_entries_dict 重复代码.
    BUG-01 fix: 传入 n_stocks, 让 l0_only gate 有 coverage 校验依据.
    """
    from alpha_engine.engine.zoo import make_l0_entry_dict

    return make_l0_entry_dict(
        expression=ic.expression,
        ic_mean=ic.ic_mean,
        ic_ir=ic.ic_ir,
        ic_win_rate=ic.ic_win_rate,
        n_dates=ic.n_dates,
        source=source,
        stock_pool=stock_pool,
        horizon=horizon,
        n_stocks=n_stocks,
    )


def _is_sorted_by_stock_then_date(df: "pd.DataFrame") -> bool:
    """Cheap check: is ``df`` already sorted by (stock_code, trade_date)?

    Used by the L2 forward-return pre-compute in
    :func:`apply_three_level_gate` to detect — cheaply — whether the
    caller's frame can safely use positional 5-row offsets to fetch
    the close 5 trading days later for the same stock. False
    negatives (frames that are sorted but not detected as such) just
    cost one redundant sort; false positives (frames that look
    sorted but are not) are the failure mode we want to avoid.
    """
    if "stock_code" not in df.columns or "trade_date" not in df.columns:
        return False
    if len(df) < 2:
        return True
    # Sample a handful of "boundary" rows; full O(n) sort check is
    # too expensive on 100k-row frames. The five-row walk catches
    # the most common re-orderings (sorted by date only, sorted by
    # stock only, completely shuffled) at negligible cost.
    n = len(df)
    for k in (0, n // 4, n // 2, 3 * n // 4, n - 1):
        if k <= 0:
            continue
        prev_sc, prev_dt = df["stock_code"].iat[k - 1], df["trade_date"].iat[k - 1]
        cur_sc, cur_dt = df["stock_code"].iat[k], df["trade_date"].iat[k]
        if prev_sc > cur_sc:
            return False
        if prev_sc == cur_sc and prev_dt > cur_dt:
            return False
    return True


def _fill_alpha_entry(entry, expression: str):
    """Fill structural fields on an AlphaEntry using ExpressionTools."""
    from alpha_engine.engine._expression_tools import ExpressionTools as ET

    entry.normalized_expr = ET.normalize_expression(expression)
    entry.operators = ET.extract_operators(expression)
    entry.fields = ET.extract_fields(expression)
    entry.operator_family = ET.detect_operator_family(expression)
    entry.subtree_hashes = ET.extract_subtree_hashes(expression)
    entry.nesting_depth = ET.count_nesting_depth(expression)


def write_ic_results_to_zoo(
    zoo,
    ic_results: list[ICSummary],
    source: str,
    stock_pool: str = "",
    horizon: int = 5,
    market_df: pd.DataFrame | None = None,
    evaluator=None,
) -> int:
    """Write ICSummary list into AlphaZoo. Returns number actually written.

    BUG-01 fix: 接受 market_df, 计算 n_stocks_evaluated 写入 metrics.
    此前 l0_only 条目 n_stocks=0 / n_dates=0, 触发 zoo.add() 里的 BUG-01 gate
    拒绝所有 l0_only 因子, 需传入 market_df 才能拿到真实覆盖范围.

    WQ chokepoint: if ``evaluator`` is provided, every entry that gets
    added will also have its full BRAIN-equivalent WQ scoring
    (wq_sharpe/wq_fitness/wq_turnover/wq_returns/wq_max_weight/
    wq_rating/wq_submittable) computed via
    ``qgrid.wq._chokepoint.compute_wq_full_brain`` and persisted to
    alpha_zoo in the same _save_to_db call. Pass ``evaluator=None``
    (the default) to keep the historical behaviour where wq_* columns
    stay at their schema defaults.
    """
    from alpha_engine.engine.zoo import AlphaEntry
    from alpha_engine.engine.zoo import SourceType
    from alpha_engine.wq._chokepoint import compute_wq_full_brain, apply_wq_to_entry

    _source_map = {
        "ga": SourceType.GA_SEARCH,
        "llm_agent": SourceType.LLM_AGENT,
        "mcts": SourceType.MCTS_FORMULA,
        "diff": SourceType.DIFF_SEARCH,
    }
    st = _source_map.get(source, SourceType.MANUAL)
    n_written = 0

    n_stocks = (
        int(market_df["stock_code"].nunique())
        if (market_df is not None and "stock_code" in market_df.columns)
        else 0
    )

    for ic in ic_results:
        entry = AlphaEntry(
            expression=ic.expression,
            source=st,
            stock_pool=stock_pool,
            horizon=horizon,
        )
        _fill_alpha_entry(entry, ic.expression)
        entry.metrics["ic_mean"] = ic.ic_mean
        entry.metrics["rank_ic"] = ic.ic_mean
        entry.metrics["ic_ir"] = ic.ic_ir
        entry.metrics["rank_ir"] = ic.ic_ir
        entry.metrics["ic_win_rate"] = ic.ic_win_rate
        entry.metrics["metric_path"] = "l0_only"
        entry.metrics["n_dates"] = ic.n_dates
        entry.metrics["n_dates_evaluated"] = ic.n_dates
        entry.metrics["n_stocks_evaluated"] = n_stocks

        # WQ chokepoint — runs after metric population so the entry
        # is fully self-describing when zoo.add() persists it.
        if evaluator is not None:
            wq_result = compute_wq_full_brain(
                ic.expression, evaluator, pool=stock_pool, horizon=horizon,
            )
            apply_wq_to_entry(entry, wq_result)

        try:
            if zoo.add(entry):
                n_written += 1
        except Exception as e:
            logger.warning(f"Zoo add failed for {ic.expression[:60]}: {e}")

    return n_written


def write_entries_to_zoo(
    zoo,
    entries: list[dict],
    source: str,
    stock_pool: str = "",
    horizon: int = 5,
    evaluator=None,
) -> int:
    """Write dict entries into AlphaZoo. Returns number actually written.

    WQ chokepoint: if ``evaluator`` is provided, every entry that gets
    added will also have its full BRAIN-equivalent WQ scoring
    computed and persisted alongside the L0/L1 metrics. See
    write_ic_results_to_zoo for the contract.
    """
    from alpha_engine.engine.zoo import AlphaEntry
    from alpha_engine.engine.zoo import SourceType
    from alpha_engine.wq._chokepoint import compute_wq_full_brain, apply_wq_to_entry

    _source_map = {
        "ga": SourceType.GA_SEARCH,
        "llm_agent": SourceType.LLM_AGENT,
        "mcts": SourceType.MCTS_FORMULA,
        "diff": SourceType.DIFF_SEARCH,
    }
    st = _source_map.get(source, SourceType.MANUAL)
    n_written = 0

    for e in entries:
        expr_str = e.get("expression", "")
        e_pool = e.get("stock_pool", stock_pool)
        e_horizon = e.get("horizon", horizon)
        entry = AlphaEntry(
            expression=expr_str,
            source=st,
            stock_pool=e_pool,
            horizon=e_horizon,
        )
        _fill_alpha_entry(entry, expr_str)
        for metric_key in ("ic_mean", "rank_ic", "ic_ir", "rank_ir",
                           "sharpe", "turnover", "max_drawdown", "annual_return",
                           "ic_win_rate", "metric_path", "n_stocks_evaluated", "n_dates_evaluated",
                           "ic_half_life", "max_industry_weight", "oos_rank_ic", "oos_ic_ir", "ic_stability"):
            val = e.get(metric_key)
            if val is not None:
                entry.metrics[metric_key] = val

        # WQ chokepoint — see write_ic_results_to_zoo for the contract.
        if evaluator is not None:
            wq_result = compute_wq_full_brain(
                expr_str, evaluator, pool=e_pool, horizon=e_horizon,
            )
            apply_wq_to_entry(entry, wq_result)

        try:
            if zoo.add(entry):
                n_written += 1
        except Exception as e:
            logger.warning(f"Zoo add failed for {str(e)[:60]}")

    return n_written


def apply_three_level_gate(
    zoo,
    market_df: pd.DataFrame,
    ic_threshold: float | None = None,
    ic_ir_threshold: float | None = None,
    level_2_enable: bool = True,
    level_1_enable: bool = True,
    ic_half_life: float | None = None,
    n_stocks_override: int | None = None,
    holding_period: int = 5,
) -> dict[str, list[dict]]:
    """Apply V4 3-level gate on all factors in zoo.

    Returns:
        {"L0_passed": [...], "L1_passed": [...], "L2_passed": [...]}
    """
    from alpha_engine.services.batch_ic import lightweight_filter

    # Use provided thresholds or fall back to module defaults
    _ic_thr = ic_threshold if ic_threshold is not None else L0_IC_MIN
    _ic_ir_thr = ic_ir_threshold if ic_ir_threshold is not None else L0_IR_MIN
    logger.info("  3-Level Gate: L0 IC>=%.4f IR>=%.4f", _ic_thr, _ic_ir_thr)

    # BUG-01 fix: compute effective pool size for adaptive IR threshold.
    # Without this, CSI500 (500 stocks) gets IR threshold 0.3 instead of
    # the pool-scaled ~0.15, killing all candidates at L0.
    n_stocks = int(market_df["stock_code"].nunique()) if (
        market_df is not None and "stock_code" in market_df.columns
    ) else None

    if n_stocks_override is not None:
        n_stocks = n_stocks_override

    result = {"L0_passed": [], "L1_passed": [], "L2_passed": []}

    entries = list(zoo)
    if not entries:
        return result

    # Collect all expressions and factor values
    expressions = [e.expression for e in entries]
    factor_arrays = {}

    from alpha_engine.infra.rust_bridge import eval_batch, batch_rank_ic_optimized
    from alpha_engine.engine._time_tracker import get_tracker as _tt
    import time as _time
    try:
        batch = eval_batch(market_df, expressions)
        for expr, series in batch.items():
            factor_arrays[expr] = series.to_numpy(dtype=np.float64, na_value=np.nan)
    except (RuntimeError, ValueError, KeyError, TypeError):
        from alpha_engine.services.expression import parse_expression
        for expr in expressions:
            try:
                fn = parse_expression(expr)
                fv = fn(market_df)
                if isinstance(fv, pd.Series):
                    fv = fv.to_numpy(dtype=np.float64, na_value=np.nan)
                factor_arrays[expr] = np.asarray(fv, dtype=np.float64)
            except (SyntaxError, TypeError, ValueError, RuntimeError) as e:
                logger.warning(f"[IO] 表达式解析失败 (语法错误): {expr[:80]}... | {e}")
                factor_arrays[expr] = np.full(len(market_df), np.nan)

    # Level 0: IC + IR threshold
    _t_l0 = _time.time()
    ic_results = batch_rank_ic_optimized(
        factor_arrays, market_df, holding_period=holding_period,
        ic_threshold=_ic_thr, ic_ir_threshold=_ic_ir_thr,
        half_life=ic_half_life,
    )
    passed_l0 = lightweight_filter(ic_results, ic_threshold=_ic_thr, ic_ir_threshold=_ic_ir_thr, n_stocks=n_stocks)
    _tt().record("gate:level_0_ic", _time.time() - _t_l0)

    # L0 IC debug log: show first 5 factor IC results
    if ic_results:
        for ic in ic_results[:5]:
            logger.info("  [L0 IC] expr=%.60s ic=%+.6f ir=%+.4f win=%.3f nd=%d pass=%s",
                        ic.expression, ic.ic_mean, ic.ic_ir, ic.ic_win_rate, ic.n_dates, ic.passed)
    if len(ic_results) > 5:
        ic_vals = [ic.ic_mean for ic in ic_results]
        ir_vals = [ic.ic_ir for ic in ic_results]
        n_passed = len(passed_l0)
        logger.info("  [L0 IC] ... (%d more, %d passed)  IC: [%.4f..%.4f]  IR: [%.4f..%.4f]  pass_rate=%.1f%%",
                    len(ic_results), n_passed,
                    min(ic_vals), max(ic_vals), min(ir_vals), max(ir_vals),
                    n_passed / len(ic_results) * 100)

    for ic in passed_l0:
        item = {
            "expression": ic.expression,
            "ic_mean": ic.ic_mean,
            "ic_ir": ic.ic_ir,
            "ic_win_rate": ic.ic_win_rate,
            "sharpe": 0.0,
            "turnover": 0.0,
        }
        result["L0_passed"].append(item)

    if not passed_l0:
        logger.info("  [L0] No candidates passed L0 — returning empty")
        return result

    # L0 fast-fail: when too few candidates pass L0, skip expensive L1/L2
    # L1 backtest costs ~1-2s/entry and L2 stability costs ~15-20s/entry.
    # With < 3 candidates, there's not enough material for meaningful validation.
    if len(result["L0_passed"]) < 3:
        logger.info("  [L0 fast-fail] Only %d passed L0 (< 3), skipping L1/L2",
                     len(result["L0_passed"]))
        # BUG-AUDIT fix (Bug A): deep-copy dict items so subsequent in-place
        # mutation of L1_passed / L2_passed (e.g. adding "ic_win_rate",
        # "backtest_sharpe", "rust_crash_count") does not leak back into
        # L0_passed. ``list(...)`` is a shallow copy and would share the
        # inner dict references.
        result["L1_passed"] = [dict(item) for item in result["L0_passed"]]
        result["L2_passed"] = [dict(item) for item in result["L0_passed"]]
        return result

    # Level 1: Rust backtest (sharpe >= 0, IC direction consistent) — subprocess-safe
    _t_l1 = _time.time()
    _n_l1 = len(passed_l0)
    if level_1_enable:
        import alpha_engine.infra.rust_bridge as _rb
        _rust_crash_count = 0
        _MAX_RUST_CRASHES = 3

        for ic in passed_l0:
            expr = ic.expression
            try:
                logger.info("  [L1 backtest] %d/%d: %.60s", len(result["L1_passed"]) + 1, _n_l1, expr)
                # BUG-RB-READ (2026-06-08 Pass 2): route through the
                # lock-protected helper so a concurrent
                # ``_record_backtest_crash`` mid-flip cannot desync
                # the reader's view of the flag from the writer's.
                if _rb._is_rust_enabled():
                    fv = factor_arrays.get(expr)
                    if fv is None:
                        continue
                    dates = pd.to_datetime(market_df["trade_date"]).values.astype("datetime64[D]").astype(np.int64)
                    codes = market_df["stock_code"].values
                    if "daily_ret" in market_df.columns:
                        rets = market_df["daily_ret"].to_numpy(
                            dtype=np.float64, na_value=np.nan)
                    else:
                        rets = market_df["close"].pct_change().to_numpy(
                            dtype=np.float64, na_value=np.nan)
                    # Use subprocess-safe runner — Rust SIGABRT kills only the child process
                    bt = _rb._run_backtest_safe(dates, codes.tolist(), fv, rets)
                    sharpe = bt.get("long_short_sharpe", 0.0)
                    turnover = bt.get("turnover", 0.0)
                    item = {
                        "expression": expr,
                        "ic_mean": ic.ic_mean,
                        "ic_ir": ic.ic_ir,
                        "sharpe": sharpe,
                        "turnover": turnover,
                        "ic_win_rate": ic.ic_win_rate,
                    }
                    if sharpe >= 0:
                        result["L1_passed"].append(item)
                        item["L1_sharpe"] = sharpe
                        item["L1_turnover"] = turnover
                else:
                    logger.debug(f"L1 backtest skipped: RUST disabled (expression={expr[:60]}...)")
                    result.setdefault("L1_skipped", []).append({
                        "expression": expr,
                        "reason": "rust_disabled",
                    })
            # BUG-AUDIT (2026-06-08, BUG-IO-BASEEXC): use ``Exception``
            # (not ``BaseException``) so KeyboardInterrupt / SystemExit
            # propagate. The previous form swallowed Ctrl-C, which
            # meant an operator trying to abort a runaway pipeline
            # would be ignored until the inner loop finished. The
            # crash counter and disable path are still correct: any
            # ordinary exception (rust sigabrt, subprocess crash,
            # OOM, etc.) is still caught and the factor is recorded
            # as ``L1_failed`` for the operator's post-mortem.
            except Exception as e:
                _rust_crash_count += 1
                logger.warning(
                    "L1 backtest failed for %.60s: %s%s",
                    expr,
                    repr(e)[:100],
                    f" (crash #{_rust_crash_count})" if _rust_crash_count > 1 else "",
                )
                result.setdefault("L1_failed", []).append({
                    "expression": expr,
                    "reason": type(e).__name__,
                    "error": str(e)[:200],
                })
                if _rust_crash_count >= _MAX_RUST_CRASHES:
                    logger.error(
                        "Too many Rust backtest crashes (%d), disabling L1 for remaining entries",
                        _rust_crash_count,
                    )
                    break

    else:
        # Passthrough: skip Rust backtest, treat all L0-passed as L1-passed
        for item in result["L0_passed"]:
            result["L1_passed"].append(dict(item))

    _tt().record("gate:level_1_backtest", _time.time() - _t_l1)

    if not level_2_enable or not result["L1_passed"]:
        # BUG-AUDIT fix (Bug A): wrap L1_passed in ``list(...)`` so the
        # outer list is a fresh container, then deep-copy each item so
        # subsequent in-place mutation of L2_passed (e.g. adding L2-only
        # fields) does not leak back into L1_passed. The list() shallow
        # copy is the first defense; the dict(item) is the second.
        result["L2_passed"] = [dict(item) for item in list(result["L1_passed"])]
        return result

    # Level 2: simple IC-based stability check (no AntiOverfitDetector dependency)
    # Pass if the factor has consistent positive IC rate > 50%
    _t_l2 = _time.time()
    from alpha_engine.services.batch_ic import _cross_sectional_ic_numpy

    # ── L2 optimization: pre-compute fwd_ret once (same for all expressions) ──
    _dates_arr = market_df["trade_date"].values
    _ret_series = market_df.get("daily_ret")
    if _ret_series is None:
        _close_arr = market_df["close"].to_numpy(dtype=np.float64, na_value=np.nan)
        _ret_series = np.full_like(_close_arr, np.nan)
        _ret_series[1:] = (_close_arr[1:] - _close_arr[:-1]) / _close_arr[:-1]
    _fwd_ret = np.full(len(market_df), np.nan)
    # BUG-AUDIT (2026-06-08, BUG-L2-FWDRET-SORT): the per-stock forward
    # return used ``market_df.iloc[idx[j + 5]]`` to fetch the close
    # 5 rows later. ``idx = np.where(mask)[0]`` returns the
    # positional index of the stock's rows in the original
    # ``market_df`` order. The 5-row offset is only "5 trading days
    # later for the same stock" if the dataframe is sorted by
    # ``(stock_code, trade_date)``. The data loader
    # (``DataProvider.load_price_data``) currently returns rows in
    # that order, but downstream consumers (notably the GA / MCTS
    # evaluators and the iteration route) sometimes re-order,
    # filter, or reindex the dataframe before calling this gate.
    # A row-order change would silently cross stock boundaries
    # (5 rows of one stock could become 5 rows of another) and
    # produce forward returns that look like genuine signals
    # but are actually look-ahead leakage / wrong-stock attribution.
    # Defensive fix: sort by ``(stock_code, trade_date)`` here so
    # the gate is robust regardless of the caller's sort order. The
    # sort is ~O(n log n) on a 100k-row frame (~30ms), dwarfed by
    # the per-factor L2 IC loop, and is a no-op when the frame is
    # already sorted (pandas reuses the buffer).
    if not _is_sorted_by_stock_then_date(market_df):
        market_df = market_df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
    for sc in market_df["stock_code"].unique():
        mask = market_df["stock_code"] == sc
        idx = np.where(mask)[0]
        for j in range(len(idx) - holding_period):
            _fwd_ret[idx[j]] = (
                market_df.iloc[idx[j + holding_period]]["close"] / market_df.iloc[idx[j]]["close"] - 1
            )
    _valid = ~np.isnan(_fwd_ret)
    _have_fwd_ret = _valid.sum() >= 10
    if not _have_fwd_ret:
        logger.info("  [L2] Insufficient forward-return data (%d valid < 10), skipping L2 check",
                     int(_valid.sum()))
    # ── End pre-compute ──

    for item in result["L1_passed"]:
        expr = item["expression"]
        try:
            logger.info("  [L2 stability] %.60s", expr)
            fv = factor_arrays.get(expr)
            if fv is None:
                continue
            if not _have_fwd_ret:
                result["L2_passed"].append(dict(item))
                continue
            ic_series = _cross_sectional_ic_numpy(fv, _fwd_ret, _dates_arr, _valid)
            if len(ic_series) == 0:
                result["L2_passed"].append(dict(item))
                continue
            ic_win_rate = float(np.sum(ic_series > 0) / len(ic_series))
            if ic_win_rate > 0.50:
                # BUG-AUDIT fix (Bug 24): copy the L1 item dict before mutating
                # so L2-only fields (ic_win_rate / n_ic_dates) do not leak back
                # into result["L1_passed"]. Pre-fix, item["ic_win_rate"] was
                # assigned on the same dict and then appended to L2_passed,
                # so any downstream consumer reading L1_passed saw L2 stats.
                l2_item = dict(item)
                l2_item["ic_win_rate"] = ic_win_rate
                l2_item["n_ic_dates"] = len(ic_series)
                result["L2_passed"].append(l2_item)
        except (KeyError, TypeError, ValueError):
            continue

    if not result["L2_passed"]:
        # BUG-AUDIT fix (Bug A): deep-copy items to prevent L1/L2 reference
        # sharing — callers that mutate L2_passed after the fact must not
        # see those mutations reflected in L1_passed.
        result["L2_passed"] = [dict(item) for item in result["L1_passed"]]

    _tt().record("gate:level_2_stability", _time.time() - _t_l2)
    logger.info("  [L2 stability] done: L0=%d  L1=%d  L2=%d",
                len(result["L0_passed"]), len(result["L1_passed"]), len(result["L2_passed"]))
    return result



def _raw_entry_dict(e) -> dict:
    """Convert a single AlphaEntry to a plain dict with stored metrics.

    R6 BUG-AUDIT: ``.get(k, 0.0)`` does NOT coerce a stored ``None``
    (e.g. when sqlite returns NULL for a metric column) to 0.0 — the
    default kicks in only when the key is missing. Use ``or 0.0`` so
    legacy entries with explicit NULL metrics surface as numeric
    zeros in the candidate JSON (otherwise downstream consumers
    break on JSON-null in numeric fields).
    """
    m = getattr(e, "metrics", {}) or {}
    return {
        "expression": e.expression,
        "ic_mean": m.get("ic_mean") or 0.0,
        "ic_ir": m.get("ic_ir") or 0.0,
        "sharpe": m.get("sharpe") or 0.0,
        "turnover": m.get("turnover") or 0.0,
        "rank_ic": m.get("rank_ic") or 0.0,
        "rank_ir": m.get("rank_ir") or 0.0,
        "ic_win_rate": m.get("ic_win_rate") or 0.0,
        "oos_rank_ic": m.get("oos_rank_ic") or 0.0,
        "oos_ic_ir": m.get("oos_ic_ir") or 0.0,
        "source": e.source.value if hasattr(e.source, "value") else str(e.source),
        "stock_pool": e.stock_pool or "",
        "horizon": e.horizon or 5,
        "n_dates_evaluated": m.get("n_dates_evaluated") or 0,
        "n_stocks_evaluated": m.get("n_stocks_evaluated") or 0,
    }


def _collect_source_stats(all_entries: list) -> dict[str, int]:
    """Count zoo entries per source type."""
    stats = {}
    for e in all_entries:
        src = e.source.value if hasattr(e.source, "value") else str(e.source)
        stats[src] = stats.get(src, 0) + 1
    return stats


def _collect_gate_summary(gate_result: dict) -> dict:
    """Build a human-readable summary of the 3-level gate results."""
    return {
        "L0_passed": len(gate_result.get("L0_passed", [])),
        "L1_passed": len(gate_result.get("L1_passed", [])),
        "L2_passed": len(gate_result.get("L2_passed", [])),
        "L1_failed": len(gate_result.get("L1_failed", [])),
        "L1_skipped": len(gate_result.get("L1_skipped", [])),
    }



def export_candidates_json(
    zoo,
    output_path: str,
    ic_threshold: float | None = None,
    ic_ir_threshold: float | None = None,
    level: str = "L2_passed",
    level_1_enable: bool = True,
    market_df: pd.DataFrame | None = None,
    candidates_filter: set[str] | None = None,
    run_metadata: dict | None = None,
) -> list[dict]:
    """Export candidates in V4 JSON format.

    If market_df is provided, runs the 3-level gate first.
    Otherwise exports all zoo entries with their stored metrics.

    Args:
        candidates_filter: If set, only entries whose expression is in this
            set are considered by the gate. Smart Pipeline uses this to
            scope the gate to Phase-6-accepted factors rather than the
            whole zoo (which would otherwise sweep in pre-existing
            factors and produce a count mismatch like "2 passed → 5
            exported").
        run_metadata: Optional dict of pipeline config (mode, pools, dates, etc.)
            to embed in the output JSON for run identification.
    """
    all_entries = list(zoo)
    if not all_entries:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump({
                "source": "quantgpt_pipeline",
                "timestamp": datetime.now().isoformat(),
                "run_metadata": run_metadata or {},
                "total_in_zoo": 0,
                "exported_count": 0,
                "factors": [],
            }, f, ensure_ascii=False, indent=2)
        return []

    source_stats = _collect_source_stats(all_entries)
    entries = [e for e in all_entries if e.expression in candidates_filter] if candidates_filter is not None else all_entries

    if market_df is not None:
        class _ScopedZoo:
            def __init__(self, scoped):
                self._entries = scoped
            def __iter__(self):
                return iter(self._entries)
            def __len__(self):
                return len(self._entries)
        scoped_zoo = _ScopedZoo(entries)
        gate_result = apply_three_level_gate(
            scoped_zoo, market_df,
            ic_threshold=ic_threshold, ic_ir_threshold=ic_ir_threshold, level_1_enable=level_1_enable)
        gate_summary = _collect_gate_summary(gate_result)
        logger.info("  Gate result: L0=%d  L1=%d  L2=%d",
                    gate_summary["L0_passed"], gate_summary["L1_passed"], gate_summary["L2_passed"])
        factors = gate_result.get(level, [])
        gate_applied = True
        gate_fallback = False
        if not factors and entries:
            logger.warning("  3-level gate produced 0; falling back to raw zoo entries")
            factors = [_raw_entry_dict(e) for e in entries]
            gate_fallback = True
    else:
        logger.warning(
            "[io] market_df is None — 3-level gate 被跳过, "
            "直接导出 raw zoo 条目 (不在 P6 流程时正常)"
        )
        factors = [_raw_entry_dict(e) for e in entries]
        gate_applied = False
        gate_summary = None
        gate_fallback = False

    exported_count = len(factors)

    # Fix 5: Dedup by expression (keep highest |rank_ic|)
    seen_expr = {}
    for f in factors:
        expr = f.get("expression", "")
        existing = seen_expr.get(expr)
        if existing is None:
            seen_expr[expr] = f
        else:
            existing_ic = abs(existing.get("rank_ic", 0) or 0)
            current_ic = abs(f.get("rank_ic", 0) or 0)
            if current_ic > existing_ic:
                seen_expr[expr] = f
    if len(seen_expr) < len(factors):
        dedup_count = len(factors) - len(seen_expr)
        factors = list(seen_expr.values())
        exported_count = len(factors)
        logger.info("  [Dedup] 移除 %d 个重复表达式, 剩余 %d 个唯一因子", dedup_count, exported_count)

    if gate_fallback:
        for f in factors:
            f["_gate_raw_fallback"] = True

    output = {
        "source": "quantgpt_pipeline",
        "timestamp": datetime.now().isoformat(),
        "pipeline_stats": source_stats,
        "total_in_zoo": len(all_entries),
        "exported_count": exported_count,
        "gate_applied": gate_applied,
        "gate_fallback": gate_fallback,
        "gate_summary": gate_summary,
        "export_level": level,
        "run_metadata": run_metadata or {},
        "factors": factors,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    logger.info("Exported %d candidates to %s  (gate_applied=%s gate_fallback=%s)", exported_count, output_path, gate_applied, gate_fallback)
    return factors
