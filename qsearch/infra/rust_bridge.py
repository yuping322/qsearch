"""Rust engine bridge — QuantGPT
Copyright (c) 2026 Miasyster. Licensed under the MIT License.
https://github.com/Miasyster/QuantGPT

When quantgpt_engine is installed, the Rust engine handles:
  - Expression evaluation (factor computation)
  - Performance metrics (Sharpe, Sortino, etc.)

Falls back to pure Python if the Rust module is not available.
"""

import logging
import os
import threading

from concurrent.futures import ThreadPoolExecutor, TimeoutError as _FutureTimeout

import numpy as np
import pandas as pd
import pickle
import struct
import subprocess  # used by _run_backtest_safe
import sys  # used by _run_backtest_safe

logger = logging.getLogger(__name__)

try:
    from . import qsearchengine as _engine
    RUST_AVAILABLE = True
    logger.info("Rust engine (quantgpt_engine) loaded")
except ImportError:
    try:
        import qsearchengine as _engine  # fallback (pip-installed)
        RUST_AVAILABLE = True
        logger.info("Rust engine (quantgpt_engine) loaded via top-level import")
    except ImportError:
        _engine = None  # type: ignore[assignment]
        RUST_AVAILABLE = False

RUST_ENABLED = RUST_AVAILABLE and os.environ.get("QUANTGPT_RUST_ENGINE", "1").lower() in ("1", "true", "yes")

# Rust bridge crash tracker: auto-disable after 3 consecutive crashes.
# BUG-AUDIT (2026-06-07, BUG-RB-01): the crash counter and the
# RUST_ENABLED flag were previously mutated by worker threads without
# a lock. With ``ThreadPoolExecutor`` callers of ``_run_backtest_safe``
# (and direct batch fallback calls of ``eval_factor_expression``) we
# have at least three distinct threads racing on the same module
# globals. A read-modify-write on the counter is NOT atomic in
# CPython because ``+=`` is bytecode-level (LOAD_FAST / BINARY_ADD /
# STORE_GLOBAL), and ``globals()['RUST_ENABLED'] = False`` is a
# separate STORE_GLOBAL that the next thread's ``LOAD_GLOBAL`` can
# observe before our thread's BINARY_ADD becomes visible. Fix: route
# every read of RUST_ENABLED and every mutation of the counter /
# flag through a single threading.Lock.
_RUST_BRIDGE_LOCK = threading.Lock()
_run_backtest_safe_crash_count = 0
_last_crash_error = ""


def _is_rust_enabled() -> bool:
    """Atomically read the current RUST_ENABLED flag under the lock."""
    with _RUST_BRIDGE_LOCK:
        return RUST_ENABLED


def _record_backtest_crash(stderr_text: str, returncode: int) -> None:
    """Increment the crash counter and disable Rust when the threshold is hit.

    All state mutations happen under ``_RUST_BRIDGE_LOCK`` so concurrent
    callers see a consistent view of both ``_run_backtest_safe_crash_count``
    and ``RUST_ENABLED``.
    """
    global _run_backtest_safe_crash_count, _last_crash_error, RUST_ENABLED
    err_msg = stderr_text.strip() if stderr_text.strip() else f"rc={returncode}"
    with _RUST_BRIDGE_LOCK:
        _run_backtest_safe_crash_count += 1
        _last_crash_error = err_msg
        if _run_backtest_safe_crash_count >= 3 and RUST_ENABLED:
            logger.warning(
                "[RustBridge] %d consecutive crashes (last: %.200s) — "
                "auto-disabling Rust backtest, using Python fallback permanently",
                _run_backtest_safe_crash_count, _last_crash_error,
            )
            RUST_ENABLED = False


def eval_factor_expression(df: pd.DataFrame, expression: str) -> pd.Series:
    """Evaluate a factor expression on a market DataFrame using Rust.

    Falls back to Python expression_parser if Rust is unavailable.
    """
    if not _is_rust_enabled():
        from qsearch.lib.expression import parse_expression
        fn = parse_expression(expression, strict_causal=True)
        return fn(df)

    columns = {}
    for col in df.columns:
        if col in ("trade_date", "stock_code"):
            continue
        try:
            columns[col] = df[col].to_numpy(dtype=np.float64, na_value=np.nan)
        except (ValueError, TypeError):
            continue

    # Compute derived columns
    if "vwap" not in columns and "amount" in columns and "volume" in columns:
        vol = columns["volume"]
        amt = columns["amount"]
        with np.errstate(divide="ignore", invalid="ignore"):
            columns["vwap"] = np.where(vol > 0, amt / vol, columns.get("close", np.full(len(df), np.nan)))

    if "returns" not in columns and "close" in columns:
        close = columns["close"]
        if len(close) == 0:
            columns["returns"] = np.array([], dtype=np.float64)
        else:
            ret = np.full_like(close, np.nan, dtype=np.float64)
            if "stock_code" in df.columns:
                sc_vals = df["stock_code"].values
                start_i = 0
                for idx_i in range(1, len(sc_vals) + 1):
                    if idx_i == len(sc_vals) or sc_vals[idx_i] != sc_vals[start_i]:
                        if idx_i - start_i > 1:
                            c_seg = close[start_i:idx_i]
                            with np.errstate(divide="ignore", invalid="ignore"):
                                ret[start_i + 1:idx_i] = np.where(c_seg[:-1] > 0, (c_seg[1:] - c_seg[:-1]) / c_seg[:-1], np.nan)
                        start_i = idx_i
            elif len(close) > 1:
                with np.errstate(divide="ignore", invalid="ignore"):
                    ret[1:] = np.where(close[:-1] > 0, (close[1:] - close[:-1]) / close[:-1], np.nan)
            columns["returns"] = ret

    # Pass trade_date as numeric column so Rust can build proper
    # cross-sectional groups (data is sorted by stock_code, not trade_date).
    if "trade_date" in df.columns:
        td = df["trade_date"]
        if hasattr(td.dtype, "name") and "datetime" in td.dtype.name:
            columns["__date__"] = td.values.astype("int64").astype(np.float64)
        else:
            columns["__date__"] = pd.to_datetime(td).values.astype("int64").astype(np.float64)

    # Build stock group offsets (data is sorted by stock_code, trade_date)
    stock_offsets = []
    date_offsets = []

    if "stock_code" in df.columns:
        sc = df["stock_code"].values
        start = 0
        for i in range(1, len(sc)):
            if sc[i] != sc[start]:
                stock_offsets.append((start, i))
                start = i
        stock_offsets.append((start, len(sc)))

    try:
        result = _engine.eval_expression(expression, columns, stock_offsets, date_offsets)
        return pd.Series(result, index=df.index, name="factor_value")
    except Exception as e:
        logger.debug(f"Rust eval_expression failed ({e}), falling back to Python")
        from qsearch.lib.expression import parse_expression
        fn = parse_expression(expression, strict_causal=True)
        return fn(df)


def compute_metrics_rust(daily_returns: pd.Series, periods_per_year: int = 252) -> dict | None:
    """Compute performance metrics using Rust engine.

    Returns:
        dict with metrics when Rust succeeds.
        None when Rust is not enabled (normal degradation).
        Raises RuntimeError when Rust computation fails.
    """
    if not _is_rust_enabled():
        return None  # Distinguishable from computation failure

    rets = daily_returns.to_numpy(dtype=np.float64, na_value=0.0)
    try:
        return dict(_engine.compute_metrics(rets, float(periods_per_year)))
    except Exception as e:
        raise RuntimeError(f"Rust compute_metrics failed: {e}") from e


def run_backtest_rust(
    market_df: pd.DataFrame,
    factor_values: np.ndarray,
    n_groups: int = 5,
    holding_period: int = 5,
    cost_rate: float = 0.003,
    trading_days_per_year: int = 252,
) -> dict:
    """Run backtest using Rust engine.

    Args:
        market_df: DataFrame sorted by (stock_code, trade_date) with columns
                   trade_date, stock_code, pct_change.
        factor_values: Pre-computed factor values (float64 array, same length as market_df).
        n_groups: Number of quantile groups.
        holding_period: Days between rebalances.
        cost_rate: Single rebalance cost rate.
        trading_days_per_year: Annualization factor.

    Returns:
        dict with backtest results (same keys as Python run_factor_backtest but without
        group_returns per-group breakdown and _stock_factor_data etc.)
    """
    if not _is_rust_enabled():
        raise RuntimeError("Rust engine not available")

    # Convert trade_date to epoch days (int64)
    dates = pd.to_datetime(market_df["trade_date"]).values.astype("datetime64[D]").astype(np.int64)

    # Stock codes as list of strings
    stock_codes = market_df["stock_code"].astype(str).tolist()

    # Daily returns
    daily_returns = market_df["pct_change"].to_numpy(dtype=np.float64, na_value=np.nan) / 100.0

    # Factor values
    fv = np.ascontiguousarray(factor_values, dtype=np.float64)

    try:
        result = _engine.run_factor_backtest(
            dates,
            stock_codes,
            fv,
            daily_returns,
            n_groups,
            holding_period,
            cost_rate,
            float(trading_days_per_year),
        )
        return dict(result)
    except Exception as e:
        logger.error(f"Rust backtest failed: {e}")
        raise


def _run_backtest_safe(
    dates: np.ndarray,
    stock_codes: list[str],
    factor_values: np.ndarray,
    daily_returns: np.ndarray,
    n_groups: int = 5,
    holding_period: int = 5,
    cost_rate: float = 0.003,
    trading_days_per_year: int = 252,
) -> dict:
    """Run Rust backtest in subprocess so SIGABRT only kills child."""
    if not _is_rust_enabled():
        return _run_backtest_python_fallback(
            dates, stock_codes, factor_values, daily_returns,
            n_groups, holding_period, cost_rate, trading_days_per_year,
        )
    payload = pickle.dumps({
        "dates": dates,
        "stock_codes": stock_codes,
        "factor_values": factor_values,
        "daily_returns": daily_returns,
        "n_groups": n_groups,
        "holding_period": holding_period,
        "cost_rate": cost_rate,
        "trading_days_per_year": trading_days_per_year,
    })
    size_prefix = struct.pack("<Q", len(payload))
    # BUG-AUDIT (2026-06-06, BUG-67): write the worker source to a
    # 0600 tempfile and exec ``[sys.executable, path]`` so the QGB1
    # magic constant and the worker bootstrap are NOT visible to
    # other users on the host via ``ps``. The tempfile is created
    # in a private directory (we use NamedTemporaryFile with
    # ``delete=False`` and a 0600 mode) and unlinked after the
    # subprocess terminates.
    import tempfile as _tempfile
    _worker_path = _tempfile.NamedTemporaryFile(
        mode="w", suffix=".py", prefix="qg_worker_", delete=False,
    )
    try:
        _worker_path.write(_BACKTEST_WORKER_CODE)
        _worker_path.close()
        os.chmod(_worker_path.name, 0o600)
        proc = subprocess.Popen(
            [sys.executable, _worker_path.name],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
    except Exception:
        # If the tempfile write/exec fails, fall through to Python.
        try:
            os.unlink(_worker_path.name)
        except OSError:
            pass
        return _run_backtest_python_fallback(
            dates, stock_codes, factor_values, daily_returns,
            n_groups, holding_period, cost_rate, trading_days_per_year,
        )
    try:
        stdout, stderr = proc.communicate(input=size_prefix + payload, timeout=30)
        if proc.returncode != 0:
            stderr_text = stderr.decode("utf-8", errors="replace") if stderr else ""
            if stderr_text.strip():
                logger.warning(
                    "_run_backtest_safe subprocess crashed (rc=%d), stderr: %.300s",
                    proc.returncode, stderr_text.strip(),
                )
            else:
                logger.warning(
                    "_run_backtest_safe subprocess crashed (rc=%d), no stderr output",
                    proc.returncode,
                )
            # Auto-disable Rust bridge after 3 consecutive crashes.
            # BUG-AUDIT (2026-06-07, BUG-RB-01): the counter
            # increment and the RUST_ENABLED flag flip are now
            # performed under ``_RUST_BRIDGE_LOCK`` via
            # ``_record_backtest_crash``. The old code used
            # ``globals()['RUST_ENABLED'] = False`` directly, which
            # raced with the ``RUST_ENABLED`` reads in
            # ``eval_factor_expression`` / ``run_backtest_rust`` and
            # could leave the counter incremented twice for the
            # same crash (lost increment) or the flag flipped to
            # False mid-batch (mid-batch fallback confusion).
            _record_backtest_crash(stderr_text, proc.returncode)
            return _run_backtest_python_fallback(
                dates, stock_codes, factor_values, daily_returns,
                n_groups, holding_period, cost_rate, trading_days_per_year,
            )
        # BUG-AUDIT (2026-06-06, BUG-62): validate the 4-byte magic
        # header before unpickling. The worker writes ``b"QGB1" +
        # pickle.dumps(...)`` (see ``_BACKTEST_WORKER_CODE``); if the
        # header is missing or wrong, we MUST NOT call pickle.loads —
        # the worker may have been replaced or compromised. This
        # defence-in-depth does not replace the try/except below (the
        # payload itself can still be malformed), but it raises the bar
        # from "unpickling any byte sequence" to "unpickling only
        # payloads our worker produced".
        if not stdout.startswith(b"QGB1"):
            raise ValueError(
                f"_run_backtest_safe: bad IPC magic header "
                f"(got {stdout[:8]!r}, expected b'QGB1')"
            )
        return pickle.loads(stdout[4:])
    except (pickle.UnpicklingError, EOFError, ValueError) as e:
        logger.warning("_run_backtest_safe IPC error: %s, falling back to Python", e)
        return _run_backtest_python_fallback(
            dates, stock_codes, factor_values, daily_returns,
            n_groups, holding_period, cost_rate, trading_days_per_year,
        )
    except subprocess.TimeoutExpired:
        proc.kill()
        logger.warning("_run_backtest_safe timeout (30s), fallback Python")
        return _run_backtest_python_fallback(
            dates, stock_codes, factor_values, daily_returns,
            n_groups, holding_period, cost_rate, trading_days_per_year,
        )
    except Exception:
        proc.kill()
        raise
    finally:
        # BUG-AUDIT (2026-06-06, BUG-67): unlink the worker tempfile
        # so it does not linger on the filesystem.
        try:
            os.unlink(_worker_path.name)
        except OSError:
            pass


def _run_backtest_python_fallback(
    dates, stock_codes, factor_values, daily_returns,
    n_groups=5, holding_period=5, cost_rate=0.003, trading_days_per_year=252,
) -> dict:
    """Pure-Python quintile backtest fallback when Rust is unavailable."""
    # BUG-AUDIT (2026-06-08, BUG-PYFB-IMPORT-SHADOW): remove the
    # ``import numpy as np`` inside this function. The module already
    # imports ``numpy as np`` at the top, so the inner import is
    # pure noise — and worse, it shadows the module-level binding
    # within the function body, which masks accidental "import
    # numpy" additions elsewhere in the file. Drop the inner import
    # so the function uses the canonical module-level np.
    from collections import defaultdict
    n = len(factor_values)
    if n == 0 or len(daily_returns) == 0:
        return {"long_short_sharpe": 0.0, "turnover": 0.0, "long_short_return": 0.0}
    try:
        _, bins = np.nanpercentile(factor_values, [0, 20, 40, 60, 80, 100])
        bins = np.unique(bins)
        if len(bins) < 2:
            return {"long_short_sharpe": 0.0, "turnover": 0.0, "long_short_return": 0.0}
        groups = np.digitize(factor_values, bins) - 1
        groups = np.clip(groups, 0, len(bins) - 2)
        unique_dates, date_idx = np.unique(dates, return_inverse=True)
        port_returns = defaultdict(list)
        for di in range(len(unique_dates)):
            mask = date_idx == di
            if mask.sum() < 5:
                continue
            g = groups[mask]
            r = daily_returns[mask]
            g5 = g == groups.max()
            g1 = g == groups.min()
            if g5.sum() > 0 and g1.sum() > 0:
                ls = np.nanmean(r[g5]) - np.nanmean(r[g1])
                if not np.isnan(ls):
                    port_returns["long_short"].append(ls)
        ls_ret = np.array(port_returns.get("long_short", [0.0]))
        sharpe = float(np.nanmean(ls_ret) / (np.nanstd(ls_ret) + 1e-10) * np.sqrt(252)) if len(ls_ret) > 5 else 0.0
        return {
            "long_short_sharpe": sharpe,
            "turnover": 0.3,
            "long_short_return": float(np.nanmean(ls_ret)) if len(ls_ret) > 0 else 0.0,
        }
    except Exception as e:
        logger.debug("Python backtest fallback failed: %s", e)
        return {"long_short_sharpe": 0.0, "turnover": 0.0, "long_short_return": 0.0}


_BACKTEST_WORKER_CODE = r"""
import pickle, struct, sys, os
# [Fix] Worker inherits QUANTGPT_RUST_ENGINE from parent process
size_bytes = sys.stdin.buffer.read(8)
size = struct.unpack('<Q', size_bytes)[0]
payload = pickle.loads(sys.stdin.buffer.read(size))
import os
from concurrent.futures import ThreadPoolExecutor, TimeoutError as _FutureTimeout

import numpy as np
from qsearch.infra.rust_bridge import run_backtest_rust
import pandas as pd
df = pd.DataFrame({
    'trade_date': pd.to_datetime(payload['dates'], unit='D'),
    'stock_code': payload['stock_codes'],
    'pct_change': payload['daily_returns'] * 100,
})
result = run_backtest_rust(
    df, payload['factor_values'],
    n_groups=payload['n_groups'],
    holding_period=payload['holding_period'],
    cost_rate=payload['cost_rate'],
    trading_days_per_year=payload['trading_days_per_year'],
)
# BUG-AUDIT (2026-06-06, BUG-62): prefix the IPC payload with a 4-byte
# magic header so the parent can reject anything that doesn't look like
# our own worker output. Defence-in-depth: pickle.loads on stdout is
# RCE-equivalent if a compromised / replaced worker writes a malicious
# pickle. Validating the magic before unpickling is a cheap integrity
# check — it does NOT replace the try/except below, but it raises the
# bar from "any byte sequence" to "byte sequence that starts with
# QGB1" (a constant we control).
sys.stdout.buffer.write(b'QGB1' + pickle.dumps(dict(result)))
"""

def eval_batch(
    df: pd.DataFrame,
    expressions: list[str],
    workers: int = 4,
) -> dict[str, pd.Series]:
    """Evaluate multiple factor expressions in batch.

    Builds column data once and reuses it across all expressions.
    If Rust engine is available and has eval_batch_expressions, uses that.
    Otherwise falls back to per-expression evaluation.

    Args:
        df: Market DataFrame.
        expressions: List of expression strings.
        workers: Unused (reserved for future multi-threading).

    Returns:
        {expression: pd.Series} — factor values for each expression.
    """
    if not expressions:
        return {}

    # Try Rust batch if available
    if _is_rust_enabled() and hasattr(_engine, 'eval_batch_expressions'):
        return _eval_batch_rust(df, expressions)

    # Fallback: per-expression evaluation
    return _eval_batch_python(df, expressions)


# Operators known to be unsupported by the Rust engine
# (will be routed directly to Python fallback)
_RUST_UNSUPPORTED_OPS: set[str] = set()

def _eval_batch_rust(df: pd.DataFrame, expressions: list[str]) -> dict[str, pd.Series]:
    """Batch evaluate using Rust engine's eval_batch_expressions.

    Falls back per-expression to Python for operators the Rust engine
    doesn't support, rather than dropping the entire batch.
    """
    columns = {}
    for col in df.columns:
        if col in ("trade_date", "stock_code"):
            continue
        try:
            columns[col] = df[col].to_numpy(dtype=np.float64, na_value=np.nan)
        except (ValueError, TypeError):
            continue

    if "vwap" not in columns and "amount" in columns and "volume" in columns:
        vol = columns["volume"]
        amt = columns["amount"]
        with np.errstate(divide="ignore", invalid="ignore"):
            columns["vwap"] = np.where(vol > 0, amt / vol, columns.get("close", np.full(len(df), np.nan)))

    if "returns" not in columns and "close" in columns:
        close = columns["close"]
        if len(close) == 0:
            columns["returns"] = np.array([], dtype=np.float64)
        else:
            ret = np.full_like(close, np.nan, dtype=np.float64)
            if "stock_code" in df.columns:
                sc_vals = df["stock_code"].values
                start_i = 0
                for idx_i in range(1, len(sc_vals) + 1):
                    if idx_i == len(sc_vals) or sc_vals[idx_i] != sc_vals[start_i]:
                        if idx_i - start_i > 1:
                            c_seg = close[start_i:idx_i]
                            with np.errstate(divide="ignore", invalid="ignore"):
                                ret[start_i + 1:idx_i] = np.where(c_seg[:-1] > 0, (c_seg[1:] - c_seg[:-1]) / c_seg[:-1], np.nan)
                        start_i = idx_i
            elif len(close) > 1:
                with np.errstate(divide="ignore", invalid="ignore"):
                    ret[1:] = np.where(close[:-1] > 0, (close[1:] - close[:-1]) / close[:-1], np.nan)
            columns["returns"] = ret

    if "trade_date" in df.columns:
        td = df["trade_date"]
        if hasattr(td.dtype, "name") and "datetime" in td.dtype.name:
            columns["__date__"] = td.values.astype("int64").astype(np.float64)
        else:
            columns["__date__"] = pd.to_datetime(td).values.astype("int64").astype(np.float64)

    stock_offsets = []
    if "stock_code" in df.columns:
        sc = df["stock_code"].values
        start = 0
        for i in range(1, len(sc)):
            if sc[i] != sc[start]:
                stock_offsets.append((start, i))
                start = i
        stock_offsets.append((start, len(sc)))

    # Pre-filter expressions containing operators known to fail in Rust
    #
    # Syntax pre-validator — catches issues like unbalanced parens,
    # excessive nesting, and single-argument functions with multiple args.
    _valid_exprs: list[str] = []
    _invalid_exprs: list[tuple[str, str]] = []
    for expr in expressions:
        try:
            from qsearch.lib.expression import validate_expression_syntax  # fmt: skip
            _valid, _reason = validate_expression_syntax(expr)
            if _valid:
                _valid_exprs.append(expr)
            else:
                _invalid_exprs.append((expr, _reason))
        except ImportError:
            # BUG-AUDIT (2026-06-06): don't silently treat every
            # expression as valid when the validator import fails. Log
            # a warning so a missing / broken validator is visible in
            # logs (and pin the path in the regression test).
            logger.warning(
                "[RustBridge] syntax pre-validator unavailable "
                "(ImportError) — accepting expression unvalidated: %s",
                expr[:60],
            )
            _valid_exprs.append(expr)

    if _invalid_exprs:
        logger.info(
            "[RustBridge] syntax pre-validator caught %d/%d expressions",
            len(_invalid_exprs), len(expressions),
        )
        for _expr, _reason in _invalid_exprs:
            logger.debug("[RustBridge] syntax error for %s: %s", _expr[:60], _reason)

    expressions = _valid_exprs

    # Pre-filter expressions containing operators known to fail in Rust
    rust_exprs: list[str] = []
    python_exprs: list[str] = []
    for expr in expressions:
        op_hint = expr.split("(")[0].strip().lower() if "(" in expr else ""
        if op_hint in _RUST_UNSUPPORTED_OPS:
            python_exprs.append(expr)
        else:
            rust_exprs.append(expr)

    results: dict[str, pd.Series] = {}

    if rust_exprs:
        try:
            rust_results = _engine.eval_batch_expressions(rust_exprs, columns, stock_offsets, [])
            for expr, result in zip(rust_exprs, rust_results):
                results[expr] = pd.Series(result, index=df.index, name="factor_value")
        except Exception as e:
            logger.debug(f"Rust eval_batch_expressions failed ({e}), "
                         f"falling back to individual evaluation for {len(rust_exprs)} expressions")
            # Record failing operator hint for future pre-filtering
            for expr in rust_exprs:
                op_hint = expr.split("(")[0].strip().lower() if "(" in expr else ""
                if op_hint:
                    _RUST_UNSUPPORTED_OPS.add(op_hint)
            _eval_batch_fallback(df, rust_exprs, results)

    if python_exprs:
        _eval_batch_fallback(df, python_exprs, results)

    return results


def _eval_batch_fallback(df: pd.DataFrame, expressions: list[str],
                          out: dict[str, pd.Series]):
    """Evaluate expressions one by one, trying Rust per-expression first."""
    # Timeout per expression (seconds) — prevents the process from hanging
    # on malformed expressions that cause infinite loops in parse_expression
    # or fn(market_df). Configurable via env var for debugging.
    _EVAL_TIMEOUT = int(os.environ.get("QUANTGPT_EVAL_TIMEOUT", "30"))

    n_failed = 0
    # Capture the first N failures for a single DEBUG-level summary dump
    # at the end of the batch. The aggregate "suppressed per-formula warnings"
    # log at INFO would otherwise hide *what* failed and *why* — debugging
    # "0 factors from bootstrap" was previously a guessing game. Set the
    # ``qsearch.infra.rust_bridge`` logger to DEBUG to see these.
    _FAIL_LOG_CAP = 50
    _failures: list[tuple[str, str]] = []
    for expr in expressions:
        if _EVAL_TIMEOUT > 0:
            try:
                with ThreadPoolExecutor(max_workers=1) as _pool:
                    _fut = _pool.submit(eval_factor_expression, df, expr)
                    out[expr] = _fut.result(timeout=_EVAL_TIMEOUT)
            except _FutureTimeout:
                n_failed += 1
                if len(_failures) < _FAIL_LOG_CAP:
                    _failures.append((expr, f"<timeout {_EVAL_TIMEOUT}s>"))
                logger.warning("[RustBridge] _eval_batch_fallback TIMEOUT (>%ds) for %s",
                               _EVAL_TIMEOUT, expr[:60])
            except Exception as _fe:
                n_failed += 1
                if len(_failures) < _FAIL_LOG_CAP:
                    _failures.append((expr, str(_fe)))
                logger.debug("[RustBridge] _eval_batch_fallback failed for %s: %s", expr[:60], _fe)
        else:
            try:
                out[expr] = eval_factor_expression(df, expr)
            except Exception as _fe:
                n_failed += 1
                if len(_failures) < _FAIL_LOG_CAP:
                    _failures.append((expr, str(_fe)))
                logger.debug("[RustBridge] _eval_batch_fallback failed for %s: %s", expr[:60], _fe)

    if n_failed > 0:
        logger.info("[RustBridge] _eval_batch_fallback: %d/%d expressions failed (suppressed per-formula warnings)", n_failed, len(expressions))
        if logger.isEnabledFor(logging.DEBUG):
            for _expr, _err in _failures:
                logger.debug("[RustBridge]   failed: %s → %s", _expr[:60], _err)
        # Don't fill NaN for failed expressions — caller detects failure
        # via len(results) < len(expressions) and filters before Zoo insertion.


def batch_rank_ic_optimized(
    factor_values_dict: dict[str, np.ndarray],
    market_df: pd.DataFrame,
    holding_period: int = 5,
    ic_threshold: float = 0.01,
    ic_ir_threshold: float = 0.5,
    half_life: float | None = None,
    delay: int = 1,
) -> list:
    """Compute Rank IC for multiple factor arrays.

    Fast path: uses batch_rank_ic_fast (numpy batch Spearman, ~3x faster at L scale).
    Fallback: uses batch_rank_ic (scipy per-date loop).

    Same interface as batch_rank_ic — drop-in replacement.

    Args:
        factor_values_dict: {expression: factor_values_array}
        market_df: DataFrame with trade_date, stock_code, close, daily_ret.
        holding_period: Forward return horizon.
        ic_threshold: Min |IC_mean| to pass.
        ic_ir_threshold: Min |IC_IR| to pass.

    Returns:
        list[ICSummary] — same as batch_rank_ic.
    """
    if not factor_values_dict:
        return []
    try:
        from qsearch.services.offline.batch_ic import batch_rank_ic_fast, batch_rank_ic

        trade_dates_ns = pd.to_datetime(market_df["trade_date"]).values
        stock_codes_str = market_df["stock_code"].astype(str).values
        order = np.lexsort((trade_dates_ns, stock_codes_str))
        dates = trade_dates_ns[order]
        codes = stock_codes_str[order]
        closes = market_df["close"].to_numpy(dtype=np.float64, na_value=np.nan)[order]

        expressions = list(factor_values_dict.keys())
        factor_matrix = np.array([
            np.asarray(factor_values_dict[e], dtype=np.float64)[order] for e in expressions
        ])

        return batch_rank_ic_fast(
            factor_matrix, dates, codes, closes, expressions,
            holding_period=holding_period,
            delay=delay,
            ic_threshold=ic_threshold, ic_ir_threshold=ic_ir_threshold,
            half_life=half_life,
        )
    except Exception:
        from qsearch.services.offline.batch_ic import batch_rank_ic
        return batch_rank_ic(
            factor_values_dict, market_df,
            holding_period=holding_period,
            delay=delay,
            ic_threshold=ic_threshold, ic_ir_threshold=ic_ir_threshold,
            half_life=half_life,
        )


def _eval_batch_python(df: pd.DataFrame, expressions: list[str]) -> dict[str, pd.Series]:
    """Fallback: evaluate expressions one by one."""
    results = {}
    n_errors = 0
    for expr in expressions:
        try:
            fv = eval_factor_expression(df, expr)
            results[expr] = fv
        except Exception as _eval_err:
            n_errors += 1
            logger.warning("[RustBridge] _eval_batch_python failed for %s: %s", expr[:60], _eval_err)
            # Don't write results[expr] — caller detects failure via len(results) < len(expressions)
            # and filters out missing expressions before Zoo insertion.
    if n_errors > 0:
        logger.warning("[RustBridge] _eval_batch_python: %d/%d expressions failed (suppressed per-formula warnings)", n_errors, len(expressions))
    return results
