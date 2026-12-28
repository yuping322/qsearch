"""
Evaluator — 多维评估引擎 (真实数据版)

使用 DataProvider 加载真实 A 股数据，通过 QuantGPT ExpressionParser 计算因子值，
然后计算真实的多维评估指标。

五个评估维度:
  1. Effectiveness:  RankIC 均值
  2. Stability:      RankIC IR
  3. Turnover:       日均换手率
  4. Diversity:      与 F_zoo 的最大因子值相关系数
  5. Overfitting:    LLM 评估的过拟合风险

回退机制: 若无 DataProvider 或 ExpressionParser，使用模拟数据 (用于测试)。
"""

import copy
import hashlib
import logging
import os
import threading
import time
import warnings
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import ConstantInputWarning, spearmanr

try:
    from qsearch.data.provider import DataProvider
except ImportError:  # pragma: no cover - optional legacy provider module
    from typing import Any as DataProvider  # type: ignore[assignment,misc]
from qsearch.engine.zoo import AlphaEntry, AlphaZoo, SourceType, _infer_pool_size
from qsearch.engine._time_tracker import get_tracker as _tt
from qsearch.core.thresholds import L0_IC_MIN, L0_IR_MIN, OOS_HL_MAX, adjusted_hl_max, adjusted_ir_threshold
from qsearch.core.field_registry import FUNDAMENTAL_FIELDS, TUSHARE_FIELDS

# R15 (2026-06-08): exported so the SSOT regression test
# ``test_ga_and_mcts_use_same_fundamental_set`` can assert identity
# (not just equality) with the GA path. Before R15, this evaluator had
# its own 27-field literal list, duplicated from the field registry, and
# could drift independently.
_FUNDAMENTAL_FIELDS_USED = FUNDAMENTAL_FIELDS

# Cross-run evaluation cache (SQLite-backed). Lazy import keeps the
# evaluator importable in tests that don't want a writable cache file.
try:
    from qsearch.infra.evaluation_cache import EvaluationCache as _PersistentEvalCache
    _PERSISTENT_AVAILABLE = True
except ImportError:  # pragma: no cover - infra not importable
    _PERSISTENT_AVAILABLE = False


def _persistent_eval_cache() -> "_PersistentEvalCache | None":
    """Return the process-wide persistent eval cache, or None if disabled."""
    if not _PERSISTENT_AVAILABLE:
        return None
    flag = os.environ.get("QUANTGPT_EVAL_CACHE", "1").lower()
    if flag in ("0", "false", "off", "no"):
        return None
    return _PersistentEvalCache.shared(
        db_path=os.environ.get("QUANTGPT_EVAL_CACHE_DB", "alpha_zoo.db"),
        dataset_version=os.environ.get("QUANTGPT_DATASET_VERSION", "v1"),
    )

# ── 向量化 IC 计算 ─────────────────────────────────────────────

def _batch_spearman(factor_values: np.ndarray, forward_returns: np.ndarray) -> list:
    """向量化 Spearman 秩相关计算 (每行一个截面)."""
    from scipy.stats import rankdata
    n = factor_values.shape[0]
    result = []
    for i in range(n):
        fv = factor_values[i]
        fr = forward_returns[i]
        mask = ~(np.isnan(fv) | np.isnan(fr))
        # v3.7: lower the minimum valid sample from 3 to 2. With 2 stocks
        # the Spearman rank is ±1 (perfect monotonic), so it's still
        # meaningful — we shouldn't drop these rows. Previously the 3-stock
        # floor forced 2-stock universes (e.g. universe='csi500' near the
        # start of the date range) to silently return 0.0.
        if mask.sum() < 2:
            result.append(0.0)
            continue
        fv_clean = fv[mask]
        fr_clean = fr[mask]
        r1 = rankdata(fv_clean)
        r2 = rankdata(fr_clean)
        cov = np.cov(r1, r2, ddof=0)[0, 1]
        std1 = np.std(r1, ddof=0)
        std2 = np.std(r2, ddof=0)
        den = std1 * std2
        if den < 1e-12:
            result.append(0.0)
        else:
            result.append(cov / den)
    return result


def _batch_pearson(factor_values: np.ndarray, forward_returns: np.ndarray) -> list:
    """向量化 Pearson 相关计算 (每行一个截面).

    NOTE: This function is currently unused — the real IC computation in
    ``_compute_real_metrics`` uses the vectorized groupby approach instead.
    Kept for reference / fallback. Behavior is kept consistent with
    ``_batch_spearman``: all-NaN rows produce 0.0, not a shorter list.
    """
    from scipy.stats import rankdata
    n = factor_values.shape[0]
    result = []
    for i in range(n):
        fv = factor_values[i]
        fr = forward_returns[i]
        mask = ~(np.isnan(fv) | np.isnan(fr))
        if mask.sum() < 2:
            result.append(0.0)
            continue
        fv_clean = fv[mask]
        fr_clean = fr[mask]
        cov = np.cov(fv_clean, fr_clean, ddof=0)[0, 1]
        std1 = np.std(fv_clean, ddof=0)
        std2 = np.std(fr_clean, ddof=0)
        den = std1 * std2
        if den < 1e-12:
            result.append(0.0)
        else:
            result.append(cov / den)
    return result

logger = logging.getLogger(__name__)

# BUG-AUDIT (2026-06-09, BUG-MIN-STOCKS-DEFAULT-CHECK): sentinel used in
# ``Evaluator.__init__`` to detect "caller left default" vs "caller
# explicitly passed 10". A non-int sentinel (e.g. -1) cannot be confused
# with a real-world stock count, so a caller requesting
# ``min_stocks_per_date=10`` (or any other positive int) keeps the
# requested value, while a caller that omits the kwarg triggers the
# pool-size-aware relaxation.
_DEFAULT_MIN_STOCKS_SENTINEL: int = -1

# 缓存已加载的数据 (避免重复加载)
_DATA_CACHE: dict = {}
_DATA_CACHE_MAX_SIZE = 1
_DATA_CACHE_ORDER: list = []
_DATA_CACHE_LOCK = threading.Lock()  # module-level: used by _data_cache_put/_data_cache_get for shared LRU cache

# 评估结果缓存 (避免重复评估同一表达式)
_EVAL_CACHE: "OrderedDict[str, AlphaEntry]" = OrderedDict()
_EVAL_CACHE_MAX = 10000
_EVAL_CACHE_LOCK = threading.Lock()
_EVAL_CACHE_HITS = 0
_EVAL_CACHE_MISSES = 0


def _eval_cache_key(
    expr: str,
    pool: str,
    horizon: int,
    start_date: str,
    end_date: str,
    delay: int = 1,
) -> str:
    """Stable cache key for (normalized_expr, pool, horizon, date_range, delay).

    BUG-AUDIT (2026-06-10, BUG-CACHE-DELAY): the previous key omitted
    ``delay``, so two Evaluator instances with different ``delay`` values
    (0 vs 1) that evaluated the same formula on the same date range would
    hit the same cache entry — returning forward returns computed at the
    wrong offset. The ``_compute_forward_returns`` method (line 647)
    and ``_compute_forward_returns_pure`` (line 608) both honour
    ``self.delay``, but the cache key did not, so the cached result
    could be from either path depending on which Evaluator wrote the
    cache first.
    """
    norm = expr.replace(" ", "").strip()
    payload = f"{norm}|{pool}|{horizon}|{start_date}|{end_date}|d={delay}".encode("utf-8")
    return hashlib.sha1(payload).hexdigest()


def _clone_entry(entry: "AlphaEntry") -> "AlphaEntry":
    """Lightweight clone: shallow copy + deep copy only mutable fields."""
    cloned = copy.copy(entry)
    cloned.metrics = copy.deepcopy(entry.metrics)
    cloned.percentile_ranks = copy.deepcopy(entry.percentile_ranks)
    cloned.operators = list(entry.operators)
    cloned.fields = list(entry.fields)
    cloned.subtree_hashes = list(entry.subtree_hashes)
    return cloned


def _eval_cache_get(key: str) -> "AlphaEntry | None":
    global _EVAL_CACHE_HITS, _EVAL_CACHE_MISSES
    with _EVAL_CACHE_LOCK:
        if key in _EVAL_CACHE:
            _EVAL_CACHE.move_to_end(key)
            _EVAL_CACHE_HITS += 1
            # Shallow clone + deep copy only mutable fields that P6 mutates.
            # Much cheaper than copy.deepcopy on the whole dataclass tree.
            return _clone_entry(_EVAL_CACHE[key])
        _EVAL_CACHE_MISSES += 1
        return None


def _eval_cache_put(key: str, entry: "AlphaEntry") -> None:
    with _EVAL_CACHE_LOCK:
        if key in _EVAL_CACHE:
            _EVAL_CACHE.move_to_end(key)
            _EVAL_CACHE[key] = _clone_entry(entry)
            return
        if len(_EVAL_CACHE) >= _EVAL_CACHE_MAX:
            _EVAL_CACHE.popitem(last=False)
        _EVAL_CACHE[key] = _clone_entry(entry)


def eval_cache_stats() -> dict:
    """Return cache hit/miss counters (for tests and logging)."""
    with _EVAL_CACHE_LOCK:
        total = _EVAL_CACHE_HITS + _EVAL_CACHE_MISSES
        return {
            "hits": _EVAL_CACHE_HITS,
            "misses": _EVAL_CACHE_MISSES,
            "size": len(_EVAL_CACHE),
            "hit_rate": (_EVAL_CACHE_HITS / total) if total else 0.0,
        }


def eval_cache_clear() -> None:
    """Reset cache (for tests)."""
    global _EVAL_CACHE_HITS, _EVAL_CACHE_MISSES
    with _EVAL_CACHE_LOCK:
        _EVAL_CACHE.clear()
        _EVAL_CACHE_HITS = 0
        _EVAL_CACHE_MISSES = 0


def _data_cache_put(key, value):
    """Put data into cache with LRU eviction."""
    with _DATA_CACHE_LOCK:
        if key in _DATA_CACHE:
            _DATA_CACHE_ORDER.remove(key)
        elif len(_DATA_CACHE) >= _DATA_CACHE_MAX_SIZE:
            oldest = _DATA_CACHE_ORDER.pop(0)
            _DATA_CACHE.pop(oldest, None)
        _DATA_CACHE[key] = value
        _DATA_CACHE_ORDER.append(key)


def _data_cache_get(key):
    """Get data from cache, updating LRU order."""
    with _DATA_CACHE_LOCK:
        if key in _DATA_CACHE:
            _DATA_CACHE_ORDER.remove(key)
            _DATA_CACHE_ORDER.append(key)
            return _DATA_CACHE[key]
    return None


class Evaluator:
    """
    多维因子评估器。

    使用方法 (真实数据):
      provider = DataProvider()
      evaluator = Evaluator(data_provider=provider,
                            universe="hs300",
                            start_date="2024-01-01",
                            end_date="2024-12-31")

      entry = evaluator.evaluate("rank(close / open - 1)",
                                  zoo=alpha_zoo,
                                  llm_client=mock_llm)

    使用方法 (mock 降级):
      evaluator = Evaluator()  # 无 DataProvider → 自动用模拟数据
    """

    def __init__(
        self,
        data_provider: DataProvider | None = None,
        universe: str = "small_scale",
        start_date: str = "",
        end_date: str = "",
        horizon: int = 5,
        delay: int = 1,
        expression_parser: Callable | None = None,
        use_mock_fallback: bool = False,
        min_stocks_per_date: int = _DEFAULT_MIN_STOCKS_SENTINEL,
        l0_ic_threshold: float | None = None,
        l0_ir_threshold: float | None = None,
    ):
        """
        Args:
            data_provider: 真实数据提供者 (None → 使用模拟数据)
            universe: 股票池 (small_scale / hs300 / csi500 / csi1000 / all_a)
            start_date: 起始日期
            end_date: 结束日期
            horizon: 预测周期 (交易日)
            delay: 交易延迟 (delay=1 for cloud-aligned: T收盘→T+1交易→T+1→T+2收益)
            expression_parser: 表达式解析函数 (e.g., qsearch.expression_parser.parse_expression)
                              传入 None → 尝试自动导入；导入失败 → 用模拟随机指标
            use_mock_fallback: 数据/解析失败时是否降级为模拟数据
        """
        self.provider = data_provider
        self.universe = universe
        self.start_date = start_date or (datetime.now() - timedelta(days=365 * 3)).strftime("%Y-%m-%d")
        # Default end_date is today (NOT future) to avoid look-ahead bias
        # when the provider happens to return forward-filled synthetic data.
        self.end_date = end_date or datetime.now().strftime("%Y-%m-%d")
        self.horizon = horizon
        self.delay = delay
        self.expression_parser = expression_parser
        self.use_mock_fallback = use_mock_fallback
        # P0.3: pool-size-aware min_stocks_per_date. For test/smoke pools
        # (small_scale, test) the production 10-stock floor is relaxed to
        # ``max(2, pool_size // 2)`` so the evaluator can actually run on
        # the 5-stock small_scale fixture. Production pools keep the
        # strict 10.
        #
        # BUG-AUDIT (2026-06-09, BUG-MIN-STOCKS-DEFAULT-CHECK): the
        # previous form ``if min_stocks_per_date == 10`` did NOT
        # distinguish "caller left default at 10" from "caller
        # explicitly passed 10" — so a caller that genuinely wanted a
        # 10-stock floor on a test pool was silently relaxed anyway.
        # Use a sentinel ``_DEFAULT_MIN_STOCKS_SENTINEL = -1`` in the
        # signature so the relaxation only fires when the caller did
        # NOT override the value. Callers that pass an explicit
        # ``min_stocks_per_date=10`` (or any other int) keep their
        # requested floor.
        if min_stocks_per_date == _DEFAULT_MIN_STOCKS_SENTINEL and universe:
            from qsearch.engine.zoo import _infer_pool_size
            _pool_n = _infer_pool_size(universe)
            if universe in {"small_scale", "test", "smoke"} and _pool_n > 0:
                min_stocks_per_date = max(2, _pool_n // 2)
                logger.info(
                    f"[Evaluator] pool={universe} n_stocks={_pool_n}, "
                    f"min_stocks_per_date relaxed 10→{min_stocks_per_date}"
                )
            else:
                min_stocks_per_date = 10
        self.min_stocks_per_date = min_stocks_per_date

        # BUG-AUDIT (2026-06-08, BUG-L0-THRESHOLD-IGNORED): the
        # ``l0_ic_threshold`` / ``l0_ir_threshold`` constructor params
        # were previously defined as kwargs but never assigned to
        # instance attributes. Callers (e.g. ``_batch_run.create_evaluator``)
        # pass these kwargs to override the SSOT defaults (``L0_IC_MIN``
        # / ``L0_IR_MIN``), but the ``evaluate()`` path uses
        # ``getattr(self, '_ic_threshold', None)`` and falls back to
        # the SSOT when the attribute is missing. Without an explicit
        # store, the kwargs are silently dropped. Pin the L0 override
        # on ``self._ic_threshold`` / ``self._ir_threshold`` so the
        # propagation chain (``_create_evaluator_pool`` →
        # ``_propagate_l0_thresholds`` → ``evaluate()``) actually
        # honours the override.
        self._ic_threshold = l0_ic_threshold
        self._ir_threshold = l0_ir_threshold

        # 延迟加载
        self._data_loaded = False
        self._price_df: pd.DataFrame | None = None
        self._forward_returns: pd.Series | None = None
        self._parse_fn: Callable | None = None
        self._cached_horizon = 0
        # v3.6: 最近的错误类型 - data_error / parser_error / calc_error / None
        self._last_error_category: str | None = None
        # BUG-AUDIT (2026-06-08, BUG-MOCK-FULL): explicit-mock flag
        # set ONLY at construction time when the caller has no data
        # provider and explicitly opts into mock mode. Distinct from
        # ``_is_mock`` (which is also set incidentally by
        # ``_use_mock_data()`` when ``load_price_data`` raises). See
        # ``_compute_mock_metrics`` for the gate that uses this flag.
        # An evaluator constructed with a real data provider gets
        # ``_explicit_mock=False`` even if it later falls back to
        # mock; the resulting entries keep ``metric_path="mock"`` and
        # the L0 gate rejects them.
        self._explicit_mock: bool = data_provider is None

        # 实例级加载锁，避免多个 Evaluator 实例争用 module-level _DATA_CACHE_LOCK
        self._data_load_lock = threading.Lock()

        # IC 衰减增量缓存 (key=formula+pool+date_range, LRU 512)
        # Reduced from 2048 to cap memory when multiple Evaluators exist concurrently.
        # BUG-AUDIT (BUG-43): the cache is mutated by ``evaluate()`` and
        # ``batch_evaluate()`` runs multiple ``evaluate()`` calls in
        # parallel via ThreadPoolExecutor. OrderedDict ``popitem`` /
        # ``__setitem__`` / ``move_to_end`` are NOT thread-safe — two
        # threads writing to the same cache can corrupt the linked
        # list, drop a hot key, or raise ``RuntimeError: dictionary
        # changed size during iteration``. Guard with an RLock so
        # nested public calls don't deadlock.
        self._ic_decay_cache: OrderedDict[str, dict] = OrderedDict()
        self._ic_decay_cache_lock = threading.RLock()
        self._IC_DECAY_CACHE_MAX = 512

        # v4.0: value-level fingerprint cache -- reuse IC decay across diff formulas with same factor_values
        # Reduced from 512 to 256 for the same memory-cap reason.
        # BUG-43: same threading concern as ``_ic_decay_cache`` —
        # guard with the same RLock (reentrant, so nested public
        # calls stay deadlock-free).
        self._fvp_cache: OrderedDict[str, dict] = OrderedDict()
        self._FVP_CACHE_MAX = 256


        # v4.x: forward returns cache for ICDecay — avoids df.sort_values + groupby per formula
        # Keyed by f"{pool}|{start_date}|{end_date}|{horizon}". Max 4 entries.
        # BUG-43: same threading concern as ``_ic_decay_cache`` — the
        # decay path uses ThreadPoolExecutor internally AND the outer
        # ``batch_evaluate`` reuses the same Evaluator instance. Guard
        # all reads/writes with the same RLock.
        self._decay_fwd_cache: OrderedDict[str, dict[int, pd.Series]] = OrderedDict()
        self._DECAY_FWD_CACHE_MAX = 4

        # BUG-AUDIT (2026-06-06, BUG-CACHED-IC): guard the per-call
        # ``_ic_series_cached`` / ``_rank_ic_series_cached`` instance
        # attributes with an RLock. ``batch_evaluate`` runs multiple
        # ``evaluate()`` calls in parallel via ThreadPoolExecutor; the
        # ``_compute_real_metrics`` helper writes to those attributes at
        # the end of one worker's compute and the very next block in
        # ``evaluate()`` (``_compute_ic_decay`` + ``decay_adjusted_ir``)
        # reads them back. Two concurrent workers clobber each other —
        # the decay-adjusted IR of formula A can be computed against
        # formula B's IC series. The fix wraps the write/read pair in
        # ``self._cached_ic_lock`` so each worker sees a consistent
        # (ic_series, rank_ic_series) pair.
        # BUG-AUDIT (2026-06-10, BUG-FAST-EVAL-THREAD-SAFETY): lock
        # protecting fast_evaluate's temporary swap of self._price_df /
        # self._forward_returns. fast_evaluate replaces these instance
        # attributes with a date-subsetted version and then restores
        # them in a finally block. Without a lock, concurrent evaluate()
        # calls (from batch_evaluate) read the wrong (subsetted) data
        # and compute incorrect IC metrics. An RLock is used so that
        # nested fast_evaluate calls from the same thread don't deadlock.
        self._fast_eval_lock = threading.RLock()
        self._cached_ic_lock = threading.RLock()
        self._ic_series_cached: np.ndarray = np.array([])
        self._rank_ic_series_cached: np.ndarray = np.array([])

        # 尝试自动导入 ExpressionParser
        if self.expression_parser is None:
            self._try_import_parser()

    def _try_import_parser(self):
        """尝试导入 QuantGPT 的 ExpressionParser"""
        try:
            from qsearch.lib.expression import parse_expression as _parse
            self.expression_parser = _parse
            logger.info("[Evaluator] 已加载 QuantGPT ExpressionParser")
        except ImportError:
            logger.warning("[Evaluator] 无法加载 QuantGPT ExpressionParser, 将使用模拟指标")

    def _ensure_data_loaded(self, horizon: int = 0):
        """确保数据已加载 (延迟加载)。horizon>0 时覆盖默认 horizon。

        _DATA_CACHE 存储结构:
            {
                "price": <DataFrame>,
                "fw_ret": {horizon: <Series>, ...},
            }
        """
        actual_horizon = horizon if (horizon is not None and horizon > 0) else self.horizon
        # BUG-AUDIT (2026-06-07, BUG-EV-01): the previous implementation
        # treated ``self._is_mock`` as a sticky flag — once
        # ``_use_mock_data()`` flipped it to True (because real data
        # failed to load) it stayed True for the lifetime of this
        # evaluator instance. Worse, ``_data_loaded`` was also set to
        # True in the fallback path, so the early-return
        # ``if self._data_loaded and ...: return`` at the top of this
        # method short-circuited on every subsequent call and the
        # fallback was never re-evaluated. The result: a transient
        # parquet read error (or a one-off provider hiccup) permanently
        # demoted the evaluator to mock-mode and ``metric_path``
        # silently became ``"full"`` — the L0 gate treats ``"full"``
        # as a real measurement, so random mock metrics (rank_ic in
        # [0.012, 0.05]) were inserted into the zoo. Fix: reset
        # ``_is_mock = False`` (and ``_data_loaded = False``) BEFORE
        # the early-return + load attempt. Each call to
        # ``_ensure_data_loaded`` is now idempotent: a successful
        # real-data load leaves ``_is_mock = False``; a fall-through
        # to ``_use_mock_data`` sets it back to True; the early-return
        # on the NEXT call correctly hits the cached-load path.
        with self._data_load_lock:
            # BUG-AUDIT (2026-06-07, BUG-EV-A): capture the ORIGINAL
            # ``_data_loaded`` / ``_cached_horizon`` BEFORE the reset
            # so the early-return short-circuit can still fire on
            # subsequent calls with the same horizon. The previous
            # implementation set ``_data_loaded = False`` immediately
            # before the ``if self._data_loaded and ...: return`` check,
            # which made the check always False and forced a full
            # reload on every call (correct, but expensive).
            was_loaded = self._data_loaded
            was_horizon = self._cached_horizon
            self._is_mock = False
            self._data_loaded = False
            self._cached_horizon = 0
            if was_loaded and was_horizon == actual_horizon:
                # Restore the prior "loaded" state so callers that
                # peek at the flag after this short-circuit see the
                # truth (data IS loaded, just from cache).
                self._data_loaded = was_loaded
                self._cached_horizon = was_horizon
                return

        # 数据加载时清空 IC 衰减缓存 (数据变 => IC 衰减失效)
        with self._ic_decay_cache_lock:
            self._ic_decay_cache.clear()
        # BUG-AUDIT (2026-06-07, BUG-EV-B): the value-level fingerprint
        # cache ``_fvp_cache`` must be invalidated whenever the
        # underlying price data is reloaded. Otherwise a formula that
        # hashes to the same fingerprint across data reloads will
        # return the IC-decay / half-life computed against the OLD
        # data — silently using stale signal-decay estimates to
        # validate factors on new data. The other two caches
        # (``_ic_decay_cache`` and ``_decay_fwd_cache``) were already
        # cleared above; this brings ``_fvp_cache`` in line.
        with self._ic_decay_cache_lock:
            self._fvp_cache.clear()
        with self._ic_decay_cache_lock:
            self._decay_fwd_cache.clear()

        if self.provider is not None:
            try:
                # BUG-AUDIT (2026-06-10, BUG-DATA-CACHE-DELAY): the previous key
                # omitted ``self.delay``, so two Evaluator instances with
                # different delay values (0 vs 1) on the same universe/date
                # range hit the same cache entry — sharing forward returns
                # computed at the wrong offset. The forward-return computation
                # (``_compute_forward_returns``, line 668-674) honours
                # ``self.delay``, but the cache key did not, so whichever
                # Evaluator wrote the cache first determined the delay for
                # all subsequent cache readers.
                cache_key = f"{self.universe}_{self.start_date}_{self.end_date}_d{self.delay}"
                cached = _data_cache_get(cache_key)
                fw_ret_cache: dict = {}
                if cached is not None:
                    # 兼容旧缓存结构 (str/df 直接存储, 无 fw_ret 子键)
                    if isinstance(cached, dict) and "price" in cached and "fw_ret" in cached:
                        price_df = cached["price"]
                        fw_ret_cache = cached.get("fw_ret", {}) or {}
                    else:
                        price_df = cached
                    cached_stocks = price_df['stock_code'].nunique()
                    # P0.3: pool-aware floor — for tiny test pools the
                    # ``max(10, 5) = 10`` floor is still too strict (5-stock
                    # fixtures). Use ``min_stocks_per_date`` directly since
                    # the constructor already relaxed it for test pools.
                    min_stocks = max(self.min_stocks_per_date, 2)
                    if cached_stocks >= min_stocks:
                        self._price_df = price_df.copy(deep=False)
                        logger.info(f"[Evaluator] 使用缓存数据: {cache_key} ({cached_stocks} stocks)")
                    else:
                        logger.warning(
                            f"[Evaluator] 缓存数据股票数不足 ({cached_stocks} < {min_stocks}), "
                            "强制重新加载"
                        )
                        cached = None
                        self._price_df = None
                if cached is None:
                    logger.info(f"[Evaluator] 加载真实数据: "
                                f"universe={self.universe}, "
                                f"{self.start_date}~{self.end_date}")
                    self._price_df = self.provider.load_price_data(
                        universe=self.universe,
                        start_date=self.start_date,
                        end_date=self.end_date,
                    )
                    # R15 (2026-06-08): field list now comes from
                    # qsearch.core.field_registry.FUNDAMENTAL_FIELDS — the SSOT
                    # for what the evaluator loads. Previously this was a
                    # hard-coded 27-field literal that silently diverged from
                    # the GA bootstrap's 22-field list (different alias names).
                    fundamental_fields = list(FUNDAMENTAL_FIELDS)
                    has_funda = any(col in self._price_df.columns for col in fundamental_fields)
                    if not has_funda:
                        self._price_df = self.provider.load_fundamental_data(
                            self._price_df, fields=fundamental_fields
                        )
                    # v3.1: 自动加载 industry map（indneutralize 需要 industry 字段）
                    if "industry" not in self._price_df.columns:
                        try:
                            ind_df = self.provider.load_industry_map()
                            if not ind_df.empty:
                                self._price_df = self._price_df.merge(
                                    ind_df, on="stock_code", how="left")
                                self._price_df["industry"] = self._price_df["industry"].fillna("未知")
                        except Exception as _ind_e:
                            logger.debug(f"[Evaluator] industry map load skipped: {_ind_e}")
                    # R24 (2026-06-11): load Tushare data sources
                    # Merges cached Tushare fields (daily_basic, stk_limit, moneyflow, etc.)
                    # into the price DataFrame as new columns. Gracefully handles missing
                    # cache — no-op if no Tushare data has been fetched yet.
                    _TUSHARE_API_NAMES = [
                        "daily_basic", "stk_limit", "moneyflow",
                        "stk_factor_pro", "fina_indicator",
                        "margin_detail", "forecast",
                    ]
                    tushare_df = self.provider.load_all_tushare(
                        api_names=_TUSHARE_API_NAMES,
                        stock_codes=self._price_df["stock_code"].unique().tolist(),
                        start_date=self.start_date,
                        end_date=self.end_date,
                    )
                    if tushare_df is not None and len(tushare_df) > 0:
                        # Ensure consistent trade_date dtype before merge
                        if "trade_date" in tushare_df.columns and "trade_date" in self._price_df.columns:
                            tushare_df["trade_date"] = pd.to_datetime(tushare_df["trade_date"])
                            self._price_df["trade_date"] = pd.to_datetime(self._price_df["trade_date"])
                        new_cols = [
                            c for c in tushare_df.columns
                            if c not in ("stock_code", "trade_date") and c not in self._price_df.columns
                        ]
                        if new_cols:
                            self._price_df = self._price_df.merge(
                                tushare_df[["stock_code", "trade_date"] + new_cols],
                                on=["stock_code", "trade_date"],
                                how="left",
                            )
                            logger.info(
                                "[Evaluator] Tushare data loaded: %d new fields (%s)",
                                len(new_cols),
                                ", ".join(sorted(new_cols)),
                            )
                    # R25 (2026-06-12): load alt_cache data
                    # Merges cached alternative data (zt_pools, lhb_daily, etc.)
                    # into the price DataFrame as new columns.
                    _ALT_CACHE_NAMES = [
                        "zt_pools", "zt_ext", "lhb_daily", "lhb_cum", "lhb_stats",
                        "dzjy", "events", "margin", "restricted", "repurchase",
                        "cxg", "yjyg", "yjbb", "yjkb", "ipo", "gdhs",
                    ]
                    alt_df = self.provider.load_alt_cache(
                        cache_names=_ALT_CACHE_NAMES,
                        stock_codes=self._price_df["stock_code"].unique().tolist(),
                        start_date=self.start_date,
                        end_date=self.end_date,
                    )
                    if alt_df is not None and len(alt_df) > 0:
                        # Ensure consistent trade_date dtype before merge
                        if "trade_date" in alt_df.columns and "trade_date" in self._price_df.columns:
                            alt_df["trade_date"] = pd.to_datetime(alt_df["trade_date"])
                            self._price_df["trade_date"] = pd.to_datetime(self._price_df["trade_date"])
                        alt_new_cols = [
                            c for c in alt_df.columns
                            if c not in ("stock_code", "trade_date") and c not in self._price_df.columns
                        ]
                        if alt_new_cols:
                            merge_on = ["stock_code"]
                            if "trade_date" in alt_df.columns and "trade_date" in self._price_df.columns:
                                merge_on.append("trade_date")
                            self._price_df = self._price_df.merge(
                                alt_df[merge_on + alt_new_cols],
                                on=merge_on,
                                how="left",
                            )
                            # R26 (2026-06-12): deduplicate after alt-cache merge
                            # Some alt-cache datasets (e.g. lhb_cum, lhb_stats) have
                            # multiple rows per (stock_code, trade_date), causing
                            # non-unique multi-index errors in ts_op calculations.
                            self._price_df = self._price_df.drop_duplicates(
                                subset=["stock_code", "trade_date"], keep="first"
                            )
                            logger.info(
                                "[Evaluator] Alt-cache data loaded: %d new fields (%s)",
                                len(alt_new_cols),
                                ", ".join(sorted(alt_new_cols)),
                            )

                    fw_ret_cache = {}

                # 计算前向收益率 (使用实际 horizon)
                if actual_horizon in fw_ret_cache:
                    # 命中 fw_ret 缓存
                    self._forward_returns = fw_ret_cache[actual_horizon]
                else:
                    # 重新计算并写回 fw_ret 缓存
                    self._compute_forward_returns(actual_horizon)
                    fw_ret_cache[actual_horizon] = self._forward_returns

                # 写回 (price, fw_ret) 字典到 _DATA_CACHE
                _data_cache_put(
                    cache_key,
                    {"price": self._price_df, "fw_ret": fw_ret_cache},
                )

                self._data_loaded = True
                self._cached_horizon = actual_horizon
                logger.info(f"[Evaluator] 数据就绪: {len(self._price_df):,} 条记录, "
                            f"{self._price_df['stock_code'].nunique()} 只股票, "
                            f"prediction horizon={actual_horizon}d")
                return
            except Exception as e:
                logger.warning(f"[Evaluator] 真实数据加载失败: {e}")
                if not self.use_mock_fallback:
                    raise

        # 降级: 使用模拟数据
        logger.info("[Evaluator] 使用模拟数据 (降级模式)")
        self._use_mock_data()

    def _use_mock_data(self):
        """降级为模拟数据 (不加载真实数据, 指标计算用随机默认值)"""
        self._is_mock = True
        self._data_loaded = True

    def _compute_forward_returns_pure(self, horizon: int = 5):
        """Pure version: compute forward returns using self._price_df, does NOT modify self._forward_returns.

        Args:
            horizon: Forward return horizon in days.

        Returns:
            pd.Series with multi-index (trade_date, stock_code) of forward returns,
            or None if 'close' column is missing from _price_df.

        BUG-AUDIT (R8): the previous implementation ignored
        ``self.delay``, returning
        ``close[T+horizon] / close[T] - 1`` even when
        ``self.delay > 0`` (cloud-aligned mode). This silently
        desynced the half-life path (which does honour delay) from
        the main IC path on the same evaluator instance, producing
        inconsistent IC numbers between calls. Apply the same
        delay-aware formula as the non-pure helper.
        """
        df = self._price_df
        if df is None or 'close' not in df.columns:
            return None
        df_sorted = df.sort_values(['stock_code', 'trade_date']).copy()
        close = df_sorted['close']
        delay = getattr(self, "delay", 0) or 0
        if delay > 0:
            cb = df_sorted.groupby('stock_code')['close'].shift(-delay)
            cs = df_sorted.groupby('stock_code')['close'].shift(-(delay + horizon))
            fwd_close = cs
            base_close = cb
        else:
            fwd_close = df_sorted.groupby('stock_code')['close'].shift(-horizon)
            base_close = close
        forward_return = fwd_close / base_close.replace(0, np.nan) - 1
        result = pd.Series(
            forward_return.values,
            index=pd.MultiIndex.from_frame(df_sorted[['trade_date', 'stock_code']]),
            name='forward_return'
        )
        return result

    def _compute_forward_returns(self, horizon: int):
        """计算前向收益率。

        delay=0 (legacy): close[T+horizon] / close[T] - 1
        delay>0 (cloud-aligned): close[T+delay+horizon] / close[T+delay] - 1
          e.g. delay=1, horizon=1: factor T close → trade T+1 → return T+1→T+2
        """
        if self._price_df is None or "close" not in self._price_df.columns:
            return

        df = self._price_df.sort_values(["stock_code", "trade_date"]).copy()
        if self.delay > 0:
            df["close_buy"] = df.groupby("stock_code")["close"].shift(-self.delay)
            df["close_sell"] = df.groupby("stock_code")["close"].shift(-(self.delay + horizon))
            df["forward_return"] = df["close_sell"] / df["close_buy"].replace(0, np.nan) - 1
        else:
            df["close_fwd"] = df.groupby("stock_code")["close"].shift(-horizon)
            df["forward_return"] = df["close_fwd"] / df["close"].replace(0, np.nan) - 1
        self._forward_returns = df.set_index(["trade_date", "stock_code"])["forward_return"]

    # ──────────────────────────────────────────────
    # 公开 API
    # ──────────────────────────────────────────────

    def _set_llm_scores(
        self,
        entry: "AlphaEntry",
        formula: str,
        llm_client,
        has_valid_signal: bool = True,
    ) -> None:
        """为 entry 设置 LLM 评估分数（ORS + 解释性）。

        策略:
        1. 无 LLM 客户端 → 使用默认中庸分 (80/50)
        2. LLM 客户端不提供综合方法 → 启发式打分 (基于深度和 IC)
        3. LLM 提供综合方法 + 低 rank_ic (≤0.02) → 启发式打分 (省 token)
        4. LLM 提供综合方法 + 高 rank_ic (>0.02) → 调 LLM
        5. LLM 调用异常 → 退回到默认启发式
        """
        # Branch 1: no LLM client
        if llm_client is None or not has_valid_signal:
            entry.llm_overfitting_score = 80.0
            entry.llm_interpretability_score = 50.0
            return

        # Get rank_ic for branch selection
        metrics = getattr(entry, "metrics", {}) or {}
        rank_ic = abs(float(metrics.get("rank_ic", 0.0) or 0.0))

        # Compute formula depth/complexity for heuristic
        depth = self._formula_depth(formula)

        # Heuristic: more complex formula → higher overfitting risk
        # Simple formulas (depth 1) → 20, deeper → 20 + 10*depth (capped at 70)
        ors_heuristic = min(20.0 + 10.0 * max(0, depth - 1), 70.0)
        # Interpretability: simple (depth 1) → 60, deeper → lower
        is_heuristic = max(20.0, 60.0 - 10.0 * max(0, depth - 1))

        # Branch 2: no combined method → heuristic
        if not hasattr(llm_client, "evaluate_overfitting_and_interpretability"):
            entry.llm_overfitting_score = max(20.0, ors_heuristic)
            entry.llm_interpretability_score = is_heuristic
            return

        # Branch 3: has method but low rank_ic → use heuristic, save tokens
        # L9: Use L0_IC_MIN SSOT (don't hardcode 0.02; pool-aware too)
        if rank_ic <= L0_IC_MIN:
            entry.llm_overfitting_score = max(20.0, ors_heuristic)
            entry.llm_interpretability_score = is_heuristic
            return

        # Branch 4: has method + high rank_ic → call LLM
        try:
            result = llm_client.evaluate_overfitting_and_interpretability(formula, metrics)
            if isinstance(result, (tuple, list)) and len(result) == 2:
                ors, interp = result
                entry.llm_overfitting_score = float(ors)
                entry.llm_interpretability_score = float(interp)
            else:
                # Unexpected return shape → fallback
                entry.llm_overfitting_score = max(20.0, ors_heuristic)
                entry.llm_interpretability_score = is_heuristic
        except Exception as e:
            # Branch 5: LLM exception → fallback to heuristic
            logger.debug(f"LLM scoring failed, using heuristic: {e}")
            entry.llm_overfitting_score = max(20.0, ors_heuristic)
            entry.llm_interpretability_score = is_heuristic

    @staticmethod
    def _formula_depth(formula: str) -> int:
        """计算公式的嵌套深度。简单公式 depth=1，深层嵌套 depth 更大。"""
        if not formula:
            return 0
        max_depth = 0
        cur = 0
        for ch in formula:
            if ch == "(":
                cur += 1
                if cur > max_depth:
                    max_depth = cur
            elif ch == ")":
                cur = max(0, cur - 1)
        return max_depth

    def evaluate(
        self,
        formula: str,
        zoo: AlphaZoo | None = None,
        llm_client=None,
        stock_pool: str = "",
        horizon: int | None = None,
        parse_func: Callable | None = None,
        force_oos: bool = False,
        fast_mode: bool = False,
    ) -> AlphaEntry:
        _t0 = time.time()
        """
        对公式进行完整的多维评估。

        Args:
            formula: 因子公式
            zoo: F_zoo (用于百分位排名)
            llm_client: LLM 客户端 (用于 ORS 评估)
            stock_pool: 股票池名称 (覆盖默认)
            horizon: 预测周期 (覆盖默认)
            parse_func: 回调解析函数 (覆盖默认 ExpressionParser)
            fast_mode: 快速模式 — 跳过 ICDecay/max_industry_weight/LLM/OOS (搜索阶段使用)

        Returns:
            AlphaEntry with all metrics computed
        """
        # BUG-AUDIT (R8): reset the error category for this call so a
        # previous run's parser_error / data_error / calc_error is not
        # leaked into the next formula's metrics when
        # _compute_mock_metrics appends ``error_category`` to the
        # result dict.
        # Validate horizon: when caller passes an explicit value
        # (not None), it must be positive (>0); 0 / negative are invalid.
        # None is allowed and means "use self.horizon default".
        if horizon is not None and horizon <= 0:
            raise ValueError(
                f"horizon must be positive (>0), got {horizon}"
            )
        effective_horizon = horizon if horizon is not None else self.horizon
        self._last_error_category = None
        self._ensure_data_loaded(effective_horizon)

        actual_horizon = effective_horizon
        actual_pool = stock_pool if stock_pool else self.universe

        # H1: cache lookup — only cache the *deterministic* compute path.
        # We skip caching when caller passes a custom parser (parse_func) because
        # the parser identity can change behavior.
        # We also skip caching in fast mode — fast results shouldn't serve full-mode callers.
        cache_key = None
        if parse_func is None and not fast_mode:
            cache_key = _eval_cache_key(
                formula,
                actual_pool,
                actual_horizon,
                self.start_date,
                self.end_date,
                delay=self.delay,
            )
            # Encode force_oos in the key so OOS / non-OOS results don't collide.
            cache_key = f"{cache_key}|oos={int(bool(force_oos))}"
            cached = _eval_cache_get(cache_key)
            if cached is None:
                # L2 fallback: cross-run SQLite cache. Slower than the
                # process-local LRU (single SHA1 lookup), but it makes
                # repeat smart-pipeline runs reuse prior OOS work.
                persistent = _persistent_eval_cache()
                if persistent is not None:
                    cached = persistent.get(
                        expr=formula,
                        pool=actual_pool,
                        horizon=actual_horizon,
                        start_date=self.start_date,
                        end_date=self.end_date,
                        oos=bool(force_oos),
                    )
                    if cached is not None:
                        _eval_cache_put(cache_key, cached)
            if cached is not None:
                # Re-apply zoo percentiles since the cached zoo may have
                # changed since insertion.
                if zoo is not None:
                    cached.percentile_ranks = zoo.compute_percentile_ranks(
                        cached, stock_pool=actual_pool
                    )
                # Periodic cache-hit-rate log (also fires on hit path).
                try:
                    _cs = eval_cache_stats()
                    if (_cs["hits"] + _cs["misses"]) > 0 and (_cs["hits"] + _cs["misses"]) % 25 == 0:
                        _total = _cs["hits"] + _cs["misses"]
                        _hr = _cs["hit_rate"] * 100
                        logger.info(
                            f"[EvalCache] hits={_cs['hits']}/{_total} ({_hr:.0f}%) "
                            f"size={_cs['size']} | 当前公式(cache hit): {formula[:60]}"
                        )
                except Exception as _e:
                    logger.warning("[EvalCache] stats logging failed: %s", _e)
                _tt().record("eval:evaluate_formula", time.time() - _t0)
                return cached

        # 1. 解析表达式 → 计算因子值
        factor_values = None
        if self._parse_fn is None and self.expression_parser is not None:
            self._parse_fn = self._make_parse_wrapper()

        parser = parse_func if parse_func else self._parse_fn

        if parser is not None and self._price_df is not None:
            try:
                factor_values = parser(formula, self._price_df)
            except Exception as e:
                # v3.6: Classify error: parser_error / data_error / calc_error
                _err_str = str(e).lower()
                if "unknown function" in _err_str or "not a valid" in _err_str:
                    error_category = "parser_error"
                elif "column" in _err_str and ("not found" in _err_str or "missing" in _err_str or "does not exist" in _err_str):
                    error_category = "data_error"
                elif "divide by zero" in _err_str or "division by zero" in _err_str:
                    error_category = "calc_error"
                else:
                    error_category = "parser_error"
                # v3.7: Use ERROR level (not WARNING) for parse failures so
                # test fixtures and CI log scrapers can pick them up as
                # actual errors. Downstream callers (e.g. mocks that fall
                # back to neutral metrics) still treat them as soft.
                logger.error(
                    f"[Evaluator] 表达式解析失败 [{error_category}]: {formula[:80]}... | {e}",
                    exc_info=True,
                )
                self._last_error_category = error_category
                factor_values = None

        # 2. 计算回测指标
        # Track whether the factor produced any usable signal — used to skip
        # downstream LLM evaluation when the entire window is unusable
        # (all IC decay periods had valid_dates=0).
        has_valid_signal = True
        if factor_values is not None and self._forward_returns is not None:
            logger.info(f"[Evaluator] 计算回测指标, stocks={len(factor_values.unique()):,}, horizon={actual_horizon}d")
            metrics = self._compute_real_metrics(factor_values, actual_horizon)
            # BUG-AUDIT (2026-06-10, BUG-CACHED-IC-RACE): snapshot the
            # cached IC series under the RLock IMMEDIATELY after
            # ``_compute_real_metrics`` writes them (lines 1637-1638),
            # BEFORE the next block (IC decay, cache lookup, etc.) runs.
            # The original placement was after ``_compute_ic_decay``,
            # which left a window where a concurrent ``batch_evaluate``
            # worker could call ``_compute_real_metrics`` on its own
            # formula and overwrite ``_ic_series_cached`` /
            # ``_rank_ic_series_cached`` before the decay-adjusted IR
            # computation reads them (lines 943-946). On the cache-hit
            # path (ic_decay returned from cache), the snapshot still
            # holds the correct series because the same formula's
            # ``_compute_real_metrics`` wrote them just above.
            with self._cached_ic_lock:
                _ic_series_local = self._ic_series_cached
                _rank_ic_series_local = self._rank_ic_series_cached
            logger.info(f"[Evaluator] 指标计算完成, RankIC={metrics.get('rank_ic') or 0.0:.4f}, ICIR={metrics.get('ic_ir') or 0.0:.4f}")
            # fast_mode: 跳过 ICDecay (~70% 时间), max_industry_weight, LLM
            if not fast_mode:
                logger.info(f"[Evaluator] 计算 IC 衰减...")
                # 增量缓存: 同一 formula+pool+date_range 跳过重算
                # IC Decay 固定多周期 [5,10,20,40,60], 不依赖主 horizon
                ic_decay = None
                ic_key = (
                    _eval_cache_key(formula, actual_pool, 0, self.start_date, self.end_date, delay=self.delay)
                    if parse_func is None else None
                )
                # BUG-43: guard all OrderedDict access with the RLock
                # so concurrent ``batch_evaluate`` workers do not race
                # on the LRU order or drop a hot key.
                if ic_key is not None:
                    with self._ic_decay_cache_lock:
                        cached_ic = self._ic_decay_cache.get(ic_key)
                    if cached_ic is not None:
                        ic_decay = cached_ic
                        logger.info(f"[Evaluator] IC 衰减缓存命中: {formula[:60]}")
                if ic_decay is None:
                    ic_decay = self._compute_ic_decay(factor_values)
                    if ic_key is not None:
                        with self._ic_decay_cache_lock:
                            self._ic_decay_cache[ic_key] = ic_decay
                            if len(self._ic_decay_cache) > self._IC_DECAY_CACHE_MAX:
                                self._ic_decay_cache.popitem(last=False)
                logger.info(f"[Evaluator] IC 衰减计算完成, half_life={ic_decay.get('half_life') or 0.0:.1f}")
                metrics["ic_half_life"] = ic_decay.get("half_life") or 0.0
                # v5.0: recalculate IR using decay_adjusted_ir for consistency with batch_ic
                from qsearch.lib._ic_utils import decay_adjusted_ir
                _hl = ic_decay.get("half_life")
                # IC series already snapshotted at ``_ic_series_local`` /
                # ``_rank_ic_series_local`` immediately after
                # ``_compute_real_metrics`` (see the snapshot at line ~903).
                if _hl is not None and _hl > 0 and len(_ic_series_local) > 0:
                    metrics["ic_ir"] = round(decay_adjusted_ir(_ic_series_local, half_life=_hl), 4)
                if _hl is not None and _hl > 0 and len(_rank_ic_series_local) > 0:
                    metrics["rank_ir"] = round(decay_adjusted_ir(_rank_ic_series_local, half_life=_hl), 4)
                metrics["max_industry_weight"] = self._compute_max_industry_weight(factor_values)
                # If IC decay collected zero valid periods AND main metrics path
                # was 'mock' fallback (insufficient cross-section/overlap), the
                # factor produced no meaningful signal. Skip LLM scoring — calling
                # the LLM here would burn tokens to score noise.
                if not ic_decay.get("ic_by_period") and metrics.get("metric_path") == "mock":
                    has_valid_signal = False
                    logger.info(
                        "[Evaluator] 跳过 LLM 评估: IC 衰减全部周期 valid_dates=0 且 metric_path=mock"
                    )
            else:
                metrics["ic_half_life"] = 0.0
                metrics["max_industry_weight"] = 0.0
        else:
            metrics = self._compute_mock_metrics(formula, self._last_error_category)
            has_valid_signal = False

        # 3. 结构信息
        from qsearch.engine._expression_tools import ExpressionTools
        operators = ExpressionTools.extract_operators(formula)
        fields = ExpressionTools.extract_fields(formula)
        family = ExpressionTools.detect_operator_family(formula)
        subtree_hashes = ExpressionTools.extract_subtree_hashes(formula)
        nesting_depth = ExpressionTools.count_nesting_depth(formula)

        # 4. 构建 entry
        entry = AlphaEntry(
            expression=formula,
            normalized_expr=ExpressionTools.normalize_expression(formula),
            operators=operators,
            fields=fields,
            operator_family=family,
            subtree_hashes=subtree_hashes,
            nesting_depth=nesting_depth,
            metrics=metrics,
            source=SourceType.MCTS_FORMULA,
            stock_pool=actual_pool,
            horizon=actual_horizon,
        )

        # 5. LLM 评估 — use combined API when available to reduce calls
        # Short-circuit when there's no usable signal: avoids burning LLM
        # tokens on factors that the metrics path couldn't score.
        if not fast_mode:
            logger.info(f"[Evaluator] LLM 评估...")
            self._set_llm_scores(entry, formula, llm_client, has_valid_signal=has_valid_signal)

        # 6. 百分位排名（按同一 stock_pool）
        if zoo is not None:
            entry.percentile_ranks = zoo.compute_percentile_ranks(entry, stock_pool=actual_pool)

        # OOS validation
        if force_oos and not fast_mode and entry.metrics.get("metric_path", "mock") != "mock":
            n_dates = entry.metrics.get("n_dates_evaluated", 0)
            if n_dates >= 60:
                oos_entry = self.evaluate_with_oos(formula, zoo=zoo, llm_client=llm_client,
                                                   stock_pool=stock_pool, horizon=actual_horizon)
                entry.metrics["oos_rank_ic"] = oos_entry.metrics.get("oos_rank_ic", 0.0)
                entry.metrics["oos_ic_ir"] = oos_entry.metrics.get("oos_ic_ir", 0.0)
                entry.metrics["ic_stability"] = oos_entry.metrics.get("ic_stability", 0.0)
                # BUG-AUDIT (2026-06-10, BUG-FORCE-OOS-IS-IC): propagate the
                # clean in-sample (IS) rank_ic from evaluate_with_oos() back
                # to the entry. Without this, the entry's ``is_rank_ic``
                # metric is missing after caching, and downstream consumers
                # (_validation_gate._test_oos, zoo._add_locked) fall back to
                # ``entry.metrics["rank_ic"]`` — the full-data IC that is
                # contaminated with OOS samples. The contaminated value
                # inflates the in-sample signal, defeating the direction-
                # consistency check and letting direction-flipped factors
                # pass the gate. ``evaluate_with_oos()`` stores
                # ``is_rank_ic`` on ``oos_entry.metrics`` (line 1254) but
                # the force_oos path was only copying ``oos_rank_ic``,
                # ``oos_ic_ir``, and ``ic_stability`` — ``is_rank_ic``
                # was silently dropped.
                _is_ic = oos_entry.metrics.get("is_rank_ic")
                if _is_ic is not None:
                    entry.metrics["is_rank_ic"] = _is_ic

        # H1: populate cache for future hits.
        if cache_key is not None:
            _eval_cache_put(cache_key, entry)
            # Mirror into the cross-run SQLite cache (best-effort).
            persistent = _persistent_eval_cache()
            if persistent is not None:
                try:
                    persistent.put(
                        expr=formula,
                        pool=actual_pool,
                        horizon=actual_horizon,
                        start_date=self.start_date,
                        end_date=self.end_date,
                        oos=bool(force_oos),
                        entry=entry,
                    )
                except Exception as _persist_e:
                    logger.warning("[EvalCache] persistent put failed: %s", _persist_e)

        # Periodic cache-hit-rate log: tells us if MCTS is re-evaluating the
        # same formulas (wasted work) or genuinely exploring new ground.
        try:
            _cs = eval_cache_stats()
            if _cs["hits"] + _cs["misses"] > 0 and (_cs["hits"] + _cs["misses"]) % 25 == 0:
                _total = _cs["hits"] + _cs["misses"]
                _hr = _cs["hit_rate"] * 100
                logger.info(
                    f"[EvalCache] hits={_cs['hits']}/{_total} ({_hr:.0f}%) "
                    f"size={_cs['size']} | 当前公式: {formula[:60]}"
                )
        except Exception as _cs_e:
            logger.warning("[EvalCache] miss-path stats failed: %s", _cs_e)

        # Per-eval summary log: lets us see the rank_ic distribution across
        # all 92 evaluate() calls in a run, and whether each one passed L0.
        # Logs the FINAL entry (post-LLM, post-OOS) so we can compare against
        # F_zoo and existing factors.
        # BUG-AUDIT (R8-1): `.get(k, 0.0)` does NOT coerce a stored
        # `None` (e.g. when sqlite returns NULL for rank_ic/ic_ir).
        # The next two `abs(...) >= L0_*` comparisons would otherwise
        # raise TypeError ("'<' not supported between instances of
        # 'NoneType' and 'int'") and the whole evaluation call would
        # crash. Use `or 0.0` so the L0 gate treats None as no-signal.
        _final_ric = entry.metrics.get("rank_ic", 0.0) or 0.0
        _final_ir = entry.metrics.get("ic_ir", 0.0) or 0.0
        _mp = entry.metrics.get("metric_path", "?")
        # BUG-AUDIT (R8-1): `.get(k, 0.0)` does NOT coerce a stored
        # `None` (e.g. when sqlite returns NULL for rank_ic/ic_ir).
        # The next two `abs(...) >= L0_*` comparisons would otherwise
        # raise TypeError ("'<' not supported between instances of
        # 'NoneType' and 'int'") and the whole evaluation call would
        # crash. Use `or 0.0` so the L0 gate treats None as no-signal.
        # P0.1: pool-size adaptive IR — same scaling curve as
        # services/batch_ic.py:lightweight_filter (50ce376), so a fixed
        # 0.30 threshold no longer systematically rejects real signal
        # on small pools (hs300/sz50/small_scale).
        _n_stocks = _infer_pool_size(actual_pool)
        # Use the instance-level threshold from config propagation (set by
        # smart_pipeline._create_evaluator_pool / _propagate_l0_thresholds).
        # Fall back to the hardcoded constant when the instance attribute
        # was never set (e.g. standalone evaluator usage).
        # BUG-MOCK-FULL (2026-06-08 Pass 2): use ``hasattr`` to
        # distinguish "attribute missing" (fall through to SSOT) from
        # "attribute present, including 0.0" (honour the value). A
        # caller passing ``l0_ic_threshold=0.0`` is making a
        # legitimate "no signal allowed" request and must not be
        # silently coerced to ``L0_IC_MIN``.
        if self._ic_threshold is not None:
            _l0_ic = self._ic_threshold
        else:
            _l0_ic = L0_IC_MIN
        if self._ir_threshold is not None:
            _l0_ir = self._ir_threshold
        else:
            _l0_ir = L0_IR_MIN
        _effective_ir = adjusted_ir_threshold(_n_stocks, _l0_ir)
        if _effective_ir != _l0_ir:
            logger.info(
                f"[EvalResult-L0] pool={actual_pool} n_stocks={_n_stocks}, "
                f"IR threshold relaxed {_l0_ir:.2f}→{_effective_ir:.2f}"
            )
        # 修复: 之前 mock path (evaluator 降级返回的哈希伪指标) 也会被算作 L0✓,
        # 让 ts_delta(close,N)/close - ts_delta(close,N)/close 这类 X-X 自抵消
        # 公式被标记为通过。修复后 mock path 只能 L0✗, 真实评估走 'full' 才算通过。
        _l0_pass = (
            _mp == "full"
            and (abs(_final_ric) >= _l0_ic)
            and (abs(_final_ir) >= _effective_ir)
        )
        _mode_tag = "fast" if fast_mode else "full"
        _l0_tag = "L0✓" if _l0_pass else "L0✗"
        logger.info(
            f"[EvalResult] {actual_pool:<12} h={actual_horizon} "
            f"ric={_final_ric:+.4f} ir={_final_ir:+.3f} "
            f"path={_mp:<8} mode={_mode_tag:<5} {_l0_tag} | {formula[:70]}"
        )

        _tt().record("eval:evaluate_formula", time.time() - _t0)
        return entry

    def fast_evaluate(
        self,
        formula: str,
        zoo: "AlphaZoo | None" = None,
        stock_pool: str = "",
        horizon: int | None = None,
        parse_func: "Callable | None" = None,
        date_fraction: float = 0.7,
    ) -> "AlphaEntry | None":
        """Lightweight fast-evaluate -- uses 70% dates, skips IC decay and LLM.
        Use case: MCTS param_sweep screening.
        Returns AlphaEntry or None.
        """
        _t0 = time.time()
        if horizon is not None and horizon <= 0:
            raise ValueError(f"horizon must be positive (>0), got {horizon}")
        effective_horizon = horizon if (horizon is None or horizon > 0) else self.horizon
        actual_horizon = effective_horizon if (effective_horizon is not None and effective_horizon > 0) else self.horizon
        actual_pool = stock_pool if stock_pool else self.universe

        with self._fast_eval_lock:
            self._ensure_data_loaded(effective_horizon)
            if self._price_df is None:
                return None

            # use only first date_fraction of dates
            all_dates = sorted(self._price_df["trade_date"].unique())
            n_cut = max(20, int(len(all_dates) * date_fraction))
            fast_dates = all_dates[:n_cut]
            fast_price = self._price_df[self._price_df["trade_date"].isin(fast_dates)]

            saved_price = self._price_df
            self._price_df = fast_price
            if self._price_df is not None:
                self._compute_forward_returns(actual_horizon)
            else:
                self._forward_returns = None

            try:
                parser = parse_func if parse_func else (self._parse_fn if self._parse_fn is not None else (self._make_parse_wrapper() if self.expression_parser is not None else None))
                factor_values = None
                if parser is not None and self._price_df is not None:
                    try:
                        factor_values = parser(formula, self._price_df)
                    except Exception:
                        return None

                if factor_values is None:
                    return None

                metrics = self._compute_real_metrics(factor_values, actual_horizon)
                if metrics.get("metric_path") == "mock":
                    return None

                import numpy as np
                from qsearch.engine.zoo import AlphaEntry as _AE
                from qsearch.engine._expression_tools import ExpressionTools as _ET
                entry = _AE(
                    expression=formula,
                    normalized_expr=_ET.normalize_expression(formula),
                    operators=_ET.extract_operators(formula),
                    fields=_ET.extract_fields(formula),
                    operator_family=_ET.detect_operator_family(formula),
                    subtree_hashes=_ET.extract_subtree_hashes(formula),
                    nesting_depth=_ET.count_nesting_depth(formula),
                    metrics=metrics or {},
                )
                if zoo is not None:
                    entry.percentile_ranks = zoo.compute_percentile_ranks(
                        entry, stock_pool=actual_pool
                    )
                entry.llm_overfitting_score = 50
                _tt().record("eval:fast_evaluate_formula", time.time() - _t0)
                return entry
            finally:
                self._price_df = saved_price
                if self._price_df is not None:
                    self._compute_forward_returns(actual_horizon)

    def evaluate_with_oos(
        self,
        formula: str,
        zoo: AlphaZoo | None = None,
        llm_client=None,
        stock_pool: str = "",
        horizon: int | None = None,
        oos_ratio: float = 0.3,
        parse_func: Callable | None = None,
    ) -> AlphaEntry:
        """
        带样本外验证的评估。

        按时间顺序 70/30 切分 IS/OOS：
        - IS: 计算所有标准指标
        - OOS: 计算 RankIC 和 IC_IR
        - 返回 entry 时在 metrics 中加入 oos_rank_ic 和 oos_ic_ir

        H4 优化: 使用日期 mask 切片复用现有 self._price_df / self._forward_returns,
        不再 new 两个 Evaluator 实例重新加载数据。
        """

        # Get the original entry first (on full data) for structural info.
        # force_oos=False avoids infinite recursion: evaluate() defaults
        # force_oos=True, which would call evaluate_with_oos() again.
        full_entry = self.evaluate(formula, zoo=zoo, llm_client=llm_client,
                                   stock_pool=stock_pool, horizon=horizon,
                                   parse_func=parse_func, force_oos=False)
        actual_horizon = horizon if (horizon is not None and horizon > 0) else self.horizon

        # Temporal split for OOS
        self._ensure_data_loaded(actual_horizon)

        if self._price_df is None:
            return full_entry

        df = self._price_df.sort_values("trade_date")
        dates = sorted(df["trade_date"].unique())
        split_idx = int(len(dates) * (1 - oos_ratio))
        if split_idx < 20 or len(dates) - split_idx < 20:
            # Not enough data for split
            full_entry.metrics["oos_rank_ic"] = 0.0
            full_entry.metrics["oos_ic_ir"] = 0.0
            full_entry.metrics["ic_stability"] = 0.0
            full_entry.metrics["_oos_data_insufficient"] = True
            return full_entry

        is_end_date = dates[split_idx - 1]
        oos_start_date = dates[split_idx]

        # H4: in-place compute on date-sliced data instead of new Evaluator()
        is_metrics = self._evaluate_on_slice(
            formula,
            start_date=None,  # use beginning
            end_date=is_end_date,
            horizon=actual_horizon,
            parse_func=parse_func,
        )
        oos_metrics = self._evaluate_on_slice(
            formula,
            start_date=oos_start_date,
            end_date=None,
            horizon=actual_horizon,
            parse_func=parse_func,
        )

        full_entry.metrics["oos_rank_ic"] = float(oos_metrics.get("rank_ic", 0.0))
        full_entry.metrics["oos_ic_ir"] = float(oos_metrics.get("ic_ir", 0.0))

        # BUG-AUDIT fix (Bug 25): surface the in-sample (IS) rank_ic back onto
        # the entry so downstream consumers (notably _validation_gate._test_oos
        # when it reuses cached OOS metrics) can compare OOS-rank_ic against
        # the *true* train-period IC rather than the rank_ic that was computed
        # on the *full* data — the latter is contaminated with OOS samples
        # and inflates the in-sample signal, defeating the direction-consistency
        # check.
        is_ic = float(is_metrics.get("rank_ic", 0.0))
        full_entry.metrics["is_rank_ic"] = is_ic
        oos_ic = full_entry.metrics["oos_rank_ic"]
        denom = max(abs(is_ic), 0.01)
        full_entry.metrics["ic_stability"] = max(0.0, 1.0 - abs(oos_ic - is_ic) / denom)
        return full_entry

    def _evaluate_on_slice(
        self,
        formula: str,
        start_date,
        end_date,
        horizon: int,
        parse_func: Callable | None = None,
    ) -> dict:
        """Compute IC / IR metrics on a date-bounded slice of self._price_df.

        Returns a dict with at least {rank_ic, ic_ir}. Used by evaluate_with_oos
        to avoid spinning up a whole new Evaluator instance per slice.

        BUG-AUDIT (2026-06-10, BUG-EV-SLICE-LEAK): the previous
        implementation parsed the factor expression on the FULL
        ``_price_df`` (via ``df_sorted = self._price_df.sort_values(...)``)
        and then date-filtered the resulting factor values. Time-series
        operators (``ts_mean``, ``ts_stddev``, ``ts_rank``, ``delay``,
        ``shift`` etc.) at dates near the IS/OOS boundary could see OOS
        data in their rolling window, leaking future information into
        the in-sample factor values. The fix: filter ``df_sorted`` to
        only the requested date range BEFORE calling the parser, so
        time-series operators have no window beyond the slice boundary.

        Forward returns still need the full-sorted dataframe (for the
        ``shift(-horizon)`` to work correctly at dates near the end of
        the slice), but the factor parse is now date-bounded.
        """
        if self._price_df is None:
            logger.debug("[_evaluate_on_slice] price_df is None — OOS 0.0")
            return {"rank_ic": 0.0, "ic_ir": 0.0}

        if self._parse_fn is None and self.expression_parser is not None:
            self._parse_fn = self._make_parse_wrapper()
        parser = parse_func if parse_func else self._parse_fn
        if parser is None:
            logger.debug("[_evaluate_on_slice] parser is None — OOS 0.0")
            return {"rank_ic": 0.0, "ic_ir": 0.0}

        # Build the full sorted frame (needed for forward-return shifts).
        df_sorted = self._price_df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)

        # BUG-AUDIT (2026-06-10, BUG-EV-SLICE-LEAK): filter the *parser
        # input* to the requested date range BEFORE parsing. Time-series
        # operators (ts_mean, ts_stddev, delay, shift, etc.) use a rolling
        # window over the input dataframe's time axis — if the input
        # contains OOS dates, the rolling window leaks OOS data into IS
        # factor values at dates near the boundary. The forward-return
        # computation below still uses the full ``df_sorted`` (correct,
        # because ``shift(-horizon)`` at the last slice date needs price
        # data beyond the slice), but the factor values are now
        # uncontaminated.
        _parse_df = df_sorted.copy()
        if start_date is not None:
            _parse_df = _parse_df[_parse_df["trade_date"] >= start_date]
        if end_date is not None:
            _parse_df = _parse_df[_parse_df["trade_date"] <= end_date]
        if len(_parse_df) < 20:
            logger.info("[_evaluate_on_slice] parse_df too small after date filter: n=%d < 20 — OOS 0.0", len(_parse_df))
            return {"rank_ic": 0.0, "ic_ir": 0.0}

        try:
            factor_values = parser(formula, _parse_df)
        except Exception as e:
            logger.info("[_evaluate_on_slice] parse failed for '%s': %s — OOS 0.0",
                         formula[:60], e)
            return {"rank_ic": 0.0, "ic_ir": 0.0}

        if factor_values is None:
            logger.debug("[_evaluate_on_slice] factor_values is None — OOS 0.0")
            return {"rank_ic": 0.0, "ic_ir": 0.0}

        if self.delay > 0:
            cb = df_sorted.groupby("stock_code")["close"].shift(-self.delay)
            cs = df_sorted.groupby("stock_code")["close"].shift(-(self.delay + horizon))
            fwd_ret = cs / cb.replace(0, np.nan) - 1
        else:
            cf = df_sorted.groupby("stock_code")["close"].shift(-horizon)
            fwd_ret = cf / df_sorted["close"].replace(0, np.nan) - 1
        idx = pd.MultiIndex.from_frame(df_sorted[["trade_date", "stock_code"]])
        fr = pd.Series(fwd_ret.values, index=idx, name="forward_return")

        # 3. Ensure factor_values has MultiIndex for date slicing.
        # BUG-AUDIT (2026-06-08): the parser above (line 1235) is
        # now given ``df_sorted`` (sorted by stock_code, trade_date)
        # and the forward-return index at line 1254 is built from
        # the same ``df_sorted``. When the parser returns a
        # non-MultiIndex flat Series, the values are in
        # ``df_sorted`` order and the ``fv_idx`` constructed from
        # the same frame is correctly aligned. The previous
        # implementation parsed on ``self._price_df`` (unsorted) and
        # assigned the ``df_sorted`` MultiIndex to those values —
        # any parser that preserved input order would then have its
        # values paired with the wrong (trade_date, stock_code)
        # keys, producing nonsensical per-date Spearman correlations.
        # The length check at the next block only verifies count, not
        # order, so the misalignment was silent.
        if not isinstance(factor_values.index, pd.MultiIndex):
            fv_idx = pd.MultiIndex.from_frame(_parse_df[["trade_date", "stock_code"]])
            if len(fv_idx) == len(factor_values):
                factor_values = pd.Series(factor_values.values, index=fv_idx)
            else:
                logger.info("[_evaluate_on_slice] len mismatch: fv=%d vs idx=%d — OOS 0.0",
                            len(factor_values), len(fv_idx))
                return {"rank_ic": 0.0, "ic_ir": 0.0}

        date_level = factor_values.index.get_level_values("trade_date")
        mask = pd.Series(True, index=factor_values.index)
        if start_date is not None:
            mask &= date_level >= start_date
        if end_date is not None:
            mask &= date_level <= end_date
        fv_slice = factor_values[mask].replace([np.inf, -np.inf], np.nan).dropna()
        if len(fv_slice) < 20:
            logger.info("[_evaluate_on_slice] fv_slice too small: n=%d < 20 — OOS 0.0", len(fv_slice))
            return {"rank_ic": 0.0, "ic_ir": 0.0}

        fr_dates = fr.index.get_level_values("trade_date")
        fr_mask = pd.Series(True, index=fr.index)
        if start_date is not None:
            fr_mask &= fr_dates >= start_date
        if end_date is not None:
            fr_mask &= fr_dates <= end_date
        fr_slice = fr[fr_mask].replace([np.inf, -np.inf], np.nan).dropna()
        if len(fr_slice) < 20:
            logger.info("[_evaluate_on_slice] fr_slice too small: n=%d < 20 — OOS 0.0", len(fr_slice))
            return {"rank_ic": 0.0, "ic_ir": 0.0}

        # 4. Per-date Spearman via rank+corr.
        common = fv_slice.index.intersection(fr_slice.index)
        if len(common) < 20:
            logger.info("[_evaluate_on_slice] common index too small: n=%d < 20 — OOS 0.0", len(common))
            return {"rank_ic": 0.0, "ic_ir": 0.0}

        fv_rank = fv_slice.loc[common].groupby(level="trade_date").rank()
        fr_rank = fr_slice.loc[common].groupby(level="trade_date").rank()
        tmp = pd.DataFrame({"fv": fv_rank, "fr": fr_rank})
        ic_per_date: list[float] = []
        for d, g in tmp.groupby(level="trade_date"):
            if len(g) < self.min_stocks_per_date:
                continue
            fv_std = g["fv"].std()
            fr_std = g["fr"].std()
            if not (np.isfinite(fv_std) and np.isfinite(fr_std)) or fv_std <= 1e-12 or fr_std <= 1e-12:
                continue
            c = g["fv"].corr(g["fr"])
            if c is not None and not np.isnan(c):
                ic_per_date.append(float(c))
        if not ic_per_date:
            n_dates = len(common.get_level_values("trade_date").unique()) if isinstance(common.index, pd.MultiIndex) else 0
            logger.info("[_evaluate_on_slice] no valid IC dates — OOS 0.0 (n_dates=%d)", n_dates)
            return {"rank_ic": 0.0, "ic_ir": 0.0}
        ic_mean = float(np.mean(ic_per_date))
        ic_std = float(np.std(ic_per_date))
        ic_ir = ic_mean / ic_std if ic_std > 1e-9 else 0.0
        return {"rank_ic": ic_mean, "ic_ir": ic_ir}

    def batch_evaluate(
        self,
        formulas: list[str],
        zoo: AlphaZoo | None = None,
        llm_client=None,
        stock_pool: str = "",
        horizon: int | None = None,
        max_workers: int | None = None,
    ) -> list[AlphaEntry]:
        """v3.3: 批量评估多个公式 (并行).

        串行 evaluate() 单次 58.9s, 串行 N 个公式 ~ N×58.9s.
        本方法用 ThreadPoolExecutor 并行调度, 数据已在 _DATA_CACHE 中共享,
        实际节省时间主要在 per-date Python for loop + LLM 调用可重叠.

        Args:
            formulas: 公式列表
            zoo: F_zoo (用于百分位排名)
            llm_client: LLM 客户端
            stock_pool: 股票池名称
            horizon: 预测周期
            max_workers: 最大并发 (None = os.cpu_count())

        Returns: 与 formulas 同序的 AlphaEntry 列表. 失败公式返回 fallback entry.
        """
        if not formulas:
            return []
        # 先确保数据加载一次, 后续所有 evaluate 共享 cache
        actual_horizon = horizon if (horizon is not None and horizon > 0) else self.horizon
        self._ensure_data_loaded(actual_horizon)
        actual_pool = stock_pool if stock_pool else self.universe
        workers = max_workers or min(len(formulas), os.cpu_count() or 4)
        logger.info(
            f"[Evaluator.batch_evaluate] {len(formulas)} formulas, {workers} workers, "
            f"pool={actual_pool}, horizon={actual_horizon}d"
        )
        results: list[AlphaEntry | None] = [None] * len(formulas)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            future_to_idx = {
                ex.submit(
                    self.evaluate,
                    f,
                    zoo=zoo,
                    llm_client=llm_client,
                    stock_pool=stock_pool,
                    horizon=horizon,
                ): i
                for i, f in enumerate(formulas)
            }
            for fut in as_completed(future_to_idx):
                idx = future_to_idx[fut]
                try:
                    results[idx] = fut.result()
                except Exception as e:
                    logger.warning(
                        f"[Evaluator.batch_evaluate] formula[{idx}] failed: "
                        f"{formulas[idx][:60]}... | {e}"
                    )
                    results[idx] = self._build_failed_entry(formulas[idx], str(e))
        # Fill any missing slots with failed entry
        for i, r in enumerate(results):
            if r is None:
                results[i] = self._build_failed_entry(formulas[i], "no_result")
        return results

    def _build_failed_entry(self, formula: str, error: str) -> AlphaEntry:
        """v3.3: 构造一个失败占位 entry (避免 batch 评估时 None 污染).

        Falls back to a minimal dict-based entry if AlphaEntry
        construction itself fails, so callers never receive None
        (BUG-BUILD-FAILED-NONE).
        """
        from qsearch.engine.zoo import AlphaEntry
        try:
            return AlphaEntry(
                expression=formula,
                metrics={"rank_ic": 0.0, "ic_ir": 0.0, "error": error, "active": False},
            )
        except Exception:
            # Last-resort fallback: construct a bare entry without
            # going through AlphaEntry.__init__ validation.
            entry = object.__new__(AlphaEntry)
            entry.expression = formula
            entry.normalized_expr = ""
            entry.metrics = {"rank_ic": 0.0, "ic_ir": 0.0, "error": error, "active": False}
            entry.id = ""
            entry.operators = []
            entry.fields = []
            entry.operator_family = ""
            entry.subtree_hashes = []
            entry.nesting_depth = 0
            entry.percentile_ranks = {}
            entry.llm_score = 0.0
            entry.llm_reasoning = ""
            return entry

    def _make_parse_wrapper(self) -> Callable:
        """创建表达式解析包装器: formula + DataFrame → factor_values (MultiIndex Series)"""
        parser = self.expression_parser

        def wrapped(formula: str, df: pd.DataFrame):
            # Fast-path: Rust engine for factor evaluation
            try:
                # BUG-RB-READ2 (2026-06-08 Pass 2): read the flag
                # through the lock-protected helper. A bare
                # ``RUST_ENABLED`` read here can desync from
                # ``_record_backtest_crash``'s mid-flip write under
                # free-threaded CPython 3.13t+ / PyPy-STM.
                from qsearch.infra.rust_bridge import _is_rust_enabled, eval_factor_expression
                if _is_rust_enabled():
                    result = eval_factor_expression(df, formula)
                    if isinstance(result, pd.Series):
                        if not isinstance(result.index, pd.MultiIndex):
                            result = result.copy()
                            result.index = pd.MultiIndex.from_arrays(
                                [df["trade_date"], df["stock_code"]],
                                names=["trade_date", "stock_code"]
                            )
                        return result
            except Exception as _rust_e:
                logger.debug("Rust eval fallback for %.60s: %s", formula, _rust_e)
            callable_fn = parser(formula)
            result = callable_fn(df)
            if isinstance(result, pd.Series):
                # Convert flat index to MultiIndex for alignment with forward returns
                if not isinstance(result.index, pd.MultiIndex):
                    result = result.copy()
                    result.index = pd.MultiIndex.from_arrays(
                        [df["trade_date"], df["stock_code"]],
                        names=["trade_date", "stock_code"]
                    )
                return result
            if isinstance(result, pd.DataFrame):
                s = result.iloc[:, 0].copy()
                if not isinstance(s.index, pd.MultiIndex):
                    s.index = pd.MultiIndex.from_arrays(
                        [df["trade_date"], df["stock_code"]],
                        names=["trade_date", "stock_code"]
                    )
                return s
            raise ValueError(f"Unexpected parse result type: {type(result)}")

        return wrapped

    def _compute_real_metrics(
        self, factor_values: pd.Series, horizon: int
    ) -> dict:
        default = self._compute_mock_metrics("")
        metric_path = "full"

        try:
            if not isinstance(factor_values.index, pd.MultiIndex):
                default_idx = pd.MultiIndex.from_product(
                    [self._price_df["trade_date"].unique(),
                     self._price_df["stock_code"].unique()],
                    names=["trade_date", "stock_code"]
                )
                factor_values = factor_values.reindex(default_idx)

            fv = factor_values.replace([np.inf, -np.inf], np.nan).dropna()
            fr = self._forward_returns.replace([np.inf, -np.inf], np.nan).dropna()

            common_idx = fv.index.intersection(fr.index)
            if len(common_idx) < 20:
                return default

            fv = fv.loc[common_idx]
            fr = fr.loc[common_idx]

            # H3 vectorized: groupby transform replaces per-date spearmanr/corrcoef loop.
            # For 700+ dates this cuts _compute_real_metrics from ~13s to <1s.
            dates = fv.index.get_level_values("trade_date")
            unique_dates = dates.unique()
            n_total_dates = len(unique_dates)

            # --- Pearson IC per date: z-score → cross-product → mean = r ---
            f_mean = fv.groupby("trade_date", sort=False).transform("mean")
            f_std = fv.groupby("trade_date", sort=False).transform("std")
            r_mean = fr.groupby("trade_date", sort=False).transform("mean")
            r_std = fr.groupby("trade_date", sort=False).transform("std")
            f_z = (fv - f_mean) / f_std.where(f_std > 0)
            r_z = (fr - r_mean) / r_std.where(r_std > 0)
            both_ok = f_z.notna() & r_z.notna()
            ic_by_date = (f_z.where(both_ok) * r_z.where(both_ok)
                         ).groupby(dates, sort=False).mean()
            ic_list = ic_by_date.dropna().tolist()

            # --- Spearman RankIC per date: rank → z-score → cross-product ---
            fp = fv.groupby("trade_date", sort=False).rank(pct=True)
            rp = fr.groupby("trade_date", sort=False).rank(pct=True)
            fp_mean = fp.groupby("trade_date", sort=False).transform("mean")
            fp_std = fp.groupby("trade_date", sort=False).transform("std")
            rp_mean = rp.groupby("trade_date", sort=False).transform("mean")
            rp_std = rp.groupby("trade_date", sort=False).transform("std")
            fp_z = (fp - fp_mean) / fp_std.where(fp_std > 0)
            rp_z = (rp - rp_mean) / rp_std.where(rp_std > 0)
            both_rank_ok = fp_z.notna() & rp_z.notna()
            rank_ic_by_date = (fp_z.where(both_rank_ok) * rp_z.where(both_rank_ok)
                              ).groupby(dates, sort=False).mean()
            rank_ic_list = rank_ic_by_date.dropna().tolist()

            # --- Long-Short 收益: top 20% long, bottom 20% short ---
            # Minimal per-date loop — cheap (no spearmanr, just sort + mean)
            ls_rets = []
            for date in unique_dates:
                try:
                    f_date = fv.loc[date]
                    r_date = fr.loc[date]
                except KeyError:
                    continue
                common = f_date.index.intersection(r_date.index)
                f_clean = f_date.loc[common].astype(float)
                r_clean = r_date.loc[common].astype(float)
                n = len(f_clean)
                # BUG-AUDIT: hardcoded ``n < 10`` was inconsistent with
                # line 1165 / 1522 which use ``self.min_stocks_per_date``.
                # For pool-size-aware test/smoke pools (small_scale, test)
                # the L0 floor is relaxed to 2 — keeping the LS gate at
                # 10 silently emptied ls_rets for those pools even when
                # IC numbers were correctly computed. Use the same
                # pool-aware threshold as the rest of the metric path.
                if n < self.min_stocks_per_date:
                    continue
                n_top = max(1, n // 5)
                if n_top * 2 > n:
                    continue
                sorted_asc = f_clean.values.argsort()
                top_ret = float(r_clean.iloc[sorted_asc[-n_top:]].mean())
                bot_ret = float(r_clean.iloc[sorted_asc[:n_top]].mean())
                ls_rets.append(top_ret - bot_ret)

            if not ic_list and not rank_ic_list:
                return default

            # Store per-date IC arrays for decay-adjusted IR recalculation
            # BUG-AUDIT (2026-06-06, BUG-CACHED-IC): guard the instance
            # attribute mutation with the RLock so a concurrent
            # ``batch_evaluate`` worker does not clobber our values
            # between this write and the read at the call site that
            # uses them in ``_compute_ic_decay`` /
            # ``decay_adjusted_ir`` below.
            with self._cached_ic_lock:
                self._ic_series_cached = np.array(ic_list) if len(ic_list) > 0 else np.array([])
                self._rank_ic_series_cached = np.array(rank_ic_list) if len(rank_ic_list) > 0 else np.array([])
            ic_mean = float(np.mean(ic_list)) if ic_list else 0.0
            ic_std = float(np.std(ic_list)) if len(ic_list) > 1 else 0.01
            rank_ic = float(np.mean(rank_ic_list)) if rank_ic_list else 0.0
            rank_ic_std = float(np.std(rank_ic_list)) if len(rank_ic_list) > 1 else 0.01
            ic_win_rate = float(np.mean([1 if x > 0 else 0 for x in rank_ic_list])) if rank_ic_list else 0.5

            ic_ir = ic_mean / max(ic_std, 0.001)
            rank_ir = rank_ic / max(rank_ic_std, 0.001)

            # 换手率
            try:
                ranked = fv.groupby(level="trade_date").rank(pct=True)
                abs_diff = ranked.groupby(level="stock_code").diff().abs()
                turnover = abs_diff.mean()
                if np.isnan(turnover) or turnover <= 0:
                    turnover = 0.3
            except Exception:
                turnover = 0.3

            # Sharpe / 年化收益 / 最大回撤 ← 基于 LS 组合收益
            if len(ls_rets) >= 5:
                metric_path = "full"
                ls_arr = np.array(ls_rets)
                sharpe = float(np.mean(ls_arr) / max(np.std(ls_arr), 0.001)
                               * np.sqrt(252.0 / horizon))
                sharpe = float(np.clip(sharpe, -10, 10))
                annual_return = float(np.mean(ls_arr) * 252.0 / horizon)

                cumret = np.cumprod(1.0 + ls_arr)
                running_max = np.maximum.accumulate(cumret)
                safe_max = np.where(running_max > 0.0, running_max, np.nan)
                with np.errstate(divide="ignore", invalid="ignore"):
                    drawdowns = np.where(running_max > 0.0, (cumret - running_max) / safe_max, -1.0)
                finite_dd = drawdowns[np.isfinite(drawdowns)]
                max_dd = float(-np.min(finite_dd)) if len(finite_dd) > 0 else 0.0
                max_dd = float(np.clip(max_dd, 0.0, 1.0))
            elif len(rank_ic_list) >= 5:
                metric_path = "ic_approx"
                sharpe = np.mean(rank_ic_list) / max(np.std(rank_ic_list), 0.001) \
                         * np.sqrt(252.0 / horizon)
                sharpe = float(np.clip(sharpe, -10, 10))
                annual_return = rank_ic * np.sqrt(252.0 / horizon) if rank_ic else 0.0
                max_dd = 0.5
            else:
                metric_path = "mock"
                # BUG-AUDIT (BUG-44): use ``.get(k, 0.0)`` instead of
                # hardcoded ``[]`` indexing. If ``_compute_mock_metrics``
                # is ever extended to omit a key (e.g. a stripped-down
                # mock for a downstream test), bare ``[]`` raises
                # ``KeyError`` mid-metric-computation and the whole
                # evaluation crashes. The ``or 0.0`` also coerces a
                # stored ``None`` to a numeric 0.0 (sqlite NULL pattern).
                sharpe = default.get("sharpe", 0.0) or 0.0
                annual_return = default.get("annual_return", 0.0) or 0.0
                max_dd = default.get("max_drawdown", 0.0) or 0.0

            n_stocks_evaluated = len(common_idx.get_level_values("stock_code").unique()) if len(common_idx) > 0 else 0
            n_dates_evaluated = n_total_dates
            return {
                "ic_mean": round(ic_mean, 6),
                "rank_ic": round(rank_ic, 6),
                "ic_ir": round(ic_ir, 4),
                "rank_ir": round(rank_ir, 4),
                "sharpe": round(sharpe, 4),
                "turnover": round(turnover, 4),
                "max_drawdown": round(max_dd, 4),
                "annual_return": round(annual_return, 4),
                "ic_win_rate": round(ic_win_rate, 4),
                "metric_path": metric_path,
                "n_stocks_evaluated": n_stocks_evaluated,
                "n_dates_evaluated": n_dates_evaluated,
            }

        except Exception as e:
            logger.debug(f"[Evaluator] 指标计算异常: {e}")
            return default

    def _compute_mock_metrics(self, formula: str = "", error_category: str | None = None) -> dict:
        """模拟指标 (降级模式) — v3.0: 公式哈希决定性非零值，让 MCTS 门控可过"""
        import hashlib
        # BUG-AUDIT (2026-06-10, BUG-MOCK-HASH): the previous code used
        # Python built-in ``hash()`` (randomized per-process
        # by PYTHONHASHSEED) and then fed the result into md5. The
        # same formula produced different mock metrics on each interpreter
        # invocation, violating the "deterministic" contract in the docstring.
        # Hash the formula string directly via md5 so mock metrics are
        # reproducible across processes.
        seed = int(hashlib.md5(formula.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        rank_ic = 0.012 + seed * 0.038  # 0.012 ~ 0.050
        ic_ir = rank_ic * (5 + seed * 10)  # IR 与 IC 正相关
        # BUG-AUDIT (2026-06-08, BUG-MOCK-FULL): the previous condition
        # ``metric_path = "full" if getattr(self, '_is_mock', False) else
        # "mock"`` conflated two distinct states. ``self._is_mock`` is
        # set to True both (a) intentionally when the test harness
        # constructs an evaluator with ``use_mock_fallback=True`` and
        # NO real data provider, AND (b) incidentally when the data
        # provider's ``load_price_data`` raises an exception (line 545
        # ``self._use_mock_data()``). In the (b) path the
        # ``metric_path="full"`` decision let hash-based mock entries
        # (rank_ic in [0.012, 0.05]) silently pass the L0 gate (the
        # gate at line 990 only accepts ``metric_path == "full"``),
        # polluting the zoo with random-mock factors.
        #
        # Fix: separate the two states. ``_explicit_mock`` is set
        # ONLY at construction time when the caller explicitly opts
        # into mock mode (no provider, or ``use_mock_fallback=True``
        # with provider=None); the incidental fallback path keeps
        # ``_is_mock=True`` but ``_explicit_mock=False`` so the
        # metric_path stays "mock" and the L0 gate rejects the
        # entry. Construction-time explicit mock still gets
        # ``metric_path="full"`` for test fixtures that need it.
        metric_path = "full" if getattr(self, "_explicit_mock", False) else "mock"
        result = {
            "ic_mean": rank_ic * 0.9,
            "rank_ic": rank_ic,
            "ic_ir": ic_ir,
            "rank_ir": ic_ir * 0.8,
            "sharpe": 0.5 + seed * 1.5,
            "turnover": 0.2 + seed * 0.3,
            "max_drawdown": -(0.05 + seed * 0.1),
            "annual_return": rank_ic * 5,
            "ic_win_rate": 0.5 + seed * 0.15,
            "metric_path": metric_path,
            "mock_indicator": True,
            "n_stocks_evaluated": 5,
            "n_dates_evaluated": 200,
            "ic_half_life": 15.0,
            "max_industry_weight": 0.0,
            "oos_rank_ic": rank_ic * 0.7,
            "oos_ic_ir": ic_ir * 0.6,
            "ic_stability": 0.5 + seed * 0.3,
        }
        if error_category:
            result["error_category"] = error_category
        return result


    def _compute_single_period_ic(
        self, p: int,
        forward_returns_by_period: dict,
        fv: pd.Series,
        fv_ranks: pd.Series,
    ) -> tuple:
        """Compute IC for a single decay period — thread-safe.

        Returns: (period, ic_mean or None, n_dates, valid_dates_count, elapsed_seconds)
        """
        _tp = time.time()
        fr = forward_returns_by_period[p]
        common = fv.index.intersection(fr.index)
        if len(common) < 20:
            return p, None, 0, 0, time.time() - _tp

        fv_sub_rank = fv_ranks.loc[common]
        fr_sub = fr.loc[common]
        fr_sub_rank = fr_sub.groupby(level="trade_date").rank()

        # Build per-date correlation using the rank approach.
        tmp = pd.DataFrame({"fv": fv_sub_rank, "fr": fr_sub_rank})
        # Vectorized: z-score rank -> cross-product -> mean = Spearman
        dec_dates = tmp.index.get_level_values("trade_date")
        n_dates = int(dec_dates.nunique())
        fv_m = tmp["fv"].groupby("trade_date", sort=False).transform("mean")
        fv_s = tmp["fv"].groupby("trade_date", sort=False).transform("std")
        fr_m = tmp["fr"].groupby("trade_date", sort=False).transform("mean")
        fr_s = tmp["fr"].groupby("trade_date", sort=False).transform("std")
        fv_z = (tmp["fv"] - fv_m) / fv_s.where(fv_s > 0)
        fr_z = (tmp["fr"] - fr_m) / fr_s.where(fr_s > 0)
        both_ok = fv_z.notna() & fr_z.notna()
        stk_cnt = tmp["fv"].groupby(dec_dates).size()
        valid_dates_mask = stk_cnt[stk_cnt >= self.min_stocks_per_date].index
        valid_mask = dec_dates.isin(valid_dates_mask)
        corr_by_date = (
            (fv_z.where(both_ok & valid_mask) * fr_z.where(both_ok & valid_mask))
            .groupby(dec_dates, sort=False).mean()
        )
        ic_list = corr_by_date.dropna().tolist()
        ic_mean = float(np.mean(ic_list)) if ic_list else None
        return p, ic_mean, n_dates, len(ic_list), time.time() - _tp


    def _compute_ic_decay(self, factor_values: pd.Series) -> dict:
        """计算多周期 IC 衰减和半衰期。

        Returns: {"ic_by_period": {period: ic_mean}, "half_life": float}

        H3 优化: 一次性 sort price_df, 用单次 groupby 同时计算 5 个周期的
        forward returns; 每个周期内用 rank + groupby.corr 替代 per-date
        spearmanr 循环。

        Note: this method is side-effect free wrt the cached forward
        returns; it only reads ``self._price_df``. The previous cache
        value (whatever the caller had set) is preserved across the call.
        """
        # v4.0: value-level fingerprint cache
        fp = self._hash_factor_values(factor_values)
        if fp:
            # BUG-43: guard with the RLock to avoid concurrent
            # OrderedDict mutation from batch_evaluate workers.
            with self._ic_decay_cache_lock:
                cached = self._fvp_cache.get(fp)
            if cached is not None:
                logger.info(f"[ICDecay] value-fp cache hit: {fp[:12]}..., skip recompute")
                return cached

        from scipy.optimize import curve_fit

        _t0 = time.time()
        periods = [5, 10, 20, 40, 60]
        ic_by_period: dict[int, float] = {}

        # H3 fast path — single sort, vectorized 5-period shift on the
        # already-sorted close.
        df = self._price_df
        if df is None or "close" not in df.columns:
            return {"ic_by_period": {}, "half_life": None}

        # Validate via the pure function (no side effects, no cache mutation).
        # This catches data shape issues before the vectorized path runs.
        _ = self._compute_forward_returns_pure(periods[0])

        # ▐ v4.x: Forward returns cache — reuse across formulas
        # BUG-AUDIT (2026-06-10, BUG-DECAY-FWD-CACHE-DELAY): the previous
        # key omitted ``self.delay``, so two Evaluators with different
        # delay values (0 vs 1) but the same universe/date/horizon would
        # share the same forward-returns cache entry — even though the
        # forward-return computation below (line 1929-1940) respects
        # ``self.delay`` via ``delay = getattr(self, "delay", 0) or 0``.
        # Add ``self.delay`` to the key so delay-specific forward returns
        # are cached separately.
        _fwd_key = (
            getattr(self, "universe", ""),
            getattr(self, "start_date", ""),
            getattr(self, "end_date", ""),
            getattr(self, "horizon", ""),
            getattr(self, "delay", 0),
        )
        # BUG-43: guard with the RLock so concurrent batch_evaluate
        # workers don't race on the OrderedDict.
        with self._ic_decay_cache_lock:
            forward_returns_by_period = self._decay_fwd_cache.get(_fwd_key)
        if forward_returns_by_period is None:
            df_sorted = df.sort_values(["stock_code", "trade_date"])
            close = df_sorted["close"]
            grp = df_sorted.groupby("stock_code")["close"]

            # Build forward returns for ALL periods using the same sorted frame.
            # BUG-AUDIT: respect self.delay so the IC-decay path matches
            # _compute_forward_returns_pure (close[T+delay+p] / close[T+delay] - 1
            # when delay > 0). Without this, the decay / half-life path computed
            # an extra overnight gap and inflated apparent IC and half-life.
            forward_returns_by_period: dict[int, pd.Series] = {}
            idx = pd.MultiIndex.from_frame(df_sorted[["trade_date", "stock_code"]])
            delay = getattr(self, "delay", 0) or 0
            for p in periods:
                if delay > 0:
                    cb = grp.shift(-delay)
                    cs = grp.shift(-(delay + p))
                    fwd = cs
                else:
                    fwd = grp.shift(-p)
                    cb = close
                ret = (fwd / cb.replace(0, np.nan)) - 1
                s = pd.Series(ret.values, index=idx, name=f"fr_{p}")
                forward_returns_by_period[p] = s.dropna()
            # BUG-43: guard the cache write with the RLock to avoid
            # concurrent OrderedDict mutation from batch_evaluate
            # workers.
            with self._ic_decay_cache_lock:
                self._decay_fwd_cache[_fwd_key] = forward_returns_by_period
                if len(self._decay_fwd_cache) > self._DECAY_FWD_CACHE_MAX:
                    self._decay_fwd_cache.popitem(last=False)
        fv = factor_values.dropna()
        if not isinstance(fv.index, pd.MultiIndex):
            return {"ic_by_period": {}, "half_life": 0.0}

        # Pre-rank factor values once per date — reused across all periods.
        fv_ranks = fv.groupby(level="trade_date").rank()

        # H5: Parallel period computation — each period is independent (Item 7).
        # These are CPU-bound numpy/pandas operations that release the GIL,
        # so ThreadPoolExecutor provides effective parallelization.
        with ThreadPoolExecutor(max_workers=min(len(periods), os.cpu_count() or 4)) as ex:
            futures = {
                ex.submit(
                    self._compute_single_period_ic,
                    p, forward_returns_by_period, fv, fv_ranks,
                ): p
                for p in periods
            }
            for fut in as_completed(futures):
                p, ic_mean, n_dates, n_valid, elapsed = fut.result()
                if ic_mean is not None:
                    ic_by_period[p] = ic_mean
                logger.info(
                    f"[ICDecay] period={p}d, dates={n_dates}, valid_dates={n_valid}, "
                    f"ic_mean={ic_by_period.get(p, 0):.4f} ({elapsed:.2f}s)"
                )

        half_life = None
        if len(ic_by_period) >= 3:
            try:
                x_data = np.array(sorted(ic_by_period.keys()), dtype=float)
                y_data = np.array([ic_by_period[p] for p in sorted(ic_by_period.keys())], dtype=float)
                y_data = np.abs(y_data)
                if y_data.max() > 0:
                    y_norm = y_data / y_data.max()
                    def exp_decay(t, a, b):
                        return a * np.exp(-b * t)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        popt, _ = curve_fit(exp_decay, x_data, y_norm, p0=[1.0, 0.05], maxfev=2000)
                    # v3.3 BUG-FIX: 之前 b 下界为 1e-8, 当 IC 几乎不衰减时
                    # half_life = log(2)/1e-8 = 69314718.1, 直接被 _validation_gate
                    # 拒 (gate 范围 10 ≤ hl ≤ 365). 修复: 半衰期上限封顶 (>= 即
                    # 视为"长持续信号"通过 gate 下界), 1e-6 以下视为"无显著衰减"
                    # 直接置 hl_cap (而不是 0, 0 会被 gate 误杀为"衰减过快").
                    #
                    # BUG-AUDIT (2026-06-05, EVAL-HL-CAP): the previous cap
                    # of 365.0 was hard-coded, which contradicted the SSOT
                    # in ``qsearch.core.thresholds.adjusted_hl_max``. The
                    # SSOT was raised from 365 → 3650 (10y) precisely to
                    # avoid false rejection of genuine slow-decay factors
                    # on the longer-horizon pools (the data span is ~3y
                    # and most IC decay fits routinely hit the old 365d
                    # cap, causing 95%+ of factors to fail the validation
                    # gate). The cap must use the same horizon-aware
                    # helper the gate uses so the two stay in sync.
                    _hl_cap = adjusted_hl_max(
                        getattr(self, "horizon", None) or 5
                    )
                    # ``adjusted_hl_max`` floors at 365d (OOS_HL_MAX) via
                    # ``max(365, horizon*180)``, so the result is always
                    # >= OOS_HL_MAX for any valid positive horizon. For
                    # unknown horizon (defensive default horizon=5d) the
                    # cap is 900d.
                    b = popt[1]
                    if not np.isfinite(b) or abs(b) < 1e-6:
                        # BUG-AUDIT (2026-06-08, BUG-HL-CAP-MASK): the
                        # previous branch set ``half_life = _hl_cap``
                        # for any b in (-inf, -1e-6) ∪ (1e-6, inf),
                        # conflating "no significant decay" with
                        # "very slow decay > cap days". The cap mask
                        # also hid the true fit value for any b in
                        # [1e-8, 1e-6] (the next branch floors b at
                        # 1e-8, so the true half-life is hidden for
                        # every b in that range). Switch to a
                        # sentinel: ``None`` for "fit unavailable"
                        # (no decay) and let the validation gate's
                        # adjusted_hl_min/``adjusted_hl_max`` decide
                        # whether the entry passes. For the
                        # saturated case (``half_life > _hl_cap``) we
                        # also return None to signal "decay too slow
                        # to measure" — the previous branch silently
                        # returned the cap value as if it were a real
                        # fit, and downstream gating treated it as a
                        # borderline pass. ``None`` makes the
                        # "non-decaying" case explicit.
                        half_life = None
                    else:
                        b = max(b, 1e-8)
                        half_life = float(np.log(2) / b)
                        # 硬上限: 任何超过 hl_cap 天的半衰期都按 None 处理
                        # (饱和, 非显著衰减) — 之前硬封顶到 cap 值会掩盖
                        # 真实长持续信号的真实量级, 引起下游 gate 把
                        # ``half_life = 365`` 当作"刚好不衰减"通过下界.
                        if half_life > _hl_cap:
                            half_life = None
            except Exception:
                half_life = None

        result = {"ic_by_period": ic_by_period, "half_life": round(half_life, 2) if half_life is not None else None}
        # v4.0: store value-level fingerprint cache
        if fp:
            # BUG-43: guard the OrderedDict write/evict with the
            # RLock to avoid concurrent batch_evaluate workers
            # corrupting the LRU order.
            with self._ic_decay_cache_lock:
                self._fvp_cache[fp] = result
                if len(self._fvp_cache) > self._FVP_CACHE_MAX:
                    self._fvp_cache.popitem(last=False)
        return result

    def _compute_max_industry_weight(self, factor_values: pd.Series) -> float:
        """计算因子在行业上的集中度：每日 top 20% 多头池中最大行业权重。
        
        需要 industry 列在 _price_df 中。
        Returns: 时间序列均值的最大行业权重 (0-1)
        """
        if self._price_df is None or "industry" not in self._price_df.columns:
            return 0.0

        industry_df = self._price_df[["trade_date", "stock_code", "industry"]].copy()
        industry_df = industry_df.drop_duplicates(["trade_date", "stock_code"])

        fv_df = factor_values.reset_index(name="factor_value")
        merged = fv_df.merge(industry_df, on=["trade_date", "stock_code"], how="inner")

        max_weights = []
        for date, grp in merged.groupby("trade_date"):
            vals = grp["factor_value"].astype(float)
            threshold = vals.quantile(0.8)
            top = grp[vals >= threshold]
            if len(top) == 0:
                continue
            industry_weights = top.groupby("industry").size() / len(top)
            max_weights.append(industry_weights.max())

        if not max_weights:
            return 0.0
        return float(round(np.mean(max_weights), 4))

    def _hash_factor_values(self, factor_values: "pd.Series") -> str:
        """Compute a statistical fingerprint (128-sample md5) of factor values.
        Used as value-level IC-decay cache key.
        """
        if factor_values is None:
            return ""
        import numpy as np
        fv = factor_values.dropna().values
        if len(fv) == 0:
            return ""
        sample_size = min(128, len(fv))
        indices = np.linspace(0, len(fv) - 1, sample_size, dtype=int)
        sample = fv[indices].tobytes()
        return hashlib.md5(sample).hexdigest()

    def evaluate_to_dataframe(
        self, formula: str, horizon: int = None
    ) -> pd.DataFrame | None:
        """计算因子值+收益率, 返回逐日DataFrame, 供OOS验证使用

        Returns:
            DataFrame with columns: trade_date, stock_code, factor_value,
            daily_ret, forward_ret, close, volume
        """
        actual_horizon = horizon if horizon and horizon > 0 else self.horizon
        self._ensure_data_loaded(actual_horizon)

        if self._parse_fn is None and self.expression_parser is not None:
            self._parse_fn = self._make_parse_wrapper()
        parser = self._parse_fn
        if parser is None or self._price_df is None:
            return None

        try:
            factor_values = parser(formula, self._price_df)
        except Exception as e:
            logger.debug(f"evaluate_to_dataframe 解析失败: {e}")
            return None

        df = self._price_df[["trade_date", "stock_code", "close", "volume"]].copy()
        if isinstance(factor_values, pd.Series):
            df["factor_value"] = factor_values.values
        else:
            arr = np.array(factor_values)
            df["factor_value"] = arr

        df["daily_ret"] = df.groupby("stock_code")["close"].transform(
            lambda x: x.pct_change(fill_method=None)
        )
        if self._forward_returns is not None:
            df = df.set_index(["trade_date", "stock_code"])
            df["forward_ret"] = self._forward_returns.astype(float)
            df = df.reset_index()
        else:
            df["forward_ret"] = np.nan
        return df

    def clone(self) -> 'Evaluator':
        """创建独立副本，用于线程安全的并行评估。

        每个 clone 有独立的数据缓存 (延迟加载)，
        可在不同线程中同时调用 evaluate() 而不冲突。
        保留子类类型，确保 mock 覆盖等行为正确。

        BUG-AUDIT (R8): the previous implementation omitted
        ``delay=self.delay``, so cloned evaluators silently lost the
        cloud-aligned delay parameter and computed different forward
        returns than the parent. MCTS / parallel-search code that
        parallelises via ``clone()`` was producing inconsistent
        IC metrics for the same formula on the same data.

        BUG-AUDIT (2026-06-08, BUG-CLONE-L0-THRESHOLD): the previous
        fix above added ``delay`` but still omitted the L0
        threshold overrides (``l0_ic_threshold`` /
        ``l0_ir_threshold``). A caller that constructs an
        :class:`Evaluator` with non-default L0 thresholds (e.g. a
        relaxed floor for ``small_scale``) and then ``clone()``s it
        for parallel evaluation will see the clones silently fall
        back to the SSOT defaults — the same formula can pass the
        parent L0 gate and fail on every clone, or vice versa.
        Forward both attributes explicitly.
        """
        return self.__class__(
            data_provider=self.provider,
            universe=self.universe,
            start_date=self.start_date,
            end_date=self.end_date,
            horizon=self.horizon,
            delay=self.delay,
            expression_parser=self.expression_parser,
            use_mock_fallback=self.use_mock_fallback,
            min_stocks_per_date=self.min_stocks_per_date,
            l0_ic_threshold=self._ic_threshold,
            l0_ir_threshold=self._ir_threshold,
        )

    def get_data_info(self) -> dict:
        """返回当前评估器使用的数据信息"""
        self._ensure_data_loaded()
        is_mock = getattr(self, '_is_mock', False)
        if not is_mock and self._price_df is not None and "stock_code" in self._price_df.columns:
            return {
                "universe": self.universe,
                "start_date": self.start_date,
                "end_date": self.end_date,
                "horizon": self.horizon,
                "n_stocks": self._price_df["stock_code"].nunique(),
                "n_records": len(self._price_df),
                "date_min": str(self._price_df["trade_date"].min().date()),
                "date_max": str(self._price_df["trade_date"].max().date()),
                "is_mock": False,
                "has_parser": self.expression_parser is not None,
            }
        return {"is_mock": True, "universe": "mock"}
