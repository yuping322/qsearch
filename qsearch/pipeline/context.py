"""PipelineContext — shared resources for all 4 search pipelines.

Usage:
    from qsearch.pipeline.context import PipelineContext, PipelineConfig

    cfg = PipelineConfig(llm_type="deepseek")
    ctx = PipelineContext(cfg)
    df = ctx.get_market_df("hs300")
    ...
    ctx.close()
"""

import logging
import time

import pandas as pd

from qsearch.pipeline.eval_cache import EvalCache
from qsearch.core.defaults import DEFAULT_BASE_FACTORS  # noqa: F401  (re-export)
from qsearch.core.field_registry import FUNDAMENTAL_FIELDS
from qsearch.core.config.pipeline import (
    PipelineMCTSConfig as MCTSConfig,
    GAConfig,
    SmartConfig,
    LLMConfig,
    LLMAgentConfig,
    GateConfig,
    DataConfig,
    PipelineConfig,
)

# R15 (2026-06-08): exported so the SSOT regression test
# ``test_ga_and_mcts_use_same_fundamental_set`` can assert identity
# (not just equality) with the MCTS path. Before R15, context.py had
# its own 22-field list using pre-P1.6 names, which silently diverged
# from the evaluator's 27-field list.
_FUNDAMENTAL_FIELDS_USED = FUNDAMENTAL_FIELDS

logger = logging.getLogger(__name__)


MAX_CACHED_DATAFRAMES = 2


class PipelineContext:
    """Shared resources holder. Initialised once, passed to all stages.

    Usage as context manager:
        with PipelineContext(config) as ctx:
            df = ctx.get_market_df("hs300")
            ...
    """

    def __init__(self, config: PipelineConfig):
        self.cfg = config
        self._search_bias: dict | None = None  # injected by DailyOrchestrator feedback loop
        self._data_cache: dict[str, pd.DataFrame] = {}
        self._cache_order: list[str] = []  # LRU tracking
        self._zoo = None
        self._provider = None
        self._evaluator = None
        self._llm = None
        self._secondary_llm = None
        self._eval_cache: EvalCache | None = None
        self._mcts_exploration_ratio: float = 0.5

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    # ── Lazily-constructed shared resources ──

    @property
    def zoo(self):
        if self._zoo is None:
            from qsearch.engine import AlphaZoo
            self._zoo = AlphaZoo(self.cfg.db_path)
            logger.info(f"AlphaZoo opened: {self.cfg.db_path} ({len(self._zoo)} factors)")
        return self._zoo

    @property
    def provider(self):
        if self._provider is None:
            from qsearch.data.provider import DataProvider
            self._provider = DataProvider()
        return self._provider

    @property
    def llm(self):
        if self._llm is None:
            from qsearch.engine import create_llm
            self._llm = create_llm(self.cfg.llm_type)
        return self._llm

    @property
    def secondary_llm(self):
        if self.cfg.secondary_llm_type and self._secondary_llm is None:
            from qsearch.engine import create_llm
            self._secondary_llm = create_llm(self.cfg.secondary_llm_type)
        return self._secondary_llm

    @property
    def eval_cache(self) -> EvalCache:
        if self._eval_cache is None:
            self._eval_cache = EvalCache(max_size=10000)
        return self._eval_cache

    @property
    def mcts_exploration_ratio(self) -> float:
        return self._mcts_exploration_ratio

    @mcts_exploration_ratio.setter
    def mcts_exploration_ratio(self, value: float):
        """Clamp to [0.1, 0.9] to keep search stable."""
        self._mcts_exploration_ratio = max(0.1, min(0.9, float(value)))

    @property
    def search_bias(self) -> dict | None:
        """Search bias injected by the feedback loop.

        Structure matches ``SearchBias`` dataclass fields:
          preferred_operators, avoid_operators, preferred_fields, avoid_fields,
          preferred_families, avoid_families, global_bias, run_bias
        """
        return self._search_bias

    @search_bias.setter
    def search_bias(self, value: dict | None):
        self._search_bias = value

    # ── Data loading (with cache) ──

    def get_market_df(self, pool: str) -> pd.DataFrame:
        """Load market data for a stock pool. Cached with LRU eviction."""
        start = self.cfg.effective_start_date()
        end = self.cfg.effective_end_date()
        key = f"{pool}_{start}_{end}"
        if key in self._data_cache:
            self._cache_order.remove(key)
            self._cache_order.append(key)
            logger.debug(f"Cache hit: {pool} ({len(self._data_cache[key])} rows, reused)")
            return self._data_cache[key]

        t_load = time.time()
        df = self.provider.load_price_data(
            universe=pool,
            start_date=start,
            end_date=end,
        )
        # R15 (2026-06-08): field list now comes from
        # qsearch.core.field_registry.FUNDAMENTAL_FIELDS — the SSOT
        # for what the evaluator loads. Previously this was a hard-coded
        # 22-field list with pre-P1.6 names (``eps_ttm`` / ``np_margin``
        # / ``ocfps`` / ``yoy_ni`` / ``yoy_pni`` / ``cfo_to_np``) that
        # silently diverged from the 27-field canonical set used by MCTS
        # / DiffSearch / OOS. A factor using ``ps`` / ``roe_waa`` /
        # ``dt_eps`` would pass MCTS but never be re-evaluated by GA
        # (the GA market_df had no such column → expression = NaN).
        # The provider emits alias views (eps_ttm → eps, etc.) at
        # ``data/provider.py:85-95`` so backward-compatible GA templates
        # still work.
        fundamental_fields = list(FUNDAMENTAL_FIELDS)
        df = self.provider.load_fundamental_data(df, fields=fundamental_fields)
        load_elapsed = time.time() - t_load
        from qsearch.engine._time_tracker import get_tracker as _tt
        _tt().record(f"data:load_{pool}", load_elapsed)

        # LRU eviction: keep at most MAX_CACHED_DATAFRAMES
        if len(self._cache_order) >= MAX_CACHED_DATAFRAMES:
            oldest = self._cache_order.pop(0)
            del self._data_cache[oldest]
            logger.debug(f"Evicted {oldest} from data cache")

        self._data_cache[key] = df
        self._cache_order.append(key)

        # Also warm the evaluator's module-level cache with an INDEPENDENT
        # copy. Both caches may hand the DataFrame to concurrent code paths
        # (smart pipeline workers, GA islands, evaluator). Sharing the same
        # object means an in-place sort/filter on one side corrupts the other.
        # The .copy() cost (~50ms/100k rows) is dwarfed by the IC computation
        # downstream that benefits from cache hits on the second lookup.
        from qsearch.engine.evaluator import _data_cache_put
        eval_key = f"{pool}_{start}_{end}"
        _data_cache_put(eval_key, df.copy())
        logger.info(f"Loaded {pool}: {len(df)} rows, "
                    f"{df['trade_date'].nunique()} days, "
                    f"{df['stock_code'].nunique()} stocks (%.1fs)", load_elapsed)
        return df

    def get_market_df_for_ga(self, pool: str) -> pd.DataFrame:
        """Load GA-compatible DataFrame."""
        return self.get_market_df(pool)

    # ── Evaluator (lazy) ──

    def get_evaluator(self, pool: str = "hs300"):
        """Create Evaluator for MCTS. 池改变时重建实例避免数据错乱。"""
        from qsearch.engine.evaluator import Evaluator
        if self._evaluator is None or self._evaluator.universe != pool:
            if self._evaluator is not None:
                logger.info(
                    f"[Context] 切换池: {self._evaluator.universe} → {pool}, "
                    "创建新的 Evaluator"
                )
            self._evaluator = Evaluator(
                data_provider=self.provider,
                universe=pool,
                start_date=self.cfg.effective_start_date(),
                end_date=self.cfg.effective_end_date(),
                horizon=self.cfg.horizon,
            )
        return self._evaluator

    # ── Lifecycle ──

    def close(self):
        self._data_cache.clear()
        self._cache_order.clear()
        if self._eval_cache is not None:
            self._eval_cache.clear()
            self._eval_cache = None
        if self._evaluator is not None:
            self._evaluator = None
        if self._provider is not None:
            self._provider = None
        if self._llm is not None:
            self._llm = None
        if self._secondary_llm is not None:
            self._secondary_llm = None
        if self._zoo is not None:
            self._zoo.close()
            logger.info("AlphaZoo closed")
