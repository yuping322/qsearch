"""GA stage adapter — runs GASearch with seeds from AlphaZoo, writes results back.

Usage:
    from qgrid.pipeline.ga_adapter import run_ga_stage

    stats = run_ga_stage(ctx, stock_pools=["hs300", "csi500"])
"""

import logging
import math
import time
import json
import os
from typing import Optional

import numpy as np
import pandas as pd

from alpha_search.ga.search import GASearch
from alpha_search.pipeline.io import write_entries_to_zoo

logger = logging.getLogger(__name__)

# Skip GA on pools with too few stocks OR too few dates. The 2026-06-02 run
# produced best_fitness=-inf on small_scale (5 stocks, 117 days) and 0/150 on
# sz50, wasting time and polluting metrics. IC estimation needs:
#   - n_stocks >= 30 for stable rank-IC signal (p-values not meaningful below 10)
#   - n_dates >= 60 so GA can iterate at least 1-2 generations with a meaningful
#     train/val split (shorter than that = no signal, all fitness = -inf)
MIN_STOCKS_FOR_GA = 30
MIN_DATES_FOR_GA = 60


def run_ga_stage(ctx, stock_pools: list[str], themes: Optional[list] = None,
                 population_size: Optional[int] = None,
                 n_generations: Optional[int] = None,
                 extra_seeds: Optional[list[str]] = None) -> dict:
    """Run GA search on each stock pool.

    For each pool:
      1. Get top-N expressions from AlphaZoo (created by MCTS stage)
      2. Inject MCTS top factors as extra seeds (from theme_results)
      3. Run GA with optional theme-aware mutation/crossover
      4. Write passed factors back to AlphaZoo

    Args:
        ctx: PipelineContext
        stock_pools: list of pool names
        themes: list of SearchTheme for theme-aware GA
        population_size: override ctx.cfg.ga_population_size
        n_generations: override ctx.cfg.ga_n_generations
        extra_seeds: additional seed expressions from MCTS/DiffSearch top results

    Returns:
        {"pool_name": {"total": N, "written": N, "passed": N, "time_h": float}, ...}
    """
    pop_size = population_size or ctx.cfg.ga_population_size
    n_gen = n_generations or ctx.cfg.ga_n_generations
    stats = {}

    for pool in stock_pools:
        pool_start = time.time()
        logger.info(f"  ── GA: {pool} ──")

        # Load market data
        market_df = ctx.get_market_df_for_ga(pool)
        n_stocks = market_df["stock_code"].nunique()
        n_dates = market_df["trade_date"].nunique()
        logger.info(f"      Data: {n_stocks} stocks, {n_dates} days, {len(market_df)} rows")

        # Skip GA on tiny pools. IC estimation needs n_stocks >= MIN_STOCKS_FOR_GA
        # to produce a stable rank-IC signal. Below that, GA produces
        # -inf fitness and 0/150 L0 pass — pure noise.
        # Pool-specific overrides: if config has ga_min_stocks/ga_min_dates, use them;
        # also support per-pool overrides via pool_min_stocks/pool_min_dates dicts.
        # P0.3: for test/smoke pools (small_scale, test, smoke), use a
        # pool-size-aware threshold instead of the strict 30 so the pipeline
        # does not silently filter them out. Strict threshold still applies
        # to production pools.
        _ga_ms = getattr(ctx.cfg, 'ga_min_stocks', MIN_STOCKS_FOR_GA)
        _ga_md = getattr(ctx.cfg, 'ga_min_dates', MIN_DATES_FOR_GA)
        _pool_ms = getattr(ctx.cfg, 'pool_min_stocks', {})
        _pool_md = getattr(ctx.cfg, 'pool_min_dates', {})
        explicit_ms = _pool_ms.get(pool, _ga_ms)
        explicit_md = _pool_md.get(pool, _ga_md)
        # Only apply pool-size relaxation when the operator didn't set an
        # explicit per-pool override. Otherwise respect their intent.
        if pool in _pool_ms:
            min_stocks = explicit_ms
        else:
            from alpha_search.pipeline.seed_utils import pool_size_aware_min_stocks
            min_stocks = pool_size_aware_min_stocks(pool, n_stocks, _ga_ms)
        if pool in _pool_md:
            min_dates = explicit_md
        else:
            from alpha_search.pipeline.seed_utils import pool_size_aware_min_dates
            min_dates = pool_size_aware_min_dates(pool, n_dates, _ga_md)
        if n_stocks < min_stocks or n_dates < min_dates:
            skip_reason = (
                f"n_stocks={n_stocks} < {min_stocks}"
                if n_stocks < min_stocks
                else f"n_dates={n_dates} < {min_dates}"
            )
            logger.info(
                f"      Skipped: {skip_reason} "
                f"(insufficient cross-section or short window for stable IC estimation)"
            )
            stats[pool] = {
                "total": pop_size,
                "passed": 0,
                "written": 0,
                "best_fitness": 0.0,
                "time_h": round((time.time() - pool_start) / 3600, 2),
                "skipped": "small_pool" if n_stocks < min_stocks else "short_window",
            }
            continue

        # Get seeds from AlphaZoo — pool-specific + cross-pool injection.
        # Pool-specific: top-K from THIS pool (sorted by IC_IR for stability).
        pool_seeds = ctx.zoo.get_top_expressions(
            k=ctx.cfg.ga_n_seeds_from_zoo,
            min_rank_ic=ctx.cfg.ga_ic_threshold,
            stock_pool=pool,
            sort_by="ic_ir",
        )
        # Cross-pool: top 10 from ALL other pools (for diversity).
        other_pools = [p for p in ctx.cfg.stock_pools if p != pool]
        cross_seeds = []
        if other_pools:
            cross_seeds = ctx.zoo.get_top_expressions(
                k=10,
                min_rank_ic=ctx.cfg.ga_ic_threshold,
                exclude_pool=pool,
                sort_by="ic_ir",
            )
        seeds = pool_seeds[:]
        existing = set(seeds)
        for s in cross_seeds:
            if s not in existing:
                seeds.append(s)
                existing.add(s)
        logger.info(f"      Seeds: {len(pool_seeds)} pool-specific + "
                     f"{len(seeds) - len(pool_seeds)} cross-pool = {len(seeds)} total")

        # Inject extra seeds from MCTS/DiffSearch top results
        if extra_seeds:
            existing = set(seeds)
            n_added = 0
            for expr in extra_seeds:
                if expr not in existing:
                    seeds.append(expr)
                    existing.add(expr)
                    n_added += 1
            logger.info(f"      + {n_added} extra seeds from MCTS top results")

        logger.info(f"      Seeds total: {len(seeds)} "
                     f"({min(len(seeds), 3)} shown: {[s[:50] for s in seeds[:3]]})")

        # Run GA with optional theme awareness.
        ga = GASearch(
            population_size=pop_size,
            n_generations=n_gen,
            seed_expressions=seeds,
            ic_threshold=ctx.cfg.ga_ic_threshold,
            ic_ir_threshold=ctx.cfg.ga_ic_ir_threshold,
            early_stop_patience=getattr(ctx.cfg, "ga_early_stop_patience", 8),
            # None = auto-estimate from IC series (see decay_adjusted_ir)
            themes=themes or [],
        )
        result = ga.run(market_df, verbose=True)

        passed = result.passed
        n_passed = len(passed)
        logger.info(f"      Passed Level 0: {n_passed}/{ctx.cfg.ga_population_size}")

        n_written = 0
        if passed:
            # Compute factor values for turnover
            factor_values = {}
            from alpha_engine.infra.rust_bridge import eval_batch
            expressions = [ic.expression for ic in passed]
            eval_failed = False
            try:
                batch = eval_batch(market_df, expressions)
                if batch is None:
                    raise RuntimeError("eval_batch returned None")
                for expr, series in batch.items():
                    factor_values[expr] = series.to_numpy(dtype=np.float64, na_value=np.nan)
            except Exception as _eval_err:
                logger.warning(
                    "[GA] eval_batch failed for %s (%d expressions): %s",
                    pool, len(expressions), _eval_err,
                )
                logger.warning(
                    "[GA] Trying parse_expression fallback for each expression..."
                )
                # Fallback: use Python expression parser (same pattern as llm_adapter.py)
                from alpha_engine.services.expression import parse_expression
                for expr in expressions:
                    try:
                        fn = parse_expression(expr)
                        fv = fn(market_df)
                        if isinstance(fv, pd.Series):
                            fv = fv.to_numpy(dtype=np.float64, na_value=np.nan)
                        factor_values[expr] = fv
                    except Exception as _fallback_err:
                        logger.warning(
                            "[GA] Both eval_batch and parse_expression failed for %s: %s",
                            expr[:60], _fallback_err,
                        )
                eval_failed = True

            # Filter out expressions whose evaluation failed (modify result.passed for to_zoo_entries)
            result.passed = [ic for ic in result.passed if ic.expression in factor_values]
            skipped_count = len(expressions) - len(result.passed)
            if skipped_count:
                logger.warning("[GA] Skipping %d/%d entries with failed factor evaluation", skipped_count, len(expressions))
            if result.passed:
                # GA SignFlip — single-source utility (BUG-AUDIT-SIGNFLIP-DUP,
                # 2026-06-06). The same SignFlip block used to live in
                # engine/ga/search.py too; that copy was removed so we can't
                # double-flip when run_ga_stage wraps GASearch.run().
                from alpha_search.ga_signflip import sign_flip_if_needed
                sign_flip_if_needed(
                    result,
                    factor_values=factor_values,
                    threshold=getattr(ctx.cfg, 'ga_sign_flip_threshold', -0.003),
                    pool_label=pool,
                )

                entries = result.to_zoo_entries(
                    source="ga",
                    stock_pool=pool,
                    holding_period=ctx.cfg.horizon,
                    factor_values=factor_values,
                    market_df=market_df,
                )
                n_written = write_entries_to_zoo(
                    ctx.zoo, entries,
                    source="ga",
                    stock_pool=pool,
                    horizon=ctx.cfg.horizon,
                )

        elapsed = (time.time() - pool_start) / 3600
        # v3.0: -inf / +inf / NaN leak from search-space exhaustion or
        # numerical collapse. Normalize to 0.0 so the run summary isn't
        # visually alarming and downstream code that compares fitness
        # values doesn't trip on a non-finite float.
        raw_fitness = result.best.fitness if result.best is not None else 0.0
        if raw_fitness is None or (isinstance(raw_fitness, float) and (math.isinf(raw_fitness) or math.isnan(raw_fitness))):
            best_fitness = 0.0
        else:
            best_fitness = round(float(raw_fitness), 4)
        stats[pool] = {
            "total": pop_size,
            "passed": n_passed,
            "written": n_written,
            "best_fitness": best_fitness,
            "time_h": round(elapsed, 2),
            "eval_failed": eval_failed if 'eval_failed' in dir() else False,
        }
        logger.info(f"      Written to Zoo: {n_written}/{n_passed} | "
                     f"Best fitness: {best_fitness:.4f} | "
                     f"Time: {elapsed:.2f}h")

    return stats



class _GaYieldTracker:
    """Tracks GA writeback yield across runs for skip-decay logic."""

    _state_path: str = ""

    @classmethod
    def _ensure_path(cls, ctx):
        if not cls._state_path:
            kb_dir = getattr(ctx.cfg, 'kb_dir', '')
            cls._state_path = os.path.join(kb_dir or '.', '.ga_yield_history.json')

    @classmethod
    def load(cls, ctx) -> list:
        cls._ensure_path(ctx)
        if os.path.exists(cls._state_path):
            try:
                with open(cls._state_path) as f:
                    return json.load(f)
            except Exception:
                return []
        return []

    @classmethod
    def record_run(cls, ctx, total_written: int):
        cls._ensure_path(ctx)
        history = cls.load(ctx)
        history.append({"ts": time.time(), "written": total_written})
        history = history[-20:]
        os.makedirs(os.path.dirname(cls._state_path) or '.', exist_ok=True)
        with open(cls._state_path, 'w', encoding="utf-8") as f:
            json.dump(history, f)

    @classmethod
    def yield_rate(cls, ctx, recent_n: int = 5) -> float:
        """Average total_written over the last `recent_n` runs."""
        history = cls.load(ctx)
        recent = history[-recent_n:]
        if not recent:
            return 0.0
        return sum(r["written"] for r in recent) / len(recent)
