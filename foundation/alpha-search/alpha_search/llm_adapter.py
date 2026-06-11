"""LLM Agent stage adapter — semantic search via LLM + batch evaluation.

Usage:
    from qgrid.pipeline.llm_adapter import run_llm_agent_stage

    stats = run_llm_agent_stage(ctx, stock_pools=["hs300", "csi500"])
"""

import logging
import time

import numpy as np
import pandas as pd

from alpha_engine.services.batch_ic import lightweight_filter
from alpha_engine.services.expression import parse_expression
from alpha_search.services.meta_evolution import EvolutionStrategy, select_strategy
from alpha_search.pipeline.io import write_ic_results_to_zoo
from alpha_engine.infra.rust_bridge import eval_batch, batch_rank_ic_optimized
from alpha_search.services.trajectory import analyze_trajectory

logger = logging.getLogger(__name__)

# Operators docstring used to seed LLM generation
_OPERATORS_DOC = """
Available operators:
  Base variables: close, open, high, low, volume, amount, vwap, returns, adv20

  Unary: rank, zscore, sign, abs, log, sqrt, tanh, sigmoid, negate
  Binary: +, -, *, /
  Time-series: ts_mean(x, N), ts_std(x, N), ts_sum(x, N), ts_max(x, N),
               ts_min(x, N), ts_delta(x, N), ts_shift(x, N),
               ts_rank(x, N), ts_zscore(x, N), decay_linear(x, N),
               ema(x, N), rsi(x, N)
  Cross-sectional: rank(x), zscore(x)
  Two-input ts: ts_corr(x, y, N), ts_cov(x, y, N)
"""


def _build_generation_prompt(
    base_factors: list[str],
    top_expressions: list[str],
    strategy: EvolutionStrategy,
    kb_context: str = "",
) -> str:
    """Build a prompt asking LLM to generate candidate factor expressions."""
    strategy_guide = {
        EvolutionStrategy.EXPLOIT: (
            "Refine the existing top factors. Small changes to operators, "
            "windows, or variable combinations."
        ),
        EvolutionStrategy.EXPLORE: (
            "Try completely different approaches. Novel combinations of "
            "operators and base variables."
        ),
        EvolutionStrategy.RECOMBINE: (
            "Combine elements from different top factors. "
            "Crossover ideas from multiple high-scoring expressions."
        ),
        EvolutionStrategy.SIMPLIFY: (
            "Create simpler expressions with fewer operators. "
            "Prefer shallow nesting depth."
        ),
    }

    kb_section = ""
    if kb_context:
        kb_section = f"\n<knowledge_base>\n{kb_context}\n</knowledge_base>\n"

    prompt = f"""{_OPERATORS_DOC}
{kb_section}
Strategy: {strategy_guide.get(strategy, "")}

Base factors: {', '.join(base_factors)}

Top factors from previous search (use as inspiration):
{chr(10).join(f'  {i+1}. {e}' for i, e in enumerate(top_expressions[:10])) if top_expressions else "  (none yet)"}

Generate {20} diverse factor expressions. Rules:
- Each expression must be valid syntax
- Use at most 6 operators per expression
- Include at least 2 cross-sectional (rank/zscore) and 2 time-series expressions
- VARY the window sizes (5, 10, 15, 20, 30, 60)
- Do NOT repeat the same pattern with just a different window

Return ONLY a JSON array of strings, one expression per element:
["expr1", "expr2", ...]
"""
    return prompt


def _parse_llm_response(text: str) -> list[str]:
    """Parse LLM response into a list of expression strings."""
    import json
    import re

    # Try JSON
    text = text.strip()
    if text.startswith("["):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return [str(s).strip() for s in parsed if isinstance(s, str)]
        except json.JSONDecodeError:
            pass

    # Try extracting from ```json ... ``` block
    json_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
    if json_match:
        try:
            parsed = json.loads(json_match.group(1))
            if isinstance(parsed, list):
                return [str(s).strip() for s in parsed if isinstance(s, str)]
        except json.JSONDecodeError:
            pass

    # Fallback: split by lines, find expressions
    expressions = []
    line_prefixes = ['"', "'", "- ", "* "] + [f"{i}." for i in range(20)]
    for line in text.split("\n"):
        line = line.strip()
        if line and not line.startswith("#") and not line.startswith("//"):
            for ch in line_prefixes:
                if line.startswith(ch):
                    line = line[len(ch):].strip()
                    break
            if any(op in line for op in ["rank", "ts_", "close", "open", "volume"]):
                expressions.append(line)

    return expressions


def _validate_expression(expr: str) -> bool:
    """Check if an expression is syntactically valid."""
    depth = 0
    for ch in expr:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return False
    if depth != 0:
        return False
    try:
        from alpha_engine.services.expression import parse_expression
        fn = parse_expression(expr)
        dummy = pd.DataFrame({
            "open": [1.0, 2.0, 3.0], "high": [1.1, 2.1, 3.1],
            "low": [0.9, 1.9, 2.9], "close": [1.0, 2.0, 3.0],
            "volume": [100, 200, 300], "amount": [100, 400, 900],
            "returns": [0.01, -0.02, 0.03],
            "vwap": [1.05, 2.02, 2.98],
            "adv20": [80.0, 150.0, 250.0],
        })
        fn(dummy)
        return True
    except Exception:
        return False


def run_llm_agent_stage(ctx, stock_pools: list[str]) -> dict:
    """Run LLM Agent semantic search on each stock pool.

    For each pool:
      1. Load top expressions from AlphaZoo as few-shot examples
      2. For each round:
         a. LLM generates candidate expressions (concurrent)
         b. Evaluate via batch_rank_ic
         c. Lightweight filter
         d. Optionally mutate/crossover top candidates
         e. Write results to AlphaZoo
      3. Report stats

    Returns: {"pool_name": {"generated": N, "written": N, "rounds": N, ...}}
    """
    stats = {}

    # Load KB context for LLM injection
    kb_context = ""
    try:
        from alpha_search.pipeline.knowledge_loader import KnowledgeLoader
        loader = KnowledgeLoader(ctx.cfg.db_path, zoo=ctx.zoo)
        _ = loader.load_all()
        kb_context = loader.build_llm_context()
    except Exception:
        pass

    for pool in stock_pools:
        pool_start = time.time()
        logger.info(f"  ── LLM Agent: {pool} ──")

        market_df = ctx.get_market_df(pool)
        n_stocks = market_df["stock_code"].nunique()
        logger.info(f"      Data: {n_stocks} stocks, {len(market_df)} rows")

        base_factors = ["close", "open", "high", "low", "volume",
                        "amount", "vwap", "returns", "adv20"]
        n_generated_total = 0
        n_written_total = 0

        llm = ctx.llm
        trajectory_history = []

        for rd in range(ctx.cfg.llm_n_rounds):
            round_start = time.time()
            logger.info(f"      Round {rd + 1}/{ctx.cfg.llm_n_rounds}")

            # Select strategy from trajectory
            if trajectory_history:
                metrics = analyze_trajectory(trajectory_history)
                strategy = select_strategy(
                    metrics,
                    current_score=trajectory_history[-1].get("best_score", 0) * 100,
                )
            else:
                strategy = EvolutionStrategy.EXPLORE

            # Get top expressions from Zoo as few-shot examples
            top_expressions = ctx.zoo.get_top_expressions(
                k=10, min_rank_ic=ctx.cfg.level_0_ic_threshold,
            )

            # Build LLM prompt with KB context
            prompt = _build_generation_prompt(
                base_factors, top_expressions, strategy,
                kb_context=kb_context,
            )

            # ── LLM concurrent generation ──
            try:
                raw = llm.generate(prompt, system="You are a quantitative factor researcher.")
                candidates = _parse_llm_response(raw)
            except Exception as e:
                logger.warning(f"LLM generation failed round {rd}: {e}")
                candidates = []

            # Filter to valid expressions
            valid = [c for c in candidates if _validate_expression(c)]
            # Remove duplicates
            seen = set()
            unique_valid = []
            for c in valid:
                norm = c.replace(" ", "")
                if norm not in seen:
                    seen.add(norm)
                    unique_valid.append(c)
            candidates = unique_valid[:ctx.cfg.llm_n_per_round]

            if not candidates:
                logger.info("        0 valid expressions generated, skipping")
                continue

            n_generated_total += len(candidates)
            logger.info(f"        Strategy: {strategy.value} | "
                        f"Generated: {len(candidates)} valid")

            # Batch evaluate
            factor_arrays = {}
            try:
                batch = eval_batch(market_df, candidates)
                for expr, series in batch.items():
                    factor_arrays[expr] = series.to_numpy(
                        dtype=np.float64, na_value=np.nan)
            except Exception:
                for expr in candidates:
                    try:
                        fn = parse_expression(expr)
                        fv = fn(market_df)
                        if isinstance(fv, pd.Series):
                            fv = fv.to_numpy(dtype=np.float64, na_value=np.nan)
                        factor_arrays[expr] = np.asarray(fv, dtype=np.float64)
                    except Exception:
                        factor_arrays[expr] = np.full(len(market_df), np.nan)

            ic_results = batch_rank_ic_optimized(
                factor_arrays, market_df,
                ic_threshold=ctx.cfg.level_0_ic_threshold,
                ic_ir_threshold=ctx.cfg.level_0_ir_threshold,
                half_life=ctx.cfg.level_0_ic_half_life,
            )
            passed = lightweight_filter(
                ic_results,
                ic_threshold=ctx.cfg.level_0_ic_threshold,
                ic_ir_threshold=ctx.cfg.level_0_ir_threshold,
                half_life=ctx.cfg.level_0_ic_half_life,
            )
            logger.info(f"        Passed Level 0: {len(passed)}/{len(candidates)}")

            # ── Mutation ──
            if ctx.cfg.llm_enable_mutation and passed:
                from alpha_search.ga.mutation import MutationEngine
                mutator = MutationEngine()
                mutated = []
                for p in passed[:3]:
                    try:
                        new_expr = mutator.mutate(p.expression)
                        if new_expr and _validate_expression(new_expr):
                            mutated.append(new_expr)
                    except Exception:
                        continue
                if mutated:
                    logger.info(f"        Mutated: {len(mutated)} expressions")
                    try:
                        mut_arrays = {}
                        batch_m = eval_batch(market_df, mutated)
                        for expr, series in batch_m.items():
                            mut_arrays[expr] = series.to_numpy(
                                dtype=np.float64, na_value=np.nan)
                        mut_ic = batch_rank_ic_optimized(
                            mut_arrays, market_df,
                            ic_threshold=ctx.cfg.level_0_ic_threshold,
                            ic_ir_threshold=ctx.cfg.level_0_ir_threshold,
                            half_life=ctx.cfg.level_0_ic_half_life,
                        )
                        mut_passed = lightweight_filter(
                            mut_ic,
                            ic_threshold=ctx.cfg.level_0_ic_threshold,
                            ic_ir_threshold=ctx.cfg.level_0_ir_threshold,
                            half_life=ctx.cfg.level_0_ic_half_life,
                        )
                        passed.extend(mut_passed)
                    except Exception:
                        pass

            # ── Crossover ──
            if ctx.cfg.llm_enable_crossover and len(passed) >= 2:
                from alpha_search.ga.crossover import build_crossover_prompt
                try:
                    top_two = [p.expression for p in passed[:2]]
                    cross_prompt = build_crossover_prompt(top_two[0], top_two[1])
                    cross_raw = llm.generate(cross_prompt)
                    cross_candidates = _parse_llm_response(cross_raw)
                    cross_valid = [c for c in cross_candidates if _validate_expression(c)]
                    if cross_valid:
                        logger.info(f"        Crossover: {len(cross_valid)} expressions")
                        cross_arrays = {}
                        try:
                            batch_c = eval_batch(market_df, cross_valid)
                            for expr, series in batch_c.items():
                                cross_arrays[expr] = series.to_numpy(
                                    dtype=np.float64, na_value=np.nan)
                        except Exception:
                            for expr in cross_valid:
                                try:
                                    fn = parse_expression(expr)
                                    fv = fn(market_df)
                                    if isinstance(fv, pd.Series):
                                        fv = fv.to_numpy(dtype=np.float64, na_value=np.nan)
                                    cross_arrays[expr] = np.asarray(fv, dtype=np.float64)
                                except Exception:
                                    cross_arrays[expr] = np.full(len(market_df), np.nan)
                        cross_ic = batch_rank_ic_optimized(
                            cross_arrays, market_df,
                            ic_threshold=ctx.cfg.level_0_ic_threshold,
                            ic_ir_threshold=ctx.cfg.level_0_ir_threshold,
                            half_life=ctx.cfg.level_0_ic_half_life,
                        )
                        cross_passed = lightweight_filter(
                            cross_ic,
                            ic_threshold=ctx.cfg.level_0_ic_threshold,
                            ic_ir_threshold=ctx.cfg.level_0_ir_threshold,
                            half_life=ctx.cfg.level_0_ic_half_life,
                        )
                        passed.extend(cross_passed)
                except Exception:
                    pass

            # Write to Zoo
            n_written = write_ic_results_to_zoo(
                ctx.zoo, passed,
                source="llm_agent",
                stock_pool=pool,
                horizon=ctx.cfg.horizon,
                market_df=market_df,
            )
            n_written_total += n_written

            # Update trajectory
            best_ic = max((p.ic_mean for p in passed), default=0.0)
            trajectory_history.append({
                "round": rd,
                "best_score": best_ic,
                "n_generated": len(candidates),
                "n_passed": len(passed),
                "n_written": n_written,
                "time_s": round(time.time() - round_start, 1),
            })

            logger.info(f"        Written to Zoo: {n_written}/{len(passed)} "
                         f"| Best IC: {best_ic:.4f}")

        elapsed = (time.time() - pool_start) / 3600
        stats[pool] = {
            "generated": n_generated_total,
            "written": n_written_total,
            "rounds": ctx.cfg.llm_n_rounds,
            "time_h": round(elapsed, 2),
        }
        logger.info(f"      LLM Agent done: {n_written_total}/{n_generated_total} "
                     f"written, {elapsed:.2f}h")

    return stats
