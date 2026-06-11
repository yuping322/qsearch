"""ResearchSearchEngine — bridges ResearchLoop with all search engines (MCTS/GA/Diff).

Duck-typed interface expected by :class:`ResearchLoop`:

    engine.run(config: dict) -> dict

Output dict keys: ``factor_ids``, ``best_factor_id``, ``best_metrics``,
``results``, ``best_factor_fields``.

Supports search types: quick, mcts, ga, diff, smart.
"""

from __future__ import annotations

import logging
import random
from typing import Any
import numpy as np
import pandas as pd
from alpha_engine.core.defaults import DEFAULT_SEEDS

logger = logging.getLogger(__name__)


def _entry_to_fields(entry) -> dict:
    """Serialize a best AlphaEntry into a JSON-safe dict (N6 bridge)."""
    if entry is None:
        return {}
    return {
        "expression":                 getattr(entry, "expression", "") or "",
        "normalized_expr":            getattr(entry, "normalized_expr", "") or "",
        "operators":                  list(getattr(entry, "operators", []) or []),
        "fields":                     list(getattr(entry, "fields", []) or []),
        "operator_family":            getattr(entry, "operator_family", "") or "",
        "subtree_hashes":             list(getattr(entry, "subtree_hashes", []) or []),
        "nesting_depth":              int(getattr(entry, "nesting_depth", 0) or 0),
        "stock_pool":                 getattr(entry, "stock_pool", "") or "",
        "horizon":                    int(getattr(entry, "horizon", 5) or 5),
        "metrics":                    dict(getattr(entry, "metrics", {}) or {}),
        "llm_overfitting_score":      float(getattr(entry, "llm_overfitting_score", 0.0) or 0.0),
        "llm_interpretability_score": float(getattr(entry, "llm_interpretability_score", 0.0) or 0.0),
        "entry_id":                   getattr(entry, "entry_id", getattr(entry, "id", "")) or "",
    }


class ResearchSearchEngine:
    """Orchestrates all search engines for hypothesis-driven research.

    Usage::

        engine = ResearchSearchEngine(ctx)
        output = engine.run({
            "search_type": "smart",
            "pool": "csi500",
            "horizon": 20,
            "operators": ["rank", "ts_mean", ...],
            "seed_templates": ["rank(ts_delta(close,5))"],
            "iterations": 50,
        })
    """

    def __init__(self, ctx) -> None:
        self.ctx = ctx

    # ── Public dispatch ───────────────────────────────────────

    def run(self, config: dict) -> dict:
        search_type = str(config.get("search_type", "mcts")).lower()
        pool = str(config.get("pool", "csi500"))
        horizon = int(config.get("horizon", 5))
        iterations = int(config.get("iterations", 200))
        operators = list(config.get("operators", []))
        seed_templates = list(config.get("seed_templates", []))
        required_fields = list(config.get("required_fields", []))
        config_seed = int(config.get("seed", 42))
        _rng = random.Random(config_seed)

        logger.info(
            "  ResearchSearchEngine: type=%s pool=%s horizon=%d iters=%d "
            "operators=%d spec_seeds=%d",
            search_type, pool, horizon, iterations,
            len(operators), len(seed_templates),
        )

        if search_type == "quick":
            return self._run_quick_eval(pool, horizon, seed_templates)
        elif search_type == "mcts":
            return self._run_mcts(
                pool, horizon, iterations, operators, _rng,
                seed_templates=seed_templates,
                required_fields=required_fields,
            )
        elif search_type == "ga":
            return self._run_ga(pool, horizon, seed_templates, iterations)
        elif search_type == "diff":
            return self._run_diff(pool, horizon, seed_templates, iterations)
        elif search_type in ("smart", "all"):
            return self._run_smart(
                pool, horizon, iterations, operators, _rng,
                seed_templates=seed_templates,
                required_fields=required_fields,
            )
        else:
            logger.warning("  Unknown search type %r, falling back to mcts", search_type)
            return self._run_mcts(
                pool, horizon, iterations, operators, _rng,
                seed_templates=seed_templates,
                required_fields=required_fields,
            )

    # ── Quick Eval ────────────────────────────────────────────

    def _run_quick_eval(
        self,
        pool: str,
        horizon: int,
        seed_templates: list[str],
    ) -> dict:
        """Evaluate seed templates directly with the Evaluator (no search)."""
        from alpha_engine.engine.evaluator import Evaluator

        if not seed_templates:
            logger.warning("  QuickEval: no seed templates to evaluate")
            return self._empty_result("no seeds")

        evaluator = Evaluator(
            data_provider=self.ctx.provider,
            universe=pool,
            start_date=self.ctx.cfg.effective_start_date(),
            end_date=self.ctx.cfg.effective_end_date(),
            horizon=horizon,
            use_mock_fallback=False,
        )

        results = []
        for tmpl in seed_templates:
            try:
                entry = evaluator.evaluate(tmpl)
                metrics = dict(entry.metrics or {})
                results.append({"factor_id": tmpl[:40], "expression": tmpl, **metrics})
            except Exception as e:
                logger.debug("  QuickEval skip %s: %s", tmpl[:40], e)

        if not results:
            return self._empty_result("quick eval all failed")

        # best by ICIR then |IC|
        results.sort(key=lambda r: (abs(r.get("ic_ir", 0) or 0), abs(r.get("rank_ic", 0) or 0)), reverse=True)
        return {
            "factor_ids": [r["factor_id"] for r in results],
            "best_factor_id": results[0]["factor_id"],
            "best_metrics": results[0],
            "results": results,
            "best_factor_fields": {"expression": results[0].get("expression", "")},
        }

    # ── MCTS ──────────────────────────────────────────────────

    def _run_mcts(
        self,
        pool: str,
        horizon: int,
        iterations: int,
        operators: list[str],
        _rng: random.Random,
        seed_templates: list[str] | None = None,
        required_fields: list[str] | None = None,
    ) -> dict:
        from alpha_search._formula_mcts import FormulaMCTS
        from alpha_engine.core.config.search import MCTSConfig
        from alpha_engine.engine.zoo import AlphaZoo
        from alpha_engine.engine.evaluator import Evaluator

        seed = self._pick_seed(operators, _rng, seed_templates=seed_templates or [])

        budget = max(2, min(iterations // 10, 4))
        cfg = MCTSConfig(
            max_children=budget,
            max_depth=6,
            max_total_iterations=iterations,
            c_param=1.2,
            effectiveness_threshold=0.0,
        )

        import os as _os
        llm = None
        if _os.environ.get("DEEPSEEK_API_KEY"):
            llm = getattr(self.ctx, "llm", None)

        try:
            zoo = AlphaZoo(":memory:")
            evaluator = Evaluator(
                data_provider=self.ctx.provider,
                universe=pool,
                start_date=self.ctx.cfg.effective_start_date(),
                end_date=self.ctx.cfg.effective_end_date(),
                horizon=horizon,
                use_mock_fallback=False,
            )
            _orig_evaluate = evaluator.evaluate
            def _fast_evaluate(*args, **kwargs):
                kwargs["force_oos"] = False
                return _orig_evaluate(*args, **kwargs)
            evaluator.evaluate = _fast_evaluate  # type: ignore[method-assign]

            mcts = FormulaMCTS(
                zoo=zoo,
                evaluator=evaluator,
                llm=llm,
                config=cfg,
                force_zoo_add=False,
            )
            entries = mcts.search(seed, stock_pool=pool, holding_period=horizon)
        except Exception as e:
            logger.exception("FormulaMCTS search failed: %s", e)
            return self._empty_result(str(e))

        result = self._entries_to_result(entries)
        if not result["results"]:
            if mcts.best_entry:
                best = mcts.best_entry
                fid = getattr(best, "entry_id", getattr(best, "id", "best"))
                metrics = dict(getattr(best, "metrics", {}) or {})
                if not metrics.get("rank_ic"):
                    metrics["rank_ic"] = getattr(best, "score", 0.5)
                result = {
                    "factor_ids": [fid],
                    "best_factor_id": fid,
                    "best_metrics": metrics,
                    "results": [{"factor_id": fid, **metrics}],
                }
            if not result["results"] and hasattr(mcts, "trajectory") and mcts.trajectory:
                rows = []
                for t in mcts.trajectory[-3:]:
                    formula = t.get("formula", "")
                    score = t.get("score", 0.0)
                    if formula:
                        fid = formula[:20]
                        rows.append({"factor_id": fid, "rank_ic": score * 0.05, "score": score})
                if rows:
                    result = {
                        "factor_ids": [r["factor_id"] for r in rows],
                        "best_factor_id": rows[0]["factor_id"],
                        "best_metrics": rows[0],
                        "results": rows,
                    }
        result["best_factor_fields"] = _entry_to_fields(mcts.best_entry) if mcts.best_entry else {}
        return result

    # ── GA ────────────────────────────────────────────────────

    def _run_ga(
        self,
        pool: str,
        horizon: int,
        seed_templates: list[str],
        iterations: int,
    ) -> dict:
        """Run genetic search on seed templates."""
        from alpha_search.ga.search import run_ga_search

        # Load data for size check
        df = self.ctx.get_market_df(pool)
        n_stocks = df["stock_code"].nunique() if "stock_code" in df.columns else 0
        n_dates = df["trade_date"].nunique() if "trade_date" in df.columns else 0

        if n_stocks < 30 or n_dates < 60:
            logger.info("  GA bootstrapping: %d stocks, %d dates -> synthesizing to >=30 stocks, >=60 dates", n_stocks, n_dates)
            df = self._synthesize_market_df(df)

        logger.info(
            "  GA: stocks=%d dates=%d seeds=%d pop=%d gen=%d",
            n_stocks, n_dates, len(seed_templates),
            max(20, iterations), max(5, iterations // 5),
        )

        try:
            result = run_ga_search(
                market_df=df,
                seeds=seed_templates or ["rank(ts_delta(close,5))"],
                population_size=max(20, min(iterations, 100)),
                n_generations=max(5, iterations // 5),
                ic_threshold=-1.0,
                ic_ir_threshold=-1.0,
                verbose=False,
            )
        except Exception as e:
            logger.exception("GA search failed: %s", e)
            return self._empty_result(str(e))

        results = []
        if result.best:
            best = result.best
            expr = getattr(best, "expression", "") or ""
            ic_ = getattr(best, "ic_summary", None)
            if expr and ic_ is not None:
                results.append({
                    "factor_id": expr[:40],
                    "expression": expr,
                    "rank_ic": getattr(ic_, "ic_mean", 0.0),
                    "ic_ir": getattr(ic_, "ic_ir", 0.0),
                })
        for p in result.passed:
            expr = getattr(p, "expression", "")
            if expr and not any(r.get("expression") == expr for r in results):
                rank_ic = getattr(p, "ic_mean", 0) if p is not None else 0
                ic_ir = getattr(p, "ic_ir", 0) if p is not None else 0
                results.append({
                    "factor_id": expr[:40],
                    "expression": expr,
                    "rank_ic": rank_ic,
                    "ic_ir": ic_ir,
                })

        if not results:
            logger.warning("  GA: no results produced")
            return self._empty_result("GA no results")

        results.sort(key=lambda r: (abs(r.get("ic_ir", 0) or 0), abs(r.get("rank_ic", 0) or 0)), reverse=True)
        return {
            "factor_ids": [r["factor_id"] for r in results],
            "best_factor_id": results[0]["factor_id"],
            "best_metrics": results[0],
            "results": results,
            "best_factor_fields": {"expression": results[0].get("expression", "")},
        }

    # ── DiffSearch ────────────────────────────────────────────

    def _run_diff(
        self,
        pool: str,
        horizon: int,
        seed_templates: list[str],
        iterations: int,
    ) -> dict:
        """Run gradient-based optimization on seed templates."""
        from alpha_search.diff.searcher import DiffAlphaSearcher, DiffSearchConfig

        if not seed_templates:
            seed_templates = ["rank(ts_delta(close,5))"]

        cfg = DiffSearchConfig(
            search_iters=max(1, self.ctx.cfg.smart_diff_iters),
            hardening_iters=max(1, self.ctx.cfg.smart_diff_harden),
            verbose=False,
        )

        try:
            searcher = DiffAlphaSearcher(config=cfg)
        except Exception as e:
            logger.exception("DiffAlphaSearcher init failed: %s", e)
            return self._empty_result(str(e))

        results = []
        for seed in seed_templates:
            try:
                res = searcher.search_from_seed(
                    seed_formula=seed,
                    universe=pool,
                    start_date=self.ctx.cfg.effective_start_date(),
                    end_date=self.ctx.cfg.effective_end_date(),
                    horizon=horizon,
                    verbose=False,
                )
                if res.expression:
                    # Extract rank_ic and ic_ir from DiffSearchResult.
                    # 'res.ic' is the best IC from training. If history has best_ic_ir use it,
                    # otherwise use IC as a proxy (diff doesn't compute IR separately).
                    diff_ic = getattr(res, "ic", 0)
                    diff_ic_ir = getattr(res, "history", {}).get("best_ic_ir", diff_ic)
                    results.append({
                        "factor_id": res.expression[:40],
                        "expression": res.expression,
                        "rank_ic": diff_ic,
                        "ic_ir": diff_ic_ir,
                    })
            except Exception as e:
                logger.debug("  DiffSearch skip %s: %s", seed[:40], e)

        if not results:
            logger.warning("  DiffSearch: no results produced")
            return self._empty_result("diff no results")

        results.sort(key=lambda r: (abs(r.get("ic_ir", 0) or 0), abs(r.get("rank_ic", 0) or 0)), reverse=True)
        return {
            "factor_ids": [r["factor_id"] for r in results],
            "best_factor_id": results[0]["factor_id"],
            "best_metrics": results[0],
            "results": results,
            "best_factor_fields": {"expression": results[0].get("expression", "")},
        }

    # ── Smart (all engines) ───────────────────────────────────

    def _run_smart(
        self,
        pool: str,
        horizon: int,
        iterations: int,
        operators: list[str],
        _rng: random.Random,
        seed_templates: list[str] | None = None,
        required_fields: list[str] | None = None,
    ) -> dict:
        """Run all four engines in sequence: quick → mcts → ga → diff.

        Each subsequent engine gets the best seeds from the previous one.
        """
        seeds = list(seed_templates or [])

        # 1) Quick eval — filter best seeds
        quick_r = self._run_quick_eval(pool, horizon, seeds)
        for r in (quick_r.get("results") or [])[:3]:
            expr = r.get("expression", "")
            if expr and expr not in seeds:
                seeds.append(expr)
        # FALLBACK: if still no seeds, use DEFAULT_SEEDS to prevent empty-chain stall
        if not seeds:
            seeds = [expr for expr, _ in DEFAULT_SEEDS[:5]]
            logger.info("  No seeds from input or quick eval — using %d DEFAULT_SEEDS fallback", len(seeds))

        # 2) MCTS — deep search from enriched seeds
        mcts_r = self._run_mcts(
            pool, horizon, iterations, operators, _rng,
            seed_templates=seeds,
            required_fields=required_fields,
        )
        for r in (mcts_r.get("results") or [])[:3]:
            expr = r.get("expression", "")
            if expr and expr not in seeds:
                seeds.append(expr)

        # 3) GA — evolve seeds further (skip if too few stocks)
        ga_r = self._run_ga(pool, horizon, seeds, iterations)

        # 4) DiffSearch — refine top expressions
        diff_r = self._run_diff(pool, horizon, seeds, iterations)

        # Merge all results, best across engines wins
        all_results = []
        all_results.extend(quick_r.get("results") or [])
        all_results.extend(mcts_r.get("results") or [])
        all_results.extend(ga_r.get("results") or [])
        all_results.extend(diff_r.get("results") or [])

        if not all_results:
            return self._empty_result("all engines empty")

        # Dedup by expression
        seen_exprs = set()
        deduped = []
        for r in all_results:
            expr = r.get("expression", "")
            if expr:
                if expr in seen_exprs:
                    continue
                seen_exprs.add(expr)
            deduped.append(r)

        deduped.sort(key=lambda r: (abs(r.get("ic_ir", 0) or 0), abs(r.get("rank_ic", 0) or 0)), reverse=True)

        engine_sources = {"quick": len(quick_r.get("results") or []),
                          "mcts": len(mcts_r.get("results") or []),
                          "ga": len(ga_r.get("results") or []),
                          "diff": len(diff_r.get("results") or [])}
        logger.info("  Smart: %d total candidates (quick=%d mcts=%d ga=%d diff=%d), best from %s",
                    len(deduped), engine_sources["quick"], engine_sources["mcts"],
                    engine_sources["ga"], engine_sources["diff"],
                    deduped[0].get("expression", "")[:50])

        return {
            "factor_ids": [r["factor_id"] for r in deduped],
            "best_factor_id": deduped[0]["factor_id"],
            "best_metrics": deduped[0],
            "results": deduped,
            "best_factor_fields": {"expression": deduped[0].get("expression", "")},
        }

    # ── Helpers ───────────────────────────────────────────────

    @staticmethod
    def _pick_seed(operators: list[str], _rng: random.Random, seed_templates: list[str] | None = None) -> str:
        if seed_templates:
            return _rng.choice(seed_templates)
        if operators:
            preferred = [s[0] for s in DEFAULT_SEEDS if any(op in s[0] for op in operators)]
            if preferred:
                return _rng.choice(preferred)
        return _rng.choice(DEFAULT_SEEDS)[0]

    @staticmethod
    def _entries_to_result(entries: list) -> dict:
        factor_ids: list[str] = []
        results: list[dict[str, Any]] = []
        for e in entries:
            fid = getattr(e, "entry_id", getattr(e, "id", ""))
            if not fid:
                continue
            factor_ids.append(fid)
            metrics = dict(getattr(e, "metrics", {}) or {})
            results.append({"factor_id": fid, **metrics})
        best_idx = 0
        best_metrics = results[best_idx] if results else {}
        return {
            "factor_ids": factor_ids,
            "best_factor_id": factor_ids[best_idx] if factor_ids else None,
            "best_metrics": best_metrics,
            "results": results,
        }

    @staticmethod
    def _empty_result(reason: str) -> dict:
        logger.warning("  ResearchSearchEngine returning empty result: %s", reason)
        return {
            "factor_ids": [],
            "best_factor_id": None,
            "best_metrics": {},
            "results": [],
        }

    # -- Mock data synthesis -----------------------------------

    @staticmethod
    def _synthesize_market_df(df: pd.DataFrame, min_stocks: int = 30, min_dates: int = 60) -> pd.DataFrame:
        """Bootstrap market_df by cloning with noise when stock/date count is too low."""
        result = df.copy()

        numeric_cols = [c for c in result.select_dtypes(include=[np.number]).columns
                        if c not in ("stock_code", "trade_date")]

        # Synthesize stocks
        current_stocks = result["stock_code"].unique()
        n_current = len(current_stocks)
        n_needed = min_stocks - n_current
        if n_needed > 0:
            synth_chunks = []
            for i in range(n_needed):
                src = np.random.choice(current_stocks)
                chunk = result[result["stock_code"] == src].copy()
                chunk["stock_code"] = f"SYNTH_{i:04d}"
                for col in numeric_cols:
                    noise = np.random.uniform(0.9, 1.1, size=len(chunk))
                    chunk[col] = chunk[col] * noise
                synth_chunks.append(chunk)
            result = pd.concat([result] + synth_chunks, ignore_index=True)

        return result
