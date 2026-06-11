"""Ingestion service: write factors into alpha_zoo.db.

Consolidates 11 scripts:
  - scripts/ingest_10jqka_to_zoo.py        → IngestService.from_10jqka
  - scripts/ingest_v2_to_zoo.py            → IngestService.from_v2
  - scripts/hypothesis_test.py             → IngestService.from_hypothesis (regime_split=True)
  - scripts/write_h_to_zoo.py              → IngestService.from_hypothesis (hardcoded exprs)
  - scripts/ht_eval.py                     → IngestService.from_hypothesis (bypass_dedup=True)
  - scripts/batch_to_zoo.py                → IngestService.batch (alias)
  - scripts/ga_search_csi500.py            → IngestService.from_ga (pool="csi500")
  - scripts/ga_search_hs300.py             → IngestService.from_ga (pool="hs300")
  - scripts/merge_to_zoo.py                → IngestService.merge
  - scripts/re_eval_all.py                 → IngestService.rebuild
  - scripts/backfill_10jqka_to_zoo.py      → IngestService.backfill_10jqka

All methods return a dict with stats (added/skipped/failed counts). The
`cli_main` thin wrappers in the original scripts/ call these methods and
print the same console output the old scripts produced.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import logging
import os
import re
import sqlite3
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════
# SSOT — single source for SQL filters & helpers (was duplicated 6+ times)
# ═══════════════════════════════════════════════════════════════════════

#: Triple-negative (junk) filter. Was duplicated in cleanup_alpha_zoo.py:48
#: and zoo_stats.py:40 — keep as the public constant; zoo_stats imports this.
TRIPLE_NEG_SQL = "rank_ic < 0 AND sharpe < 0 AND ic_ir < 0"

#: Push-candidate filter. Was duplicated in zoo_stats.py:42,
#: partition_local_factors.py (PUSH) and push_top_factors.py:88-93.
PUSH_FILTER_SQL = (
    "abs(rank_ic) >= 0.01 "
    "AND metric_path IN ('full','l0_only') "
    "AND stock_pool IN ('hs300','csi500','csi1000','all_a')"
)

#: P1 (main push) filter. Was duplicated in zoo_stats.py:46 and
#: partition_local_factors.py:88-96.
P1_FILTER_SQL = "abs(rank_ic) >= 0.02 AND metric_path='full'"


# ═══════════════════════════════════════════════════════════════════════
# Helpers shared by multiple ingestion paths
# ═══════════════════════════════════════════════════════════════════════


def pick_best_pool(pools: dict, by: str = "sharpe") -> str | None:
    """Pick the best (pool, pr) tuple from a 10jqka-style pools dict.

    Default metric is |long_short_sharpe| (matches ingest_10jqka_to_zoo.py).
    """
    best, best_v = None, -1.0
    for pool, pr in pools.items():
        if pr.get("status") != "ok":
            continue
        v = abs(float(pr.get("long_short_sharpe", 0) or 0)) if by == "sharpe" else abs(float(pr.get("rank_ic_mean", 0) or 0))
        if v > best_v:
            best_v, best = v, pool
    return best


def _normalize(expr: str) -> str:
    """Simplistic normalize: strip whitespace + lowercase. Used by
    backfill_10jqka dedup checks (lightweight vs. ExpressionTools)."""
    return expr.replace(" ", "").lower()


def _id_for_expression(expr: str) -> str:
    """16-char SHA-256 prefix as factor id (matches backfill_10jqka)."""
    return hashlib.sha256(expr.encode()).hexdigest()[:16]


# ═══════════════════════════════════════════════════════════════════════
# IngestService
# ═══════════════════════════════════════════════════════════════════════


class IngestService:
    """All ingestion paths share this class. Use ``IngestService(db_path).method(...)``.

    Each method returns a dict like:
        {"added": N, "skipped": M, "failed": K, "details": [...]}
    and prints a human-readable summary to stdout/stderr.

    A companion ``cli_main_<method>`` function lives at the bottom of this
    module for the old scripts/ thin wrappers to call. The argparse parsers
    there preserve the original CLI flags so callers do not break.
    """

    def __init__(self, db_path: str | Path = "alpha_zoo.db"):
        self.db_path = str(db_path)

    # ── from_10jqka ──────────────────────────────────────────────────
    def from_10jqka(
        self,
        json_path: str | Path,
        tiers: tuple[str, ...] = ("A+", "A", "B"),
        dry_run: bool = False,
        force: bool = True,
        bypass_dedup: bool = True,
        db_path: str | Path | None = None,
    ) -> dict:
        """Read 10jqka mining results JSON, write A+/A/B tier entries to alpha_zoo.

        Body lifted from scripts/ingest_10jqka_to_zoo.py.
        """
        from qsearch.engine.zoo import AlphaZoo, AlphaEntry, SourceType  # noqa: I001
        from qsearch.engine._expression_tools import ExpressionTools as ET

        json_path = Path(json_path)
        if not json_path.exists():
            return {"added": 0, "skipped": 0, "failed": 0, "error": f"file not found: {json_path}"}

        results = json.loads(json_path.read_text(encoding="utf-8"))
        print(f"Loaded {len(results)} results from {json_path}")

        by_tier: dict[str, int] = {}
        targets: list[tuple[dict, str]] = []
        for r in results:
            by_tier[r.get("tier", "?")] = by_tier.get(r.get("tier", "?"), 0) + 1
            if r.get("tier") not in tiers:
                continue
            bp = pick_best_pool(r.get("pools", {}))
            if not bp:
                continue
            targets.append((r, bp))

        print(f"Tier distribution: {by_tier}")
        print(f"Targets to ingest: {len(targets)}")
        for r, bp in targets:
            pr = r["pools"][bp]
            print(f"  {r['file']:60s} tier={r['tier']:3s} best_pool={bp:8s} "
                  f"sharpe={pr.get('long_short_sharpe', 0):+.2f} ic={pr.get('ic_mean', 0):+.4f}")

        if dry_run:
            return {"added": 0, "skipped": 0, "failed": 0, "dry_run": True, "targets": len(targets)}

        zoo = AlphaZoo(db_path or self.db_path)
        added = dup = err = 0
        for rec, bp in targets:
            try:
                expr = rec["expression"]
                pr = rec["pools"][bp]
                ic = float(pr.get("ic_mean", 0) or 0)
                ir = float(pr.get("ic_ir", 0) or 0)
                sh = float(pr.get("long_short_sharpe", 0) or 0)
                to = float(pr.get("turnover", 0) or 0)
                iwr = float(pr.get("ic_win_rate", 0.5) or 0.5)
                entry = AlphaEntry(
                    expression=expr,
                    normalized_expr=ET.normalize_expression(expr),
                    operators=ET.extract_operators(expr),
                    fields=ET.extract_fields(expr),
                    metrics={
                        "ic_mean": ic, "rank_ic": float(pr.get("rank_ic_mean", ic) or ic),
                        "ic_ir": ir, "rank_ir": ir, "sharpe": sh, "turnover": to,
                        "max_drawdown": float(pr.get("max_drawdown", 0) or 0),
                        "annual_return": float(pr.get("long_short_annual", 0) or 0),
                        "ic_win_rate": iwr, "metric_path": "full",
                        "n_stocks_evaluated": int(pr.get("n_stocks_evaluated", 0) or 0),
                        "n_dates_evaluated": int(pr.get("n_dates_evaluated", 0) or 0),
                        "ic_half_life": float(pr.get("ic_half_life", 0) or 0),
                        "max_industry_weight": float(pr.get("max_industry_weight", 0) or 0),
                        "oos_rank_ic": float(pr.get("oos_rank_ic", 0) or 0),
                        "oos_ic_ir": float(pr.get("oos_ic_ir", 0) or 0),
                        "ic_stability": float(pr.get("ic_stability", 0) or 0),
                    },
                    source=SourceType.TENJQKA_MINING,
                    stock_pool=bp,
                    horizon=int(rec.get("horizon", 5)),
                    created_at=datetime.now().isoformat(),
                )
                ok = zoo.add(entry, force=force, bypass_dedup=bypass_dedup)
                if ok:
                    added += 1
                else:
                    dup += 1
                    print(f"  DUP: {rec['file']} (skipped by gate)")
            except Exception as e:
                err += 1
                print(f"  ERR: {rec['file']}: {type(e).__name__}: {e}")
        print(f"\nDone. added={added}, dup/skip={dup}, err={err}")
        return {"added": added, "skipped": dup, "failed": err, "targets": len(targets)}

    # ── from_v2 ──────────────────────────────────────────────────────
    def from_v2(
        self,
        oos_json: str | Path,
        dry_run: bool = False,
        db_path: str | Path | None = None,
    ) -> dict:
        """Read 10jqka v2 OOS-pass JSON, write entries using OOS metrics as rank_ic.

        Body lifted from scripts/ingest_v2_to_zoo.py.
        """
        from qsearch.engine.zoo import AlphaZoo, AlphaEntry, SourceType
        from qsearch.engine._expression_tools import ExpressionTools as ET

        oos_path = Path(oos_json)
        if not oos_path.exists():
            return {"added": 0, "skipped": 0, "failed": 0, "error": f"file not found: {oos_path}"}
        oos = json.loads(oos_path.read_text(encoding="utf-8"))
        pass_results = [r for r in oos if r.get("verdict") == "pass"]
        print(f"Loaded {len(oos)} OOS results, {len(pass_results)} pass")

        for r in pass_results:
            oos_r = r.get("oos", {})
            ic = oos_r.get("rank_ic_mean", 0)
            sh = oos_r.get("long_short_sharpe", 0)
            train_ic = r.get("train", {}).get("rank_ic_mean", 0)
            print(f"  {r.get('base','?')[:30]:30s} {r.get('tag','?'):15s} × {r.get('pool','?'):7s} | "
                  f"train_IC={train_ic:+.4f} OOS_IC={ic:+.4f} Sh={sh:+.2f} | {r.get('expression','')[:50]}")

        if dry_run:
            return {"added": 0, "skipped": 0, "failed": 0, "dry_run": True, "passes": len(pass_results)}

        zoo = AlphaZoo(db_path or self.db_path)
        added = dup = err = 0
        for r in pass_results:
            try:
                oos = r.get("oos", {})
                train = r.get("train", {})
                expr = r["expression"]
                ic_oos = float(oos.get("rank_ic_mean", 0) or 0)
                ic_train = float(train.get("rank_ic_mean", 0) or 0)
                sh_oos = float(oos.get("long_short_sharpe", 0) or 0)
                to_oos = float(oos.get("turnover", 0) or 0)
                iwr_oos = float(oos.get("ic_win_rate", 0.5) or 0.5)
                entry = AlphaEntry(
                    expression=expr,
                    normalized_expr=ET.normalize_expression(expr),
                    operators=ET.extract_operators(expr),
                    fields=ET.extract_fields(expr),
                    metrics={
                        "ic_mean": ic_oos, "rank_ic": ic_oos,
                        "ic_ir": float(oos.get("rank_ir", 0) or 0),
                        "rank_ir": float(oos.get("rank_ir", 0) or 0),
                        "sharpe": sh_oos, "turnover": to_oos,
                        "max_drawdown": float(oos.get("max_drawdown", 0) or 0),
                        "annual_return": float(oos.get("long_short_annual", 0) or 0),
                        "ic_win_rate": iwr_oos, "metric_path": "full",
                        "n_stocks_evaluated": int(oos.get("n_stocks_evaluated", 0) or 0),
                        "n_dates_evaluated": int(oos.get("n_dates_evaluated", 0) or 0),
                        "ic_half_life": float(oos.get("ic_half_life", 0) or 0),
                        "max_industry_weight": float(oos.get("max_industry_weight", 0) or 0),
                        "oos_rank_ic": ic_oos,
                        "oos_ic_ir": float(oos.get("rank_ir", 0) or 0),
                        "ic_stability": abs(ic_oos) / max(abs(ic_train), 1e-9),
                        "train_rank_ic": ic_train,
                    },
                    source=SourceType.TENJQKA_MINING,
                    stock_pool=r["pool"],
                    horizon=5,
                    created_at=datetime.now().isoformat(),
                )
                ok = zoo.add(entry, force=True, bypass_dedup=True)
                if ok:
                    added += 1
                else:
                    dup += 1
            except Exception as e:
                err += 1
                print(f"  ERR: {r.get('base','?')}_{r.get('tag','?')}: {type(e).__name__}: {e}")
        print(f"\nDone. added={added}, dup/skip={dup}, err={err}")
        return {"added": added, "skipped": dup, "failed": err, "passes": len(pass_results)}

    # ── from_hypothesis (replaces hypothesis_test, write_h_to_zoo, ht_eval, batch_to_zoo) ──
    def from_hypothesis(
        self,
        expressions: list[dict],
        pool: str = "hs300",
        horizons: tuple[int, ...] = (10,),
        start: str = "2024-01-01",
        end: str = "2026-05-29",
        dry_run: bool = False,
        force: bool = False,
        bypass_dedup: bool = False,
        force_oos: bool = True,
        regime_split: bool = False,
        output: str | None = None,
        db_path: str | Path | None = None,
    ) -> dict:
        """Evaluate hypothesis expressions and insert into alpha_zoo.

        ``expressions`` is a list of dicts each with keys:
            id, name, expression, hypothesis_type (optional), note (optional)
        Replaces 4 scripts: hypothesis_test, write_h_to_zoo, ht_eval, batch_to_zoo.
        """
        from qsearch.data.provider import DataProvider
        from qsearch.engine.evaluator import Evaluator
        from qsearch.engine.zoo import AlphaZoo
        from qsearch.engine.zoo_stats import evaluate_with_regime_splits

        provider = DataProvider()
        zoo = AlphaZoo(db_path or self.db_path) if not dry_run else None
        zoo_before = len(zoo) if zoo else 0

        results: list[dict] = []
        for horizon in horizons:
            evaluator = Evaluator(provider, universe=pool, start_date=start,
                                  end_date=end, horizon=horizon)
            for spec in expressions:
                eid = spec.get("id", "?")
                expr = spec["expression"]
                name = spec.get("name", eid)
                htype = spec.get("hypothesis_type", "factor")
                result: dict = {
                    "id": eid, "name": name, "hypothesis_type": htype,
                    "expression": expr, "pool": pool, "horizon": horizon,
                }
                print(f"\n{'='*60}\n[{eid}] {name}\n  expr: {expr}\n  pool={pool} h={horizon}\n{'='*60}",
                      flush=True)
                try:
                    entry = evaluator.evaluate(
                        formula=expr, zoo=zoo, llm_client=None,
                        stock_pool=pool, horizon=horizon, force_oos=force_oos,
                    )
                    m = entry.metrics
                    result.update({
                        "rank_ic": round(m.get("rank_ic", 0), 5),
                        "ic_ir": round(m.get("ic_ir", 0), 4),
                        "sharpe": round(m.get("sharpe", 0) or 0, 3),
                        "turnover": round(m.get("turnover", 0), 4),
                        "metric_path": m.get("metric_path", "?"),
                        "n_dates": m.get("n_dates_evaluated", 0),
                    })
                    if regime_split and not dry_run:
                        # Match the original hypothesis_test.py call shape.
                        factory = lambda p, s, e, h: Evaluator(provider, universe=p,
                                                               start_date=s, end_date=e, horizon=h)
                        regime = evaluate_with_regime_splits(
                            factory, expr, pool=pool, start=start, end=end,
                            horizons=list(horizons),
                        )
                        result["regime"] = regime

                    if zoo and not dry_run:
                        added = zoo.add(entry, force=force, bypass_dedup=bypass_dedup)
                        result["zoo_added"] = bool(added)
                        print(f"  → zoo {'✅ ADDED' if added else '⚠️ SKIP'}  "
                              f"ric={result['rank_ic']:+.5f}  ir={result['ic_ir']:+.4f}",
                              flush=True)
                    else:
                        result["zoo_added"] = False
                except Exception as e:
                    result["error"] = str(e)[:200]
                    print(f"  ❌ ERROR: {result['error']}", flush=True)
                results.append(result)

        added_count = sum(1 for r in results if r.get("zoo_added"))
        zoo_after = len(zoo) if zoo else 0
        if output:
            Path(output).parent.mkdir(parents=True, exist_ok=True)
            with open(output, "w", encoding="utf-8") as f:
                json.dump({
                    "zoo_before": zoo_before, "zoo_after": zoo_after,
                    "added": added_count, "pool": pool, "horizons": list(horizons),
                    "results": results,
                }, f, ensure_ascii=False, indent=2, default=str)
            print(f"\nWrote: {output}", flush=True)
        print(f"\nZOO: {zoo_before} → {zoo_after} (+{added_count})", flush=True)
        return {
            "added": added_count, "skipped": len(results) - added_count,
            "failed": sum(1 for r in results if r.get("error")),
            "results": results, "dry_run": dry_run,
        }

    # ── from_ga (replaces ga_search_csi500 + ga_search_hs300) ────────
    def from_ga(
        self,
        pool: str = "csi500",
        population: int = 200,
        generations: int = 30,
        seeds: int = 20,
        cross_pool_seeds: int = 10,
        ic_threshold: float = 0.006,
        ic_ir_threshold: float = 0.35,
        start_date: str = "",
        end_date: str = "",
        no_write: bool = False,
        db_path: str | Path | None = None,
    ) -> dict:
        """Run GA search for a single pool and write top factors to alpha_zoo.

        Body lifted from scripts/ga_search_csi500.py and ga_search_hs300.py
        (the two are byte-identical except for the hardcoded ``pool``).
        """
        from datetime import timedelta
        from qsearch.data.provider import DataProvider
        from qsearch.engine.zoo import AlphaZoo, AlphaEntry, SourceType
        from qsearch.engine.ga.search import GASearch

        db_path = str(db_path or self.db_path)
        if not os.path.exists(db_path):
            return {"error": f"DB not found: {db_path}", "passed": 0, "written": 0}

        sd = start_date or (datetime.now() - timedelta(days=365 * 3)).strftime("%Y-%m-%d")
        ed = end_date or datetime.now().strftime("%Y-%m-%d")
        print(f"═══ GA Search for {pool} ═══")
        print(f"DB={db_path}, Pop={population}, Gen={generations}, "
              f"Seeds={seeds}, CrossSeeds={cross_pool_seeds}")
        if no_write:
            print("DRY RUN mode: will not write to DB")

        print(f"[1/4] Loading market data for {pool}...")
        provider = DataProvider()
        market_df = provider.load_price_data(universe=pool, start_date=sd, end_date=ed)
        n_stocks = market_df["stock_code"].nunique()
        n_dates = market_df["trade_date"].nunique()
        print(f"      Data: {n_stocks} stocks, {n_dates} days, {len(market_df)} rows")
        if n_stocks < 30:
            return {"error": f"too few stocks ({n_stocks})", "passed": 0, "written": 0}

        print("[2/4] Loading seeds from AlphaZoo...")
        zoo_ro = AlphaZoo(db_path, readonly=True)
        pool_seeds = zoo_ro.get_top_expressions(
            k=seeds, min_rank_ic=ic_threshold, stock_pool=pool, sort_by="ic_ir",
        )
        seeds_list = list(pool_seeds)
        existing = set(seeds_list)
        if cross_pool_seeds > 0:
            cross = zoo_ro.get_top_expressions(k=cross_pool_seeds, min_rank_ic=ic_threshold, sort_by="ic_ir")
            for s in cross:
                if s not in existing:
                    seeds_list.append(s)
                    existing.add(s)
        zoo_ro.close()
        print(f"      Seeds: {len(seeds_list)} total")
        if not seeds_list:
            seeds_list = [
                "rank(close / open - 1)", "rank(ts_corr(close, volume, 10))",
                "rank(close - vwap)", "ts_delta(close, 5) / close",
                "rank(volume) - rank(ts_mean(volume, 20))",
            ]

        print("[3/4] Running GA search...")
        ga = GASearch(
            population_size=population, n_generations=generations,
            seed_expressions=seeds_list, ic_threshold=ic_threshold,
            ic_ir_threshold=ic_ir_threshold,
        )
        t0 = time.time()
        result = ga.run(market_df, verbose=True)
        elapsed_h = (time.time() - t0) / 3600
        passed = result.passed if hasattr(result, "passed") else []
        print(f"      Passed Level 0: {len(passed)}/{population} ({elapsed_h:.2f}h)")

        if not passed or no_write:
            return {"passed": len(passed), "written": 0, "elapsed_h": elapsed_h,
                    "no_write": no_write, "dry_run": no_write}

        print(f"[4/4] Writing {len(passed)} factors to {db_path}...")
        entries = result.to_zoo_entries(source="ga", holding_period=5, stock_pool=pool)
        zoo = AlphaZoo(db_path, readonly=False)
        n_written = 0
        for ed_entry in entries:
            try:
                entry = AlphaEntry(
                    expression=ed_entry["expression"],
                    source=SourceType.GA_SEARCH,
                    stock_pool=pool, horizon=5,
                    metrics={k: v for k, v in ed_entry.items()
                             if k not in ("expression", "source", "stock_pool", "horizon")},
                )
                if zoo.add(entry, force=True):
                    n_written += 1
            except Exception as e:
                print(f"      Write failed: {e}")
        zoo.close()
        print(f"      Written: {n_written}/{len(entries)}")
        return {"passed": len(passed), "written": n_written, "elapsed_h": elapsed_h}

    # ── merge (replaces merge_to_zoo.py) ─────────────────────────────
    def merge(
        self,
        source_dbs: list[str],
        target_db: str | None = None,
        snapshot: bool = True,
        no_subtree: bool = False,
        force: bool = True,
    ) -> dict:
        """Merge factors from source_dbs into target_db (default self.db_path).

        Body lifted from scripts/merge_to_zoo.py. Evaluates and inserts new
        factors via the same Evaluator + AlphaZoo path as from_hypothesis.
        """
        from qsearch.data.provider import DataProvider
        from qsearch.engine.evaluator import Evaluator
        from qsearch.engine.llm.client import MockLLM
        from qsearch.engine.zoo import AlphaZoo

        from ._db import backup_db, open_db

        target = str(target_db or self.db_path)
        if not source_dbs:
            return {"error": "no source_dbs", "added": 0}

        if snapshot:
            backup_db(target, prefix="alpha_zoo_pre_merge")

        # ── Collect known expressions
        known_expr: set[str] = set()
        known_norm: set[str] = set()
        with open_db(target, mode="ro") as conn:
            for expr, norm in conn.execute("SELECT expression, normalized_expr FROM alpha_zoo").fetchall():
                if expr:
                    known_expr.add(expr.strip())
                if norm:
                    known_norm.add(norm.strip())
        print(f"Target zoo: {target}, has {len(known_expr)} factors")

        # ── Read factors from source DBs
        all_factors: list[dict] = []
        for db_path in source_dbs:
            if not os.path.exists(db_path):
                print(f"  {db_path} not found, skip")
                continue
            try:
                with open_db(db_path, mode="ro") as conn:
                    cur = conn.execute("PRAGMA table_info(alpha_zoo)")
                    cols = [r[1] for r in cur.fetchall()]
                    if "expression" not in cols:
                        continue
                    cur = conn.execute("SELECT * FROM alpha_zoo")
                    for row in cur.fetchall():
                        expr = (row[cols.index("expression")] or "").strip()
                        if not expr:
                            continue
                        all_factors.append({
                            "db": os.path.basename(db_path),
                            "expression": expr,
                            "normalized_expr": (row[cols.index("normalized_expr")] or "").strip()
                                if "normalized_expr" in cols else "",
                            "stock_pool": (row[cols.index("stock_pool")] or "small_scale")
                                if "stock_pool" in cols else "small_scale",
                            "horizon": row[cols.index("horizon")] if "horizon" in cols else 5,
                        })
                print(f"  {db_path}: {len(all_factors)} factors")
            except Exception as e:
                print(f"  {db_path} read failed: {e}")

        # ── Dedup
        new_exprs: list[dict] = []
        seen: set = set()
        for item in all_factors:
            key = (item["normalized_expr"], item["stock_pool"], item["horizon"])
            if key in seen:
                continue
            if item["expression"] in known_expr or (item["normalized_expr"] and item["normalized_expr"] in known_norm):
                continue
            seen.add(key)
            new_exprs.append(item)

        print(f"\nNew factors: {len(new_exprs)}")
        if not new_exprs:
            return {"added": 0, "skipped": 0, "failed": 0, "new_total": 0}

        # ── Group by (pool, horizon) and evaluate
        groups: dict = defaultdict(list)
        for item in new_exprs:
            groups[(item["stock_pool"], item["horizon"])].append(item)

        provider = DataProvider()
        llm = MockLLM()
        all_results: list[dict] = []
        for (pool, horizon), items in sorted(groups.items()):
            print(f"\n{'='*60}\nGroup: pool={pool}, horizon={horizon}, n={len(items)}\n{'='*60}")
            zoo = AlphaZoo(target)
            evaluator = Evaluator(
                data_provider=provider, universe=pool, horizon=horizon,
                start_date="", end_date="", use_mock_fallback=True,
            )
            grp = {"pool": pool, "horizon": horizon, "total": len(items),
                   "success": 0, "skipped": 0, "failed": 0, "errors": []}
            for i, item in enumerate(items, 1):
                try:
                    entry = evaluator.evaluate(
                        formula=item["expression"], zoo=zoo, llm_client=llm,
                        stock_pool=pool, horizon=horizon, fast_mode=False,
                    )
                    added = zoo.add(entry, force=force, bypass_dedup=True)
                    if added:
                        grp["success"] += 1
                    else:
                        grp["skipped"] += 1
                except Exception as e:
                    grp["failed"] += 1
                    grp["errors"].append(f"{item['expression'][:50]}: {e}")
            all_results.append(grp)
            try:
                zoo._release_lock()
                zoo._conn.close()
            except Exception:  # noqa: BLE001
                pass

        # ── Copy subtree_index
        if not no_subtree:
            self._copy_subtree(target, source_dbs)

        total_success = sum(r["success"] for r in all_results)
        total_skipped = sum(r["skipped"] for r in all_results)
        total_failed = sum(r["failed"] for r in all_results)
        print(f"\nMerge complete: success={total_success} skipped={total_skipped} failed={total_failed}")
        return {
            "added": total_success, "skipped": total_skipped, "failed": total_failed,
            "groups": all_results,
        }

    # ── rebuild (replaces re_eval_all.py) ────────────────────────────
    def rebuild(
        self,
        target_db: str | None = None,
        snapshot: bool = True,
        force: bool = True,
        historical_dbs: list[str] | None = None,
    ) -> dict:
        """Bulk re-evaluation of historical factors. Re-evaluates and re-inserts
        any factor in HISTORICAL_DBS not already in target_db.

        Body lifted from scripts/re_eval_all.py (which is structurally
        similar to merge() but the input set is the canonical historical list).
        """
        from qsearch.data.provider import DataProvider
        from qsearch.engine.evaluator import Evaluator
        from qsearch.engine.llm.client import MockLLM
        from qsearch.engine.zoo import AlphaZoo

        from ._db import backup_db, open_db

        target = str(target_db or self.db_path)
        # Default historical DB list (from scripts/re_eval_all.py:52-70)
        historical = historical_dbs or [
            "exp1.db", "exp2.db", "exp3.db", "exp3_v2.db", "exp4.db",
            "exp4446.db", "expnet.db", "minimal_rank.db", "minimal_run.db",
            "minimal_v2.db", "minimal_v3.db", "minimal_v4.db",
            "minimal_v5_mcts_only.db", "minimal_v6_full.db", "minimal_v8.db",
            "minimal_v9_mcts_only.db",
            "test_fix.db", "test_minimal.db", "test_minimal2.db", "test_minimal3.db",
            "alpha_zoo_10jqka_ingest.db", "alpha_zoo_hs300.db",
            "alpha_zoo_minimal_refined.db", "alpha_zoo_minimal_v2.db",
            "alpha_zoo_minimal_v4.db",
            "minimal_v10_full.db", "minimal_v11_mcts_boost.db",
            "test_variant.db", "minimal_v12_balanced.db",
            "minimal_v13_ga_max.db", "minimal_v14_no_gate.db",
        ]
        os.environ["QUANTGPT_EVAL_CACHE"] = "1"

        if snapshot:
            backup_db(target, prefix="alpha_zoo_pre_rebuild")

        known_expr: set[str] = set()
        known_norm: set[str] = set()
        with open_db(target, mode="ro") as conn:
            for expr, norm in conn.execute("SELECT expression, normalized_expr FROM alpha_zoo").fetchall():
                if expr:
                    known_expr.add(expr.strip())
                if norm:
                    known_norm.add(norm.strip())
        print(f"alpha_zoo.db has {len(known_expr)} factors")

        new_exprs: list[dict] = []
        seen: set = set()
        for dbname in historical:
            if not os.path.exists(dbname):
                continue
            try:
                with open_db(dbname, mode="ro") as conn:
                    cur = conn.execute(
                        "SELECT expression, normalized_expr, stock_pool, horizon, source "
                        "FROM alpha_zoo"
                    )
                    for row in cur.fetchall():
                        expr, norm, pool, horizon, source = (str(c) if c else "" for c in row)
                        if not expr or not expr.strip():
                            continue
                        key = (norm, pool, horizon)
                        if key in seen:
                            continue
                        if expr in known_expr or (norm and norm in known_norm):
                            continue
                        seen.add(key)
                        new_exprs.append({
                            "db": dbname, "expression": expr.strip(),
                            "normalized_expr": norm.strip(),
                            "stock_pool": pool or "small_scale",
                            "horizon": int(horizon) if str(horizon).isdigit() else 5,
                            "source": source or "MCTS_FORMULA",
                        })
            except Exception as e:
                print(f"  {dbname} read failed: {e}")
        print(f"New factors discovered: {len(new_exprs)}")
        if not new_exprs:
            return {"added": 0, "skipped": 0, "failed": 0}

        groups: dict = defaultdict(list)
        for item in new_exprs:
            groups[(item["stock_pool"], item["horizon"])].append(item)

        provider = DataProvider()
        llm = MockLLM()
        all_results: list[dict] = []
        for (pool, horizon), items in sorted(groups.items()):
            print(f"\n{'='*60}\nGroup: pool={pool}, horizon={horizon}, n={len(items)}\n{'='*60}")
            zoo = AlphaZoo(target)
            evaluator = Evaluator(
                data_provider=provider, universe=pool, horizon=horizon,
                start_date="", end_date="", use_mock_fallback=True,
            )
            grp = {"pool": pool, "horizon": horizon, "total": len(items),
                   "success": 0, "skipped": 0, "failed": 0, "errors": []}
            for i, item in enumerate(items, 1):
                try:
                    entry = evaluator.evaluate(
                        formula=item["expression"], zoo=zoo, llm_client=llm,
                        stock_pool=pool, horizon=horizon, fast_mode=False,
                    )
                    added = zoo.add(entry, force=force, bypass_dedup=True)
                    if added:
                        grp["success"] += 1
                    else:
                        grp["skipped"] += 1
                except Exception as e:
                    grp["failed"] += 1
                    grp["errors"].append(f"{item['expression'][:50]}: {e}")
            all_results.append(grp)
            try:
                zoo._release_lock()
                zoo._conn.close()
            except Exception:  # noqa: BLE001
                pass

        total_success = sum(r["success"] for r in all_results)
        total_skipped = sum(r["skipped"] for r in all_results)
        total_failed = sum(r["failed"] for r in all_results)
        print(f"\nRebuild complete: success={total_success} skipped={total_skipped} failed={total_failed}")
        return {
            "added": total_success, "skipped": total_skipped, "failed": total_failed,
            "groups": all_results,
        }

    # ── backfill_10jqka (replaces backfill_10jqka_to_zoo.py) ─────────
    def backfill_10jqka(
        self,
        db_path: str | Path | None = None,
        dry_run: bool = False,
        target_pools: tuple[str, ...] = ("csi500", "hs300", "csi1000"),
        min_rank_ic: float = 0.02,
    ) -> dict:
        """Backfill 10jqka mining candidates with |IC|>=min_rank_ic as l0_only
        entries via direct SQLite insert (bypasses AlphaZoo quality gates).

        Body lifted from scripts/backfill_10jqka_to_zoo.py.
        """
        target = str(db_path or self.db_path)
        if not os.path.exists(target):
            return {"added": 0, "skipped": 0, "error": f"DB not found: {target}"}

        # 1) Read latest results JSON
        mining_dir = Path("docs/knowledge/10jqka_mining")
        results_files = sorted(glob.glob(str(mining_dir / "results-*-full.json")))
        if not results_files:
            results_files = sorted(glob.glob(str(mining_dir / "results-*.json")))
        if not results_files:
            return {"added": 0, "skipped": 0, "error": "no 10jqka results JSON found"}
        results = json.loads(Path(results_files[-1]).read_text(encoding="utf-8"))
        print(f"Loaded {len(results)} results from {results_files[-1]}")

        # 2) Extract candidates
        seen_expr: set = set()
        candidates: list[dict] = []
        for r in results:
            if r.get("tier") in ("Skip",):
                continue
            expr = (r.get("expression") or "").strip()
            if not expr or expr in seen_expr:
                continue
            seen_expr.add(expr)
            pools = r.get("pools", {}) or {}
            for pool_name in target_pools:
                pd = pools.get(pool_name, {})
                if pd.get("status", "ok") != "ok":
                    continue
                raw_ic = pd.get("rank_ic_mean") or pd.get("ic_mean") or 0
                if raw_ic is None or abs(raw_ic) < min_rank_ic:
                    continue
                candidates.append({
                    "expression": expr, "pool": pool_name,
                    "rank_ic": round(float(raw_ic), 6),
                    "ic_ir": round(float(pd.get("ic_ir") or 0), 4),
                    "sharpe": round(float(pd.get("long_short_sharpe") or 0), 4),
                    "horizon": int(r.get("horizon", 5)),
                    "tier": r.get("tier", "C"),
                    "flip_needed": float(raw_ic) < 0,
                })

        by_pool: dict = defaultdict(list)
        for c in candidates:
            by_pool[c["pool"]].append(c)
        for pool in sorted(by_pool):
            print(f"\n  {pool} ({len(by_pool[pool])} candidates):")
            for c in by_pool[pool][:5]:
                flip_tag = " [FLIP]" if c["flip_needed"] else ""
                print(f"    {c['tier']:4s} | ic={c['rank_ic']:+7.4f} | ir={c['ic_ir']:+5.3f} | "
                      f"{c['expression'][:65]}{flip_tag}")
            if len(by_pool[pool]) > 5:
                print(f"    ... and {len(by_pool[pool]) - 5} more")

        if dry_run:
            return {"added": 0, "skipped": 0, "candidates": len(candidates), "dry_run": True}

        # 3) Direct SQLite insert (l0_only entries, no quality gate)
        conn = sqlite3.connect(target)
        conn.row_factory = sqlite3.Row
        existing: set = set()
        try:
            for r in conn.execute("SELECT expression, normalized_expr FROM alpha_zoo").fetchall():
                existing.add(r["expression"])
                existing.add(r["normalized_expr"])
        except Exception:  # noqa: BLE001
            pass

        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        n_new = 0
        n_skipped = 0
        for c in candidates:
            if c["flip_needed"]:
                entry_expr = f"-1 * ({c['expression']})"
                entry_ic = -c["rank_ic"]
            else:
                entry_expr = c["expression"]
                entry_ic = c["rank_ic"]
            if entry_expr in existing or _normalize(entry_expr) in existing:
                n_skipped += 1
                continue
            try:
                conn.execute("""
                    INSERT OR IGNORE INTO alpha_zoo (
                        id, expression, normalized_expr, operators, fields,
                        operator_family, subtree_hashes, nesting_depth,
                        ic_mean, rank_ic, ic_ir, rank_ir, sharpe, turnover,
                        max_drawdown, annual_return,
                        ic_win_rate, metric_path, n_stocks_evaluated, n_dates_evaluated,
                        ic_half_life, max_industry_weight, oos_rank_ic, oos_ic_ir, ic_stability,
                        percentile_effectiveness, percentile_stability,
                        percentile_turnover, percentile_diversity,
                        llm_overfitting_score, llm_interpretability_score,
                        source, stock_pool, horizon, created_at,
                        search_depth, parent_id, wq_status, wq_sharpe,
                        wq_submittable, hypothesis_id, calibrated_ic, calibrated_ir
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                              ?, ?, ?, ?, ?, ?, ?, ?, ?,
                              ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                              0, ?, 0, 0)
                """, (
                    _id_for_expression(entry_expr), entry_expr,
                    _normalize(entry_expr), json.dumps([]), json.dumps([]),
                    "", json.dumps([]), 0,
                    entry_ic, entry_ic, c["ic_ir"], c["ic_ir"],
                    abs(c["sharpe"]) if c["sharpe"] else 0, 0,
                    0, 0,
                    0.5, "l0_only", 300, 250,
                    0, 0, 0, 0, 0,
                    0.5, 0.5, 0.5, 0.5,
                    None, None,
                    "10jqka_mining", c["pool"], c["horizon"], now,
                    0, "", "", 0,
                    "", 0, 0,
                ))
                if conn.total_changes > 0:
                    n_new += 1
                    existing.add(entry_expr)
                    existing.add(_normalize(entry_expr))
                else:
                    n_skipped += 1
            except Exception as e:
                n_skipped += 1
                print(f"  Failed: {entry_expr[:50]}: {e}")
        conn.commit()
        conn.close()
        print(f"\nSummary: {n_new} added, {n_skipped} skipped")
        return {"added": n_new, "skipped": n_skipped, "candidates": len(candidates)}

    # ── batch (replaces batch_to_zoo.py) ─────────────────────────────
    def batch(
        self,
        expressions: list[tuple[str, str, str]] | None = None,
        pool: str = "hs300",
        horizons: tuple[int, ...] = (10,),
        start: str = "2024-01-01",
        end: str = "2026-05-29",
        dry_run: bool = False,
        output: str | None = None,
        db_path: str | Path | None = None,
    ) -> dict:
        """Batch insert hardcoded H1-H10 expressions. Lighter than from_hypothesis
        (no regime split, no LLM client, force_oos=False for speed).

        Body lifted from scripts/batch_to_zoo.py.
        """
        from qsearch.data.provider import DataProvider
        from qsearch.engine.evaluator import Evaluator
        from qsearch.engine.zoo import AlphaZoo

        # Default: 8 corrected H1-H9 expressions from batch_to_zoo.py
        expressions = expressions or [
            ("H1_fix", "indneutralize(rank(pe) - rank(roe), 0)", "PE-ROE行业中性"),
            ("H2_proxy", "rank(ts_mean(volume / adv20, 10))", "量比异常"),
            ("H3", "rank(indneutralize(close / ts_mean(close, 60) - 1, 0))", "行业相对强弱"),
            ("H4", "indneutralize(rank(ts_delta(close, 5)) * rank(ts_mean(returns, 5)), 0)", "板块动量"),
            ("H6_fix", "rank(ts_delta(close, 20) / ts_std(close, 20))", "20日动量"),
            ("H7", "rank(ema(returns, 10) - ema(returns, 30))", "EMA交叉"),
            ("H9_fix", "rank(ts_std(returns, 60))", "波动率动量"),
            ("H8", "where(rank(roe) - 0.5, rank(ts_delta(close, 20)), -1)", "ROE两阶段动量"),
        ]
        specs = [{"id": eid, "name": name, "expression": expr} for eid, expr, name in expressions]
        return self.from_hypothesis(
            expressions=specs, pool=pool, horizons=horizons,
            start=start, end=end, dry_run=dry_run, force=True,
            bypass_dedup=False, force_oos=False, regime_split=False,
            output=output, db_path=db_path,
        )

    # ── subtree_index helper (shared by merge / rebuild) ─────────────
    @staticmethod
    def _copy_subtree(target_db: str, source_dbs: list[str]) -> int:
        """Copy subtree_index rows from source_dbs to target_db. Returns count."""
        n = 0
        for db_path in source_dbs:
            if not os.path.exists(db_path):
                continue
            try:
                conn_src = sqlite3.connect(db_path)
                rows = conn_src.execute("SELECT hash, entry_id FROM subtree_index").fetchall()
                conn_src.close()
                if not rows:
                    continue
                conn_dst = sqlite3.connect(target_db)
                for h, eid in rows:
                    try:
                        conn_dst.execute(
                            "INSERT OR IGNORE INTO subtree_index (hash, entry_id) VALUES (?, ?)",
                            (h, eid),
                        )
                        n += 1
                    except Exception:  # noqa: BLE001
                        pass
                conn_dst.commit()
                conn_dst.close()
            except Exception as e:  # noqa: BLE001
                logger.debug("subtree copy from %s: %r", db_path, e)
        print(f"  subtree_index: copied {n} rows")
        return n


# ═══════════════════════════════════════════════════════════════════════
# CLI entry points (called by old scripts/ thin wrappers)
# ═══════════════════════════════════════════════════════════════════════


def cli_main_from_10jqka(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="DEPRECATED wrapper for scripts/ingest_10jqka_to_zoo.py. "
                    "Use: python -m qsearch.zoo_admin ingest 10jqka",
    )
    ap.add_argument("--results", default="docs/knowledge/10jqka_mining/results-2026-06-03-p0-full.json")
    ap.add_argument("--db", default="alpha_zoo.db")
    ap.add_argument("--tiers", nargs="+", default=["A+", "A", "B"])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-force", dest="force", action="store_false")
    ap.add_argument("--no-bypass-dedup", dest="bypass_dedup", action="store_false")
    args = ap.parse_args(argv)
    IngestService(args.db).from_10jqka(
        json_path=args.results, tiers=tuple(args.tiers), dry_run=args.dry_run,
        force=args.force, bypass_dedup=args.bypass_dedup,
    )
    return 0


def cli_main_from_v2(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="DEPRECATED wrapper for scripts/ingest_v2_to_zoo.py. "
                    "Use: python -m qsearch.zoo_admin ingest v2",
    )
    ap.add_argument("--oos", default="v2-oos-validation-2026-06-03.json")
    ap.add_argument("--db", default="alpha_zoo_10jqka_ingest.db")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    IngestService(args.db).from_v2(oos_json=args.args.oos if hasattr(args, 'args') else args.oos,
                                    dry_run=args.dry_run)
    return 0


def cli_main_hypothesis(argv: list[str] | None = None) -> int:
    """Unified CLI for hypothesis_test, write_h_to_zoo, ht_eval, batch_to_zoo.

    Each of the four original scripts had a slightly different default
    expression list. We default to the most general (DEFAULT_SPECS from
    hypothesis_test.py). Pass --batch to use the 8-expression batch list.
    """
    ap = argparse.ArgumentParser(
        description="DEPRECATED wrapper. Use: python -m qsearch.zoo_admin ingest hypothesis",
    )
    ap.add_argument("--spec", default="", help="JSON file with hypothesis specs (uses DEFAULT_SPECS if empty)")
    ap.add_argument("--pools", default="hs300")
    ap.add_argument("--horizons", default="10")
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--end", default="2026-05-29")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-zoo", dest="no_zoo", action="store_true", help="Skip zoo insertion (dry-run)")
    ap.add_argument("--regime-split", dest="regime_split", action="store_true")
    ap.add_argument("--batch", action="store_true", help="Use the 8-expression batch list (batch_to_zoo)")
    ap.add_argument("--bypass-dedup", dest="bypass_dedup", action="store_true")
    ap.add_argument("--no-oos", dest="force_oos", action="store_false")
    ap.add_argument("--output", default="")
    ap.add_argument("--db", default="alpha_zoo.db")
    args = ap.parse_args(argv)

    if args.batch:
        IngestService(args.db).batch(
            pool=args.pools.split(",")[0],
            horizons=tuple(int(h) for h in args.horizons.split(",")),
            start=args.start, end=args.end, dry_run=args.no_zoo,
            output=args.output or None,
        )
        return 0

    if args.spec:
        specs = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    else:
        # Inline the DEFAULT_SPECS from hypothesis_test.py (10 corrected H1-H10)
        specs = [
            {"id": "H1_corrected", "name": "Quality-Value (方向修正: PE-ROE)",
             "expression": "indneutralize(rank(pe) - rank(roe), 0)",
             "hypothesis_type": "factor"},
            {"id": "H2_proxy", "name": "量比异常 (北向资金替代)",
             "expression": "rank(ts_mean(volume / adv20, 10))",
             "hypothesis_type": "factor"},
            {"id": "H3", "name": "行业内部相对强弱",
             "expression": "rank(indneutralize(close / ts_mean(close, 60) - 1, 0))",
             "hypothesis_type": "factor"},
            {"id": "H4", "name": "行业内主题动量",
             "expression": "indneutralize(rank(ts_delta(close, 5)) * rank(ts_mean(returns, 5)), 0)",
             "hypothesis_type": "factor"},
            {"id": "H5_proxy", "name": "金额反转 (融资余额替代)",
             "expression": "-rank(ts_delta(amount, 5)) * rank(ts_mean(returns, 5))",
             "hypothesis_type": "factor"},
            {"id": "H6_corrected", "name": "20日动量 (方向修正: 非反转)",
             "expression": "rank(ts_delta(close, 20) / ts_std(close, 20))",
             "hypothesis_type": "factor"},
            {"id": "H7", "name": "EMA 交叉动量",
             "expression": "rank(ema(returns, 10) - ema(returns, 30))",
             "hypothesis_type": "factor"},
            {"id": "H8", "name": "ROE 两阶段动量",
             "expression": "where(rank(roe) - 0.5, rank(ts_delta(close, 20)), -1)",
             "hypothesis_type": "selection_rule"},
            {"id": "H9_corrected", "name": "波动率动量 (方向修正)",
             "expression": "rank(ts_std(returns, 60))",
             "hypothesis_type": "factor"},
            {"id": "H10", "name": "均值回归 (全样本基线)",
             "expression": "rank(ts_mean(returns, 5))",
             "hypothesis_type": "meta_rule"},
        ]

    IngestService(args.db).from_hypothesis(
        expressions=specs,
        pool=args.pools.split(",")[0],
        horizons=tuple(int(h) for h in args.horizons.split(",")),
        start=args.start, end=args.end,
        dry_run=args.no_zoo, force=args.force, bypass_dedup=args.bypass_dedup,
        force_oos=args.force_oos, regime_split=args.regime_split,
        output=args.output or None,
    )
    return 0


def cli_main_from_ga(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="DEPRECATED wrapper. Use: python -m qsearch.zoo_admin ingest ga",
    )
    ap.add_argument("--pool", default="csi500", choices=["csi500", "hs300", "csi1000"])
    ap.add_argument("--population", type=int, default=200)
    ap.add_argument("--generations", type=int, default=30)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--ic-threshold", type=float, default=0.006)
    ap.add_argument("--ic-ir-threshold", type=float, default=0.35)
    ap.add_argument("--start-date", default="")
    ap.add_argument("--end-date", default="")
    ap.add_argument("--db", default="alpha_zoo.db")
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--cross-pool-seeds", type=int, default=10)
    args = ap.parse_args(argv)
    IngestService(args.db).from_ga(
        pool=args.pool, population=args.population, generations=args.generations,
        seeds=args.seeds, cross_pool_seeds=args.cross_pool_seeds,
        ic_threshold=args.ic_threshold, ic_ir_threshold=args.ic_ir_threshold,
        start_date=args.start_date, end_date=args.end_date,
        no_write=args.no_write,
    )
    return 0


def cli_main_merge(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="DEPRECATED wrapper. Use: python -m qsearch.zoo_admin ingest merge",
    )
    ap.add_argument("dbs", nargs="*")
    ap.add_argument("--zoo", default="alpha_zoo.db")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--no-snapshot", action="store_true")
    ap.add_argument("--no-subtree", action="store_true")
    args = ap.parse_args(argv)
    sources = args.dbs
    if args.all:
        sources = sorted(glob.glob("*.db"))
        exclude = set(args.exclude) | {args.zoo}
        sources = [s for s in sources if os.path.basename(s) not in exclude]
    IngestService(args.zoo).merge(
        source_dbs=sources, target_db=args.zoo,
        snapshot=not args.no_snapshot, no_subtree=args.no_subtree,
    )
    return 0


def cli_main_rebuild(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="DEPRECATED wrapper. Use: python -m qsearch.zoo_admin ingest rebuild",
    )
    ap.add_argument("--db", default="alpha_zoo.db")
    ap.add_argument("--no-snapshot", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)
    IngestService(args.db).rebuild(
        target_db=args.db, snapshot=not args.no_snapshot,
    )
    return 0


def cli_main_backfill_10jqka(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="DEPRECATED wrapper. Use: python -m qsearch.zoo_admin backfill 10jqka",
    )
    ap.add_argument("--db", default="alpha_zoo.db")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    IngestService(args.db).backfill_10jqka(db_path=args.db, dry_run=args.dry_run)
    return 0


def cli_main_batch(argv: list[str] | None = None) -> int:
    """CLI for batch ingest: read expressions from --expressions JSON file.

    Format: [{"id": "H1", "expr": "rank(close)", "name": "..."}, ...]
    """
    import json
    ap = argparse.ArgumentParser(
        description="Batch ingest: read expressions from JSON file and add to alpha_zoo.db.",
    )
    ap.add_argument("--expressions", required=True,
                    help="JSON file with [{id, expr, name?}, ...] entries")
    ap.add_argument("--pool", default="hs300", help="stock_pool (default hs300)")
    ap.add_argument("--horizon", type=int, default=10, help="horizon days (default 10)")
    ap.add_argument("--db", default="alpha_zoo.db")
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--end", default="2026-05-29")
    ap.add_argument("--no-write", action="store_true",
                    help="Run evaluation but do not write to DB")
    args = ap.parse_args(argv)

    with open(args.expressions) as f:
        expressions = json.load(f)
    if not isinstance(expressions, list):
        raise ValueError("expressions JSON must be a list")

    from qsearch.data.provider import DataProvider
    from qsearch.engine.evaluator import Evaluator
    from qsearch.engine.zoo import AlphaZoo
    from qsearch.engine._expression_tools import ExpressionTools

    provider = DataProvider()
    zoo = AlphaZoo(args.db)
    zoo_before = len(zoo)
    evaluator = Evaluator(
        provider, universe=args.pool, start_date=args.start,
        end_date=args.end, horizon=args.horizon,
    )
    results = []
    n_added = 0
    for eid_obj in expressions:
        eid = eid_obj.get("id", "?")
        expr = eid_obj.get("expr", "")
        try:
            entry = evaluator.evaluate(
                formula=expr, zoo=zoo, llm_client=None,
                stock_pool=args.pool, horizon=args.horizon, force_oos=False,
            )
            m = entry.metrics
            added = False
            if not args.no_write:
                added = zoo.add(entry, force=True)
                if added:
                    n_added += 1
            print(f"  [{eid}] rank_ic={m.get('rank_ic', 0):+.4f} "
                  f"path={m.get('metric_path', '?')} added={added}")
            results.append({"id": eid, "pool": args.pool, "horizon": args.horizon,
                            "rank_ic": m.get("rank_ic", 0), "added": added})
        except Exception as e:
            print(f"  [{eid}] ERROR: {e}")
            results.append({"id": eid, "error": str(e)[:200], "added": False})
    zoo_after = len(zoo)
    print(f"\nZOO: {zoo_before} → {zoo_after} (+{n_added})")
    return 0
