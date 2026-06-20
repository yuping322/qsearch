#!/usr/bin/env python3
"""
v12 Theme Factor Mining — Direct Seed Evaluation
Evaluates all seed_hints from themes_v12.json against real market data.
Runs across csi500 (best mid-cap pool for most themes) and outputs structured results.

Usage:
    python scripts/eval_v12_themes.py                    # default: csi500, h=5
    python scripts/eval_v12_themes.py --pool csi1000
    python scripts/eval_v12_themes.py --pool hs300 --horizon 10
    python scripts/eval_v12_themes.py --all-pools        # run all 3 pools
"""

import argparse
import gc
import json
import logging
import os
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# Ensure project root is in path
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger("eval_v12")

# Import project modules
from qsearch.engine._batch_run import create_evaluator
from qsearch.lib.expression import parse_expression
from qsearch.engine.evaluator import Evaluator
from qsearch.engine.zoo import AlphaEntry


# ── Load themes_v12.json ────────────────────────────────────────

THEMES_PATH = REPO_ROOT / "themes_v12.json"


def load_themes(path: str = None) -> list[dict]:
    path = path or THEMES_PATH
    with open(path) as f:
        themes = json.load(f)
    logger.info(f"Loaded {len(themes)} themes from {path}")
    # Map theme fields for display
    for t in themes:
        t["n_seeds"] = len(t.get("seed_hints", []))
    return themes


# ── Evaluation worker ───────────────────────────────────────────

def evaluate_expression(evaluator: Evaluator, expression: str) -> dict:
    """Evaluate a single factor expression. Returns metrics dict (or error)."""
    t0 = time.time()
    try:
        entry = evaluator.evaluate(expression)
        elapsed = time.time() - t0
        metrics = getattr(entry, "metrics", {}) or {}

        # Detect mock/error metrics — evaluator catches KeyError internally
        # and returns mock metrics with rank_ic in [0.012, 0.050]. We must
        # treat these as failures, not valid factors.
        metric_path = metrics.get("metric_path", "")
        error_category = metrics.get("error_category", "")
        is_mock = (
            metrics.get("mock_indicator", False)
            or metric_path == "mock"
            or bool(error_category)
        )
        if is_mock:
            return {
                "expression": expression,
                "error": f"Mock/error metric (path={metric_path}, err={error_category})",
                "elapsed_s": round(elapsed, 2),
            }


        return {
            "expression": expression,
            "rank_ic": metrics.get("rank_ic", 0) or 0,
            "ic_mean": metrics.get("ic_mean", 0) or 0,
            "ic_ir": metrics.get("ic_ir", 0) or 0,
            "sharpe": metrics.get("sharpe", 0) or 0,
            "turnover": metrics.get("turnover", 1.0) or 1.0,
            "n_dates": metrics.get("n_dates", 0) or 0,
            "n_stocks": metrics.get("n_stocks_evaluated", 0) or 0,
            "metric_path": metrics.get("metric_path", ""),
            "elapsed_s": round(elapsed, 2),
        }
    except Exception as e:
        elapsed = time.time() - t0
        logger.warning(f"  ✗ Failed [{expression[:60]}]: {type(e).__name__}: {e}")
        return {
            "expression": expression,
            "error": f"{type(e).__name__}: {str(e)[:120]}",
            "elapsed_s": round(elapsed, 2),
        }


def evaluate_theme_seeds(
    evaluator: Evaluator,
    theme: dict,
    pool: str,
    horizon: int,
) -> list[dict]:
    """Evaluate all seed_hints for a given theme."""
    theme_name = theme["name"]
    seeds = theme.get("seed_hints", [])
    logger.info(f"  Theme: {theme_name} ({len(seeds)} seeds)")

    results = []
    for i, seed in enumerate(seeds):
        result = evaluate_expression(evaluator, seed)
        result["theme"] = theme_name
        result["theme_idx"] = i + 1
        result["pool"] = pool
        result["horizon"] = horizon
        results.append(result)
        # Log progress
        if not result.get("error"):
            logger.info(
                f"    [{i+1}/{len(seeds)}] IC={result['rank_ic']:+.4f} "
                f"IR={result['ic_ir']:+.2f} Sh={result['sharpe']:+.2f} "
                f"To={result['turnover']:.1%} | {seed[:50]}"
            )
        else:
            logger.info(f"    [{i+1}/{len(seeds)}] ✗ {result['error'][:50]} | {seed[:50]}")

    return results


# ── Pool evaluation ─────────────────────────────────────────────

def evaluate_pool(
    themes: list[dict],
    pool: str,
    horizon: int = 5,
    start_date: str = "2024-01-01",
    end_date: str = None,
) -> dict:
    """Evaluate all theme seed_hints for a single pool."""
    if end_date is None:
        end_date = datetime.now().strftime("%Y-%m-%d")

    logger.info(f"\n{'='*70}")
    logger.info(f"  Pool: {pool} | Horizon: {horizon}d | {start_date} → {end_date}")
    logger.info(f"{'='*70}")

    # Create evaluator
    t0 = time.time()
    evaluator, data_label = create_evaluator(
        universe=pool,
        start_date=start_date,
        end_date=end_date,
        holding_period=horizon,
        use_mock=False,
    )
    logger.info(f"  Data: {data_label} ({time.time()-t0:.0f}s to load)")

    # Evaluate each theme
    all_results = []
    for theme in themes:
        t_theme = time.time()
        results = evaluate_theme_seeds(evaluator, theme, pool, horizon)
        all_results.extend(results)
        logger.info(f"    → {time.time()-t_theme:.0f}s")

    # Collect summary stats
    n_total = len(all_results)
    n_success = sum(1 for r in all_results if not r.get("error"))
    n_fail = n_total - n_success

    # Top factors by |IC|
    valid = [r for r in all_results if not r.get("error") and abs(r.get("rank_ic", 0)) > 0.001]
    valid.sort(key=lambda r: -abs(r["rank_ic"]))

    pool_result = {
        "pool": pool,
        "horizon": horizon,
        "start_date": start_date,
        "end_date": end_date,
        "data_label": data_label,
        "n_total": n_total,
        "n_success": n_success,
        "n_fail": n_fail,
        "results": all_results,
        "top_factors": valid[:20] if valid else [],
        "generated_at": datetime.now().isoformat(),
    }

    return pool_result


# ── Report generation ──────────────────────────────────────────

def generate_report(all_pool_results: list[dict]) -> str:
    """Generate a comprehensive human-readable report."""
    lines = []
    lines.append("=" * 110)
    lines.append("  V12 THEME FACTOR MINING REPORT")
    lines.append(f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append("=" * 110)

    # ── Section 1: Per-pool summary ──
    for pr in all_pool_results:
        pool = pr["pool"]
        horizon = pr["horizon"]
        n_success = pr["n_success"]
        n_total = pr["n_total"]
        valid = pr["top_factors"]

        lines.append(f"\n{'─'*110}")
        lines.append(f"  1. {pool.upper()} h={horizon} — {n_success}/{n_total} evaluated")
        lines.append(f"  Data: {pr.get('data_label', '?')}")
        lines.append(f"{'─'*110}")

        if valid:
            lines.append(
                f"  {'#':>3} {'Theme':<32s} {'IC':>9s} {'IR':>9s} "
                f"{'Sharpe':>8s} {'Turnover':>9s} {'Expression':<45s}"
            )
            lines.append(f"  {'─'*110}")
            for i, f in enumerate(valid[:15]):
                theme_short = f.get("theme", "")[:30]
                ic = f.get("rank_ic", 0)
                ir = f.get("ic_ir", 0)
                sh = f.get("sharpe", 0)
                to = f.get("turnover", 0)
                expr = f.get("expression", "")[:43]
                lines.append(
                    f"  {i+1:>3d} {theme_short:<32s} {ic:>+9.4f} {ir:>+9.2f} "
                    f"{sh:>+8.2f} {to:>8.1%}  {expr:<45s}"
                )
        else:
            lines.append("  No significant factors found.")

        # Per-theme breakdown
        lines.append(f"\n  Per-theme breakdown:")
        themes_in_pool = defaultdict(list)
        for r in pr["results"]:
            if not r.get("error"):
                themes_in_pool[r.get("theme", "?")].append(r)

        for theme_name, tresults in sorted(themes_in_pool.items()):
            ics = [r["rank_ic"] for r in tresults]
            abs_ics = [abs(r["rank_ic"]) for r in tresults]
            n_sig = sum(1 for ic in abs_ics if ic > 0.05)
            n_good = sum(1 for ic in abs_ics if ic > 0.03)
            best_idx = max(range(len(tresults)), key=lambda i: abs_ics[i])
            best = tresults[best_idx]
            lines.append(
                f"    {theme_name[:40]:<42s} | {len(tresults):>2d} seeds | "
                f"|IC|>0.05={n_sig} >0.03={n_good} | "
                f"Best: IC={best.get('rank_ic',0):+.4f} IR={best.get('ic_ir',0):+.2f} "
                f"| {best.get('expression','')[:35]}"
            )

    # ── Section 2: Cross-pool robust factors ──
    if len(all_pool_results) > 1:
        lines.append(f"\n{'─'*110}")
        lines.append("  2. CROSS-POOL ROBUST FACTORS")
        lines.append(f"{'─'*110}")

        # Build cross-pool lookup
        expr_map = defaultdict(dict)
        for pr in all_pool_results:
            for r in pr["results"]:
                if not r.get("error"):
                    expr_map[r["expression"]][pr["pool"]] = r

        cross_factors = []
        for expr, pools in expr_map.items():
            ics = [(p, pools[p]["rank_ic"]) for p in sorted(pools.keys()) if abs(pools[p]["rank_ic"]) > 0.01]
            if len(ics) >= len(all_pool_results):
                ic_vals = [v for _, v in ics]
                avg_ic = sum(ic_vals) / len(ic_vals)
                avg_abs = sum(abs(v) for v in ic_vals) / len(ic_vals)
                sign_consistent = all(v * ic_vals[0] > 0 for v in ic_vals[1:])
                cross_factors.append({
                    "expression": expr,
                    "pools": dict(pools),
                    "avg_ic": avg_ic,
                    "avg_abs_ic": avg_abs,
                    "sign_consistent": sign_consistent,
                })

        cross_factors.sort(key=lambda x: -x["avg_abs_ic"])

        if cross_factors:
            lines.append(
                f"  {'#':>3} {'Expression':<50s} {'Avg|IC|':>9s} "
                + " ".join(f"{p.upper():>9s}" for p in sorted(set(pr["pool"] for pr in all_pool_results)))
                + "  Sign"
            )
            lines.append(f"  {'─'*110}")
            for i, cf in enumerate(cross_factors[:15]):
                ic_strs = " ".join(f"{cf['pools'].get(p, {}).get('rank_ic', 0):+>+9.4f}" for p in sorted(set(pr["pool"] for pr in all_pool_results)))
                sign = "✓" if cf["sign_consistent"] else "✗"
                lines.append(
                    f"  {i+1:>3d} {cf['expression'][:48]:<50s} {cf['avg_abs_ic']:>+9.4f} {ic_strs}  {sign}"
                )
        else:
            lines.append("  No cross-pool factors (need multiple pools to compare).")

    # ── Section 3: Best factor per theme (across all pools) ──
    lines.append(f"\n{'─'*110}")
    lines.append("  3. BEST FACTOR PER THEME (ALL POOLS COMBINED)")
    lines.append(f"{'─'*110}")

    # Group by theme
    theme_all = defaultdict(list)
    for pr in all_pool_results:
        for r in pr["results"]:
            if not r.get("error") and abs(r.get("rank_ic", 0)) > 0.001:
                theme_all[r.get("theme", "?")].append(r)

    for theme_name, tresults in sorted(theme_all.items()):
        tresults.sort(key=lambda r: -abs(r["rank_ic"]))
        best = tresults[0]
        pool_info = f"({best['pool']} h={best['horizon']})"
        lines.append(
            f"    [{theme_name[:45]:<47s}] {pool_info:<15s} IC={best['rank_ic']:+.4f} "
            f"IR={best['ic_ir']:+.2f} Sh={best['sharpe']:+.2f} To={best['turnover']:.1%}"
        )
        lines.append(f"      → {best['expression']}")
        if len(tresults) > 1:
            second = tresults[1]
            lines.append(f"      → 2nd: IC={second['rank_ic']:+.4f} IR={second['ic_ir']:+.2f} | {second['expression'][:60]}")

    return "\n".join(lines)


# ── Main ────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="v12 Theme Factor Mining")
    parser.add_argument("--pool", default="csi500", help="Stock pool (csi500, csi1000, hs300)")
    parser.add_argument("--horizon", type=int, default=5, help="Forward return horizon")
    parser.add_argument("--start", default="2024-01-01", help="Start date")
    parser.add_argument("--end", default=None, help="End date (default: today)")
    parser.add_argument("--all-pools", action="store_true", help="Run all 3 pools sequentially")
    parser.add_argument("--output", default=None, help="Output JSON path")
    args = parser.parse_args()

    # Determine pools
    pools = [args.pool]
    if args.all_pools:
        pools = ["csi500", "csi1000", "hs300"]

    # Load themes
    themes = load_themes()

    # Evaluate each pool
    all_pool_results = []
    for pool in pools:
        pr = evaluate_pool(themes, pool, args.horizon, args.start, args.end)
        all_pool_results.append(pr)

        # Save per-pool raw results
        out_dir = REPO_ROOT / "output" / "theme_eval"
        out_dir.mkdir(parents=True, exist_ok=True)
        pool_file = out_dir / f"v12_zhihu_{pool}_h{args.horizon}.json"
        with open(pool_file, "w") as f:
            json.dump(pr, f, ensure_ascii=False, indent=2, default=str)
        logger.info(f"Saved per-pool results → {pool_file}")

        gc.collect()

    # Generate report
    report = generate_report(all_pool_results)
    print("\n" + report)

    # Save report
    report_path = REPO_ROOT / "output" / "theme_eval" / f"v12_zhihu_report_h{args.horizon}.txt"
    with open(report_path, "w") as f:
        f.write(report)
    logger.info(f"Report saved → {report_path}")

    # Save consolidated JSON
    output_path = args.output or (REPO_ROOT / "output" / "theme_eval" / f"v12_zhihu_consolidated_h{args.horizon}.json")
    consolidated = {
        "generated_at": datetime.now().isoformat(),
        "config": {"horizon": args.horizon, "start": args.start, "end": args.end},
        "pools": [pr["pool"] for pr in all_pool_results],
        "results": all_pool_results,
    }
    with open(output_path, "w") as f:
        json.dump(consolidated, f, ensure_ascii=False, indent=2, default=str)
    logger.info(f"Consolidated results → {output_path}")


if __name__ == "__main__":
    main()
