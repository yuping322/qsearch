"""
WQ BRAIN 批量验证 — 三种验证模式合并版

用法:
    # 模式 a: 单池单模式验证
    python -m quantgpt.wq.validate --mode a

    # 模式 v2: 多组合扫描 (horizon+monthly_21 × original+flipped) + 并发
    python -m quantgpt.wq.validate --mode v2

    # 模式 v3: 跨池交叉验证 + hidden gem 发现
    python -m quantgpt.wq.validate --mode v3

    # 通用选项
    python -m quantgpt.wq.validate --mode v2 --db alpha_zoo.db --limit 10 --write-db
"""

import argparse
import json
import sqlite3
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from alpha_engine.data.provider import DataProvider
from alpha_engine.services.expression import parse_expression
from alpha_engine.wq.simulate import wq_simulate

_DATA_CACHE: dict = {}
# BUG-AUDIT (2026-06-03): ``load_data`` is invoked from worker threads in
# mode v2/v3 via ``ThreadPoolExecutor`` (see ``_run_mode_v2`` /
# ``_run_mode_v3``). The cache dict is a shared singleton, so concurrent
# insert / read can race; protect with a single lock. ``load_data`` is the
# only mutator, so a plain ``Lock`` (not RLock) is sufficient.
_DATA_CACHE_LOCK = threading.Lock()
WQ_MODE_21 = 21
MAX_WORKERS = 4

WQ_IS_TESTS_LABELS = {
    "sharpe": "Sharpe ≥ 1.25",
    "fitness": "Fitness ≥ 1.0",
    "returns": "Returns ≥ 6.3%",
    "turnover_range": "Turnover 1%-70%",
    "weight": "Max Weight ≤ 10%",
    "sub_universe": "Sub-Univ Sharpe ≥ 1.19",
}

CROSS_POOLS = [
    "hs300", "csi500", "csi1000", "csi2000",
    "concept_军工", "concept_华为概念", "concept_新能源",
    "concept_大数据", "concept_航天军工",
    "行业_电气设备", "行业_半导体", "行业_元器件",
    "行业_软件服务", "行业_医疗保健",
]


def _is_flipped_mode(best_mode: str) -> int:
    """Return 1 iff ``best_mode`` represents a flipped (sign-inverted) variant.

    BUG-AUDIT (2026-06-06, BUG-64): the previous substring check
    ``"flipped" in best_mode`` accepts the current 4 mode keys
    (``horizon_original``, ``horizon_flipped``, ``monthly_21_original``,
    ``monthly_21_flipped``) but would silently mis-classify any future
    mode whose name contains the literal ``"flipped"`` substring
    (e.g. ``auto_flipped``, ``is_flipped``). Pin the check to the
    suffix: split on ``_`` and compare the last segment to
    ``"flipped"`` so the prefix is open to extension without
    breaking the detector.
    """
    if not best_mode:
        return 0
    return 1 if best_mode.rsplit("_", 1)[-1] == "flipped" else 0


def load_data(pool: str, start: str, end: str, with_fundamentals: bool = False) -> pd.DataFrame:
    # BUG-AUDIT (2026-06-03): read/write to the module-level cache under
    # a lock so concurrent calls from v2/v3 worker threads can't race
    # the cache insert with the cache lookup.
    cache_key = f"{pool}_{start}_{end}"
    with _DATA_CACHE_LOCK:
        if cache_key in _DATA_CACHE:
            return _DATA_CACHE[cache_key]
    provider = DataProvider()
    df = provider.load_price_data(universe=pool, start_date=start, end_date=end)
    if with_fundamentals:
        try:
            df = provider.load_fundamental_data(df)
        except Exception:
            pass
    df["daily_ret"] = df["returns"].fillna(0.0)
    with _DATA_CACHE_LOCK:
        # Re-check: another thread may have populated while we were
        # loading the data. Avoid clobbering a freshly-built frame.
        if cache_key not in _DATA_CACHE:
            _DATA_CACHE[cache_key] = df
        return _DATA_CACHE[cache_key]


def get_a_factors(db_path: str, exclude_all_a: bool = True) -> list[dict]:
    conn = sqlite3.connect(db_path)
    if exclude_all_a:
        query = """
            SELECT id, expression, stock_pool, horizon,
                ROUND(rank_ic, 4) as rank_ic,
                ROUND(sharpe, 2) as alpha_sharpe,
                ROUND(turnover, 4) as alpha_turnover,
                ROUND(ic_ir, 4) as ic_ir
            FROM alpha_zoo
            WHERE stock_pool != 'all_a'
              AND (0.35*percentile_effectiveness
                 + 0.25*percentile_stability
                 + 0.20*percentile_turnover
                 + 0.10*percentile_diversity
                 + 0.10*(1.0 - COALESCE(llm_overfitting_score,0)/100.0)) >= 0.80
            ORDER BY stock_pool, id
        """
    else:
        query = """
            SELECT id, expression, stock_pool, horizon,
                ROUND(rank_ic, 4) as rank_ic,
                ROUND(sharpe, 2) as alpha_sharpe,
                ROUND(turnover, 4) as alpha_turnover
            FROM alpha_zoo
            WHERE (0.35*percentile_effectiveness
                 + 0.25*percentile_stability
                 + 0.20*percentile_turnover
                 + 0.10*percentile_diversity
                 + 0.10*(1.0 - CASE WHEN llm_overfitting_score IS NOT NULL
                               THEN llm_overfitting_score/100.0 ELSE 0 END)) >= 0.80
            ORDER BY stock_pool, id
        """
    factors = pd.read_sql(query, conn).to_dict("records")
    conn.close()
    return factors


def build_work_df(df: pd.DataFrame, fv) -> pd.DataFrame:
    base = pd.DataFrame(index=range(len(df)))
    base["trade_date"] = df["trade_date"].values
    base["stock_code"] = df["stock_code"].values
    base["daily_ret"] = df["daily_ret"].values
    if isinstance(fv, pd.Series):
        base["factor_value"] = fv.values
    else:
        base["factor_value"] = np.asarray(fv).ravel()
    base = base.dropna(subset=["daily_ret"])
    base = base.drop_duplicates(subset=["trade_date", "stock_code"], keep="first")
    base = base.reset_index(drop=True)
    return base


def resolve_db_path(db_path: str) -> Path:
    p = Path(db_path)
    if not p.exists():
        p = Path(__file__).resolve().parent.parent.parent / db_path
    if not p.exists():
        print(f"DB not found: {db_path}")
        sys.exit(1)
    return p


# ══════════════════════════════════════════════════════════════════
#  Mode A — 单池单模式验证
# ══════════════════════════════════════════════════════════════════

def _run_wq_for_factor_a(factor_id: str, expr: str, df: pd.DataFrame,
                          rebalance_dates: list) -> dict:
    fn = parse_expression(expr)
    fv = fn(df)
    work_df = build_work_df(df, fv)
    result = wq_simulate(work_df, list(rebalance_dates))
    return result


def _print_report_a(results: list[dict], total_time: float):
    n_total = len(results)
    n_pass = sum(1 for r in results if r.get("submittable"))
    n_fail = n_total - n_pass

    fail_reasons = Counter()
    for r in results:
        if r.get("submittable"):
            continue
        tests = r.get("wq_is_tests", {})
        if isinstance(tests, dict) and tests:
            for name, info in tests.items():
                if isinstance(info, dict) and not info.get("pass"):
                    fail_reasons[name] += 1
        else:
            fail_reasons["error"] += 1

    print()
    print("=" * 72)
    print(f"  WQ VALIDATION REPORT  —  {n_total} A-level factors")
    print("=" * 72)
    print(f"  Pass:  {n_pass:3d} / {n_total}  ({100 * n_pass / max(n_total, 1):.1f}%)")
    print(f"  Fail:  {n_fail:3d} / {n_total}  ({100 * n_fail / max(n_total, 1):.1f}%)")
    print(f"  Time:  {total_time:.0f}s  ({total_time / max(n_total, 1):.1f}s avg)")
    print()

    if fail_reasons:
        print(f"  Failure breakdown (may overlap):")
        total_fails = sum(fail_reasons.values())
        for reason, count in fail_reasons.most_common():
            bar = "█" * max(1, count * 40 // max(total_fails, 1))
            print(f"    {reason:<30s}  {count:3d}  {bar}")

    print()
    print(f"  {'ID':<14s} {'WQ-Sharpe':>10s} {'Fitness':>8s} {'Turnover':>9s} "
          f"{'Returns':>8s} {'MaxWt':>6s} {'Rating':<18s} {'Pass':>5s}")
    print(f"  {'─' * 14} {'─' * 10} {'─' * 8} {'─' * 9} {'─' * 8} "
          f"{'─' * 6} {'─' * 18} {'─' * 5}")

    for r in results:
        rid = r["id"][:12]
        sh = r.get("wq_sharpe", 0.0)
        fit = r.get("wq_fitness", 0.0)
        to = r.get("wq_turnover", 0.0)
        ret = r.get("wq_returns", 0.0)
        mw = r.get("wq_max_weight", 0.0)
        rating = r.get("wq_rating", "?")
        ok = "✅" if r.get("submittable") else "❌"
        print(f"  {rid:<14s} {sh:>10.2f} {fit:>8.2f} {to:>9.4f} "
              f"{ret:>8.4f} {mw:>6.3f} {rating:<18s} {ok:>5s}")

    by_pool = Counter(r.get("stock_pool", "?") for r in results if r.get("submittable"))
    if by_pool:
        print()
        print(f"  Pass by stock pool:")
        for pool, cnt in sorted(by_pool.items()):
            total = sum(1 for r in results if r.get("stock_pool") == pool)
            print(f"    {pool:<12s}  {cnt:2d} / {total:2d}")


def _write_to_db_a(results: list[dict], db_path: str):
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    cur.execute("PRAGMA table_info(alpha_zoo)")
    existing = {row[1] for row in cur.fetchall()}
    for col in ["wq_status", "wq_sharpe", "wq_fitness", "wq_turnover",
                "wq_returns", "wq_max_weight", "wq_rating", "wq_submittable"]:
        if col not in existing:
            cur.execute(f"ALTER TABLE alpha_zoo ADD COLUMN {col} TEXT")

    n = 0
    for r in results:
        status = json.dumps({
            "wq_sharpe": r.get("wq_sharpe"),
            "wq_fitness": r.get("wq_fitness"),
            "wq_turnover": r.get("wq_turnover"),
            "wq_returns": r.get("wq_returns"),
            "wq_max_weight": r.get("wq_max_weight"),
            "wq_rating": r.get("wq_rating"),
            "submittable": r.get("submittable"),
            "wq_is_tests": r.get("wq_is_tests"),
            "error": r.get("error", ""),
        })
        cur.execute("""
            UPDATE alpha_zoo
            SET wq_status=?, wq_sharpe=?, wq_fitness=?, wq_turnover=?,
                wq_returns=?, wq_max_weight=?, wq_rating=?, wq_submittable=?
            WHERE id=?
        """, (
            status,
            r.get("wq_sharpe", 0.0),
            r.get("wq_fitness", 0.0),
            r.get("wq_turnover", 0.0),
            r.get("wq_returns", 0.0),
            r.get("wq_max_weight", 0.0),
            r.get("wq_rating", ""),
            1 if r.get("submittable") else 0,
            r["id"],
        ))
        n += 1

    conn.commit()
    conn.close()
    print(f"  Written {n} results back to {db_path}")


def _run_mode_a(args):
    db_path = resolve_db_path(args.db)
    factors = get_a_factors(str(db_path), exclude_all_a=False)
    if not factors:
        print("No A-level factors found.")
        return

    if args.limit > 0:
        factors = factors[:args.limit]

    print(f"Loaded {len(factors)} A-level factors from {db_path.name}")

    pool_groups: dict[str, list[dict]] = defaultdict(list)
    for f in factors:
        pool_groups[f["stock_pool"]].append(f)

    all_results: list[dict] = []
    wall_start = time.time()

    for pool, pool_fs in sorted(pool_groups.items()):
        print(f"\n{'=' * 72}")
        print(f"  Stock Pool:  {pool}  ({len(pool_fs)} factors)")
        print(f"{'=' * 72}")

        try:
            df = load_data(pool, args.start, args.end)
        except Exception as e:
            print(f"  [SKIP] cannot load data for {pool}: {e}")
            for f in pool_fs:
                all_results.append({
                    "id": f["id"], "expression": f["expression"],
                    "stock_pool": pool, "horizon": f["horizon"],
                    "rank_ic": f["rank_ic"], "alpha_sharpe": f["alpha_sharpe"],
                    "alpha_turnover": f["alpha_turnover"],
                    "wq_sharpe": 0.0, "wq_turnover": 0.0, "wq_returns": 0.0,
                    "wq_fitness": 0.0, "wq_max_weight": 0.0,
                    "wq_rating": "Error", "margin_bps": 0.0,
                    "submittable": False, "error": str(e),
                })
            continue

        all_dates = sorted(df["trade_date"].unique())
        n_stocks = df["stock_code"].nunique()
        print(f"  Data: {n_stocks} stocks, {len(all_dates)} trading days")
        n_ok = 0

        for idx, f_info in enumerate(pool_fs):
            factor_id = f_info["id"]
            expr = f_info["expression"]
            horizon = f_info["horizon"]
            short_id = factor_id[:12]

            rebal_dates = all_dates[::horizon]
            print(f"\n  [{idx + 1}/{len(pool_fs)}] {short_id}  "
                  f"rank_ic={f_info['rank_ic']:.4f}  "
                  f"rebal={len(rebal_dates)}d@{horizon}d  ", end="", flush=True)

            t0 = time.time()
            try:
                wq = _run_wq_for_factor_a(factor_id, expr, df, rebal_dates)
                elapsed = time.time() - t0
                ok = wq.get("submittable", False)
                n_ok += ok
                icon = "✅" if ok else "❌"
                print(f"{icon}  sharpe={wq.get('wq_sharpe', 0):.2f}  "
                      f"fit={wq.get('wq_fitness', 0):.2f}  "
                      f"{wq.get('wq_rating', '?')}  ({elapsed:.1f}s)")
                all_results.append({
                    "id": factor_id, "expression": expr[:100],
                    "stock_pool": pool, "horizon": horizon,
                    "rank_ic": f_info["rank_ic"],
                    "alpha_sharpe": f_info["alpha_sharpe"],
                    "alpha_turnover": f_info["alpha_turnover"],
                    **wq,
                })
            except Exception as e:
                elapsed = time.time() - t0
                import traceback
                traceback.print_exc()
                print(f"❌  ERROR: {e}  ({elapsed:.1f}s)")
                all_results.append({
                    "id": factor_id, "expression": expr[:100],
                    "stock_pool": pool, "horizon": horizon,
                    "rank_ic": f_info["rank_ic"],
                    "alpha_sharpe": f_info["alpha_sharpe"],
                    "alpha_turnover": f_info["alpha_turnover"],
                    "wq_sharpe": 0.0, "wq_turnover": 0.0, "wq_returns": 0.0,
                    "wq_fitness": 0.0, "wq_max_weight": 0.0,
                    "wq_rating": "Error", "margin_bps": 0.0,
                    "submittable": False, "error": str(e),
                    "sub_universe": {}, "wq_is_tests": {},
                })

        print(f"\n  ── Pool result: {n_ok}/{len(pool_fs)} submittable")

    total_time = time.time() - wall_start
    _print_report_a(all_results, total_time)

    if args.write_db:
        _write_to_db_a(all_results, str(db_path))

    print()


# ══════════════════════════════════════════════════════════════════
#  Mode V2 — 多组合扫描 + 并发
# ══════════════════════════════════════════════════════════════════

def _eval_one_factor_v2(f_info: dict, df: pd.DataFrame, all_dates: list) -> dict:
    factor_id = f_info["id"]
    expr = f_info["expression"]
    horizon = f_info["horizon"]

    fn = parse_expression(expr)
    fv = fn(df)
    base_df = build_work_df(df, fv)

    modes = [("horizon", horizon), ("monthly_21", WQ_MODE_21)]
    flips = [("original", 1), ("flipped", -1)]

    sim_results: dict[str, dict] = {}
    for mode_name, rebal_step in modes:
        rebal_dates = all_dates[::rebal_step]
        for flip_name, flip_mult in flips:
            key = f"{mode_name}_{flip_name}"
            test_df = base_df.copy()
            test_df["factor_value"] = base_df["factor_value"].values * flip_mult
            try:
                wq = wq_simulate(test_df, list(rebal_dates))
            except Exception:
                wq = {
                    "wq_sharpe": 0.0, "wq_turnover": 0.0, "wq_returns": 0.0,
                    "wq_fitness": 0.0, "wq_max_weight": 0.0,
                    "wq_rating": "Error", "margin_bps": 0.0,
                    "submittable": False, "sub_universe": {}, "wq_is_tests": {},
                }
            sim_results[key] = wq

    best_key = max(sim_results, key=lambda k: sim_results[k].get("wq_fitness", -999))
    best = sim_results[best_key]

    return {
        "id": factor_id,
        "expression": expr[:120],
        "stock_pool": f_info["stock_pool"],
        "horizon": horizon,
        "rank_ic": f_info["rank_ic"],
        "alpha_sharpe": f_info["alpha_sharpe"],
        "alpha_turnover": f_info["alpha_turnover"],
        "ic_ir": f_info["ic_ir"],
        "best_mode": best_key,
        "best_sharpe": best.get("wq_sharpe", 0.0),
        "best_fitness": best.get("wq_fitness", 0.0),
        "best_turnover": best.get("wq_turnover", 0.0),
        "best_returns": best.get("wq_returns", 0.0),
        "best_maxweight": best.get("wq_max_weight", 0.0),
        "best_rating": best.get("wq_rating", "Error"),
        "submittable": best.get("submittable", False),
        "wq_is_tests": best.get("wq_is_tests", {}),
        "sub_universe": best.get("sub_universe", {}),
        "details": {k: {
            "wq_sharpe": v.get("wq_sharpe", 0.0),
            "wq_fitness": v.get("wq_fitness", 0.0),
            "wq_turnover": v.get("wq_turnover", 0.0),
            "wq_returns": v.get("wq_returns", 0.0),
            "wq_rating": v.get("wq_rating", "Error"),
            "submittable": v.get("submittable", False),
        } for k, v in sim_results.items()},
    }


def _print_report_v2(results: list[dict], total_time: float):
    n = len(results)
    n_pass = sum(1 for r in results if r.get("submittable"))

    print()
    print("=" * 78)
    print(f"  WQ Validation v2 Report  —  {n} A-level factors")
    print("=" * 78)
    print(f"  Pass:  {n_pass:3d} / {n}  ({100 * n_pass / max(n, 1):.0f}%)")
    print(f"  Fail:  {n - n_pass:3d} / {n}  ({100 * (n - n_pass) / max(n, 1):.0f}%)")
    print(f"  Time:  {total_time:.0f}s  ({total_time / max(n, 1):.1f}s avg)")
    print()

    pool_stats = defaultdict(lambda: {"total": 0, "pass": 0})
    for r in results:
        pool = r.get("stock_pool", "?")
        pool_stats[pool]["total"] += 1
        pool_stats[pool]["pass"] += r.get("submittable", False)
    print(f"  {'Pool':<12s}  {'Pass':>6s}  {'Rate':>6s}")
    print(f"  {'─' * 12}  {'─' * 6}  {'─' * 6}")
    for pool in sorted(pool_stats):
        s = pool_stats[pool]
        print(f"  {pool:<12s}  {s['pass']:>3d}/{s['total']:<3d}  "
              f"{100 * s['pass'] / max(s['total'], 1):>5.0f}%")

    mode_count = Counter(r.get("best_mode", "?").split("_", 1)[0] for r in results)
    flipped_count = sum(_is_flipped_mode(r.get("best_mode", "")) for r in results)
    print()
    print(f"  Best mode:  horizon={mode_count.get('horizon', 0)}, "
          f"monthly_21={mode_count.get('monthly', 0)}")
    print(f"  Auto-flipped:  {flipped_count} / {n}")

    fail_reasons = Counter()
    for r in results:
        if r.get("submittable"):
            continue
        tests = r.get("wq_is_tests", {})
        if isinstance(tests, dict) and tests:
            for name, info in tests.items():
                if isinstance(info, dict) and not info.get("pass"):
                    fail_reasons[WQ_IS_TESTS_LABELS.get(name, name)] += 1
        else:
            fail_reasons["error"] += 1

    if fail_reasons:
        print(f"\n  Failure breakdown (may overlap):")
        for reason, count in fail_reasons.most_common():
            bar = "█" * max(1, count * 40 // max(sum(fail_reasons.values()), 1))
            print(f"    {reason:<35s}  {count:3d}  {bar}")

    improved = 0
    total_delta = 0.0
    for r in results:
        details = r.get("details", {})
        best_fit = r.get("best_fitness", 0.0)
        orig_fit = max(
            details.get("horizon_original", {}).get("wq_fitness", -999),
            details.get("monthly_21_original", {}).get("wq_fitness", -999),
        )
        if best_fit > orig_fit and orig_fit != -999:
            improved += 1
            total_delta += best_fit - orig_fit
    if improved > 0:
        print(f"\n  Optimization impact: {improved}/{n} factors improved "
              f"(avg fitness +{total_delta / improved:.2f})")

    sorted_best = sorted(results,
                         key=lambda r: r.get("best_fitness", -999),
                         reverse=True)
    print(f"\n  Top 15 by WQ Fitness (best of 4 combos):")
    print(f"  {'ID':<14s} {'Pool':<10s} {'Mode/F':<14s} {'Sharpe':>8s} "
          f"{'Fitness':>8s} {'Returns':>8s} {'Pass':>5s}")
    print(f"  {'─' * 14} {'─' * 10} {'─' * 14} {'─' * 8} {'─' * 8} {'─' * 8} {'─' * 5}")
    for r in sorted_best[:15]:
        rid = r["id"][:12]
        pool = r.get("stock_pool", "")[:10]
        mode = r.get("best_mode", "?")
        sh = r.get("best_sharpe", 0.0)
        fit = r.get("best_fitness", 0.0)
        ret = r.get("best_returns", 0.0)
        ok = "✅" if r.get("submittable") else "❌"
        print(f"  {rid:<14s} {pool:<10s} {mode:<14s} {sh:>8.2f} "
              f"{fit:>8.2f} {ret:>8.4f} {ok:>5s}")

    print(f"\n  {'='*78}")
    print(f"  Full Detail (best of 4 per factor)")
    print(f"  {'='*78}")
    print(f"  {'ID':<14s} {'Pool':<10s} {'Mode':<14s} {'Sharpe':>8s} "
          f"{'Fitness':>8s} {'Turnover':>9s} {'MaxWt':>6s} "
          f"{'| H-o':>6s} {'H-f':>6s} {'M-o':>6s} {'M-f':>6s} {'Pass':>5s}")
    print(f"  {'─'*14} {'─'*10} {'─'*14} {'─'*8} {'─'*8} {'─'*9} {'─'*6} "
          f"{'─'*6} {'─'*6} {'─'*6} {'─'*6} {'─'*5}")

    for r in sorted_best:
        rid = r["id"][:12]
        pool = r.get("stock_pool", "")[:10]
        mode = r.get("best_mode", "?")
        sh = r.get("best_sharpe", 0.0)
        fit = r.get("best_fitness", 0.0)
        to = r.get("best_turnover", 0.0)
        mw = r.get("best_maxweight", 0.0)
        ok = "✅" if r.get("submittable") else "❌"
        d = r.get("details", {})
        hof = d.get("horizon_original", {}).get("wq_fitness", 0)
        hff = d.get("horizon_flipped", {}).get("wq_fitness", 0)
        mof = d.get("monthly_21_original", {}).get("wq_fitness", 0)
        mff = d.get("monthly_21_flipped", {}).get("wq_fitness", 0)
        print(f"  {rid:<14s} {pool:<10s} {mode:<14s} {sh:>8.2f} "
              f"{fit:>8.2f} {to:>9.4f} {mw:>6.3f} "
              f"{hof:>6.2f} {hff:>6.2f} {mof:>6.2f} {mff:>6.2f} {ok:>5s}")


def _write_to_db_v2(results: list[dict], db_path: str):
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    cur.execute("PRAGMA table_info(alpha_zoo)")
    existing = {row[1] for row in cur.fetchall()}
    for col in ["wq_best_sharpe", "wq_best_fitness", "wq_best_mode",
                "wq_flipped", "wq_original_sharpe", "wq_original_fitness",
                "wq_detail", "wq_rating", "wq_status"]:
        if col not in existing:
            try:
                cur.execute(f"ALTER TABLE alpha_zoo ADD COLUMN {col} TEXT")
            except Exception:
                pass

    n = 0
    for r in results:
        best_mode = r.get("best_mode", "")
        flipped = _is_flipped_mode(best_mode)
        d = r.get("details", {})
        orig_sharpe = max(
            d.get("horizon_original", {}).get("wq_sharpe", 0.0),
            d.get("monthly_21_original", {}).get("wq_sharpe", 0.0),
        )
        orig_fitness = max(
            d.get("horizon_original", {}).get("wq_fitness", 0.0),
            d.get("monthly_21_original", {}).get("wq_fitness", 0.0),
        )
        detail = json.dumps(r.get("details", {}), default=str)
        wq_status = json.dumps({
            "submittable": r.get("submittable"),
            "wq_is_tests": r.get("wq_is_tests"),
            "best_sharpe": r.get("best_sharpe"),
            "best_fitness": r.get("best_fitness"),
            "best_mode": best_mode,
            "flipped": bool(flipped),
        })
        cur.execute("""
            UPDATE alpha_zoo
            SET wq_best_sharpe=?, wq_best_fitness=?, wq_best_mode=?,
                wq_flipped=?, wq_original_sharpe=?, wq_original_fitness=?,
                wq_detail=?, wq_rating=?, wq_status=?
            WHERE id=?
        """, (
            r.get("best_sharpe", 0.0),
            r.get("best_fitness", 0.0),
            best_mode,
            flipped,
            orig_sharpe,
            orig_fitness,
            detail,
            r.get("best_rating", ""),
            wq_status,
            r["id"],
        ))
        n += 1

    conn.commit()
    conn.close()
    print(f"\n  Written {n} results back to {db_path}")


def _run_mode_v2(args):
    db_path = resolve_db_path(args.db)
    factors = get_a_factors(str(db_path))
    if not factors:
        print("No A-level factors found (excl. all_a).")
        return
    if args.limit > 0:
        factors = factors[:args.limit]

    print(f"Loaded {len(factors)} A-level factors "
          f"(excl. all_a) from {db_path.name}")
    print(f"  Modes: horizon + monthly_21 | Flips: auto | Workers: {args.workers}")
    print()

    pool_groups: dict[str, list[dict]] = defaultdict(list)
    for f in factors:
        pool_groups[f["stock_pool"]].append(f)

    all_results: list[dict] = []
    wall_start = time.time()
    n_ok = 0

    for pool in sorted(pool_groups):
        pool_fs = pool_groups[pool]
        print(f"  [{pool}]  loading data ...", end=" ", flush=True)
        t0 = time.time()
        try:
            df = load_data(pool, args.start, args.end)
        except Exception as e:
            print(f"SKIP: {e}")
            continue
        all_dates = sorted(df["trade_date"].unique())
        n_stocks = df["stock_code"].nunique()
        print(f"{n_stocks} stocks, {len(all_dates)} days ({time.time() - t0:.1f}s)")

        pool_pass = 0
        with ThreadPoolExecutor(max_workers=min(args.workers, len(pool_fs))) as executor:
            futures = {}
            for f_info in pool_fs:
                f = executor.submit(_eval_one_factor_v2, f_info, df, all_dates)
                futures[f] = f_info

            for future in as_completed(futures):
                f_info = futures[future]
                try:
                    r = future.result()
                except Exception as e:
                    r = {
                        "id": f_info["id"],
                        "expression": f_info["expression"][:120],
                        "stock_pool": pool,
                        "horizon": f_info["horizon"],
                        "rank_ic": f_info["rank_ic"],
                        "alpha_sharpe": f_info["alpha_sharpe"],
                        "alpha_turnover": f_info["alpha_turnover"],
                        "ic_ir": f_info["ic_ir"],
                        "best_mode": "error",
                        "best_sharpe": 0.0, "best_fitness": 0.0,
                        "best_turnover": 0.0, "best_returns": 0.0,
                        "best_maxweight": 0.0, "best_rating": "Error",
                        "submittable": False, "wq_is_tests": {},
                        "sub_universe": {}, "details": {},
                    }
                all_results.append(r)
                if r.get("submittable"):
                    pool_pass += 1
                    n_ok += 1
                mode = r.get("best_mode", "?")
                sh = r.get("best_sharpe", 0.0)
                fit = r.get("best_fitness", 0.0)
                icon = "✅" if r.get("submittable") else "❌"
                print(f"    {icon} {r['id'][:12]}  mode={mode}  "
                      f"sharpe={sh:.2f}  fit={fit:.2f}  "
                      f"{r.get('best_rating', '?')}")

        print(f"    ── {pool}: {pool_pass}/{len(pool_fs)} pass")

    total_time = time.time() - wall_start
    _print_report_v2(all_results, total_time)

    if args.write_db:
        _write_to_db_v2(all_results, str(db_path))

    print()


# ══════════════════════════════════════════════════════════════════
#  Mode V3 — 跨池交叉验证
# ══════════════════════════════════════════════════════════════════

def _eval_one_factor_v3(f_info: dict, df: pd.DataFrame,
                         all_dates: list, pool: str) -> dict:
    factor_id = f_info["id"]
    expr = f_info["expression"]
    horizon = f_info["horizon"]

    fn = parse_expression(expr)
    fv = fn(df)
    base_df = build_work_df(df, fv)

    modes = [("horizon", horizon), ("monthly_21", WQ_MODE_21)]
    flips = [("original", 1), ("flipped", -1)]

    best_fitness = -999
    best_result = None
    best_key = "none"

    for mode_name, rebal_step in modes:
        rebal_dates = all_dates[::rebal_step]
        for flip_name, flip_mult in flips:
            key = f"{mode_name}_{flip_name}"
            test_df = base_df.copy()
            test_df["factor_value"] = base_df["factor_value"].values * flip_mult
            try:
                wq = wq_simulate(test_df, list(rebal_dates))
            except Exception:
                wq = {"wq_sharpe": 0.0, "wq_turnover": 0.0, "wq_returns": 0.0,
                      "wq_fitness": 0.0, "wq_max_weight": 0.0,
                      "wq_rating": "Error", "margin_bps": 0.0,
                      "submittable": False, "sub_universe": {}, "wq_is_tests": {}}
            fit = wq.get("wq_fitness", 0.0)
            if fit > best_fitness:
                best_fitness = fit
                best_result = wq
                best_key = key

    return {
        "pool": pool,
        "best_mode": best_key,
        "wq_sharpe": best_result.get("wq_sharpe", 0.0),
        "wq_fitness": best_result.get("wq_fitness", 0.0),
        "wq_turnover": best_result.get("wq_turnover", 0.0),
        "wq_returns": best_result.get("wq_returns", 0.0),
        "wq_maxweight": best_result.get("wq_max_weight", 0.0),
        "wq_rating": best_result.get("wq_rating", "Error"),
        "submittable": best_result.get("submittable", False),
        "wq_is_tests": best_result.get("wq_is_tests", {}),
        "sub_universe": best_result.get("sub_universe", {}),
    }


def _print_report_v3(all_results: dict[str, list[dict]], total_time: float, pools: list[str]):
    factor_best = {}
    for fid, pool_results in all_results.items():
        best = max(pool_results, key=lambda r: r["wq_fitness"])
        factor_best[fid] = best

    n_factors = len(factor_best)
    n_pass = sum(1 for r in factor_best.values() if r["submittable"])

    print()
    print("=" * 80)
    print(f"  WQ Cross-Pool Validation v3  —  {n_factors} A-level factors × {len(pools)} pools")
    print("=" * 80)
    print(f"  Pass (on best pool):  {n_pass:3d} / {n_factors}  "
          f"({100 * n_pass / max(n_factors, 1):.0f}%)")
    print(f"  Failed:               {n_factors - n_pass:3d} / {n_factors}")
    print(f"  Time:                 {total_time:.0f}s")

    pool_pass = defaultdict(lambda: {"total": 0, "pass": 0})
    for fid, pool_results in all_results.items():
        for pr in pool_results:
            pool_name = pr["pool"]
            pool_pass[pool_name]["total"] += 1
            pool_pass[pool_name]["pass"] += pr.get("submittable", False)

    print(f"\n  {'Pool':<25s}  {'Pass':>8s}  {'Rate':>6s}  {'Stocks':>8s}")
    print(f"  {'─' * 25}  {'─' * 8}  {'─' * 6}  {'─' * 8}")
    for pool_name in pools:
        s = pool_pass.get(pool_name, {"total": 0, "pass": 0})
        if s["total"] > 0:
            try:
                df = load_data(pool_name, "2023-01-01", "2025-12-31")
                n_stocks = df["stock_code"].nunique()
            except Exception:
                n_stocks = 0
            print(f"  {pool_name:<25s}  {s['pass']:>4d}/{s['total']:<4d}"
                  f"  {100 * s['pass'] / max(s['total'], 1):>5.0f}%"
                  f"  {n_stocks:>5d}只")

    hidden = []
    for fid, pool_results in all_results.items():
        orig_pool_results = [r for r in pool_results
                             if r["pool"] in ("hs300", "csi500", "csi1000", "csi2000")]
        orig_best = max(orig_pool_results, key=lambda r: r["wq_fitness"]) if orig_pool_results else None
        overall_best = max(pool_results, key=lambda r: r["wq_fitness"])

        if (orig_best and not orig_best["submittable"]
                and overall_best["submittable"]
                and overall_best["pool"] not in ("hs300", "csi500", "csi1000", "csi2000")):
            hidden.append((fid, orig_best, overall_best))

    if hidden:
        print(f"\n  Hidden Gems (fail on index pools, pass on concept/industry):")
        print(f"  {'Factor ID':<14s} {'Orig Pool':<15s} {'Best Pool':<25s} "
              f"{'OrigFit':>8s} {'BestFit':>8s} {'BestShp':>8s}")
        print(f"  {'─' * 14} {'─' * 15} {'─' * 25} {'─' * 8} {'─' * 8} {'─' * 8}")
        for fid, orig, best in hidden[:10]:
            short_id = fid[:12]
            ofit = orig["wq_fitness"]
            bfit = best["wq_fitness"]
            bsh = best["wq_sharpe"]
            print(f"  {short_id:<14s} {'index pools':<15s} {best['pool']:<25s} "
                  f"{ofit:>8.2f} {bfit:>8.2f} {bsh:>8.2f}")

    sorted_best = sorted(factor_best.items(),
                         key=lambda kv: kv[1]["wq_fitness"],
                         reverse=True)
    print(f"\n  Top 20 by WQ Fitness (best pool per factor):")
    print(f"  {'ID':<14s} {'Best Pool':<25s} {'Mode':<12s} "
          f"{'Sharpe':>8s} {'Fitness':>8s} {'Rating':<15s} {'Pass':>5s}")
    print(f"  {'─' * 14} {'─' * 25} {'─' * 12} {'─' * 8} {'─' * 8} {'─' * 15} {'─' * 5}")
    for fid, r in sorted_best[:20]:
        short_id = fid[:12]
        ok = "✅" if r["submittable"] else "❌"
        print(f"  {short_id:<14s} {r['pool']:<25s} {r['best_mode']:<12s} "
              f"{r['wq_sharpe']:>8.2f} {r['wq_fitness']:>8.2f} "
              f"{r['wq_rating']:<15s} {ok:>5s}")

    fail_reasons = Counter()
    for r in factor_best.values():
        if r["submittable"]:
            continue
        tests = r.get("wq_is_tests", {})
        if isinstance(tests, dict) and tests:
            for name, info in tests.items():
                if isinstance(info, dict) and not info.get("pass"):
                    fail_reasons[name] += 1
    if fail_reasons:
        print(f"\n  Failure breakdown (on best pool per factor):")
        for reason, count in fail_reasons.most_common():
            bar = "█" * max(1, count * 30 // max(sum(fail_reasons.values()), 1))
            print(f"    {reason:<20s} {count:>3d} {bar}")

    print(f"\n  {'=' * 80}")
    print(f"  Full Detail — best pool per factor")
    print(f"  {'=' * 80}")
    hdr = (f"  {'ID':<14s} {'OrigPool':<10s} {'BestPool':<25s} "
           f"{'Mode':<12s} {'Shp':>7s} {'Fit':>7s} {'Turn':>7s} {'Pass':>5s}")
    print(hdr)
    print(f"  {'─' * (len(hdr) - 2)}")
    for fid, r in sorted_best:
        short_id = fid[:12]
        orig_pool_info = [pr for pr in all_results.get(fid, [])
                         if pr["pool"] in ("hs300", "csi500", "csi1000")]
        orig = orig_pool_info[0]["pool"] if orig_pool_info else "?"
        ok = "✅" if r["submittable"] else "❌"
        print(f"  {short_id:<14s} {orig:<10s} {r['pool']:<25s} "
              f"{r['best_mode']:<12s} {r['wq_sharpe']:>7.2f} "
              f"{r['wq_fitness']:>7.2f} {r['wq_turnover']:>7.4f} {ok:>5s}")


def _write_to_db_v3(all_results: dict[str, list[dict]], db_path: str):
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    cur.execute("PRAGMA table_info(alpha_zoo)")
    existing = {row[1] for row in cur.fetchall()}
    new_cols = ["wq_best_pool", "wq_best_sharpe", "wq_best_fitness",
                "wq_best_mode", "wq_flipped", "wq_rating",
                "wq_cross_results", "wq_status",
                "wq_submittable"]
    for col in new_cols:
        if col not in existing:
            try:
                cur.execute(f"ALTER TABLE alpha_zoo ADD COLUMN {col} TEXT")
            except Exception:
                pass

    n = 0
    for fid, pool_results in all_results.items():
        if not pool_results:
            continue
        best = max(pool_results, key=lambda r: r["wq_fitness"])
        flipped = _is_flipped_mode(best.get("best_mode", ""))
        cross_results = json.dumps(
            {r["pool"]: {"sharpe": r["wq_sharpe"], "fitness": r["wq_fitness"],
                         "submittable": r["submittable"]}
             for r in pool_results},
            ensure_ascii=False)

        wq_status = json.dumps({
            "submittable": best["submittable"],
            "best_pool": best["pool"],
            "best_sharpe": best["wq_sharpe"],
            "best_fitness": best["wq_fitness"],
            "best_mode": best["best_mode"],
            "flipped": bool(flipped),
            "wq_is_tests": best.get("wq_is_tests", {}),
        })

        cur.execute("""
            UPDATE alpha_zoo SET
                wq_best_pool=?, wq_best_sharpe=?, wq_best_fitness=?,
                wq_best_mode=?, wq_flipped=?, wq_rating=?,
                wq_cross_results=?, wq_status=?, wq_submittable=?
            WHERE id=?
        """, (
            best["pool"], best["wq_sharpe"], best["wq_fitness"],
            best["best_mode"], flipped, best["wq_rating"],
            cross_results, wq_status,
            1 if best["submittable"] else 0,
            fid,
        ))
        n += 1

    conn.commit()
    conn.close()
    print(f"\n  Written {n} results back to {db_path}")


# ══════════════════════════════════════════════════════════════════
#  Q3 (v3 cross-pool): 公开包装 — 让 backfill CLI / smart_pipeline P6
#  不必 import _private 即可调用, 并把 4 列 (wq_cross_results +
#  cross_pool_ic + cross_pool_score + cross_pool_pass + wq_submittable)
#  整合到一个返回 dict 里.
# ══════════════════════════════════════════════════════════════════

def _synth_cross_pool_score(pool_results: list[dict]) -> float:
    """从 v3 多池结果合成 cross_pool_score (0-100 区间).

    公式: best_fitness * 20, 截断到 [0, 100]. fitness 通常 [-1, 5], 乘 20
    后落在 [-20, 100] 区间, 不通过 floor(0) clamp.
    """
    if not pool_results:
        return 0.0
    best_fit = max((r.get("wq_fitness", 0.0) for r in pool_results), default=0.0)
    return float(max(0.0, min(100.0, best_fit * 20.0)))


def _synth_cross_pool_pass(pool_results: list[dict],
                            score: float,
                            index_pools: tuple[str, ...] = ("hs300", "csi500", "csi1000", "csi2000"),
                            score_min: float = 50.0) -> int:
    """cross_pool_pass 推导规则 (与 plan F 一致):
    (a) 至少一个 index 池 submittable=True
    (b) score >= score_min (默认 50, 留作可调)
    """
    if not pool_results:
        return 0
    if score < score_min:
        return 0
    if not any(r.get("submittable") and r.get("pool") in index_pools
               for r in pool_results):
        return 0
    return 1


def evaluate_factor_cross_pool_v3(
    factors: list[dict],
    pools: list[str] = None,
    start: str = "2023-01-01",
    end: str = "2025-12-31",
    workers: int = 4,
    progress_cb=None,
) -> dict[str, dict]:
    """公开 v3 跨池评估包装, 供 backfill CLI / smart_pipeline P6 调用.

    入参 factors: [{"id", "expression", "stock_pool", "horizon"}, ...]
    返回: {factor_id: {
        "wq_cross_results": JSON str,
        "cross_pool_ic": JSON str,
        "cross_pool_score": float (0-100),
        "cross_pool_pass": 0|1,
        "wq_submittable": 0|1,           # best_pool 是否 submittable
        "wq_best_pool": str,
        "wq_best_sharpe": float,
        "wq_best_fitness": float,
        "wq_best_mode": str,
        "wq_flipped": 0|1,
    }}
    """
    if pools is None:
        pools = CROSS_POOLS
    if not factors:
        return {}

    all_results: dict[str, list[dict]] = defaultdict(list)

    for pool in pools:
        try:
            df = load_data(pool, start, end, with_fundamentals=True)
        except Exception as e:
            print(f"  [warn] skip pool {pool}: {e}", file=sys.stderr)
            continue
        all_dates = sorted(df["trade_date"].unique())

        with ThreadPoolExecutor(max_workers=min(workers, len(factors))) as executor:
            futures = {executor.submit(_eval_one_factor_v3, f, df, all_dates, pool): f
                       for f in factors}
            for fut in as_completed(futures):
                f_info = futures[fut]
                try:
                    r = fut.result()
                except Exception as e:
                    r = {"pool": pool, "best_mode": "error", "wq_sharpe": 0.0,
                         "wq_fitness": 0.0, "wq_turnover": 0.0, "wq_returns": 0.0,
                         "wq_maxweight": 0.0, "wq_rating": "Error",
                         "submittable": False}
                all_results[f_info["id"]].append(r)
                if progress_cb:
                    progress_cb(f_info["id"], pool, r)

    # 汇总为 4 列 + wq_submittable + 辅助列
    out: dict[str, dict] = {}
    for fid, pool_results in all_results.items():
        if not pool_results:
            continue
        best = max(pool_results, key=lambda r: r["wq_fitness"])
        cross_results_dict = {
            r["pool"]: {"sharpe": r["wq_sharpe"], "fitness": r["wq_fitness"],
                        "submittable": r["submittable"]}
            for r in pool_results
        }
        score = _synth_cross_pool_score(pool_results)
        passed = _synth_cross_pool_pass(pool_results, score)
        flipped = _is_flipped_mode(best.get("best_mode", ""))
        out[fid] = {
            "wq_cross_results": json.dumps(cross_results_dict, ensure_ascii=False),
            "cross_pool_ic": json.dumps(
                {r["pool"]: {"fitness": r["wq_fitness"], "submittable": r["submittable"],
                             "sharpe": r["wq_sharpe"]}
                 for r in pool_results},
                ensure_ascii=False),
            "cross_pool_score": score,
            "cross_pool_pass": passed,
            "wq_submittable": 1 if best["submittable"] else 0,
            "wq_best_pool": best["pool"],
            "wq_best_sharpe": best["wq_sharpe"],
            "wq_best_fitness": best["wq_fitness"],
            "wq_best_mode": best["best_mode"],
            "wq_flipped": flipped,
        }
    return out


def _run_mode_v3(args):
    db_path = resolve_db_path(args.db)
    pools = args.pools if args.pools else CROSS_POOLS

    factors = get_a_factors(str(db_path))
    if not factors:
        print("No A-level factors found.")
        return
    if args.limit > 0:
        factors = factors[:args.limit]
    print(f"Loaded {len(factors)} A-level factors, "
          f"testing on {len(pools)} pools")
    print(f"  Pools: {', '.join(pools)}")

    all_results: dict[str, list[dict]] = defaultdict(list)
    wall_start = time.time()

    for pool in pools:
        print(f"\n  [{pool}] loading ...", end=" ", flush=True)
        t0 = time.time()
        try:
            df = load_data(pool, args.start, args.end, with_fundamentals=True)
        except Exception as e:
            print(f"SKIP: {e}")
            continue
        all_dates = sorted(df["trade_date"].unique())
        n_stocks = df["stock_code"].nunique()
        print(f"{n_stocks} stocks, {len(all_dates)}d ({time.time() - t0:.1f}s)")

        pool_pass = 0
        with ThreadPoolExecutor(max_workers=min(args.workers, len(factors))) as executor:
            futures = {}
            for f_info in factors:
                f = executor.submit(_eval_one_factor_v3, f_info, df, all_dates, pool)
                futures[f] = f_info

            for future in as_completed(futures):
                f_info = futures[future]
                try:
                    r = future.result()
                except Exception as e:
                    r = {"pool": pool, "best_mode": "error", "wq_sharpe": 0.0,
                         "wq_fitness": 0.0, "wq_turnover": 0.0, "wq_returns": 0.0,
                         "wq_maxweight": 0.0, "wq_rating": "Error",
                         "submittable": False}
                all_results[f_info["id"]].append(r)
                if r.get("submittable"):
                    pool_pass += 1
                ok = "✅" if r.get("submittable") else "❌"
                expr_short = f_info['expression'][:60].replace('\n', ' ')
                print(f"    {ok} {f_info['id'][:12]} "
                      f"s={r['wq_sharpe']:.2f} f={r['wq_fitness']:.2f} "
                      f"{r.get('wq_rating', '?'):<20s}  {expr_short}")

        print(f"    ── {pool}: {pool_pass}/{len(factors)} pass")

    total_time = time.time() - wall_start
    _print_report_v3(all_results, total_time, pools)

    if args.write_db:
        _write_to_db_v3(all_results, str(db_path))


# ══════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════

MODES = {
    "a": _run_mode_a,
    "v2": _run_mode_v2,
    "v3": _run_mode_v3,
}


def main():
    ap = argparse.ArgumentParser(description="WQ BRAIN 批量验证")
    ap.add_argument("--mode", choices=list(MODES), default="a",
                    help="验证模式: a=单池单模式, v2=多组合+并发, v3=跨池交叉验证")
    ap.add_argument("--db", default="alpha_zoo.db", help="AlphaZoo 数据库路径")
    ap.add_argument("--start", default="2023-01-01", help="数据起始日期")
    ap.add_argument("--end", default="2025-12-31", help="数据结束日期")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 个因子")
    ap.add_argument("--write-db", action="store_true", help="写回数据库")
    ap.add_argument("--workers", type=int, default=MAX_WORKERS,
                    help="并发 Worker 数 (v2/v3)")
    ap.add_argument("--pools", nargs="*", default=None,
                    help="待测池列表 (v3, 默认: CROSS_POOLS)")

    args = ap.parse_args()
    runner = MODES[args.mode]
    runner(args)


if __name__ == "__main__":
    main()
