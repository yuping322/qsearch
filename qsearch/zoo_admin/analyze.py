"""Post-ingestion analysis: Q4 (operators) + Q5 (unused vars) + grade + regime.

Consolidates scripts/analyze_alpha_zoo_stats.py (Q4/Q5 statistics) and
scripts/hypothesis_test.py (regime splits, 60% via zoo_stats SSOT).

The Q4/Q5 statistics live here as a service class so the new CLI and the
old script can both delegate to the same implementation. ``compute_grade_from_row``
and ``evaluate_with_regime_splits`` are NOT reimplemented — they come from
``qsearch.engine.zoo_stats`` (R0-R4 audit SSOT).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from qsearch.data.fundamentals import ALL_FUNDAMENTAL_NAMES
from qsearch.data.money_flow import ALL_MONEY_FLOW_NAMES
from qsearch.engine.zoo_stats import (
    POOL_WEIGHTS,
    compute_grade_from_row,
    evaluate_with_regime_splits,
)
from qsearch.zoo_admin._db import open_db
from qsearch.zoo_admin.report import (
    fmt_float,
    fmt_int,
    fmt_pct,
    md_table,
    safe_json_list,
    write_report,
)

logger = logging.getLogger(__name__)

# Re-export SSOT functions so callers can `from qsearch.zoo_admin.analyze import ...`
__all__ = [
    "AnalyzeService",
    "POOL_WEIGHTS",
    "compute_grade_from_row",
    "evaluate_with_regime_splits",
    "load_factors",
    "per_family_stats",
    "per_operator_stats",
    "per_op_combo_stats",
    "best_pattern_stats",
    "per_field_stats",
    "classify_unused",
    "high_potential_low_usage",
    "build_seed_recommendations",
    "render_report",
    "print_console",
    "cli_main_stats",
]

PRODUCTION_POOLS = {"csi500", "csi1000", "csi2000", "hs300", "sz50", "all_a"}
TEST_POOLS = {"small_scale", "test", "smoke"}

BEST_PATTERN_OPERATORS = {
    "rank",
    "ts_corr",
    "ts_delta",
    "decay_linear",
}

SEED_TEMPLATES = [
    ("rank(ts_corr(close, {var}, 10))", "相关性"),
    ("decay_linear(rank(ts_delta({var}, 5)), 10)", "动量衰减"),
    ("ts_mean({var}, 20) / ts_std({var}, 20)", "标准化"),
    ("rank(ts_mean({var}, 5) - ts_mean({var}, 20))", "快慢线差"),
    ("indneutralize(rank({var}), industry)", "行业中性"),
]


# ═══════════════════════════════════════════════════════════════════════
# DB loader
# ═══════════════════════════════════════════════════════════════════════


def load_factors(
    db_path: str,
    pool: str | None,
    include_test_pools: bool,
) -> pd.DataFrame:
    """Read all factors from alpha_zoo and parse the JSON operator/field lists."""
    with open_db(db_path, mode="ro") as conn:
        query = "SELECT * FROM alpha_zoo"
        params: list = []
        clauses: list[str] = []
        if pool:
            clauses.append("stock_pool = ?")
            params.append(pool)
        elif not include_test_pools:
            clauses.append("stock_pool NOT IN (?, ?, ?)")
            params.extend(list(TEST_POOLS))
        if clauses:
            query += " WHERE " + " AND ".join(clauses)

        df = pd.read_sql_query(query, conn, params=params)

    df["operators_list"] = df["operators"].apply(safe_json_list)
    df["fields_list"] = df["fields"].apply(safe_json_list)
    df["grade"] = df.apply(compute_grade_from_row, axis=1)
    return df


# ═══════════════════════════════════════════════════════════════════════
# Statistics
# ═══════════════════════════════════════════════════════════════════════


def per_family_stats(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("operator_family", dropna=False)
        .agg(
            count=("id", "size"),
            avg_rank_ic=("rank_ic", "mean"),
            avg_ic_ir=("ic_ir", "mean"),
            a_count=("grade", lambda s: int((s == "A").sum())),
            a_rate=("grade", lambda s: float((s == "A").mean())),
        )
        .reset_index()
        .sort_values(["a_rate", "avg_rank_ic"], ascending=[False, False])
    )


def per_operator_stats(df: pd.DataFrame, min_count: int) -> pd.DataFrame:
    exploded = df.explode("operators_list")
    exploded = exploded[exploded["operators_list"].notna() & (exploded["operators_list"] != "")]
    if exploded.empty:
        return pd.DataFrame()
    stats = (
        exploded.groupby("operators_list")
        .agg(
            count=("id", "size"),
            avg_rank_ic=("rank_ic", "mean"),
            avg_ic_ir=("ic_ir", "mean"),
            a_count=("grade", lambda s: int((s == "A").sum())),
            a_rate=("grade", lambda s: float((s == "A").mean())),
        )
        .reset_index()
        .rename(columns={"operators_list": "operator"})
    )
    stats = stats[stats["count"] >= min_count]
    return stats.sort_values(["a_rate", "avg_rank_ic"], ascending=[False, False])


def per_op_combo_stats(df: pd.DataFrame, min_count: int, k: int) -> pd.DataFrame:
    sub = df[df["operators_list"].apply(lambda ops: len(ops) == k)].copy()
    if sub.empty:
        return pd.DataFrame()
    sub["op_combo"] = sub["operators_list"].apply(lambda ops: " + ".join(sorted(ops)))
    stats = (
        sub.groupby("op_combo")
        .agg(
            count=("id", "size"),
            avg_rank_ic=("rank_ic", "mean"),
            a_count=("grade", lambda s: int((s == "A").sum())),
            a_rate=("grade", lambda s: float((s == "A").mean())),
        )
        .reset_index()
    )
    stats = stats[stats["count"] >= min_count]
    return stats.sort_values(["a_rate", "avg_rank_ic"], ascending=[False, False])


def best_pattern_stats(df: pd.DataFrame) -> dict:
    """Cross-check the 'best pattern' hypothesis (Q4):
    rank + ts_corr/ts_delta + cross-sectional wrapper + decay_linear.
    """
    sub = df[df["operators_list"].apply(lambda ops: BEST_PATTERN_OPERATORS.issubset(set(ops)))]
    if sub.empty:
        return {
            "match_count": 0,
            "match_a_rate": 0.0,
            "match_avg_rank_ic": 0.0,
            "all_a_rate": float((df["grade"] == "A").mean()) if len(df) else 0.0,
            "all_avg_rank_ic": float(df["rank_ic"].mean()) if len(df) else 0.0,
        }
    return {
        "match_count": int(len(sub)),
        "match_a_rate": float((sub["grade"] == "A").mean()),
        "match_avg_rank_ic": float(sub["rank_ic"].mean()),
        "all_a_rate": float((df["grade"] == "A").mean()) if len(df) else 0.0,
        "all_avg_rank_ic": float(df["rank_ic"].mean()) if len(df) else 0.0,
    }


def per_field_stats(df: pd.DataFrame, min_count: int = 1) -> pd.DataFrame:
    exploded = df.explode("fields_list")
    exploded = exploded[exploded["fields_list"].notna() & (exploded["fields_list"] != "")]
    if exploded.empty:
        return pd.DataFrame()
    stats = (
        exploded.groupby("fields_list")
        .agg(
            count=("id", "size"),
            avg_rank_ic=("rank_ic", "mean"),
            a_count=("grade", lambda s: int((s == "A").sum())),
            a_rate=("grade", lambda s: float((s == "A").mean())),
        )
        .reset_index()
        .rename(columns={"fields_list": "field"})
    )
    stats = stats[stats["count"] >= min_count]
    return stats.sort_values(["count", "field"], ascending=[False, True])


def classify_unused(df: pd.DataFrame) -> dict:
    """Strict (count==0) unused-variable classification."""
    used: set[str] = set()
    for fs in df["fields_list"]:
        used.update(fs)
    return {
        "money_flow_unused": sorted(set(ALL_MONEY_FLOW_NAMES) - used),
        "fundamental_unused": sorted(set(ALL_FUNDAMENTAL_NAMES) - used),
    }


def high_potential_low_usage(field_stats: pd.DataFrame, max_count: int, min_avg_ic: float) -> pd.DataFrame:
    if field_stats.empty:
        return pd.DataFrame()
    mask = (field_stats["count"] <= max_count) & (field_stats["avg_rank_ic"].abs() >= min_avg_ic)
    return field_stats[mask].sort_values("avg_rank_ic", key=lambda s: s.abs(), ascending=False)


def build_seed_recommendations(vars_: list[str], max_per_var: int = 3) -> list[dict]:
    out: list[dict] = []
    for v in vars_[:max_per_var]:
        for tmpl, tag in SEED_TEMPLATES[:3]:
            out.append({"variable": v, "pattern": tag, "expr": tmpl.format(var=v)})
    return out


def _classify_field(name: str) -> str:
    if name in ALL_MONEY_FLOW_NAMES:
        return "money_flow"
    if name in ALL_FUNDAMENTAL_NAMES:
        return "fundamental"
    return "other"


# ═══════════════════════════════════════════════════════════════════════
# Markdown rendering (Q4 + Q5 report)
# ═══════════════════════════════════════════════════════════════════════


def render_report(
    df: pd.DataFrame,
    fam: pd.DataFrame,
    op: pd.DataFrame,
    combo2: pd.DataFrame,
    combo3: pd.DataFrame,
    combo4: pd.DataFrame,
    best: dict,
    field_stats: pd.DataFrame,
    unused: dict,
    high_pot: pd.DataFrame,
    seeds: list[dict],
    args: argparse.Namespace,
    db_path: str,
) -> str:
    L: list[str] = []
    ap = L.append

    ap("# AlphaZoo 统计分析报告")
    ap("")
    ap(f"> 生成时间: {datetime.now(timezone.utc).isoformat(timespec='seconds')}  ")
    ap(f"> DB: `{db_path}` ({len(df)} 行, 过滤: pool={args.pool or '全部'}, "
       f"test_pools={'包含' if args.include_test_pools else '排除'}, "
       f"min_count={args.min_count})")
    ap("")

    # §0 Overview
    ap("## §0 DB 概览")
    ap("")
    ap("### 0.1 metric_path 分布")
    ap(md_table(
        ["metric_path", "count", "占比"],
        [
            [str(k), fmt_int(v), fmt_pct(v / max(len(df), 1))]
            for k, v in df["metric_path"].value_counts(dropna=False).items()
        ],
    ))

    ap("### 0.2 stock_pool 分布")
    ap(md_table(
        ["stock_pool", "count", "占比"],
        [
            [str(k), fmt_int(v), fmt_pct(v / max(len(df), 1))]
            for k, v in df["stock_pool"].value_counts(dropna=False).items()
        ],
    ))

    ap("### 0.3 source 分布")
    ap(md_table(
        ["source", "count", "占比"],
        [
            [str(k), fmt_int(v), fmt_pct(v / max(len(df), 1))]
            for k, v in df["source"].value_counts(dropna=False).items()
        ],
    ))

    ap("### 0.4 等级分布")
    grade_order = ["A", "B", "C", "D", "E"]
    grade_counts = df["grade"].value_counts()
    ap(md_table(
        ["grade", "count", "占比", "avg_rank_ic"],
        [
            [
                g,
                fmt_int(grade_counts.get(g, 0)),
                fmt_pct(grade_counts.get(g, 0) / max(len(df), 1)),
                fmt_float(df.loc[df["grade"] == g, "rank_ic"].mean() if (df["grade"] == g).any() else None),
            ]
            for g in grade_order
        ],
    ))

    full_n = int((df["metric_path"] == "full").sum())
    non_full_n = len(df) - full_n
    ap(f"- `metric_path='full'`（真实评估）: **{full_n}** 因子  ")
    ap(f"- 其他（mock / l0_only / ic_approx，假数据）: **{non_full_n}** 因子  ")
    ap("")

    # §1 Q4
    ap("## §1 Q4: 算子表现排名")
    ap("")

    ap("### 1.1 算子家族 (operator_family)  [全量, 含假数据]")
    ap(md_table(
        ["operator_family", "count", "avg_rank_ic", "A率", "A_count"],
        [
            [str(r["operator_family"]), fmt_int(r["count"]),
             fmt_float(r["avg_rank_ic"]), fmt_pct(r["a_rate"]), fmt_int(r["a_count"])]
            for _, r in fam.iterrows()
        ],
    ))

    ap("### 1.2 单一算子 (单 op 出现 ≥ min_count 次)")
    ap(f"> 阈值: count >= {args.min_count}。")
    ap("")
    ap(md_table(
        ["operator", "count", "avg_rank_ic", "avg_ic_ir", "A率", "A_count"],
        [
            [str(r["operator"]), fmt_int(r["count"]),
             fmt_float(r["avg_rank_ic"]), fmt_float(r["avg_ic_ir"]),
             fmt_pct(r["a_rate"]), fmt_int(r["a_count"])]
            for _, r in op.head(args.top_n).iterrows()
        ],
    ))

    ap("### 1.3 算子组合 (k=2, 3, 4)")
    ap("")
    ap(f"#### 1.3a 2-op 组合 (count >= {args.min_count})")
    ap(md_table(
        ["op_combo", "count", "avg_rank_ic", "A率", "A_count"],
        [
            [str(r["op_combo"]), fmt_int(r["count"]),
             fmt_float(r["avg_rank_ic"]), fmt_pct(r["a_rate"]), fmt_int(r["a_count"])]
            for _, r in combo2.head(args.top_n).iterrows()
        ],
    ))
    ap(f"#### 1.3b 3-op 组合 (count >= {args.min_count}, top {args.top_n})")
    ap(md_table(
        ["op_combo", "count", "avg_rank_ic", "A率", "A_count"],
        [
            [str(r["op_combo"]), fmt_int(r["count"]),
             fmt_float(r["avg_rank_ic"]), fmt_pct(r["a_rate"]), fmt_int(r["a_count"])]
            for _, r in combo3.head(args.top_n).iterrows()
        ],
    ))
    ap(f"#### 1.3c 4-op 组合 (count >= {args.min_count}, top {args.top_n})")
    ap(md_table(
        ["op_combo", "count", "avg_rank_ic", "A率", "A_count"],
        [
            [str(r["op_combo"]), fmt_int(r["count"]),
             fmt_float(r["avg_rank_ic"]), fmt_pct(r["a_rate"]), fmt_int(r["a_count"])]
            for _, r in combo4.head(args.top_n).iterrows()
        ],
    ))

    ap("### 1.4 验证 '最佳模式' 假说")
    ap("> 验证方法: 查找 `operators` 集合 *包含* `{rank, ts_corr, ts_delta, decay_linear}` 的因子。")
    ap("")
    ap(md_table(
        ["指标", "最佳模式子集", "全库对比"],
        [
            ["因子数", fmt_int(best["match_count"]), fmt_int(len(df))],
            ["A率", fmt_pct(best["match_a_rate"]), fmt_pct(best["all_a_rate"])],
            ["avg_rank_ic", fmt_float(best["match_avg_rank_ic"]), fmt_float(best["all_avg_rank_ic"])],
        ],
    ))

    # §2 Q5
    ap("## §2 Q5: 未使用 / 欠使用变量")
    ap("")

    ap("### 2.1 资金流变量使用情况")
    ap(md_table(
        ["variable", "use_count", "avg_rank_ic", "状态"],
        [
            [
                str(r["field"]),
                fmt_int(r["count"]),
                fmt_float(r["avg_rank_ic"]),
                "未用" if r["count"] == 0 else "在用",
            ]
            for _, r in field_stats[field_stats["field"].isin(ALL_MONEY_FLOW_NAMES)].iterrows()
        ]
        if not field_stats.empty else [],
    ))

    ap("### 2.2 基本面变量使用情况")
    ap(md_table(
        ["variable", "use_count", "avg_rank_ic", "状态"],
        [
            [
                str(r["field"]),
                fmt_int(r["count"]),
                fmt_float(r["avg_rank_ic"]),
                "未用" if r["count"] == 0 else "在用",
            ]
            for _, r in field_stats[field_stats["field"].isin(ALL_FUNDAMENTAL_NAMES)].iterrows()
        ]
        if not field_stats.empty else [],
    ))

    ap("### 2.3 高潜力低使用变量")
    ap(f"> 双条件: `count <= {args.high_pot_max_count}` 且 `|avg_rank_ic| >= {args.high_pot_min_ic}` (L0 IC 门槛)。")
    ap("")
    ap(md_table(
        ["field", "count", "avg_rank_ic", "category"],
        [
            [str(r["field"]), fmt_int(r["count"]), fmt_float(r["avg_rank_ic"]),
             _classify_field(r["field"])]
            for _, r in high_pot.iterrows()
        ],
    ))

    ap("### 2.4 完全未使用的资金流 / 基本面变量 (count == 0)")
    mf_unused = unused["money_flow_unused"]
    fund_unused = unused["fundamental_unused"]
    if mf_unused:
        ap(f"**资金流 ({len(ALL_MONEY_FLOW_NAMES)} 总, 未用 {len(mf_unused)}):**")
        ap("")
        for v in mf_unused:
            ap(f"- `{v}`")
        ap("")
    if fund_unused:
        ap(f"**基本面 ({len(ALL_FUNDAMENTAL_NAMES)} 总, 未用 {len(fund_unused)}, "
           f"前 30):**")
        ap("")
        for v in fund_unused[:30]:
            ap(f"- `{v}`")
        ap("")
    if not mf_unused and not fund_unused:
        ap("_(资金流 + 基本面变量在当前 DB 中均有使用)_")
        ap("")

    # §3 Seeds
    ap("## §3 候选种子推荐 (直接喂给 P2.5)")
    ap("")
    if seeds:
        ap("```yaml")
        for s in seeds:
            ap(f"- variable: {s['variable']}")
            ap(f"  pattern:  {s['pattern']}")
            ap(f"  expr:     {s['expr']}")
        ap("```")
    else:
        ap("_(§2.3 无高潜力变量, 无推荐)_\n")

    # §4 Method
    ap("## §4 方法与局限")
    ap("")
    ap("### 4.1 Grade 计算")
    ap("- 由 `qsearch.engine.zoo_stats.compute_grade_from_row(row)` 计算（SSOT，与 `AlphaZoo.aggregate_score` + `_main._grade` 对齐）")
    ap("")

    return "\n".join(L)


def print_console(df: pd.DataFrame, fam: pd.DataFrame, op: pd.DataFrame) -> None:
    print()
    print("=" * 78)
    print(f"AlphaZoo 统计 — {len(df)} 因子, A={(df['grade'] == 'A').sum()}, "
          f"B={(df['grade'] == 'B').sum()}, full={(df['metric_path'] == 'full').sum()}")
    print("=" * 78)
    print()
    print("§0.4 等级分布:")
    for g in ["A", "B", "C", "D", "E"]:
        n = int((df["grade"] == g).sum())
        avg_ic = df.loc[df["grade"] == g, "rank_ic"].mean() if (df["grade"] == g).any() else float("nan")
        if not pd.isna(avg_ic):
            print(f"  {g}: {n:>5d}  ({100 * n / max(len(df), 1):5.1f}%)   avg_rank_ic={avg_ic:+.4f}")
        else:
            print(f"  {g}: {n:>5d}  ({100 * n / max(len(df), 1):5.1f}%)")
    print()
    print("§1.1 算子家族 (operator_family)  A率排序:")
    print(f"  {'family':<20s}  {'count':>6s}  {'avg_rank_ic':>12s}  {'A率':>7s}  {'A_count':>7s}")
    for _, r in fam.head(15).iterrows():
        print(f"  {str(r['operator_family']):<20s}  {int(r['count']):>6d}  "
              f"{float(r['avg_rank_ic']):>+12.4f}  {100 * float(r['a_rate']):>6.2f}%  "
              f"{int(r['a_count']):>7d}")
    print()
    print("§1.2 单一算子 top 10 (按 A率):")
    if not op.empty:
        print(f"  {'operator':<20s}  {'count':>6s}  {'avg_rank_ic':>12s}  {'A率':>7s}")
        for _, r in op.head(10).iterrows():
            print(f"  {str(r['operator']):<20s}  {int(r['count']):>6d}  "
                  f"{float(r['avg_rank_ic']):>+12.4f}  {100 * float(r['a_rate']):>6.2f}%")
    print()
    print(f"完整报告: 见 output/alpha_zoo_stats_report.md")


# ═══════════════════════════════════════════════════════════════════════
# Service class — facade for ZooAdmin
# ═══════════════════════════════════════════════════════════════════════


class AnalyzeService:
    """Post-ingestion analysis facade.

    Methods:
        stats(): Q4/Q5 markdown + console report.
        grade(factor_id): A/B/C/D/E for a single factor (SSOT re-export).
        regime(expression, ...): pre/post-924 + 6 quarter split (SSOT re-export).
        unused_vars(): strict + lax unused variable classification.
    """

    def __init__(self, db_path: str | None = None):
        self.db_path = db_path or "alpha_zoo.db"

    def stats(
        self,
        db_path: str | None = None,
        pool: str | None = None,
        include_test_pools: bool = False,
        min_count: int = 2,
        top_n: int = 20,
        high_pot_max_count: int = 10,
        high_pot_min_ic: float = 0.02,
        seed_max_vars: int = 12,
        output: str | None = None,
        fmt: str = "console",
    ) -> str:
        """Run the Q4/Q5 statistical report. Returns the rendered content.

        fmt:
            "md"     → write to disk (output path required)
            "console" → print to stdout, return ""
            "json"   → return JSON dict (raw stats, not the rendered MD)
        """
        db = db_path or self.db_path
        if not os.path.exists(db):
            raise FileNotFoundError(f"alpha_zoo.db not found: {db}")

        df = load_factors(db, pool, include_test_pools)
        if df.empty:
            raise ValueError("过滤后无数据")

        fam = per_family_stats(df)
        op = per_operator_stats(df, min_count=min_count)
        combo2 = per_op_combo_stats(df, min_count=min_count, k=2)
        combo3 = per_op_combo_stats(df, min_count=min_count, k=3)
        combo4 = per_op_combo_stats(df, min_count=min_count, k=4)
        best = best_pattern_stats(df)
        field_stats = per_field_stats(df, min_count=1)
        unused = classify_unused(df)
        high_pot = high_potential_low_usage(
            field_stats, max_count=high_pot_max_count, min_avg_ic=high_pot_min_ic
        )
        seeds = build_seed_recommendations(
            list(high_pot["field"].astype(str)) if not high_pot.empty else [],
            max_per_var=seed_max_vars,
        )

        if fmt == "json":
            payload = {
                "db": db,
                "n_factors": len(df),
                "grade_distribution": df["grade"].value_counts().to_dict(),
                "best_pattern": best,
                "high_pot_count": len(high_pot),
                "unused_money_flow": unused["money_flow_unused"],
                "unused_fundamental": unused["fundamental_unused"],
            }
            return write_report(payload, output, fmt="json")

        # Build a Namespace to satisfy render_report() signature.
        args = argparse.Namespace(
            pool=pool,
            include_test_pools=include_test_pools,
            min_count=min_count,
            top_n=top_n,
            high_pot_max_count=high_pot_max_count,
            high_pot_min_ic=high_pot_min_ic,
            seed_max_vars=seed_max_vars,
        )
        report = render_report(
            df, fam, op, combo2, combo3, combo4, best,
            field_stats, unused, high_pot, seeds, args, db,
        )

        if fmt == "console":
            print_console(df, fam, op)
            return ""

        return write_report(report, output, fmt="md")

    def grade(self, factor_id: str, db_path: str | None = None) -> str:
        """Look up a single factor and compute its grade (SSOT)."""
        db = db_path or self.db_path
        with open_db(db, mode="ro") as conn:
            row = conn.execute("SELECT * FROM alpha_zoo WHERE id = ?", (factor_id,)).fetchone()
        if row is None:
            raise KeyError(f"Factor not found: {factor_id}")
        return compute_grade_from_row(row)

    def regime(
        self,
        expression: str,
        pool: str,
        start: str,
        end: str,
        horizons: list[int] | None = None,
    ) -> dict:
        """Run regime splits (pre/post-924 + 6 quarter) on an expression (SSOT)."""
        from qsearch.data.provider import DataProvider
        from qsearch.engine.evaluator import Evaluator

        horizons = horizons or [5]
        provider = DataProvider()
        factory = lambda p, s, e, h: Evaluator(
            data_provider=provider,
            universe=p, horizon=h, start_date=s, end_date=e,
            use_mock_fallback=True,
        )
        return evaluate_with_regime_splits(
            evaluator_factory=factory,
            expression=expression,
            pool=pool, start=start, end=end, horizons=horizons,
        )

    def unused_vars(
        self,
        db_path: str | None = None,
        pool: str | None = None,
        include_test_pools: bool = False,
        high_pot_max_count: int = 10,
        high_pot_min_ic: float = 0.02,
    ) -> dict:
        """Return strict + lax unused variable classification."""
        db = db_path or self.db_path
        df = load_factors(db, pool, include_test_pools)
        field_stats = per_field_stats(df, min_count=1)
        strict = classify_unused(df)
        lax = high_potential_low_usage(field_stats, max_count=high_pot_max_count, min_avg_ic=high_pot_min_ic)
        return {
            "strict_money_flow": strict["money_flow_unused"],
            "strict_fundamental": strict["fundamental_unused"],
            "high_potential_low_usage": lax.to_dict("records") if not lax.empty else [],
        }


# ═══════════════════════════════════════════════════════════════════════
# CLI entry point
# ═══════════════════════════════════════════════════════════════════════


def cli_main_stats(argv: list[str] | None = None) -> int:
    """CLI entry point for `python -m qsearch.zoo_admin analyze stats`.

    Backward-compatible with `scripts/analyze_alpha_zoo_stats.py --db ... --pool ...`
    """
    _PROJECT_ROOT = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="alpha_zoo.db 专用统计分析 (Q4 算子 + Q5 变量)。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--db", default=str(_PROJECT_ROOT / "alpha_zoo.db"), help="alpha_zoo.db 路径")
    parser.add_argument("--output", default=str(_PROJECT_ROOT / "output" / "alpha_zoo_stats_report.md"),
                        help="Markdown 报告输出路径")
    parser.add_argument("--pool", default=None, help="过滤单一 stock_pool (e.g. csi500)")
    parser.add_argument("--include-test-pools", action="store_true",
                        help="包含 small_scale/test/smoke (默认排除)")
    parser.add_argument("--min-count", type=int, default=2, help="最小出现次数 (过滤噪声)")
    parser.add_argument("--top-n", type=int, default=20, help="表格中显示的 top N 行")
    parser.add_argument("--high-pot-max-count", type=int, default=10, help="高潜力低使用的最大使用次数")
    parser.add_argument("--high-pot-min-ic", type=float, default=0.02, help="高潜力低使用的最小 |avg_rank_ic|")
    parser.add_argument("--seed-max-vars", type=int, default=12, help="种子推荐包含的高潜力变量数")
    parser.add_argument("--format", choices=["md", "json", "console"], default="md",
                        help="输出格式: md (写文件) / json / console (仅打印)")
    args = parser.parse_args(argv)

    if not os.path.exists(args.db):
        logger.error(f"DB 不存在: {args.db}")
        return 1

    svc = AnalyzeService(db_path=args.db)
    try:
        result = svc.stats(
            pool=args.pool,
            include_test_pools=args.include_test_pools,
            min_count=args.min_count,
            top_n=args.top_n,
            high_pot_max_count=args.high_pot_max_count,
            high_pot_min_ic=args.high_pot_min_ic,
            seed_max_vars=args.seed_max_vars,
            output=args.output if args.format == "md" else None,
            fmt=args.format,
        )
        if args.format == "md" and result:
            logger.info(f"Report written: {result}")
        return 0
    except (FileNotFoundError, ValueError) as e:
        logger.error(str(e))
        return 1
