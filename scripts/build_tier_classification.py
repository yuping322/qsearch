#!/usr/bin/env python3
"""构建 L1-L5 因子分层体系。

基于 governor.db 已有因子定义 + momentum_entries 评估数据，
用复合评分（CQS）和风格约束将 579 个已挖因子分配为 L1~L5 五个层级。

用法:
    python scripts/build_tier_classification.py
    python scripts/build_tier_classification.py --db-path governor.db --dry-run
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from collections import defaultdict, Counter
from datetime import datetime
from typing import Any

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("tier_classification")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ── 评分权重 ──
WEIGHTS = {
    "positive_ic": 6,       # ic_20d >= 0.05
    "weak_ic": 2,           # ic_20d < 0 (但有评估数据)
    "multi_pool": 3,        # 2+ pool 验证
    "single_pool": 1,       # 1 pool
    "source_master": 2,     # factors_master.yaml
    "source_standard": 1,   # factors.yaml
    "source_research": 0,   # research_factors.yaml / factor_templates_gap.yaml
    "expr_simple": 1,       # 简单可解释表达式
    "expr_template": 0,     # 模板/合成因子
}

# ── 层级阈值 ──
THRESHOLDS = {
    "L1": {"min_cqs": 10, "style_cap": 3, "family_cap": 5, "min_styles": 5},
    "L2": {"min_cqs": 6, "style_cap": 8},
}

# ── 质量来源映射 ──
SOURCE_SCORE_MAP = {
    "factors_master.yaml": 2,
    "factors.yaml": 1,
}

# ── 模板/合成因子前缀 ──
TEMPLATE_PREFIXES = (
    # L-series prefixes
    "L1_", "L7_", "L9_", "L10_",
    # b-series prefixes
    "b1_", "b2_", "b4_", "b5_", "b6_", "b7_", "b10_", "b11_",
    # c-series
    "c2_", "c8_", "c19_",
    # a-series
    "a2_", "a8_", "a9_",
)


def _migrate_schema_for_l5(conn):
    """One-time migration: update factor_tier CHECK constraint to include 'L5'."""
    create_sql = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='factor_tier'"
    ).fetchone()["sql"]
    if "L5" not in create_sql:
        logger.info("Migrating factor_tier schema: adding L5 to CHECK constraint")
        conn.execute("""
            CREATE TABLE factor_tier_new (
                factor_id INTEGER NOT NULL REFERENCES factor_definitions(id),
                tier TEXT NOT NULL CHECK(tier IN ('L1','L2','L3','L4','L5','DEPRECATED')),
                reason TEXT,
                promoted_at TEXT,
                demoted_at TEXT,
                n_pools_evaluated INTEGER DEFAULT 0,
                best_sharpe REAL DEFAULT 0.0,
                best_ic REAL DEFAULT 0.0,
                cross_pool_sharpe_mean REAL DEFAULT 0.0,
                cross_pool_sharpe_std REAL DEFAULT 0.0,
                avg_turnover REAL DEFAULT 1.0,
                ic_half_life REAL DEFAULT 0.0,
                last_evaluated_at TEXT,
                PRIMARY KEY (factor_id, tier)
            )
        """)
        conn.execute("INSERT INTO factor_tier_new SELECT * FROM factor_tier")
        conn.execute("DROP TABLE factor_tier")
        conn.execute("ALTER TABLE factor_tier_new RENAME TO factor_tier")
        logger.info("Schema migration complete")
    else:
        logger.debug("Schema already supports L5")


def compute_cqs(factor: dict, momentum: dict | None) -> float:
    """计算复合质量评分 (Composite Quality Score, 2-16 分)。"""
    score = 0.0

    # 1. 信号质量 (0-6)
    if momentum:
        ic_20d = momentum.get("ic_20d", 0) or 0
        if ic_20d >= 0.05:
            score += WEIGHTS["positive_ic"]
        else:
            score += WEIGHTS["weak_ic"]

    # 2. 池覆盖 (0-3)
    n_pools = factor.get("n_pools_evaluated", 0) or 0
    if n_pools >= 2:
        score += WEIGHTS["multi_pool"]
    elif n_pools == 1:
        score += WEIGHTS["single_pool"]

    # 3. 来源质量 (0-2)
    source = factor.get("source_file", "") or ""
    score += SOURCE_SCORE_MAP.get(source, 0)

    # 4. 表达式质量 (0-1)
    name = factor.get("name", "") or ""
    is_template = any(name.startswith(p) for p in TEMPLATE_PREFIXES) or \
                  factor.get("source_file", "") == "factor_templates_gap.yaml"
    score += WEIGHTS["expr_template"] if is_template else WEIGHTS["expr_simple"]

    return score


def get_momentum_data(conn) -> dict[str, dict]:
    """读取所有 momentum_entries，合并最新记录到 factor_expression。"""
    rows = conn.execute("""
        SELECT me1.*
        FROM momentum_entries me1
        JOIN (
            SELECT factor_expression, MAX(id) as max_id
            FROM momentum_entries
            GROUP BY factor_expression
        ) me2 ON me1.id = me2.max_id
    """).fetchall()

    result = {}
    for r in rows:
        d = dict(r)
        expr = d.pop("factor_expression")
        # Also count unique pools for this factor_expression
        pool_count = conn.execute(
            "SELECT COUNT(DISTINCT pool) as cnt FROM momentum_entries WHERE factor_expression = ?",
            (expr,),
        ).fetchone()["cnt"]
        d["n_pools"] = pool_count
        result[expr] = d
    return result


def get_factor_tier_map(conn) -> dict[int, dict]:
    """读取当前 factor_tier 记录。"""
    rows = conn.execute("""
        SELECT ft.*, fd.name, fd.expression, fd.style, fd.family,
               fd.source_file, fd.source_group
        FROM factor_tier ft
        JOIN factor_definitions fd ON fd.id = ft.factor_id
    """).fetchall()
    return {r["factor_id"]: dict(r) for r in rows}


def get_all_factors(conn) -> list[dict]:
    """读取所有因子定义。"""
    rows = conn.execute("""
        SELECT fd.*, ft.tier as current_tier, ft.best_sharpe, ft.best_ic,
               ft.n_pools_evaluated, ft.cross_pool_sharpe_mean,
               ft.cross_pool_sharpe_std, ft.avg_turnover, ft.ic_half_life
        FROM factor_definitions fd
        LEFT JOIN (
            SELECT factor_id, tier, best_sharpe, best_ic,
                   n_pools_evaluated, cross_pool_sharpe_mean,
                   cross_pool_sharpe_std, avg_turnover, ic_half_life
            FROM factor_tier
            WHERE rowid IN (
                SELECT MAX(rowid) FROM factor_tier GROUP BY factor_id
            )
        ) ft ON ft.factor_id = fd.id
        ORDER BY fd.id
    """).fetchall()
    return [dict(r) for r in rows]


def classify_factors(conn, dry_run: bool = False) -> dict[str, Any]:
    """主分类逻辑。返回层级分配结果。"""
    factors = get_all_factors(conn)
    momentum_map = get_momentum_data(conn)
    # ── Schema migration: 确保 CHECK 约束允许 L5 ──
    # 必须放在 get_all_factors 之后，因为迁移会清空 factor_tier 表
    _migrate_schema_for_l5(conn)
 
    logger.info(f"Loaded {len(factors)} factor definitions, {len(momentum_map)} momentum entries")

    # ── Step 1: 初始分类 (L5 + 基础评分) ──
    scored = []
    l5_ids = set()
    for f in factors:
        fid = f["id"]

        # L5: 继承当前 DEPRECATED
        # 使用 factor_definitions.status 替代已丢失的 factor_tier 数据
        status = f.get("status") or ""
        if status == "harmful":
            l5_ids.add(fid)
            continue

        # 如果 best_sharpe < -0.3 也进 L5
        best_sharpe = f.get("best_sharpe") or 0
        if best_sharpe < -0.3:
            l5_ids.add(fid)
            continue

        # 计算 CQS
        momentum = momentum_map.get(f["expression"])
        f["n_pools_evaluated"] = momentum["n_pools"] if momentum else (f.get("n_pools_evaluated") or 0)
        cqs = compute_cqs(f, momentum)
        ic_20d = momentum["ic_20d"] if momentum else 0
        conviction = momentum["conviction_score"] if momentum else 0
        f["_cqs"] = cqs
        f["_ic_20d"] = ic_20d
        f["_conviction"] = conviction

        scored.append(f)

    logger.info(f"L5 (DEPRECATED): {len(l5_ids)} factors")
    logger.info(f"Scored factors: {len(scored)}")

    # ── Step 2: 按 CQS 降序排序 ──
    scored.sort(key=lambda f: -f["_cqs"])

    # Log CQS distribution
    cqs_buckets = Counter()
    for f in scored:
        cqs_buckets[f["_cqs"]] += 1
    logger.info("CQS distribution:")
    for cqs in sorted(cqs_buckets.keys(), reverse=True):
        logger.info(f"  CQS={cqs}: {cqs_buckets[cqs]} factors")

    # ── Step 3: 分配 L1-L4 ──
    assignment = {}  # fid -> (tier, reason)
    style_counts: dict[str, int] = defaultdict(int)
    family_counts: dict[str, int] = defaultdict(int)

    # 找出跨池验证因子（2+ pool）
    multi_pool_names = set()
    for expr, md in momentum_map.items():
        if md["n_pools"] >= 2:
            multi_pool_names.add(expr)
    logger.info(f"Multi-pool factors: {len(multi_pool_names)}")

    def candidate_for_l1(f, multi_pool_exprs: set) -> bool:
        """检查因子是否符合 L1 候选条件（不打 style cap 前的过滤）。"""
        if f["_cqs"] < THRESHOLDS["L1"]["min_cqs"]:
            return False
        if f["_ic_20d"] < 0.05:
            return False
        # 跨池验证因子自动候选
        if f["expression"] in multi_pool_exprs:
            return True
        return True

    def candidate_for_l2(f) -> bool:
        if f["_cqs"] < THRESHOLDS["L2"]["min_cqs"]:
            return False
        if f["_ic_20d"] < 0.05:
            return False
        return True

    # Phase A: Assign L1 (top scorers, subject to style/family caps)
    l1_candidates = [f for f in scored if candidate_for_l1(f, multi_pool_names)]
    logger.info(f"L1 candidates (CQS >= {THRESHOLDS['L1']['min_cqs']} & IC+): {len(l1_candidates)}")

    l1_assigned = []
    for f in l1_candidates:
        fid = f["id"]
        style = f.get("style") or "unknown"
        family = f.get("family") or "unknown"

        # Style cap
        if style_counts[style] >= THRESHOLDS["L1"]["style_cap"]:
            continue
        # Family cap
        if family_counts[family] >= THRESHOLDS["L1"]["family_cap"]:
            continue

        l1_assigned.append(f)
        style_counts[style] += 1
        family_counts[family] += 1
        assignment[fid] = ("L1",
            f"CQS={f['_cqs']:.0f}, ic_20d={f['_ic_20d']:.3f}, "
            f"conviction={f['_conviction']:.4f}, style={style}, family={family}")

    # Check min style coverage
    covered_styles = set(f.get("style", "unknown") for f in l1_assigned)
    if len(covered_styles) < THRESHOLDS["L1"]["min_styles"]:
        logger.warning(
            f"L1 only covers {len(covered_styles)} styles (need {THRESHOLDS['L1']['min_styles']}). "
            f"Covered: {sorted(covered_styles)}"
        )

    logger.info(f"L1 assigned: {len(l1_assigned)} factors across {len(covered_styles)} styles")

    # Phase B: Assign L2 from remaining scored factors
    l2_remaining = [f for f in scored if f["id"] not in assignment and candidate_for_l2(f)]
    l2_assigned = []
    for f in l2_remaining:
        fid = f["id"]
        style = f.get("style") or "unknown"

        if style_counts[style] >= THRESHOLDS["L2"]["style_cap"]:
            continue

        l2_assigned.append(f)
        style_counts[style] += 1
        assignment[fid] = ("L2",
            f"CQS={f['_cqs']:.0f}, ic_20d={f['_ic_20d']:.3f}, "
            f"conviction={f['_conviction']:.4f}, style={style}")

    logger.info(f"L2 assigned: {len(l2_assigned)} factors")

    # Phase C: Assign L3 vs L4
    l3_bonus_sources = {"factors_master.yaml"}
    for f in scored:
        fid = f["id"]
        if fid in assignment:
            continue

        ic_20d = f["_ic_20d"]
        source = f.get("source_file", "") or ""
        style = f.get("style", "unknown")

        # L3: positive IC, or from factors_master.yaml
        if ic_20d >= 0.05 or source in l3_bonus_sources:
            assignment[fid] = ("L3",
                f"ic_20d={ic_20d:.3f}, conviction={f['_conviction']:.4f}, "
                f"source={source}, style={style}")
        else:
            assignment[fid] = ("L4",
                f"No positive signal: ic_20d={ic_20d:.3f}, source={source}")

    # ── Step 4: 统计结果 ──
    result_tiers = defaultdict(list)
    for f in factors:
        fid = f["id"]
        if fid in l5_ids:
            result_tiers["L5"].append(f)
        elif fid in assignment:
            tier, reason = assignment[fid]
            result_tiers[tier].append({**f, "_reason": reason})

    # ── Step 5: 写入 DB ──
    if not dry_run:
        now = datetime.now().isoformat()
        with conn:
            # Clear existing tier records for these factors
            all_ids = [f["id"] for f in factors]
            conn.executemany(
                "DELETE FROM factor_tier WHERE factor_id = ?",
                [(fid,) for fid in all_ids],
            )

            # Insert new records
            for fid, (tier, reason) in assignment.items():
                f = next(f for f in factors if f["id"] == fid)
                conn.execute(
                    """INSERT INTO factor_tier
                       (factor_id, tier, reason, promoted_at, n_pools_evaluated,
                        best_sharpe, best_ic, cross_pool_sharpe_mean,
                        cross_pool_sharpe_std, avg_turnover, ic_half_life, last_evaluated_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (fid, tier, reason,
                     now if tier in ("L1", "L2") else None,
                     f.get("n_pools_evaluated") or 0,
                     f.get("best_sharpe") or 0,
                     f.get("best_ic") or 0,
                     f.get("cross_pool_sharpe_mean") or 0,
                     f.get("cross_pool_sharpe_std") or 0,
                     f.get("avg_turnover") or 0,
                     f.get("ic_half_life") or 0,
                     now),
                )

            # Insert L5 records
            for fid in l5_ids:
                f = next(f for f in factors if f["id"] == fid)
                conn.execute(
                    """INSERT INTO factor_tier
                       (factor_id, tier, reason, promoted_at, n_pools_evaluated,
                        best_sharpe, best_ic, last_evaluated_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    (fid, "L5", f"DEPRECATED (status={f.get('status', 'harmful')})",
                     None, 0, f.get("best_sharpe") or 0, f.get("best_ic") or 0, now),
                )

        logger.info("factor_tier table updated")
    else:
        logger.info("DRY RUN: no changes written to DB")

    return {
        "tiers": {tier: len(fs) for tier, fs in result_tiers.items()},
        "l1_styles": covered_styles,
        "total": len(factors),
        "l1_assigned": [f["name"] for f in l1_assigned],
        "l2_assigned": [f["name"] for f in l2_assigned],
    }


def generate_inventory_report(result: dict, output_path: str = "FACTOR_INVENTORY.md"):
    """生成分层报告 Markdown。"""
    from qsearch.governor.governor_db import GovernorDB
    db = GovernorDB("governor.db")
    db.init_schema()

    lines = []
    lines.append("# 因子库存报告 (FACTOR_INVENTORY)")
    lines.append("")
    lines.append(f"> 生成时间: {datetime.now().isoformat()}")
    lines.append("")

    # ── 分层总览 ──
    tiers = result["tiers"]
    total = result["total"]
    tier_labels = {
        "L1": "生产，实盘在用，持续监控",
        "L2": "候选，跨池验证通过，可升级",
        "L3": "观察，有初步信号，需进一步验证",
        "L4": "库存，定义存在但未评估/已失效",
        "L5": "废弃，确认有害，不再评估",
    }

    lines.append("## 分层总览")
    lines.append("")
    lines.append("| 层级 | 数量 | 占比 | 说明 |")
    lines.append("|------|------|------|------|")
    for t in ["L1", "L2", "L3", "L4", "L5"]:
        cnt = tiers.get(t, 0)
        pct = cnt / max(total, 1) * 100
        label = tier_labels.get(t, "")
        lines.append(f"| {t} | {cnt} | {pct:.1f}% | {label} |")
    lines.append(f"| **合计** | **{total}** | **100%** | |")
    lines.append("")

    lines.append(f"来源: governor.db（{datetime.now().strftime('%Y-%m-%d %H:%M')}）")
    lines.append("")

    # ── 各层详情 ──
    with db._get_conn() as conn:
        for tier in ["L1", "L2", "L3", "L4", "L5"]:
            cnt = tiers.get(tier, 0)
            lines.append(f"## {tier} {'生产' if tier == 'L1' else '候选' if tier == 'L2' else '观察' if tier == 'L3' else '库存' if tier == 'L4' else '废弃'}因子 ({cnt})")
            lines.append("")

            rows = conn.execute("""
                SELECT fd.name, fd.style, fd.family, fd.expression, fd.source_file,
                       ft.tier, ft.reason, ft.best_sharpe, ft.best_ic,
                       ft.cross_pool_sharpe_mean, ft.n_pools_evaluated,
                       ft.ic_half_life, ft.promoted_at
                FROM factor_tier ft
                JOIN factor_definitions fd ON fd.id = ft.factor_id
                WHERE ft.tier = ?
                ORDER BY fd.name
            """, (tier,)).fetchall()

            if not rows:
                lines.append("（空）")
                lines.append("")
                continue

            if tier == "L1":
                lines.append("| 名称 | 风格 | 家族 | Best Sharpe | Best IC | 跨池均值 | 池数 | IC Half-life | 表达式 |")
                lines.append("|------|------|------|-----------|--------|---------|------|-------------|--------|")
                for r in rows:
                    d = dict(r)
                    expr = d["expression"]
                    expr_short = expr[:50] + "..." if len(expr) > 50 else expr
                    lines.append(
                        f"| {d['name']} | {d['style']} | {d['family']} | "
                        f"{d['best_sharpe'] or 0:.3f} | {d['best_ic'] or 0:.5f} | "
                        f"{d['cross_pool_sharpe_mean'] or 0:.3f} | {d['n_pools_evaluated'] or 0} | "
                        f"{d['ic_half_life'] or 0:.1f} | `{expr_short}` |"
                    )
            elif tier == "L2":
                lines.append("| 名称 | 风格 | 家族 | Best Sharpe | Best IC | 池数 | 表达式 |")
                lines.append("|------|------|------|-----------|--------|------|--------|")
                for r in rows:
                    d = dict(r)
                    expr = d["expression"]
                    expr_short = expr[:50] + "..." if len(expr) > 50 else expr
                    lines.append(
                        f"| {d['name']} | {d['style']} | {d['family']} | "
                        f"{d['best_sharpe'] or 0:.3f} | {d['best_ic'] or 0:.5f} | "
                        f"{d['n_pools_evaluated'] or 0} | `{expr_short}` |"
                    )
            elif tier == "L3":
                lines.append("| 名称 | 风格 | 家族 | Sharpe | IC | 来源 | 表达式 |")
                lines.append("|------|------|------|--------|------|------|--------|")
                for r in rows[:30]:
                    d = dict(r)
                    expr = d["expression"]
                    expr_short = expr[:45] + "..." if len(expr) > 45 else expr
                    lines.append(
                        f"| {d['name']} | {d['style']} | {d['family']} | "
                        f"{d['best_sharpe'] or 0:.3f} | {d['best_ic'] or 0:.5f} | "
                        f"{d['source_file'] or ''} | `{expr_short}` |"
                    )
                if len(rows) > 30:
                    lines.append(f"| ... | ... | ... | ... | ... | ... | *共 {len(rows)} 个因子，仅显示前 30* |")
            elif tier == "L4":
                lines.append("| 名称 | 风格 | 来源 | 表达式 |")
                lines.append("|------|------|------|--------|")
                for r in rows[:20]:
                    d = dict(r)
                    expr = d["expression"]
                    expr_short = expr[:45] + "..." if len(expr) > 45 else expr
                    lines.append(
                        f"| {d['name']} | {d['style']} | {d['source_file'] or ''} | `{expr_short}` |"
                    )
                if len(rows) > 20:
                    lines.append(f"| ... | ... | ... | *共 {len(rows)} 个因子，仅显示前 20* |")
            elif tier == "L5":
                lines.append("| 名称 | 风格 | 来源 | 原因 |")
                lines.append("|------|------|------|------|")
                for r in rows:
                    d = dict(r)
                    lines.append(
                        f"| {d['name']} | {d['style']} | {d['source_file'] or ''} | {d['reason']} |"
                    )

            lines.append("")

        # ── 风格分布 ──
        lines.append("## 风格分布")
        lines.append("")
        styles = ["value", "momentum", "quality", "lowvol", "size", "growth", "tech", "crossasset", "unknown"]
        lines.append("| 风格 | L1 | L2 | L3 | L4 | L5 | 合计 |")
        lines.append("|------|----|----|----|----|----|------|")
        for style in styles:
            by_tier = {}
            for tier in ["L1", "L2", "L3", "L4", "L5"]:
                with db._get_conn() as conn2:
                    row = conn2.execute(
                        "SELECT COUNT(*) as cnt FROM factor_tier ft "
                        "JOIN factor_definitions fd ON fd.id = ft.factor_id "
                        "WHERE ft.tier = ? AND fd.style = ?",
                        (tier, style),
                    ).fetchone()
                by_tier[tier] = row["cnt"] if row else 0
            total_style = sum(by_tier.values())
            if total_style > 0:
                lines.append(f"| {style} | {by_tier['L1']} | {by_tier['L2']} | {by_tier['L3']} | {by_tier['L4']} | {by_tier['L5']} | {total_style} |")
        lines.append("")

        # ── 晋升/降级阈值 ──
        lines.append("## 晋升/降级阈值")
        lines.append("")
        lines.append("| 方向 | 条件 |")
        lines.append("|------|------|")
        lines.append("| L5→L4 | 重新评估后确认有信号（Sharpe ≥ 0） |")
        lines.append("| L4→L3 | 任一 pool full 评估，Sharpe ≥ 0.3 或 |IC| ≥ 0.02 |")
        lines.append("| L3→L2 | 3+ pool 验证，Sharpe ≥ 0.5，跨池 std < 0.3，TO < 0.5 |")
        lines.append("| L2→L1 | 60 天 IC half-life > 20，3+ regime 有效，conviction ≥ 0.6 |")
        lines.append("| L1→L2 | IC 连续 20 天衰减或 conviction < 0.3 |")
        lines.append("| L2→L3 | 跨池 Sharpe 降至 < 0.3 或 turnover 飙升 |")
        lines.append("| L3→L4 | 连续 60 天无 positive 信号或 Sharpe < 0 |")
        lines.append("| 任何→L5 | 确认有害（Sharpe < -0.3）或 IC 持续为负 |")
        lines.append("")

    db.close()

    report = "\n".join(lines)
    with open(output_path, "w") as f:
        f.write(report)
    logger.info(f"Report written to {output_path}")


def verify_classification(result: dict) -> list[str]:
    """验证分层结果的合理性。"""
    issues = []
    tiers = result["tiers"]
    total = result["total"]

    # 1. L1 数量
    n_l1 = tiers.get("L1", 0)
    if n_l1 > 20:
        issues.append(f"L1 count {n_l1} > 20 (target 15-20)")
    elif n_l1 < 5:
        issues.append(f"L1 count {n_l1} < 5 (too few)")

    # 2. L1 style coverage
    covered = result.get("l1_styles", set())
    if len(covered) < 5:
        issues.append(f"L1 only covers {len(covered)} styles (need ≥5): {sorted(covered)}")

    # 3. L2 数量
    n_l2 = tiers.get("L2", 0)
    if n_l2 > 60:
        issues.append(f"L2 count {n_l2} > 60 (target 40-60)")

    # 4. L5 数量
    n_l5 = tiers.get("L5", 0)
    if n_l5 != 17:
        issues.append(f"L5 count {n_l5} ≠ 17 (expected from current DEPRECATED)")

    # 5. Total check
    assigned = sum(tiers.values())
    if assigned != total:
        issues.append(f"Total assigned {assigned} ≠ {total} total factors")

    if not issues:
        issues.append("All checks passed ✓")

    return issues


def main():
    parser = argparse.ArgumentParser(description="Build L1-L5 factor tier classification")
    parser.add_argument("--db-path", default="governor.db", help="Path to governor.db")
    parser.add_argument("--dry-run", action="store_true", help="Dry run (no DB writes)")
    parser.add_argument("--output", default="FACTOR_INVENTORY.md", help="Output report path")
    args = parser.parse_args()

    from qsearch.governor.governor_db import GovernorDB
    db = GovernorDB(args.db_path)
    db.init_schema()

    sep = "=" * 70
    print(f"\n{sep}")
    print("  L1-L5 因子分层构建")
    print(f"  {datetime.now().isoformat()}")
    print(f"{sep}")

    with db._get_conn() as conn:
        result = classify_factors(conn, dry_run=args.dry_run)

    print(f"\n  分层结果:")
    total = result["total"]
    for t in ["L1", "L2", "L3", "L4", "L5"]:
        cnt = result["tiers"].get(t, 0)
        pct = cnt / max(total, 1) * 100
        bar_len = max(1, int(cnt / max(total, 1) * 40))
        bar = "█" * bar_len
        print(f"    {t}: {cnt:>4} ({pct:5.1f}%) {bar}")

    # L1 details
    l1_names = result.get("l1_assigned", [])
    if l1_names:
        print(f"\n  L1 因子 ({len(l1_names)}):")
        for name in l1_names:
            print(f"    {name}")

    # L2 details
    l2_names = result.get("l2_assigned", [])
    if l2_names:
        print(f"\n  L2 因子 ({len(l2_names)}):")
        for name in l2_names:
            print(f"    {name}")

    # Verification
    print(f"\n{sep}")
    print("  验证结果:")
    issues = verify_classification(result)
    for issue in issues:
        symbol = "✓" if "passed" in issue else "⚠"
        print(f"    {symbol} {issue}")

    if not args.dry_run:
        # Generate report
        print(f"\n  生成报告: {args.output}")
        generate_inventory_report(result, args.output)

    print(f"{sep}\n")

    db.close()


if __name__ == "__main__":
    main()
