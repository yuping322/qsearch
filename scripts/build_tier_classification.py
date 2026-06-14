#!/usr/bin/env python3
"""
build_tier_classification.py — v2
L1-L5 因子分层体系构建（修复版）

基于 governor.db 已有因子定义 + momentum_entries 评估数据，
用复合评分（CQS）和风格约束将 579 个已挖因子分配为 L1~L5。

v2 修复:
  1. 跨池因子 IC 选择: MAX(ic_20d) 而非 MAX(id)
     → 6 个跨池因子（macd, obv, roa, ts_zscore, ts_sum, short_term_rev）
       正确定级而非误入 L4
  2. 纯 sqlite3 实现，无 GovernorDB 依赖（无需 pydantic）
  3. 从 momentum_entries 填充最佳 IC/Sharpe
  4. FACTOR_INVENTORY.md 展示真实评估数据

用法:
    python scripts/build_tier_classification.py
    python scripts/build_tier_classification.py --dry-run
"""

import argparse
import os
import sqlite3
from collections import Counter, defaultdict
from datetime import datetime

# ── 评分权重 ──
WEIGHTS = {
    "positive_ic": 6,
    "weak_ic": 2,
    "multi_pool": 3,
    "single_pool": 1,
    "source_master": 2,
    "source_standard": 1,
    "source_research": 0,
    "expr_simple": 1,
    "expr_template": 0,
}

# ── 层级阈值 ──
THRESHOLDS = {
    "L1": {"min_cqs": 10, "style_cap": 3, "family_cap": 5, "min_styles": 5},
    "L2": {"min_cqs": 6, "style_cap": 8},
}

SOURCE_SCORE = {"factors_master.yaml": 2, "factors.yaml": 1}

TEMPLATE_PREFIXES = (
    "L1_", "L7_", "L9_", "L10_",
    "b1_", "b2_", "b4_", "b5_", "b6_", "b7_", "b10_", "b11_",
    "c2_", "c8_", "c19_",
    "a2_", "a8_", "a9_",
)

SEP = "=" * 70


def get_conn(db_path):
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def get_momentum_data(conn):
    """
    读取 momentum_entries，每个 factor_expression 返回最佳记录。

    v2 修复: 使用 MAX(ic_20d) 而非 MAX(id) 选择记录。
    跨池因子同时有 hs300(+IC) 和 csi500(-IC) 条目。
    旧逻辑 MAX(id) 选了 csi500 条目 → 误判为负信号 → 打入 L4。
    新逻辑 MAX(ic_20d) 选 hs300 条目 → 正确定级。
    """
    rows = conn.execute("""
        SELECT me1.*
        FROM momentum_entries me1
        JOIN (
            SELECT factor_expression, MAX(ic_20d) AS max_ic
            FROM momentum_entries
            GROUP BY factor_expression
        ) me2 ON me1.factor_expression = me2.factor_expression
              AND me1.ic_20d = me2.max_ic
    """).fetchall()

    result = {}
    for r in rows:
        d = dict(r)
        expr = d.pop("factor_expression")
        if expr in result:
            continue  # deduplicate
        n_pools = conn.execute(
            "SELECT COUNT(DISTINCT pool) FROM momentum_entries WHERE factor_expression=?",
            (expr,)
        ).fetchone()[0]
        d["n_pools"] = n_pools
        result[expr] = d
    return result


def get_all_factor_data(conn):
    """读取所有因子定义 + 历史 factor_tier 中的最佳指标。"""
    rows = conn.execute("""
        SELECT fd.id, fd.name, fd.expression, fd.normalized_expr,
               fd.source_file, fd.source_group, fd.style, fd.family,
               fd.status, fd.operators, fd.fields, fd.tags,
               ft.best_sharpe, ft.best_ic, ft.n_pools_evaluated
        FROM factor_definitions fd
        LEFT JOIN factor_tier ft ON ft.factor_id = fd.id
        ORDER BY fd.id
    """).fetchall()

    seen = {}
    for r in rows:
        d = dict(r)
        fid = d["id"]
        if fid not in seen:
            seen[fid] = d
        else:
            # merge best metrics
            for k in ("best_sharpe", "best_ic"):
                ov = d.get(k) or 0
                sv = seen[fid].get(k) or 0
                if ov > sv:
                    seen[fid][k] = ov
    return list(seen.values())


def compute_cqs(factor, momentum):
    """复合质量评分 (2-16)。"""
    score = 0.0

    # 1. 信号质量 (0-6)
    ic_20d = (momentum.get("ic_20d") or 0) if momentum else 0
    if ic_20d >= 0.05:
        score += WEIGHTS["positive_ic"]
    elif momentum:
        score += WEIGHTS["weak_ic"]

    # 2. 池覆盖 (0-3)
    n_pools = (momentum.get("n_pools") if momentum else 0) or 0
    if n_pools >= 2:
        score += WEIGHTS["multi_pool"]
    elif n_pools >= 1:
        score += WEIGHTS["single_pool"]

    # 3. 来源质量 (0-2)
    source = (factor.get("source_file") or "")
    score += SOURCE_SCORE.get(source, 0)

    # 4. 表达式质量 (0-1)
    name = (factor.get("name") or "")
    is_template = (any(name.startswith(p) for p in TEMPLATE_PREFIXES)
                   or source == "factor_templates_gap.yaml")
    score += WEIGHTS["expr_simple"] if not is_template else WEIGHTS["expr_template"]

    return score


def verify_classification(result):
    """验证分层结果。"""
    issues = []
    tiers = result["tiers"]
    total = result["total"]

    n_l1 = tiers.get("L1", 0)
    if n_l1 > 20:
        issues.append(f"L1={n_l1} > 20 (target 15-20)")
    elif n_l1 < 5:
        issues.append(f"L1={n_l1} < 5 (too few)")

    covered = result.get("l1_styles", set())
    if len(covered) < 5:
        issues.append(f"L1 styles={len(covered)} < 5: {sorted(covered)}")

    n_l2 = tiers.get("L2", 0)
    if n_l2 > 60:
        issues.append(f"L2={n_l2} > 60 (target 40-60)")

    n_l5 = tiers.get("L5", 0)
    if n_l5 != 17:
        issues.append(f"L5={n_l5} ≠ 17 (expected)")

    assigned = sum(tiers.values())
    if assigned != total:
        issues.append(f"Assigned {assigned} ≠ {total} total")

    if not issues:
        issues.append("All checks passed")
    return issues


def generate_report(conn, result, output_path):
    """生成 FACTOR_INVENTORY.md。"""
    lines = []
    lines.append("# 因子库存报告 (FACTOR_INVENTORY)")
    lines.append("")
    lines.append(f"> 生成时间: {datetime.now().isoformat()}")
    lines.append("")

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
    for tier in ["L1", "L2", "L3", "L4", "L5"]:
        cnt = tiers.get(tier, 0)
        tname = {"L1": "生产", "L2": "候选", "L3": "观察", "L4": "库存", "L5": "废弃"}.get(tier, "")
        lines.append(f"## {tier} {tname}因子 ({cnt})")
        lines.append("")

        rows = conn.execute("""
            SELECT fd.name, fd.style, fd.family, fd.expression, fd.source_file,
                   ft.n_pools_evaluated,
                   ft.best_sharpe, ft.best_ic
            FROM factor_tier ft
            JOIN factor_definitions fd ON fd.id = ft.factor_id
            WHERE ft.tier = ?
            ORDER BY ft.best_ic DESC, fd.name
        """, (tier,)).fetchall()

        if not rows:
            lines.append("（空）")
            lines.append("")
            continue

        if tier == "L1":
            headers = ["名称", "风格", "家族", "Best IC", "Best Sharpe", "池数", "表达式"]
            sep = "|------" * len(headers) + "|"
            lines.append("| " + " | ".join(headers) + " |")
            lines.append(sep)
            for r in rows:
                d = dict(r)
                expr = (d["expression"] or "")[:50]
                lines.append(
                    f"| {d['name']} | {d['style']} | {d['family']} | "
                    f"{d['best_ic'] or 0:.5f} | {d['best_sharpe'] or 0:.3f} | "
                    f"{d['n_pools_evaluated'] or 0} | `{expr}` |"
                )
        elif tier == "L2":
            headers = ["名称", "风格", "家族", "Best IC", "Best Sharpe", "池数", "表达式"]
            sep = "|------" * len(headers) + "|"
            lines.append("| " + " | ".join(headers) + " |")
            lines.append(sep)
            for r in rows:
                d = dict(r)
                expr = (d["expression"] or "")[:50]
                lines.append(
                    f"| {d['name']} | {d['style']} | {d['family']} | "
                    f"{d['best_ic'] or 0:.5f} | {d['best_sharpe'] or 0:.3f} | "
                    f"{d['n_pools_evaluated'] or 0} | `{expr}` |"
                )
        elif tier == "L3":
            headers = ["名称", "风格", "家族", "Best IC", "来源", "表达式"]
            sep = "|------" * len(headers) + "|"
            lines.append("| " + " | ".join(headers) + " |")
            lines.append(sep)
            for r in rows[:30]:
                d = dict(r)
                expr = (d["expression"] or "")[:45]
                src = (d["source_file"] or "")[:20]
                lines.append(
                    f"| {d['name']} | {d['style']} | {d['family']} | "
                    f"{d['best_ic'] or 0:.5f} | {src} | `{expr}` |"
                )
            if len(rows) > 30:
                lines.append(f"| ... | ... | ... | ... | ... | *共 {len(rows)} 个，仅显示前 30* |")
        elif tier == "L4":
            headers = ["名称", "风格", "来源", "Best IC", "表达式"]
            sep = "|------" * len(headers) + "|"
            lines.append("| " + " | ".join(headers) + " |")
            lines.append(sep)
            for r in rows[:20]:
                d = dict(r)
                expr = (d["expression"] or "")[:45]
                src = (d["source_file"] or "")[:20]
                lines.append(
                    f"| {d['name']} | {d['style']} | {src} | "
                    f"{d['best_ic'] or 0:.5f} | `{expr}` |"
                )
            if len(rows) > 20:
                lines.append(f"| ... | ... | ... | ... | *共 {len(rows)} 个，仅显示前 20* |")
        elif tier == "L5":
            headers = ["名称", "风格", "来源", "原因"]
            sep = "|------" * len(headers) + "|"
            lines.append("| " + " | ".join(headers) + " |")
            lines.append(sep)
            for r in rows:
                d = dict(r)
                src = (d["source_file"] or "")[:20]
                lines.append(
                    f"| {d['name']} | {d['style']} | {src} | "
                    f"DEPRECATED |"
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
        for t in ["L1", "L2", "L3", "L4", "L5"]:
            row = conn.execute(
                "SELECT COUNT(*) as cnt FROM factor_tier ft "
                "JOIN factor_definitions fd ON fd.id = ft.factor_id "
                "WHERE ft.tier = ? AND fd.style = ?",
                (t, style)
            ).fetchone()
            by_tier[t] = row["cnt"] if row else 0
        total_s = sum(by_tier.values())
        if total_s > 0:
            lines.append(f"| {style} | {by_tier['L1']} | {by_tier['L2']} | {by_tier['L3']} | "
                        f"{by_tier['L4']} | {by_tier['L5']} | {total_s} |")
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

    report = "\n".join(lines)
    with open(output_path, "w") as f:
        f.write(report)
    print(f"  Report written to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Build L1-L5 factor tier classification v2")
    parser.add_argument("--db-path", default="governor.db", help="Path to governor.db")
    parser.add_argument("--dry-run", action="store_true", help="Dry run, no DB writes")
    parser.add_argument("--output", default="FACTOR_INVENTORY.md", help="Output report path")
    args = parser.parse_args()

    db_path = args.db_path
    if not os.path.isabs(db_path):
        db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", db_path)
    db_path = os.path.normpath(db_path)

    conn = get_conn(db_path)
    factors = get_all_factor_data(conn)
    momentum_map = get_momentum_data(conn)

    print(f"\n{SEP}")
    print("  L1-L5 因子分层构建 v2")
    print(f"  {datetime.now().isoformat()}")
    print(SEP)
    print(f"\n  Loaded {len(factors)} factors, {len(momentum_map)} momentum entries")

    # ── Step 1: 初始分类 ──
    scored = []
    l5_ids = set()

    for f in factors:
        fid = f["id"]
        if (f.get("status") or "") == "harmful":
            l5_ids.add(fid)
            continue

        expr = f.get("expression") or f.get("normalized_expr", "")
        momentum = momentum_map.get(expr)

        cqs = compute_cqs(f, momentum)
        ic_20d = (momentum.get("ic_20d") or 0) if momentum else 0
        conviction = (momentum.get("conviction_score") or 0) if momentum else 0

        f["_cqs"] = cqs
        f["_ic_20d"] = ic_20d
        f["_conviction"] = conviction
        f["_momentum"] = momentum
        scored.append(f)

    # 确保所有原 L5 都被保留
    try:
        old_l5 = conn.execute("""
            SELECT ft.factor_id, fd.status
            FROM factor_tier ft JOIN factor_definitions fd ON fd.id = ft.factor_id
            WHERE ft.tier = 'L5'
        """).fetchall()
        for r in old_l5:
            l5_ids.add(r["factor_id"])
    except Exception:
        pass  # factor_tier might not exist yet

    print(f"  L5 (DEPRECATED): {len(l5_ids)}")
    print(f"  Scored: {len(scored)}")

    # ── Step 2: CQS 排序 ──
    scored.sort(key=lambda f: -f["_cqs"])

    cqs_buckets = Counter()
    for f in scored:
        cqs_buckets[f["_cqs"]] += 1
    print("\n  CQS distribution:")
    for cqs in sorted(cqs_buckets.keys(), reverse=True):
        print(f"    CQS={cqs:3.0f}: {cqs_buckets[cqs]:4d} factors")

    # ── Step 3: 分配 L1-L4 ──
    assignment = {}
    style_counts = defaultdict(int)
    family_counts = defaultdict(int)

    # 跨池因子集合
    multi_pool = set()
    for expr, md in momentum_map.items():
        if md["n_pools"] >= 2:
            multi_pool.add(expr)
    print(f"\n  Multi-pool factors: {len(multi_pool)}")

    def is_multi(f):
        e = f.get("expression") or f.get("normalized_expr", "")
        return e in multi_pool

    # --- Phase A: L1 ---
    l1_candidates = [f for f in scored
                     if f["_cqs"] >= THRESHOLDS["L1"]["min_cqs"]
                     and f["_ic_20d"] >= 0.05]
    print(f"  L1 candidates: {len(l1_candidates)}")

    l1_ids = []
    for f in l1_candidates:
        fid = f["id"]
        style = f.get("style") or "unknown"
        family = f.get("family") or "unknown"

        if style_counts[style] >= THRESHOLDS["L1"]["style_cap"]:
            continue
        if family_counts[family] >= THRESHOLDS["L1"]["family_cap"]:
            continue

        l1_ids.append(fid)
        style_counts[style] += 1
        family_counts[family] += 1

        reason = (f"CQS={f['_cqs']:.0f}, ic_20d={f['_ic_20d']:.3f}, "
                  f"conviction={f['_conviction']:.4f}, style={style}, family={family}")
        if is_multi(f):
            reason += " [cross-pool]"
        assignment[fid] = ("L1", reason)

    l1_styles = set(f.get("style", "unknown") for f in scored if f["id"] in l1_ids)
    if len(l1_styles) < THRESHOLDS["L1"]["min_styles"]:
        print(f"  WARNING: L1 only covers {len(l1_styles)} styles (need {THRESHOLDS['L1']['min_styles']})")
    print(f"  L1 assigned: {len(l1_ids)} across {len(l1_styles)} styles")

    # --- Phase B: L2 ---
    l2_candidates = [f for f in scored
                     if f["id"] not in assignment
                     and f["_cqs"] >= THRESHOLDS["L2"]["min_cqs"]
                     and f["_ic_20d"] >= 0.05]

    l2_ids = []
    for f in l2_candidates:
        fid = f["id"]
        style = f.get("style") or "unknown"

        if style_counts[style] >= THRESHOLDS["L2"]["style_cap"]:
            continue

        l2_ids.append(fid)
        style_counts[style] += 1

        reason = (f"CQS={f['_cqs']:.0f}, ic_20d={f['_ic_20d']:.3f}, "
                  f"conviction={f['_conviction']:.4f}, style={style}")
        if is_multi(f):
            reason += " [cross-pool]"
        assignment[fid] = ("L2", reason)

    print(f"  L2 assigned: {len(l2_ids)}")

    # --- Phase C: L3 vs L4 ---
    l3_sources = {"factors_master.yaml"}
    for f in scored:
        fid = f["id"]
        if fid in assignment:
            continue

        ic_20d = f["_ic_20d"]
        source = f.get("source_file") or ""

        if ic_20d >= 0.05 or source in l3_sources:
            assignment[fid] = ("L3",
                f"ic_20d={ic_20d:.3f}, conviction={f['_conviction']:.4f}, "
                f"source={source}, style={f.get('style', 'unknown')}")
        else:
            assignment[fid] = ("L4",
                f"No positive signal: ic_20d={ic_20d:.3f}, source={source}")

    # ── Step 4: 统计 ──
    result_tiers = defaultdict(list)
    for f in factors:
        fid = f["id"]
        if fid in l5_ids:
            result_tiers["L5"].append(f)
        elif fid in assignment:
            tier, reason = assignment[fid]
            result_tiers[tier].append({**f, "_reason": reason})
        else:
            result_tiers["L4"].append({**f, "_reason": "fallback"})

    # ── 打印结果 ──
    print(f"\n{SEP}")
    print("  分层结果:")
    total = len(factors)
    for t in ["L1", "L2", "L3", "L4", "L5"]:
        cnt = len(result_tiers[t])
        pct = 100.0 * cnt / max(total, 1)
        bar = "█" * max(1, int(cnt * 40 / max(total, 1)))
        print(f"    {t}: {cnt:>4} ({pct:5.1f}%) {bar}")

    l1_names = [f["name"] for f in result_tiers["L1"]]
    if l1_names:
        print(f"\n  L1 因子 ({len(l1_names)}):")
        for name in l1_names:
            print(f"    {name}")

    l2_names = [f["name"] for f in result_tiers["L2"]]
    if l2_names:
        print(f"\n  L2 因子 ({len(l2_names)}):")
        for name in l2_names:
            print(f"    {name}")

    # ── 构建 result ──
    result = {
        "tiers": {t: len(result_tiers[t]) for t in ["L1", "L2", "L3", "L4", "L5"]},
        "l1_styles": l1_styles,
        "total": total,
        "l1_assigned": l1_names,
        "l2_assigned": l2_names,
    }

    # ── 验证 ──
    print(f"\n{SEP}")
    print("  验证结果:")
    issues = verify_classification(result)
    for issue in issues:
        sym = chr(10003) if "passed" in issue else chr(9888)
        print(f"    {sym} {issue}")

    # ── Step 5: 写入 DB ──
    if not args.dry_run:
        now = datetime.now().isoformat()

        # Ensure schema supports L5
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='factor_tier'"
        ).fetchone()
        if row and "L5" not in row["sql"]:
            conn.executescript("""
                CREATE TABLE factor_tier_new (
                    factor_id INTEGER NOT NULL REFERENCES factor_definitions(id),
                    tier TEXT NOT NULL CHECK(tier IN ('L1','L2','L3','L4','L5','DEPRECATED')),
                    reason TEXT,
                    promoted_at TEXT, demoted_at TEXT,
                    n_pools_evaluated INTEGER DEFAULT 0,
                    best_sharpe REAL DEFAULT 0.0, best_ic REAL DEFAULT 0.0,
                    cross_pool_sharpe_mean REAL DEFAULT 0.0,
                    cross_pool_sharpe_std REAL DEFAULT 0.0,
                    avg_turnover REAL DEFAULT 1.0, ic_half_life REAL DEFAULT 0.0,
                    last_evaluated_at TEXT,
                    PRIMARY KEY (factor_id, tier)
                );
                INSERT INTO factor_tier_new SELECT * FROM factor_tier;
                DROP TABLE factor_tier;
                ALTER TABLE factor_tier_new RENAME TO factor_tier;
            """)

        conn.execute("DELETE FROM factor_tier")

        insert_sql = """INSERT INTO factor_tier
            (factor_id, tier, reason, promoted_at, n_pools_evaluated,
             best_sharpe, best_ic, cross_pool_sharpe_mean,
             cross_pool_sharpe_std, avg_turnover, ic_half_life, last_evaluated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"""

        for fid, (tier, reason) in assignment.items():
            f = next((ff for ff in factors if ff["id"] == fid), None)
            if not f:
                continue
            momentum = f.get("_momentum") or {}
            conn.execute(insert_sql, (
                fid, tier, reason,
                now if tier in ("L1", "L2") else None,
                (momentum.get("n_pools") if momentum else 0) or 0,
                momentum.get("ic_sharpe_60d") or 0,
                momentum.get("ic_20d") or 0,
                momentum.get("ic_20d") or 0,
                0.0, 0.0, 0.0,
                now,
            ))

        for fid in l5_ids:
            f = next((ff for ff in factors if ff["id"] == fid), None)
            momentum = (f.get("_momentum") or {}) if f else {}
            conn.execute(insert_sql, (
                fid, "L5",
                f"DEPRECATED (status={f.get('status', 'harmful')})" if f else "DEPRECATED",
                None,
                (momentum.get("n_pools") if momentum else 0) or 0,
                momentum.get("ic_sharpe_60d") or 0,
                momentum.get("ic_20d") or 0,
                momentum.get("ic_20d") or 0,
                0.0, 0.0, 0.0,
                now,
            ))

        conn.commit()
        print(f"\n  factor_tier table updated ({len(assignment) + len(l5_ids)} rows)")

        # ── 生成报告 ──
        print(f"\n  生成报告: {args.output}")
        generate_report(conn, result, args.output)

    print(f"{SEP}\n")
    conn.close()

    return result


if __name__ == "__main__":
    result = main()
    print(f"\nFinal distribution: {dict(result['tiers'])}")
