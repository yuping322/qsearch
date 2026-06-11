"""alpha_zoo.db 相关的纯函数工具库（统计快照 / 等级计算 / 切片评测）。

集中三处原本散布在 scripts/ 下的"独立计算"：
  - compute_db_stats:        alpha_zoo.db 全量统计（清理前后共用）
  - compute_grade_from_row:  从 DB 行 (sqlite3.Row / dict) 算 A/B/C/D/E
  - evaluate_with_regime_splits: 在 pre/post-924 + 最近 6 quarter 上跑 Evaluator

并导出 POOL_WEIGHTS 常量（SSOT），供 AlphaZoo.aggregate_score 与
compute_grade_from_row 共用同一份池子自适应权重。

不 import 任何 engine 内部类（避免循环引用）；调用方传入 evaluator_factory 解耦。
"""
from __future__ import annotations

import calendar
import json
import sqlite3
from collections import Counter
from datetime import datetime as _dt
from pathlib import Path
from typing import Any, Callable

# ── 池子自适应权重（SSOT）──
# 历史来源：quantgpt/engine/zoo.py:2008-2051 内联 if/elif 块
# 4 档覆盖：hs300 / csi500 / csi1000+csi2000 / _default
POOL_WEIGHTS: dict[str, dict[str, float]] = {
    "hs300":    {"effectiveness": 0.25, "stability": 0.35, "turnover": 0.10,
                 "diversity": 0.10, "overfitting": 0.10, "sharpe": 0.05, "robustness": 0.05},
    "csi500":   {"effectiveness": 0.40, "stability": 0.15, "turnover": 0.15,
                 "diversity": 0.10, "overfitting": 0.05, "sharpe": 0.10, "robustness": 0.05},
    "csi1000":  {"effectiveness": 0.40, "stability": 0.15, "turnover": 0.15,
                 "diversity": 0.05, "overfitting": 0.05, "sharpe": 0.10, "robustness": 0.10},
    "csi2000":  {"effectiveness": 0.40, "stability": 0.15, "turnover": 0.15,
                 "diversity": 0.05, "overfitting": 0.05, "sharpe": 0.10, "robustness": 0.10},
    "_default": {"effectiveness": 0.30, "stability": 0.20, "turnover": 0.15,
                 "diversity": 0.10, "overfitting": 0.10, "sharpe": 0.10, "robustness": 0.05},
}

# ── 三重负 / P1 / 推送过滤 SQL（与 cleanup_alpha_zoo.py:48-58 一致）──
TRIPLE_NEG_SQL = "rank_ic < 0 AND sharpe < 0 AND ic_ir < 0"
PUSH_FILTER_SQL = (
    "abs(rank_ic) >= 0.01 "
    "AND metric_path IN ('full','l0_only') "
    "AND stock_pool IN ('hs300','csi500','csi1000','all_a')"
)
P1_FILTER_SQL = "abs(rank_ic) >= 0.02 AND metric_path='full'"


# ═══════════════════════════════════════════════════════════════════════
# 1. compute_db_stats
# ═══════════════════════════════════════════════════════════════════════


def _table_columns(cur: sqlite3.Cursor, table: str) -> list[str]:
    return [r[1] for r in cur.execute(f"PRAGMA table_info({table})").fetchall()]


def compute_db_stats(cur: sqlite3.Cursor) -> dict:
    """alpha_zoo.db 全量统计快照。清理前后都用同一函数 (输出 dict 结构稳定)。

    body 直接搬自 scripts/cleanup_alpha_zoo.py:73-196 (compute_stats)。
    返回 dict 含以下键:
        total, to_del, to_keep,
        by_source_pool, agg_all, agg_keep,
        p1_total, p1_junk, push_total, push_junk,
        subtree_refs, parents_with_child,
        cloud_inventory_path, cloud_overlap, cloud_active_overlap,
        cloud_rejected_overlap, cloud_total,
        time_earliest, time_latest, time_by_month,
        samples, keep_top
    """
    cols = _table_columns(cur, "alpha_zoo")
    s: dict = {}

    # [1] 总体
    s["total"] = cur.execute("SELECT COUNT(*) FROM alpha_zoo").fetchone()[0]
    s["to_del"] = cur.execute(
        f"SELECT COUNT(*) FROM alpha_zoo WHERE {TRIPLE_NEG_SQL}"
    ).fetchone()[0]
    s["to_keep"] = s["total"] - s["to_del"]

    # [2] source x stock_pool
    s["by_source_pool"] = cur.execute(
        f"""
        SELECT source, stock_pool, COUNT(*) total,
               SUM(CASE WHEN {TRIPLE_NEG_SQL} THEN 1 ELSE 0 END) todel
        FROM alpha_zoo
        GROUP BY source, stock_pool
        ORDER BY source, stock_pool
        """
    ).fetchall()

    # [3] 关键指标
    def _agg(where: str):
        return cur.execute(
            f"""
            SELECT
              AVG(rank_ic), AVG(sharpe), AVG(ic_ir), AVG(ic_win_rate),
              SUM(CASE WHEN rank_ic>0 THEN 1 ELSE 0 END),
              SUM(CASE WHEN sharpe>0 THEN 1 ELSE 0 END),
              SUM(CASE WHEN abs(rank_ic)>=0.01 THEN 1 ELSE 0 END),
              SUM(CASE WHEN abs(rank_ic)>=0.02 THEN 1 ELSE 0 END),
              SUM(CASE WHEN sharpe>=1.0 THEN 1 ELSE 0 END),
              SUM(CASE WHEN sharpe>=2.0 THEN 1 ELSE 0 END)
            FROM alpha_zoo WHERE {where}
            """
        ).fetchone()

    s["agg_all"] = _agg("1=1")
    s["agg_keep"] = _agg(f"NOT ({TRIPLE_NEG_SQL})")

    # [4] P1 池
    s["p1_total"] = cur.execute(f"SELECT COUNT(*) FROM alpha_zoo WHERE {P1_FILTER_SQL}").fetchone()[0]
    s["p1_junk"] = cur.execute(
        f"SELECT COUNT(*) FROM alpha_zoo WHERE {P1_FILTER_SQL} AND {TRIPLE_NEG_SQL}"
    ).fetchone()[0]

    # [5] 推送池
    s["push_total"] = cur.execute(f"SELECT COUNT(*) FROM alpha_zoo WHERE {PUSH_FILTER_SQL}").fetchone()[0]
    s["push_junk"] = cur.execute(
        f"SELECT COUNT(*) FROM alpha_zoo WHERE {PUSH_FILTER_SQL} AND {TRIPLE_NEG_SQL}"
    ).fetchone()[0]

    # [6] subtree_index 引用
    s["subtree_refs"] = cur.execute(
        f"""
        SELECT COUNT(DISTINCT s.entry_id), COUNT(s.entry_id)
        FROM subtree_index s
        JOIN alpha_zoo a ON a.id = s.entry_id
        WHERE {TRIPLE_NEG_SQL.replace('rank_ic', 'a.rank_ic').replace('sharpe', 'a.sharpe').replace('ic_ir', 'a.ic_ir')}
        """
    ).fetchone() if "entry_id" in _table_columns(cur, "subtree_index") else (0, 0)

    # [7] parent_id 子代
    s["parents_with_child"] = cur.execute(
        f"""
        SELECT COUNT(DISTINCT a.id)
        FROM alpha_zoo a
        JOIN alpha_zoo c ON c.parent_id = a.id
        WHERE a.rank_ic < 0 AND a.sharpe < 0 AND a.ic_ir < 0
        """
    ).fetchone()[0]

    # [8] 云端对账 (依赖 ROOT/output/cloud_inventory_latest.json)
    s["cloud_inventory_path"] = _resolve_cloud_inventory_path()
    if s["cloud_inventory_path"] is not None:
        with open(s["cloud_inventory_path"]) as f:
            cloud = json.load(f)
        cloud_factors = cloud.get("factors", [])
        cloud_exprs = {f.get("expression", "") for f in cloud_factors}
        cloud_active_exprs = {f.get("expression", "") for f in cloud_factors if f.get("status") == "active"}
        cloud_rejected_exprs = {f.get("expression", "") for f in cloud_factors if f.get("status") == "rejected"}

        local_209_exprs = {r[0] for r in cur.execute(
            f"SELECT expression FROM alpha_zoo WHERE {TRIPLE_NEG_SQL}"
        ).fetchall()}

        s["cloud_overlap"] = len(local_209_exprs & cloud_exprs)
        s["cloud_active_overlap"] = len(local_209_exprs & cloud_active_exprs)
        s["cloud_rejected_overlap"] = len(local_209_exprs & cloud_rejected_exprs)
        s["cloud_total"] = len(cloud_factors)
    else:
        s["cloud_overlap"] = s["cloud_active_overlap"] = s["cloud_rejected_overlap"] = s["cloud_total"] = 0

    # [9] 时间分布
    times = [r[0] for r in cur.execute(
        f"SELECT created_at FROM alpha_zoo WHERE {TRIPLE_NEG_SQL} "
        f"AND created_at IS NOT NULL AND created_at != ''"
    ).fetchall()]
    s["time_earliest"] = min(times) if times else None
    s["time_latest"] = max(times) if times else None
    s["time_by_month"] = dict(Counter(t[:7] for t in times if t and len(t) >= 7))

    # [10] 样例
    s["samples"] = cur.execute(
        f"""
        SELECT id, rank_ic, sharpe, ic_ir, source, stock_pool, expression
        FROM alpha_zoo WHERE {TRIPLE_NEG_SQL}
        ORDER BY rank_ic LIMIT 15
        """
    ).fetchall()

    # [11] 保留后最强
    s["keep_top"] = cur.execute(
        f"""
        SELECT rank_ic, sharpe, ic_ir, source, stock_pool, expression
        FROM alpha_zoo WHERE NOT ({TRIPLE_NEG_SQL})
        ORDER BY abs(rank_ic) DESC LIMIT 10
        """
    ).fetchall()

    # [12] WQ 统计
    wq_agg = cur.execute("""
        SELECT
            COUNT(*) FILTER (WHERE wq_submittable = 1  AND wq_sharpe != 0) AS wq_submitted,
            COUNT(*) FILTER (WHERE wq_sharpe >= 1.25)  AS wq_sharpe_ge_125,
            COUNT(*) FILTER (WHERE wq_sharpe >= 2.0)   AS wq_sharpe_ge_2,
            COUNT(*) FILTER (WHERE wq_sharpe > 0)       AS wq_sharpe_positive,
            AVG(CASE WHEN wq_sharpe != 0 THEN wq_sharpe END) AS wq_sharpe_avg,
            AVG(CASE WHEN wq_sharpe != 0 THEN wq_fitness END) AS wq_fitness_avg,
            COUNT(*) FILTER (WHERE cross_pool_pass = 1)  AS cp_passed,
            COUNT(*) FILTER (WHERE cross_pool_score > 0) AS cp_scored
        FROM alpha_zoo
    """).fetchone()
    s["wq_agg"] = {
        "submitted": wq_agg[0],
        "sharpe_ge_125": wq_agg[1],
        "sharpe_ge_2": wq_agg[2],
        "sharpe_positive": wq_agg[3],
        "sharpe_avg": round(float(wq_agg[4] or 0), 4),
        "fitness_avg": round(float(wq_agg[5] or 0), 4),
        "cp_passed": wq_agg[6],
        "cp_scored": wq_agg[7],
    }

    s["wq_by_rating"] = dict(cur.execute(
        "SELECT COALESCE(NULLIF(wq_rating,''), '(empty)'), COUNT(*) "
        "FROM alpha_zoo GROUP BY wq_rating ORDER BY COUNT(*) DESC"
    ).fetchall())

    s["wq_by_pool"] = dict(cur.execute(
        "SELECT COALESCE(NULLIF(wq_best_pool,''), '(none)'), COUNT(*) "
        "FROM alpha_zoo WHERE wq_best_pool != '' "
        "GROUP BY wq_best_pool ORDER BY COUNT(*) DESC"
    ).fetchall())

    s["cp_by_pool"] = dict(cur.execute(
        "SELECT stock_pool, COUNT(*) FROM alpha_zoo "
        "WHERE cross_pool_pass = 1 GROUP BY stock_pool ORDER BY COUNT(*) DESC"
    ).fetchall())

    s["wq_submit_by_pool"] = dict(cur.execute(
        "SELECT stock_pool, COUNT(*) FROM alpha_zoo "
        "WHERE wq_submittable = 1 GROUP BY stock_pool ORDER BY COUNT(*) DESC"
    ).fetchall())

    # WQ 本地 Sharpe 相关系数 (pairwise)
    pairs = cur.execute(
        "SELECT sharpe, wq_sharpe FROM alpha_zoo "
        "WHERE wq_sharpe != 0 AND wq_sharpe IS NOT NULL"
    ).fetchall()
    if len(pairs) >= 3:
        import math
        n = len(pairs)
        sx = sy = sxy = sx2 = sy2 = 0.0
        for x, y in pairs:
            sx += x; sy += y; sxy += x*y; sx2 += x*x; sy2 += y*y
        denom = math.sqrt((n*sx2 - sx*sx)*(n*sy2 - sy*sy))
        s["wq_local_sharpe_corr"] = round((n*sxy - sx*sy) / denom, 4) if denom else 0.0
    else:
        s["wq_local_sharpe_corr"] = 0.0

    return s


def _resolve_cloud_inventory_path() -> Path | None:
    """定位项目根目录下 output/cloud_inventory_latest.json。

    行为与 cleanup_alpha_zoo.py 一致：直接取 ROOT/output/。
    若文件不存在返回 None。
    """
    # 项目根 = 本文件父级的父级 (quantgpt/engine/zoo_stats.py → engine → quantgpt → ROOT)
    root = Path(__file__).resolve().parents[2]
    p = root / "output" / "cloud_inventory_latest.json"
    return p if p.exists() else None


# ═══════════════════════════════════════════════════════════════════════
# 2. compute_grade_from_row
# ═══════════════════════════════════════════════════════════════════════


def compute_grade_from_row(row: Any) -> str:
    """从 DB 行 (sqlite3.Row / dict / pandas.Series) 算 A/B/C/D/E。

    等价于 scripts/analyze_alpha_zoo_stats.py:_grade_proxy 旧实现 (L143-222)：
    - metric_path != 'full' → 直接 'E' (与 AlphaZoo.aggregate_score 短路一致)
    - 池子权重：本模块 POOL_WEIGHTS.get(pool, _default)
    - overfitting = clip(llm_overfitting_score/100, 0, 1)
    - sharpe_score = clip((sharpe+1)/4, 0, 1)
    - robustness  = ic_stability (缺省 0.25) + coverage penalty (n_stocks<50 / n_dates<60 各 -0.02)
    - 加分: wq_submittable +0.08 / wq_status in (pass|submitted|oos_stable) +0.03
    - 加分: expression 含 'indneutralize' +0.03
    - 调节: turnover ∈ [0.01, 0.70] +0.02 / 不在区间且非零 -0.08
    - 惩罚: max_industry_weight > 0.4 时按比例扣 (最高 -0.08)
    - 终值 clip 到 [0, 1] → 字母 (与 quantgpt/engine/_main.py:358 _grade 一致)

    不调 simulate_wq_tests() / _wq_compat_adjustment() —— 那些需要 live AlphaEntry
    与 percentile_ranks 实例化；本函数专为 read-only DB row 设计。
    """
    if (row.get("metric_path") or "") != "full":
        return "E"

    pool = (row.get("stock_pool") or "").lower()
    weights = POOL_WEIGHTS.get(pool, POOL_WEIGHTS["_default"])

    eff = float(row.get("percentile_effectiveness") or 0.0)
    stab = float(row.get("percentile_stability") or 0.0)
    turnover = float(row.get("percentile_turnover") or 0.0)
    diversity = float(row.get("percentile_diversity") or 0.0)

    ors_raw = row.get("llm_overfitting_score")
    ors = max(0.0, min(1.0, (float(ors_raw) if ors_raw is not None else 50.0) / 100.0))

    sharpe_raw = row.get("sharpe")
    sharpe = float(sharpe_raw) if sharpe_raw is not None else 0.0
    sharpe_score = max(0.0, min(1.0, (sharpe + 1.0) / 4.0))

    stab_raw = row.get("ic_stability")
    robustness = float(stab_raw) if stab_raw is not None else 0.25
    robustness = max(0.0, min(1.0, robustness))
    n_stocks = int(row.get("n_stocks_evaluated") or 0)
    n_dates = int(row.get("n_dates_evaluated") or 0)
    coverage_penalty = 0.0
    if n_stocks < 50:
        coverage_penalty -= 0.02
    if n_dates < 60:
        coverage_penalty -= 0.02

    score = (
        weights["effectiveness"] * eff
        + weights["stability"] * stab
        + weights["turnover"] * turnover
        + weights["diversity"] * diversity
        + weights["overfitting"] * (1.0 - ors)
        + weights["sharpe"] * sharpe_score
        + weights["robustness"] * robustness
        + coverage_penalty
    )

    # P2: WQ simulated pass bonus (proxy).
    wq_submittable = int(row.get("wq_submittable") or 0)
    wq_status = (row.get("wq_status") or "").lower()
    if wq_submittable:
        score += 0.08
    elif wq_status in ("pass", "submitted", "oos_stable"):
        score += 0.03

    # P3: indneutralize bonus.
    expr_lower = (row.get("expression") or "").lower()
    if "indneutralize" in expr_lower:
        score += 0.03

    # WQ compatibility turnover band (proxy).
    to = float(row.get("turnover") or 0.0)
    if 0.01 <= to <= 0.70:
        score += 0.02
    elif 0.0 < to < 0.01 or to > 0.70:
        score -= 0.08

    # Industry concentration penalty.
    max_ind = float(row.get("max_industry_weight") or 0.0)
    if max_ind > 0.4:
        score -= 0.08 * min((max_ind - 0.4) / 0.3, 1.0)

    score = max(0.0, min(1.0, score))

    # _grade() thresholds (与 quantgpt/engine/_main.py:358 一致)
    if score >= 0.80: return "A"
    if score >= 0.60: return "B"
    if score >= 0.40: return "C"
    if score >= 0.20: return "D"
    return "E"


# ═══════════════════════════════════════════════════════════════════════
# 3. evaluate_with_regime_splits
# ═══════════════════════════════════════════════════════════════════════


def evaluate_with_regime_splits(
    evaluator_factory: Callable[..., Any],
    expression: str,
    *,
    pool: str,
    start: str,
    end: str,
    horizons: list[int],
) -> dict:
    """在 pre/post-924 + 最近 6 个 calendar quarter 切片上跑 Evaluator。

    body 逻辑搬自 scripts/hypothesis_test.py:110-177 (compute_regime_splits)。
    evaluator_factory 解耦 DataProvider：
        factory(pool, start, end, horizon) -> Evaluator-like 对象
        (需要 .evaluate(formula=..., zoo=None, llm_client=None,
                        stock_pool=..., horizon=..., force_oos=False))

    返回 dict: {splits, total_splits, positive_splits, consistency, overall_rank_ic}
    """
    all_start = _dt.strptime(start, "%Y-%m-%d")
    all_end = _dt.strptime(end, "%Y-%m-%d")
    mid_924 = _dt(2024, 9, 24)

    splits = []

    # pre/post 924 (if applicable)
    if all_start < mid_924 < all_end:
        splits.append(("pre_924", start, "2024-09-23"))
        splits.append(("post_924", "2024-09-24", end))

    # by calendar quarter (last 4 quarters)
    for yr in range(all_end.year - 1, all_end.year + 1):
        for q_start_month, q_label in [(1, "Q1"), (4, "Q2"), (7, "Q3"), (10, "Q4")]:
            q_start = f"{yr}-{q_start_month:02d}-01"
            if q_start_month < 10:
                last_day = calendar.monthrange(yr, q_start_month + 2)[1]
                q_end = f"{yr}-{q_start_month+2:02d}-{last_day:02d}"
            else:
                q_end = f"{yr}-12-31"
            if _dt.strptime(q_start, "%Y-%m-%d") >= all_start and _dt.strptime(q_end, "%Y-%m-%d") <= all_end:
                splits.append((f"{yr}{q_label}", q_start, q_end))

    # Limit to most recent 6 splits to keep runtime manageable
    splits = splits[-6:]

    if len(splits) < 2:
        splits = [("full", start, end)]

    results = {}
    for label, s, e in splits:
        try:
            ev = evaluator_factory(pool, s, e, horizons[0])
            entry = ev.evaluate(formula=expression, zoo=None, llm_client=None,
                                stock_pool=pool, horizon=horizons[0], force_oos=False)
            m = entry.metrics
            results[label] = {
                "rank_ic": round(m.get("rank_ic", 0) or 0, 5),
                "ic_ir": round(m.get("ic_ir", 0) or 0, 4),
                "sharpe": round(m.get("sharpe", 0) or 0, 3),
                "turnover": round(m.get("turnover", 0) or 0, 4),
                "n_dates": m.get("n_dates_evaluated", 0),
            }
        except Exception as exc:  # noqa: BLE001 — 与旧实现行为一致：单切片失败不阻断其它切片
            results[label] = {"error": str(exc)[:100]}

    # Compute stability
    valid_ics = [r["rank_ic"] for r in results.values() if "rank_ic" in r]
    if len(valid_ics) >= 2:
        positive = sum(1 for ic in valid_ics if ic > 0)
        consistency = positive / len(valid_ics)
    else:
        consistency = 1.0 if len(valid_ics) == 1 else 0.0

    return {
        "splits": results,
        "total_splits": len(results),
        "positive_splits": sum(1 for r in results.values() if r.get("rank_ic", 0) > 0),
        "consistency": round(consistency, 3),
        "overall_rank_ic": round(sum(valid_ics) / max(len(valid_ics), 1), 5) if valid_ics else 0,
    }
