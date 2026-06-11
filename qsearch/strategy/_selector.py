"""选择器 — 基于多样性 + 相关性精选不相关因子组合。

用法:
    from qsearch.strategy import select_diverse, screen_candidates

    results = run_mining(factors, pool="csi500")
    good = screen_candidates(results)
    portfolio = select_diverse(good, max_count=10)
"""
from __future__ import annotations

import json
import os
from typing import Any


def screen_candidates(
    results: list[dict | Any],
    min_grade: str = "B",
) -> list[dict]:
    """从结果中筛选评分 >= min_grade 的候选因子。

    Args:
        results: run_mining 返回的结果列表 (MiningResult 或 dict)
        min_grade: 最低评分等级

    Returns:
        dict 格式的结果列表 (含 keys: name, expression, rank_ic, sharpe, ...)
    """
    def _get(r, key):
        if isinstance(r, dict):
            return r.get(key, "")
        return getattr(r, key, "")

    def _grade_ord(g: str) -> int:
        order = {"A+": 0, "A": 1, "B": 2, "C": 3, "C (low)": 3, "D": 4, "D (mock)": 4}
        base = g.split()[0] if " " in g else g
        return order.get(base, 99)

    target_ord = _grade_ord(min_grade)
    candidates = []
    for r in results:
        g = _get(r, "grade")
        if _grade_ord(g) <= target_ord:
            candidates.append(_to_dict(r))
    return candidates


def select_diverse(
    candidates: list[dict],
    max_count: int = 10,
    max_overlap: float = 0.5,
    sort_key: str = "sharpe",
) -> list[dict]:
    """贪心选取不相关因子 (基于算子/字段重叠度)。

    Args:
        candidates: 候选因子列表 (dict 格式)
        max_count: 最大选取数
        max_overlap: 最大字段+算子重叠度 (0-1)
        sort_key: 排序依据字段

    Returns:
        精选后的因子列表
    """
    if not candidates:
        return []

    # 去重
    seen = set()
    unique = []
    for r in candidates:
        if r["name"] not in seen:
            seen.add(r["name"])
            unique.append(r)

    # 按评分排序
    unique.sort(
        key=lambda r: -(abs(r.get(sort_key, 0) or 0) + abs(r.get("rank_ic", 0) or 0) * 10)
    )

    selected = []
    selected_sigs = []
    for r in unique:
        ops = set(r.get("operators", []))
        fields = set(r.get("fields", []))
        diverse = True
        for so, sf in selected_sigs:
            oo = len(ops & so) / max(len(ops | so), 1)
            fo = len(fields & sf) / max(len(fields | sf), 1)
            if (oo + fo) / 2 > max_overlap:
                diverse = False
                break
        if diverse:
            selected.append(r)
            selected_sigs.append((ops, fields))
            if len(selected) >= max_count:
                break

    # 补足
    if len(selected) < max_count:
        for r in unique:
            if r not in selected:
                selected.append(r)
                if len(selected) >= max_count:
                    break

    return selected


def merge_portfolio(
    existing_path: str,
    new_results: list[dict | Any],
    output_path: str | None = None,
    max_count: int = 10,
) -> list[dict]:
    """合并新发现因子到现有投组。

    Args:
        existing_path: 现有投组 JSON 路径
        new_results: 新挖掘结果
        output_path: 合并后保存路径 (None=覆盖 existing_path)
        max_count: 最大因子数

    Returns:
        合并后的精选因子列表
    """
    pool = []
    seen_names = set()

    # 加载现有投组
    if os.path.exists(existing_path):
        with open(existing_path) as f:
            data = json.load(f)
        pool = list(data.get("factors", []))
        seen_names = {r["name"] for r in pool}

    # 添加新结果
    new_added = 0
    for r in new_results:
        r_dict = _to_dict(r)
        if r_dict["name"] not in seen_names:
            seen_names.add(r_dict["name"])
            pool.append(r_dict)
            new_added += 1

    # 排序 + 选不相关
    pool.sort(key=lambda r: -(abs(r.get("sharpe", 0) or 0) + abs(r.get("rank_ic", 0) or 0) * 10))
    selected = select_diverse(pool, max_count=max_count)

    # 标记新因子
    for r in selected:
        if r["name"] in {x["name"] for x in new_results}:
            r["source"] = r.get("source", "") + " (NEW)"

    # 保存
    save_path = output_path or existing_path
    with open(save_path, "w") as f:
        json.dump({
            "metadata": {
                "total_candidates": len(pool),
                "selected_uncorrelated": len(selected),
                "new_added": new_added,
                "method": "field_diversity_selection",
            },
            "factors": selected,
        }, f, indent=2, ensure_ascii=False, default=str)

    print(f"\n  Portfolio merge: {new_added} new, {len(selected)} selected")
    for k, r in enumerate(selected, 1):
        marker = " <<< NEW" if "(NEW)" in r.get("source", "") else ""
        print(f"  {k:>2}. {r['name']:<28} sharpe={r.get('sharpe',0):+.3f}  fields={set(r.get('fields',[]))}  grade={r['grade']}{marker}")

    return selected


def _to_dict(r) -> dict:
    """将 MiningResult 或 dict 统一转为 dict。"""
    if isinstance(r, dict):
        return r
    return {
        "name": r.name,
        "expression": r.expression,
        "grade": r.grade,
        "rank_ic": r.rank_ic,
        "sharpe": r.sharpe,
        "turnover": r.turnover,
        "annual_return": r.annual_return,
        "max_drawdown": r.max_drawdown,
        "ic_half_life": r.ic_half_life,
        "ic_stability": r.ic_stability,
        "metric_path": r.metric_path,
        "operators": r.operators,
        "fields": r.fields,
        "family": r.family,
        "eval_time": r.eval_time,
        "source": r.source,
    }
