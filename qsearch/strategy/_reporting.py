"""报表工具 — 打印摘要表格 + 保存 JSON + 导出 YAML。"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from typing import Any

logger = logging.getLogger(__name__)


def _get(obj, key: str, default=None):
    """Safe access for both MiningResult objects and dicts."""
    return getattr(obj, key, default) if not isinstance(obj, dict) else obj.get(key, default)


def print_progress(
    idx: int,
    total: int,
    name: str,
    expr: str,
    *,
    rank_ic: float = 0,
    ic_ir: float = 0,
    sharpe: float = 0,
    turnover: float = 0,
    grade: str = "",
    elapsed: float = 0,
    error: str | None = None,
) -> None:
    """打印单条因子的评估进度 (原样复刻 batch_mine 的输出格式)。"""
    if error:
        print(f"  [{idx:>2}/{total}] {name:<24} {expr[:55]}")
        print(f"       \u2716 {error} ({elapsed:.0f}s)")
        return

    marker = " <<<<<" if grade in ("A+", "A") else ""
    print(f"  [{idx:>2}/{total}] {name:<24} {expr[:55]}", end=" ")
    print(f"       ic={rank_ic:+.5f}  ir={ic_ir:+.4f}  sharpe={sharpe:+.3f}  "
          f"to={turnover:.3f}  [{grade}]{marker}  ({elapsed:.0f}s)")


def print_summary(
    results: list[dict],
    label: str = "",
    top_k: int | None = None,
) -> None:
    """打印评估结果摘要。"""
    aplus = [r for r in results if _get(r, "grade", "") in ("A+", "A")]
    b_plus = [r for r in results if _get(r, "grade", "") == "B"]
    failed = [r for r in results if _get(r, "grade", "") == "FAIL"]

    title = f" {label} " if label else " "
    sep = "=" * 70
    print(f"\n{sep}")
    print(f"  Results{title}{'=' * (58 - len(title))}")
    print(f"  Total: {len(results)}  A/A+: {len(aplus)}  B: {len(b_plus)}  FAIL: {len(failed)}")
    print(sep)

    candidates = aplus + b_plus
    if not candidates:
        print("  (no candidates)")
        return

    show = candidates[:top_k] if top_k else candidates
    for i, r in enumerate(show, 1):
        fields = _get(r, "fields", [])
        if isinstance(fields, (list, set)):
            fields = set(fields)
        grade = _get(r, "grade", "")
        marker = " <<<" if grade in ("A+", "A") else ""
        print(f"  {i:>2}. {_get(r, 'name', '?'):<28} "
              f"ic={_get(r, 'rank_ic', 0):+.5f}  "
              f"sharpe={_get(r, 'sharpe', 0):+.3f}  "
              f"to={_get(r, 'turnover', 1.0):.3f}  "
              f"fields={fields}  "
              f"[{grade}]{marker}")


def save_json(
    results: list[dict],
    output_path: str,
    metadata: dict | None = None,
) -> str:
    """保存结果到 JSON 文件。

    Returns:
        实际写入的文件路径。
    """
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    payload: dict[str, Any] = {
        "generated_at": datetime.now().isoformat(),
        "total": len(results),
        "aplus_count": len([r for r in results if _get(r, "grade", "") in ("A+", "A")]),
        "results": results,
    }
    if metadata:
        payload["metadata"] = metadata

    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=str)

    logger.info(f"Saved {len(results)} results to {output_path}")
    return output_path


def registry_summary(registry) -> None:
    """打印注册表概览报告。"""
    s = registry.summary()
    sep = "=" * 60
    print(f"\n{sep}")
    print(f"  注册表报告")
    print(f"{sep}")
    print(f"  总评估记录: {s['total_entries']}")
    print(f"\n  评分分布:")
    for grade, count in s["grade_counts"].items():
        print(f"    {grade:>4}: {count}")
    print(f"\n  Pool 分布:")
    for pool, count in s["pool_counts"].items():
        print(f"    {pool}: {count}")
    if s["group_counts"]:
        print(f"\n  主题分布:")
        for group, count in s["group_counts"].items():
            print(f"    {group}: {count}")
    print(sep)

    cov = registry.coverage()
    top = [c for c in cov if c["grade"] in ("A+", "A", "B")]
    print(f"\n  最新 A/A+/B 因子 ({len(top)} 条):")
    for c in top[:20]:
        print(f"    {c['name']:<28} {c['config']:<18} ic={c['rank_ic']:+.5f}  sharpe={c['sharpe']:+.3f}  [{c['grade']}]")
    if len(top) > 20:
        print(f"    ... 还有 {len(top) - 20} 条")


def registry_history(registry, factor_name: str) -> None:
    """打印某个因子的所有历史评估记录。"""
    entries = registry.history(factor_name)
    if not entries:
        print(f"  因子 '{factor_name}' 无历史记录")
        return
    sep = "=" * 60
    print(f"\n{sep}")
    print(f"  因子历史: {factor_name}")
    print(f"{sep}")
    print(f"  {'Pool':<12} {'Horizon':>8} {'Grade':>6} {'Rank IC':>10} {'Sharpe':>8} {'Last Run':<20}")
    print(f"  {'-'*12} {'-'*8} {'-'*6} {'-'*10} {'-'*8} {'-'*20}")
    for e in entries:
        print(f"  {e.pool:<12} {e.horizon:>8} {e.grade:>6} {e.rank_ic:>+10.5f} {e.sharpe:>+8.3f} {e.last_run:<20}")


def export_yaml(
    registry,
    output_path: str,
    *,
    merge_existing: str | None = None,
    dry_run: bool = False,
) -> str:
    """从注册表导出因子到 YAML 文件。

    只包含 name + expr + group，没有 description/tags。
    导出的 YAML 可直接用作 strategies/factors.yaml 输入。

    Args:
        registry: FactorRegistry 实例
        output_path: YAML 输出路径
        merge_existing: 可选，现有 YAML 路径。合并其分组结构，保留未入库因子。
        dry_run: 仅打印不写入

    Returns:
        实际写入的文件路径
    """
    factor_map: dict[str, dict] = {}
    for entries in registry._entries.values():
        if not entries:
            continue
        latest = entries[-1]
        if latest.name not in factor_map:
            factor_map[latest.name] = {
                "name": latest.name,
                "expr": latest.expr,
                "group": latest.group or "uncategorized",
            }

    if merge_existing and os.path.exists(merge_existing):
        try:
            import yaml as _yaml
            with open(merge_existing) as f:
                existing = _yaml.safe_load(f)
            for g in existing.get("groups", []):
                gname = g.get("name", "uncategorized")
                for factor in g.get("factors", []):
                    name = factor.get("name", "")
                    if name and name not in factor_map:
                        factor_map[name] = {
                            "name": name,
                            "expr": factor.get("expr", ""),
                            "group": gname,
                        }
        except Exception as e:
            logger.warning(f"merge_existing 失败: {e}")

    groups_dict: dict[str, list[dict]] = {}
    group_order: list[str] = []
    if merge_existing and os.path.exists(merge_existing):
        try:
            import yaml as _yaml
            with open(merge_existing) as f:
                existing = _yaml.safe_load(f)
            for g in existing.get("groups", []):
                gname = g.get("name", "uncategorized")
                if gname not in group_order:
                    group_order.append(gname)
        except Exception:
            pass

    for f_data in factor_map.values():
        gname = f_data["group"]
        if gname not in groups_dict:
            groups_dict[gname] = []
            if gname not in group_order:
                group_order.append(gname)
        groups_dict[gname].append({"name": f_data["name"], "expr": f_data["expr"]})

    groups_yaml = []
    for gname in group_order:
        if gname in groups_dict and groups_dict[gname]:
            groups_yaml.append({"name": gname, "factors": groups_dict[gname]})

    total = sum(len(g["factors"]) for g in groups_yaml)

    lines = [
        "# Auto-generated by export_yaml()",
        "# Only name + expr + group",
        f"# Total factors: {total}",
        "",
    ]
    lines.append("groups:")
    for g in groups_yaml:
        lines.append("- name: " + g["name"])
        lines.append("  factors:")
        for f in g["factors"]:
            lines.append("  - name: " + f["name"])
            escaped = f["expr"].replace('"', '\\"')
            lines.append('    expr: "' + escaped + '"')
    lines.append("")

    text = "\n".join(lines)

    if dry_run:
        print(f"  [YAML dry-run] {total} factors -> {output_path}")
        return ""

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        f.write(text)

    print(f"  [YAML] {total} factors -> {output_path}")
    return output_path
