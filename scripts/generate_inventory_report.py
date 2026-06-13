"""generate_inventory_report.py — 生成因子库存报告 (FACTOR_INVENTORY.md)。

用法:
    python scripts/generate_inventory_report.py [--db-path governor.db] [--output FACTOR_INVENTORY.md]
"""

import argparse
import os
import sys
from datetime import datetime


def generate_report(db_path: str = "governor.db", output_path: str = "FACTOR_INVENTORY.md") -> str:
    """从 governor.db 读取因子分层数据，生成 Markdown 报告。"""
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from qsearch.strategy._tier import DBTierQuery

    query = DBTierQuery(db_path)
    summary = query.summary()

    lines = []
    lines.append("# 因子库存报告 (FACTOR_INVENTORY)")
    lines.append("")
    lines.append(f"生成时间: {datetime.now().isoformat()}")
    lines.append("")
    lines.append("## 分层总览")
    lines.append("")
    lines.append(f"| 层级 | 数量 | 占比 | 说明 |")
    lines.append(f"|------|------|------|------|")
    lines.append(f"| L1 生产 | {summary.get('L1', 0)} | {summary.get('L1', 0)/max(summary['total'],1)*100:.1f}% | 实盘在用，持续监控 |")
    lines.append(f"| L2 候选 | {summary.get('L2', 0)} | {summary.get('L2', 0)/max(summary['total'],1)*100:.1f}% | 跨池验证通过，可升级 |")
    lines.append(f"| L3 观察 | {summary.get('L3', 0)} | {summary.get('L3', 0)/max(summary['total'],1)*100:.1f}% | 有初步信号，需进一步验证 |")
    lines.append(f"| L4 库存 | {summary.get('L4', 0)} | {summary.get('L4', 0)/max(summary['total'],1)*100:.1f}% | 定义存在但未评估/已失效 |")
    lines.append(f"| DEPRECATED | {summary.get('DEPRECATED', 0)} | {summary.get('DEPRECATED', 0)/max(summary['total'],1)*100:.1f}% | 确认有害，不再评估 |")
    lines.append(f"| **合计** | **{summary['total']}** | **100%** | |")
    lines.append("")

    # L1 详情
    l1 = query.get_factors(tier="L1")
    lines.append("## L1 生产因子")
    lines.append("")
    if l1:
        lines.append("| 名称 | 风格 | 家族 | 表达式 |")
        lines.append("|------|------|------|--------|")
        for f in l1:
            expr_short = f["expression"][:60] + "..." if len(f["expression"]) > 60 else f["expression"]
            lines.append(f"| {f['name']} | {f['style']} | {f['family']} | `{expr_short}` |")
    else:
        lines.append("(暂无)")
    lines.append("")

    # L2 详情
    l2 = query.get_factors(tier="L2")
    lines.append("## L2 候选因子")
    lines.append("")
    if l2:
        lines.append("| 名称 | 风格 | 家族 | Sharpe | IC | 表达式 |")
        lines.append("|------|------|------|--------|------|--------|")
        for f in l2:
            expr_short = f["expression"][:50] + "..." if len(f["expression"]) > 50 else f["expression"]
            lines.append(f"| {f['name']} | {f['style']} | {f['family']} | {f['best_sharpe']:+.3f} | {f['best_ic']:+.5f} | `{expr_short}` |")
    else:
        lines.append("(暂无)")
    lines.append("")

    # L3 详情 (只显示前 30)
    l3 = query.get_factors(tier="L3", limit=30)
    lines.append("## L3 观察因子 (Top 30)")
    lines.append("")
    if l3:
        lines.append("| 名称 | 风格 | 家族 | 表达式 |")
        lines.append("|------|------|------|--------|")
        for f in l3:
            expr_short = f["expression"][:50] + "..." if len(f["expression"]) > 50 else f["expression"]
            lines.append(f"| {f['name']} | {f['style']} | {f['family']} | `{expr_short}` |")
    lines.append("")

    # DEPRECATED
    deprecated = query.get_factors(tier="DEPRECATED")
    lines.append("## DEPRECATED 因子")
    lines.append("")
    if deprecated:
        lines.append("| 名称 | 来源 | 表达式 |")
        lines.append("|------|------|--------|")
        for f in deprecated:
            expr_short = f["expression"][:50] + "..." if len(f["expression"]) > 50 else f["expression"]
            lines.append(f"| {f['name']} | {f['source_file']} | `{expr_short}` |")
    else:
        lines.append("(暂无)")
    lines.append("")

    # 风格分布
    lines.append("## 风格分布")
    lines.append("")
    styles = ["value", "momentum", "quality", "lowvol", "size", "growth", "tech", "crossasset"]
    lines.append("| 风格 | L1 | L2 | L3 | L4 | DEPRECATED | 合计 |")
    lines.append("|------|----|----|----|----|------------|------|")
    for style in styles:
        by_tier = {}
        for tier in ["L1", "L2", "L3", "L4", "DEPRECATED"]:
            factors = query.get_factors(tier=tier, style=style, limit=10000)
            by_tier[tier] = len(factors)
        total = sum(by_tier.values())
        lines.append(f"| {style} | {by_tier['L1']} | {by_tier['L2']} | {by_tier['L3']} | {by_tier['L4']} | {by_tier['DEPRECATED']} | {total} |")
    lines.append("")

    # 晋升/降级阈值
    lines.append("## 晋升/降级阈值")
    lines.append("")
    lines.append("| 方向 | 条件 |")
    lines.append("|------|------|")
    lines.append("| L4→L3 | 任一 pool full 评估，Sharpe ≥ 0.3 或 |IC| ≥ 0.02 |")
    lines.append("| L3→L2 | 3+ pool 验证，Sharpe ≥ 0.5，跨池 std < 0.3，TO < 0.5 |")
    lines.append("| L2→L1 | 60 天 IC half-life > 20，3+ regime 有效，conviction > 0.6 |")
    lines.append("| L1→L2 | IC 连续 20 天衰减或 conviction < 0.3 |")
    lines.append("| L2→L3 | 跨池 Sharpe 降至 < 0.3 或 turnover 飙升 |")
    lines.append("| L3→L4 | 连续 60 天无 positive 信号或 Sharpe < 0 |")
    lines.append("| 任何→DEPRECATED | 确认有害（Sharpe < -0.3）或 IC 持续为负 |")
    lines.append("")

    report = "\n".join(lines)

    with open(output_path, "w") as f:
        f.write(report)

    print(f"Inventory report written to {output_path}")
    query.close()
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Generate factor inventory report")
    parser.add_argument("--db-path", default="governor.db")
    parser.add_argument("--output", default="FACTOR_INVENTORY.md")
    args = parser.parse_args()
    generate_report(args.db_path, args.output)


if __name__ == "__main__":
    main()
