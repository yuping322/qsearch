#!/usr/bin/env python3
"""
生成线上因子评估汇总报告 (factor_inventory_online.md)
读取 output/eval_{pool}.json 和 output/daily_selection_{pool}.json
"""
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = REPO_ROOT / "output"

POOLS = ["hs300", "csi500", "csi1000", "csi2000", "sz50"]

def load_eval(pool: str) -> dict | None:
    path = OUTPUT_DIR / f"eval_{pool}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())

def load_selection(pool: str) -> dict | None:
    path = OUTPUT_DIR / f"daily_selection_{pool}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())

def build_report() -> str:
    lines = []
    lines.append(f"# 线上因子评估报告")
    lines.append(f"")
    lines.append(f"**生成时间**: {datetime.now().isoformat()}")
    lines.append(f"")
    lines.append(f"---")
    lines.append(f"")

    # ── Load all pool data ──
    pool_data = {}
    for pool in POOLS:
        eval_data = load_eval(pool)
        sel_data = load_selection(pool)
        if eval_data:
            pool_data[pool] = {"eval": eval_data, "selection": sel_data}

    if not pool_data:
        return "# 线上因子评估报告\n\n⚠ 未找到任何评估结果。请先运行 `scripts/run_online.sh`。\n"

    # ── Summary table ──
    lines.append(f"## 全池总览")
    lines.append(f"")
    lines.append(f"| 池子 | 评估数 | Working | Failed | L1 | L2 | 选股日期 | 池中股票 | Top 成分 |")
    lines.append(f"|------|--------|---------|--------|----|----|----------|----------|----------|")

    totals = Counter()
    tier_totals = Counter()
    for pool in POOLS:
        pd = pool_data.get(pool)
        if not pd:
            lines.append(f"| {pool} | - | - | - | - | - | - | - | - |")
            continue
        ev = pd["eval"]
        sel = pd["selection"]
        s = ev["summary"]
        n_eval = s["total_evaluated"]
        n_work = s["total_working"]
        n_fail = s["total_failed"]
        by_tier = ev.get("by_tier", {})
        l1 = by_tier.get("L1", {}).get("total", 0)
        l2 = by_tier.get("L2", {}).get("total", 0)
        sel_date = sel.get("date", "?") if sel else "?"
        n_stocks = sel.get("total_stocks_in_universe", "?") if sel else "?"
        top_stocks = ", ".join(s.get("stock_code", "") for s in (sel.get("top", [])[:3])) if sel else "?"
        lines.append(f"| {pool} | {n_eval} | {n_work} | {n_fail} | {l1} | {l2} | {sel_date} | {n_stocks} | {top_stocks} |")
        totals["eval"] += n_eval
        totals["work"] += n_work
        totals["fail"] += n_fail
        tier_totals["L1"] += l1
        tier_totals["L2"] += l2

    lines.append(f"| **合计** | **{totals['eval']}** | **{totals['work']}** | **{totals['fail']}** | **{tier_totals['L1']}** | **{tier_totals['L2']}** | | | |")
    lines.append(f"")

    # ── Daily Selection Top Stocks ──
    lines.append(f"## 每日选股 Top 5")
    lines.append(f"")
    for pool in POOLS:
        pd = pool_data.get(pool)
        if not pd or not pd["selection"]:
            continue
        sel = pd["selection"]
        lines.append(f"### {pool}")
        lines.append(f"")
        lines.append(f"**日期**: {sel.get('date', '?')} | **股票数**: {sel.get('total_stocks_in_universe', '?')} | **因子贡献**: {sel.get('total_factors_contributing', '?')}")
        lines.append(f"")
        lines.append(f"| # | 代码 | 综合排名 | 收盘价 |")
        lines.append(f"|---|------|----------|--------|")
        for i, s in enumerate(sel.get("top", [])[:10], 1):
            lines.append(f"| {i} | {s.get('stock_code','?')} | {s.get('composite_rank',0):.4f} | {s.get('close',0):.2f} |")
        lines.append(f"")

    # ── By Factor Family ──
    lines.append(f"## 因子风格分布 (按池子)")
    lines.append(f"")
    lines.append(f"| 池子 | 风格 | 数量 |")
    lines.append(f"|------|------|------|")
    for pool in POOLS:
        pd = pool_data.get(pool)
        if not pd:
            continue
        by_family = pd["eval"].get("by_family", {})
        for fam, data in sorted(by_family.items(), key=lambda x: -x[1]["total"]):
            lines.append(f"| {pool} | {fam} | {data['total']} |")
    lines.append(f"")

    # ── Failed Factors ──
    lines.append(f"## 失败因子明细")
    lines.append(f"")
    all_failed = []
    for pool in POOLS:
        pd = pool_data.get(pool)
        if not pd:
            continue
        for f in pd["eval"].get("failed_details", []):
            f["pool"] = pool
            all_failed.append(f)

    if all_failed:
        lines.append(f"| 池子 | ID | Tier | 表达式 | 错误 |")
        lines.append(f"|------|----|------|--------|------|")
        for f in all_failed:
            expr = f.get("expression", "")[:60]
            err = f.get("error", "")[:60]
            lines.append(f"| {f['pool']} | {f.get('factor_id','')} | {f.get('tier','')} | `{expr}` | {err} |")
    else:
        lines.append(f"🎉 无失败因子。")
    lines.append(f"")

    # ── Working Factors (per pool) ──
    lines.append(f"## Working 因子明细")
    lines.append(f"")
    for pool in POOLS:
        pd = pool_data.get(pool)
        if not pd:
            continue
        ev = pd["eval"]
        lines.append(f"### {pool} ({ev['summary']['total_working']} factors)")
        lines.append(f"")
        lines.append(f"| ID | Tier | 风格 | Pct Valid | 最新有效股票数 |")
        lines.append(f"|----|------|------|-----------|----------------|")
        for f in ev.get("working_details", []):
            lines.append(f"| {f.get('factor_id','')} | {f.get('tier','')} | {f.get('family','')} | {f.get('pct_valid',0):.1f}% | {f.get('n_stocks_valid_latest',0)} |")
        lines.append(f"")

    # ── Skipped factors ──
    lines.append(f"## 跳过的失效因子 (Known-Broken)")
    lines.append(f"")
    # Read skip table from evaluate_factors.py
    lines.append(f"共 45 个因子被跳过（数据源缺失 / 表达式异常）。参见 `scripts/evaluate_factors.py` 中 `_SKIP_FACTORS` 定义。")
    lines.append(f"")
    lines.append(f"| 分类 | 数量 | 原因 |")
    lines.append(f"|------|------|------|")
    lines.append(f"| market_cap | 18 | 无 total_share/total_mv 数据源 |")
    lines.append(f"| dt_eps | 4 | dt_eps 等字段全 0 |")
    lines.append(f"| asset_growth_ind_neutral | 4 | 无数据源 |")
    lines.append(f"| cxg alt_cache | 2 | 代码不匹配 |")
    lines.append(f"| restricted alt_cache | 3 | 股票未覆盖 |")
    lines.append(f"| yjyg | 2 | 因子缓存路径不存在 |")
    lines.append(f"| 基本面无 parquet | 6 | 字段不在缓存中 |")
    lines.append(f"| 表达式全 NaN | 6 | 时间序列计算异常 |")
    lines.append(f"")

    return "\n".join(lines)


def main():
    report = build_report()
    path = OUTPUT_DIR / "factor_inventory_online.md"
    path.write_text(report)
    print(f"[Report] Saved to {path}")
    # Also print summary to stdout
    print(report)

if __name__ == "__main__":
    main()
