#!/usr/bin/env python3
"""
Methodology → Pipeline 桥接器

三步工作流：
  1. Methodology 决策链（研究方向 → 搜索策略 → 评估阶段 → 组合参数）
  2. 方法论输出 → 推荐 pipeline runner CLI 命令
  3. (可选) 展示已有因子挖掘结果

用法:
    python methodology_to_pipeline.py                             # 方法论报告 + 推荐命令
    python methodology_to_pipeline.py --direction "动量反转"       # 其他研究方向
    python methodology_to_pipeline.py --dry-run                   # 只输出方法论报告
    python methodology_to_pipeline.py --results                   # 展示已有 DB 中的结果
"""
import argparse
import json
import logging
import os
import subprocess
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def methodology_report(direction_name: str = "CSI1000低波稳定10因子"):
    """Full methodology decision chain."""
    from qsearch.methodology import FactorTaxonomy
    from qsearch.methodology.search_strategy import SearchStrategyDecisionTree
    from qsearch.methodology.evaluation_protocol import EvaluationProtocol, EvaluationStage
    from qsearch.methodology.portfolio_methodology import PortfolioMethodologyBuilder, AllocationMethod
    from qsearch.methodology.integration import MethodologyRouter, PortfolioAdvisor

    tax = FactorTaxonomy.create_default()
    d = tax.get(direction_name)
    strat = SearchStrategyDecisionTree.for_evidence_level(d.evidence_level)
    strats_by_cat = SearchStrategyDecisionTree.for_category(d.category.value, d.evidence_level)
    use_llm = SearchStrategyDecisionTree.should_use_llm(d.evidence_level, d.category.value)
    use_regime = SearchStrategyDecisionTree.should_use_regime_adaptive(d.category.value)
    stages = EvaluationProtocol.get_required_stages(d.evidence_level)
    pm = PortfolioMethodologyBuilder.for_evidence_level(d.evidence_level)
    router = MethodologyRouter(taxonomy=tax)
    ortho = router.get_orthogonal_capacity(d.category.value)
    advisor = PortfolioAdvisor()
    alloc_vp = advisor.suggest_allocation(["csi500", "csi1000", "hs300", "csi2000"], AllocationMethod.VOL_PARITY)
    stages_skip = [s.value for s in EvaluationStage
                   if EvaluationProtocol.should_skip_stage(s, d.evidence_level, d.category.value)]

    report = {
        "direction": {
            "name": d.name, "category": d.category.value,
            "evidence_level": d.evidence_level, "sharpe_range": list(d.sharpe_range),
            "status": d.status, "hypothesis": d.core_hypothesis,
        },
        "search_strategy": {
            "engine": strat.engine_type.value, "budget": strat.budget,
            "category_priority": [s.engine_type.value for s in strats_by_cat],
            "use_llm": use_llm, "regime_adaptive": use_regime,
        },
        "evaluation_stages": {
            "path": " → ".join(s.value for s in stages),
            "skipped": stages_skip,
        },
        "portfolio": {
            "allocation_method": pm.allocation_method.value,
            "max_factors_per_pool": pm.max_factors_per_pool,
            "rebalance_frequency": pm.rebalance_frequency,
            "regime_adaptive": pm.regime_adaptive,
            "stop_loss": pm.stop_loss,
            "pool_allocation": alloc_vp,
        },
        "pipeline_hints": {
            "recommended_pool": "csi1000",
            "recommended_horizon": 60,
            "recommended_budget": strat.budget,
            "orthogonal_capacity": ortho,
            "recommended_mode": "smart",
        },
    }
    return report, tax, d


def print_report(report: dict):
    """Pretty-print methodology report."""
    d = report["direction"]
    ss = report["search_strategy"]
    es = report["evaluation_stages"]
    pm = report["portfolio"]

    print("  ┌─ 研究方向")
    print(f"  │  name:      {d['name']}")
    print(f"  │  category:  {d['category']}  (evidence={d['evidence_level']}/5)")
    print(f"  │  sharpe:    {d['sharpe_range']}  status={d['status']}")
    print(f"  │  hypothesis:{d['hypothesis']}")
    print("  ├─ 搜索策略")
    print(f"  │  engine:       {ss['engine']}  (budget={ss['budget']})")
    print(f"  │  cat priority: {ss['category_priority']}")
    print(f"  │  llm:          {ss['use_llm']}  regime={ss['regime_adaptive']}")
    print("  ├─ 评估管线")
    print(f"  │  stages:       {es['path']}")
    if es['skipped']:
        print(f"  │  skip:         {es['skipped']}")
    print("  └─ 组合参数")
    print(f"     allocation:   {pm['allocation_method']}  (max={pm['max_factors_per_pool']})")
    print(f"     rebalance:    {pm['rebalance_frequency']}  stop_loss={pm['stop_loss']}")
    print(f"     pool_alloc:   {pm['pool_allocation']}")


def show_direction_list():
    """List all research directions from the taxonomy."""
    from qsearch.methodology import FactorTaxonomy
    tax = FactorTaxonomy.create_default()
    all_dirs = list(tax._directions.values())
    active = [d for d in all_dirs if d.status == "active"]
    obs = [d for d in all_dirs if d.status == "observation"]
    disabled = [d for d in all_dirs if d.status == "disabled"]
    print(f"  Total: {len(all_dirs)} directions")
    print(f"  Active: {len(active)} | Observation: {len(obs)} | Disabled: {len(disabled)}")
    print()
    for label, items in [("Active", active), ("Observation", obs)]:
        print(f"  ── {label} ({len(items)}) ──")
        for d in items[:15]:
            print(f"  {d.name:25s}  ev={d.evidence_level}  sharpe={d.sharpe_range}")
        if len(items) > 15:
            print(f"  ... and {len(items) - 15} more")
        print()


def show_results(db_path: str = "alpha_zoo_methodology.db"):
    """Show factor mining results from an existing DB."""
    from qsearch.engine.zoo import AlphaZoo
    zoo = AlphaZoo(db_path)
    entries = list(zoo)
    total = len(entries)
    zoo.close()
    if total == 0:
        print("  (zoo is empty — run pipeline first)")
        return

    # Check candidates JSON in results/
    import glob
    candidates_files = sorted(
        glob.glob("results/candidates_*.json"),
        reverse=True,
    )
    candidates_files = [f for f in candidates_files if not f.endswith("_report.json")]
    factors = []
    if candidates_files:
        with open(candidates_files[0]) as f:
            data = json.load(f)
        factors = data.get("factors", [])
        factors.sort(key=lambda x: abs(x.get("rank_ic", 0) or 0), reverse=True)

    print(f"  Zoo: {total} factors total")
    print(f"  Candidates exported: {len(factors)}\n")

    if factors:
        by_ir = sorted(factors, key=lambda x: abs(x.get("ic_ir", 0) or 0), reverse=True)
        print(f"  Top-8 by |IC_IR|:")
        for i, f in enumerate(by_ir[:8]):
            ic = f.get("rank_ic", 0) or 0
            ir = f.get("ic_ir", 0) or 0
            sh = f.get("sharpe", 0) or 0
            exp = f.get("expression", "")[:55]
            print(f"    #{i+1:2d}  IC={ic:+7.4f}  IR={ir:+7.4f}  Sharpe={sh:+6.2f}  {exp}")

        by_sharpe = sorted([f for f in factors if abs(f.get("sharpe", 0) or 0) > 0.01],
                           key=lambda x: x.get("sharpe", 0), reverse=True)
        if by_sharpe:
            print(f"\n  Top-5 by Sharpe:")
            for i, f in enumerate(by_sharpe[:5]):
                ic = f.get("rank_ic", 0) or 0
                ir = f.get("ic_ir", 0) or 0
                sh = f.get("sharpe", 0) or 0
                exp = f.get("expression", "")[:55]
                print(f"    #{i+1:2d}  IC={ic:+7.4f}  IR={ir:+7.4f}  Sharpe={sh:+6.2f}  {exp}")

        print(f"\n  Latest output: {candidates_files[0]}")
        print(f"  DB: {db_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Methodology → Pipeline: 从研究方向到因子挖掘"
    )
    parser.add_argument("--direction", default="CSI1000低波稳定10因子",
                        help="研究方向名称 (来自 FactorTaxonomy)")
    parser.add_argument("--pool", default="csi1000",
                        help="推荐股票池")
    parser.add_argument("--horizon", type=int, default=60,
                        help="推荐持有期天数")
    parser.add_argument("--dry-run", action="store_true", default=False,
                        help="只输出方法论报告")
    parser.add_argument("--results", action="store_true", default=False,
                        help="展示已有因子库中的结果")
    parser.add_argument("--list", action="store_true", default=False,
                        help="列出所有研究方向")
    parser.add_argument("--db", default="alpha_zoo_methodology.db",
                        help="数据库文件路径 (用于 --results)")
    args = parser.parse_args()

    if args.list:
        show_direction_list()
        return

    if args.results:
        print("=" * 66)
        print("  Factor Mining Results")
        print("=" * 66)
        show_results(args.db)
        return

    # ════════════════════════════════════════════════
    # Step 1: Methodology Decision Chain
    # ════════════════════════════════════════════════
    print("=" * 66)
    print("  Methodology Decision Chain")
    print("=" * 66)
    report, tax, d = methodology_report(args.direction)
    print_report(report)

    if args.dry_run:
        return

    # ════════════════════════════════════════════════
    # Step 2: Recommended Pipeline CLI Command
    # ════════════════════════════════════════════════
    ev = report["direction"]["evidence_level"]
    mode = "smart" if ev >= 3 else "all"

    cmd = (
        f"python -m qsearch.pipeline.runner "
        f"--mode {mode} "
        f"--llm deepseek "
        f"--pools {args.pool} "
        f"--horizon {args.horizon} "
        f"--db alpha_zoo_{args.pool}_{datetime.now().strftime('%Y%m%d')}.db "
        f"--minimal "
        f"--no-diff "
        f"--mcts-workers 1 "
        f"--smart-research-seeds"
    )

    print()
    print("  ├─ 推荐执行命令")
    print(f"  │")
    print(f"  │  {cmd}")
    print(f"  │")
    print(f"  └─ 复制后终端执行，或用 subprocess 调用:")
    print(f"")
    print(f"     import subprocess")
    print(f"     subprocess.run({cmd.split()!r})")
    print()


if __name__ == "__main__":
    main()
