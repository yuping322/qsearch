#!/usr/bin/env python3
"""Methodology 包完整演示 — 覆盖所有模块和桥接类。

运行方式:
    cd /Users/fengzhi/Downloads/git2/qsearch
    python3 examples/methodology_demo.py

预期输出: 8 个章节 + 1 个端到端工作流，全部通过。
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ── 1. FactorTaxonomy ──────────────────────────────────────────────
from qsearch.methodology.taxonomy import FactorTaxonomy, FactorCategory, ResearchDirection

print("=" * 60)
print("1. FactorTaxonomy — 因子分类学")
print("=" * 60)

tax = FactorTaxonomy.create_default()
all_dirs = list(tax._directions.values())
print(f"  研究方向总数: {len(all_dirs)}")

# 按状态统计
statuses = {}
for d in all_dirs:
    statuses[d.status] = statuses.get(d.status, 0) + 1
print(f"  状态分布: active={statuses.get('active',0)}, "
      f"observation={statuses.get('observation',0)}, "
      f"disabled={statuses.get('disabled',0)}")

# 按证据等级统计
ev = {}
for d in all_dirs:
    ev[d.evidence_level] = ev.get(d.evidence_level, 0) + 1
print(f"  证据等级: {', '.join(f'E{k}={v}' for k,v in sorted(ev.items()))}")

# 正交容量
print(f"  正交容量: {tax.total_orthogonal_capacity()} (跨 {len(FactorCategory)} 个类别)")

# 按类别过滤
vol_dirs = tax.list_by_category(FactorCategory.VOLATILITY)
print(f"  VOLATILITY 类别方向数: {len(vol_dirs)}")

# 按证据等级过滤
high_ev = tax.list_by_evidence(4)
print(f"  证据等级 >=4 的方向数: {len(high_ev)}")

# 活跃方向
active = tax.list_active()
print(f"  活跃方向数: {len(active)}")

# 注册新方向
new_dir = ResearchDirection(
    name="test_demo_direction",
    category=FactorCategory.COMPOSITE,
    core_hypothesis="演示用测试方向",
    evidence_level=3,
)
tax.register(new_dir)
assert tax.get("test_demo_direction") is new_dir
print("  ✓ 注册新方向成功")

# 正交容量查询
print(f"  FUNDAMENTAL 正交容量: {tax.max_orthogonal_factors(FactorCategory.FUNDAMENTAL)}")
print(f"  CROSS_ASSET 正交容量: {tax.max_orthogonal_factors(FactorCategory.CROSS_ASSET)}")
print(f"  VWAP 正交容量: {tax.max_orthogonal_factors(FactorCategory.VWAP)}")

# ── 2. SearchStrategyDecisionTree ──────────────────────────────────
from qsearch.methodology.search_strategy import (
    SearchStrategyDecisionTree, SearchEngineType, SearchStrategy,
)

print()
print("=" * 60)
print("2. SearchStrategyDecisionTree — 搜索策略决策树")
print("=" * 60)

# 证据等级 → 引擎映射
for ev_level in [5, 4, 3, 2, 1]:
    s = SearchStrategyDecisionTree.for_evidence_level(ev_level)
    print(f"  证据等级 {ev_level} → engine={s.engine_type.value:8s} budget={s.budget}")

# 类别特化映射
print()
for cat_name in ["calendar", "fundamental", "volatility", "price_momentum", "vwap", "composite"]:
    strategies = SearchStrategyDecisionTree.for_category(cat_name, evidence_level=4)
    engine_str = " → ".join(f"{s.engine_type.value}(b={s.budget})" for s in strategies)
    print(f"  category={cat_name:18s} → {engine_str}")

# LLM 使用决策
print()
print(f"  should_use_llm(fundamental, E3) = {SearchStrategyDecisionTree.should_use_llm(3, 'fundamental')}")
print(f"  should_use_llm(calendar, E5)    = {SearchStrategyDecisionTree.should_use_llm(5, 'calendar')}")
print(f"  should_use_regime_adaptive(price_momentum) = {SearchStrategyDecisionTree.should_use_regime_adaptive('price_momentum')}")
print(f"  should_use_regime_adaptive(calendar)       = {SearchStrategyDecisionTree.should_use_regime_adaptive('calendar')}")

# ── 3. EvaluationProtocol ──────────────────────────────────────────
from qsearch.methodology.evaluation_protocol import (
    EvaluationProtocol, EvaluationStage, StageThreshold,
)

print()
print("=" * 60)
print("3. EvaluationProtocol — 评估协议")
print("=" * 60)

# 各阶段阈值
for stage in EvaluationStage:
    t = EvaluationProtocol.get_thresholds(stage)
    print(f"  {stage.value:20s}: IC≥{t.ic_min}, IR≥{t.ic_ir_min}, Sharpe≥{t.sharpe_min}, "
          f"Turnover≤{t.turnover_max}, days≥{t.min_data_days}")

# 所需阶段
print()
for ev_level in [5, 4, 3, 1]:
    stages = EvaluationProtocol.get_required_stages(ev_level)
    print(f"  证据等级 {ev_level} → 阶段: {', '.join(s.value for s in stages)}")

# 跳过逻辑
print()
print(f"  should_skip_stage(L0, E5) = {EvaluationProtocol.should_skip_stage(EvaluationStage.L0_QUICK, 5, 'momentum')}")
print(f"  should_skip_stage(L0, E1) = {EvaluationProtocol.should_skip_stage(EvaluationStage.L0_QUICK, 1, 'momentum')}")

# interpret_stage_result
passed, reason = EvaluationProtocol.interpret_stage_result(
    EvaluationStage.L1_FULL_IS,
    {"rank_ic": 0.05, "ic_ir": 0.8, "sharpe": 1.2, "turnover": 0.1},
)
print(f"  interpret_stage(pass)  = passed={passed}, reason='{reason}'")

passed, reason = EvaluationProtocol.interpret_stage_result(
    EvaluationStage.L1_FULL_IS,
    {"rank_ic": 0.01, "ic_ir": 0.1, "sharpe": 0.2, "turnover": 0.5},
)
print(f"  interpret_stage(fail)  = passed={passed}, reason='{reason}'")

# ── 4. PortfolioMethodology ────────────────────────────────────────
from qsearch.methodology.portfolio_methodology import (
    PortfolioMethodology, PortfolioMethodologyBuilder, AllocationMethod,
)

print()
print("=" * 60)
print("4. PortfolioMethodology — 组合构建方法论")
print("=" * 60)

for ev_level in [5, 4, 3]:
    pm = PortfolioMethodologyBuilder.for_evidence_level(ev_level)
    print(f"  证据等级 {ev_level} → allocation={pm.allocation_method.value}, "
          f"max_factors={pm.max_factors_per_pool}, rebalance={pm.rebalance_frequency}")

# 特化方法
for name, builder_fn in [("low_vol", PortfolioMethodologyBuilder.low_vol_methodology),
                          ("momentum", PortfolioMethodologyBuilder.momentum_methodology),
                          ("regime_adaptive", PortfolioMethodologyBuilder.regime_adaptive_methodology)]:
    pm = builder_fn()
    print(f"  特化 {name:16s}: allocation={pm.allocation_method.value}, "
          f"max_factors={pm.max_factors_per_pool}, "
          f"stop_loss={pm.stop_loss}, rebalance={pm.rebalance_frequency}")

# ── 5. MethodologyRouter ───────────────────────────────────────────
from qsearch.methodology.integration import MethodologyRouter

print()
print("=" * 60)
print("5. MethodologyRouter — 方法论路由器")
print("=" * 60)

router = MethodologyRouter()

# select_strategy
for ev_level, cat in [(5, "vwap"), (4, "volatility"), (3, "fundamental"), (1, "calendar")]:
    s = router.select_strategy(evidence_level=ev_level, category=cat)
    print(f"  select_strategy(E{ev_level}, {cat:18s}) → engine={s.engine_type.value:8s} budget={s.budget}")

# to_search_config
strategy = router.select_strategy(evidence_level=4, category="volatility", pool="csi1000")
config = router.to_search_config(strategy, pool="csi1000", horizon=20)
print(f"  to_search_config → search_type={config['search_type']}, "
      f"pool={config['pool']}, horizon={config['horizon']}, budget={config['budget']}")

# get_engine_priority
priorities = router.get_engine_priority("fundamental", 4)
print(f"  get_engine_priority(fundamental, E4) → {[s.engine_type.value for s in priorities]}")

# 正交容量
print(f"  get_orthogonal_capacity(fundamental) = {router.get_orthogonal_capacity('fundamental')}")
print(f"  total_orthogonal_capacity() = {router.total_orthogonal_capacity()}")

# ── 6. MethodologyGate ─────────────────────────────────────────────
from qsearch.methodology.integration import MethodologyGate

print()
print("=" * 60)
print("6. MethodologyGate — 方法论门控")
print("=" * 60)

gate = MethodologyGate()

# check_stage
passed, reason = gate.check_stage(
    EvaluationStage.L1_FULL_IS,
    {"rank_ic": 0.05, "ic_ir": 0.8, "sharpe": 1.2, "turnover": 0.1},
)
print(f"  check_stage(L1, good metrics) → passed={passed}, reason='{reason}'")

passed, reason = gate.check_stage(
    EvaluationStage.L1_FULL_IS,
    {"rank_ic": 0.01, "ic_ir": 0.1, "sharpe": 0.2, "turnover": 0.5},
)
print(f"  check_stage(L1, bad metrics)  → passed={passed}, reason='{reason}'")

# L0 with pool-size adaptive IR
passed, reason = gate.check_stage(
    EvaluationStage.L0_QUICK,
    {"rank_ic": 0.03, "ic_ir": 0.15, "sharpe": 0.6, "turnover": 0.2},
    n_stocks=300,
)
print(f"  check_stage(L0, n_stocks=300) → passed={passed}, reason='{reason}' (adaptive IR)")

# rank_candidates
candidates = [
    {"rank_ic": 0.05, "ic_ir": 0.8, "sharpe": 1.2, "turnover": 0.1, "name": "factor_A"},
    {"rank_ic": 0.02, "ic_ir": 0.3, "sharpe": 0.5, "turnover": 0.3, "name": "factor_B"},
    {"rank_ic": 0.01, "ic_ir": 0.1, "sharpe": 0.2, "turnover": 0.5, "name": "factor_C"},
]
ranked = gate.rank_candidates(candidates)
print(f"  rank_candidates → 排序: {[c.get('name','?') for c in ranked]}")

# should_skip_stage
print(f"  should_skip_stage(L0, E5) = {gate.should_skip_stage(EvaluationStage.L0_QUICK, 5, 'momentum')}")
print(f"  should_skip_stage(L0, E1) = {gate.should_skip_stage(EvaluationStage.L0_QUICK, 1, 'momentum')}")

# ── 7. PortfolioAdvisor ────────────────────────────────────────────
from qsearch.methodology.integration import PortfolioAdvisor

print()
print("=" * 60)
print("7. PortfolioAdvisor — 组合顾问")
print("=" * 60)

advisor = PortfolioAdvisor()

for ev_level in [5, 4, 3]:
    pm = advisor.for_evidence_level(ev_level)
    print(f"  for_evidence_level(E{ev_level}) → allocation={pm.allocation_method.value}, "
          f"max_factors={pm.max_factors_per_pool}")

for strategy in ["low_vol", "momentum", "regime_adaptive", "unknown"]:
    pm = advisor.for_strategy_type(strategy)
    print(f"  for_strategy_type({strategy:16s}) → name={pm.name}, "
          f"allocation={pm.allocation_method.value}, max_factors={pm.max_factors_per_pool}")

alloc = advisor.suggest_allocation(["csi500", "csi1000", "hs300"], AllocationMethod.EQUAL_WEIGHT)
print(f"  suggest_allocation(3 pools, EW) → {alloc}")

# ── 8. PipelineConfig 覆盖字段 ─────────────────────────────────────
from qsearch.core.config.pipeline import PipelineConfig

print()
print("=" * 60)
print("8. PipelineConfig — 方法论覆盖字段")
print("=" * 60)

cfg = PipelineConfig()
print(f"  默认值: evidence_level={cfg.methodology_evidence_level}, "
      f"category='{cfg.methodology_category}', allocation='{cfg.methodology_pool_allocation}'")

cfg.methodology_evidence_level = 4
cfg.methodology_category = "volatility"
cfg.methodology_pool_allocation = "vp"
print(f"  覆盖后: evidence_level={cfg.methodology_evidence_level}, "
      f"category='{cfg.methodology_category}', allocation='{cfg.methodology_pool_allocation}'")

# ── 9. 端到端工作流 ────────────────────────────────────────────────
print()
print("=" * 60)
print("9. 端到端工作流: CSI1000低波稳定10因子")
print("=" * 60)

# Step 1: 查找研究方向
direction = tax.get("CSI1000低波稳定10因子")
assert direction is not None
print(f"  Step 1: 找到方向 '{direction.name}'")
print(f"          category={direction.category.name}, evidence_level={direction.evidence_level}")
print(f"          sharpe_range={direction.sharpe_range}, tags={direction.tags}")

# Step 2: 选择搜索策略
strategy = router.select_strategy(
    hypothesis=direction.core_hypothesis,
    evidence_level=direction.evidence_level,
    category=direction.category.value,
)
print(f"  Step 2: 搜索策略 → engine={strategy.engine_type.value}, budget={strategy.budget}")

# Step 3: 生成搜索配置
search_config = router.to_search_config(strategy, pool="csi1000", horizon=5)
print(f"  Step 3: 搜索配置 → {search_config['search_type']}, pool={search_config['pool']}")

# Step 4: 确定评估阶段
stages = gate.get_required_stages(direction.evidence_level)
print(f"  Step 4: 评估阶段 → {[s.value for s in stages]}")

# Step 5: 推荐组合参数
pm = advisor.for_evidence_level(direction.evidence_level)
print(f"  Step 5: 组合推荐 → allocation={pm.allocation_method.value}, "
      f"max_factors={pm.max_factors_per_pool}, rebalance={pm.rebalance_frequency}")

print()
print("=" * 60)
print("✅ 所有演示章节执行完毕")
print("=" * 60)
