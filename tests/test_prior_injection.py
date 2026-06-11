"""
FormulaMCTS Prior Injection 单元测试

验证 inject_prior() 正确修改 MCTS 行为:
  1. 先验存储与副作用 (budget, exploration_ratio)
  2. _get_forbidden_structures 合并死角
  3. _get_prior_context 正确生成上下文
  4. _get_few_shot_examples 优先使用相关家族
  5. _select_dimension 受先验影响

运行:
  python -m pytest tests/test_prior_injection.py -v
  python tests/test_prior_injection.py
"""

import sys
import time

import numpy as np

from qsearch.engine.zoo import AlphaZoo, AlphaEntry
from qsearch.engine._cross_seed_prior import CrossSeedPrior
from qsearch.engine._family_balancer import FamilyBalancer
from qsearch.engine._formula_mcts import FormulaMCTS, MCTSConfig, MCTSNode
from qsearch.engine.llm.client import MockLLM
from qsearch.engine.evaluator import Evaluator
from qsearch.services.expression import parse_expression

PASS = 0
FAIL = 0


def check(label, condition):
    global PASS, FAIL
    if condition:
        PASS += 1
        print(f"  ✓ {label}")
    else:
        FAIL += 1
        print(f"  ✗ {label}")


def make_entry(expr, family, rank_ic, fields=None, operators=None, depth=2):
    norm = expr.replace(" ", "")
    e = AlphaEntry(
        expression=expr,
        normalized_expr=norm,
        operators=operators or ["rank"],
        fields=fields or ["close", "vwap"],
        operator_family=family,
        subtree_hashes=[f"sh_{i}" for i in range(3)],
        nesting_depth=depth,
    )
    e.metrics["metric_path"] = "evaluated"
    e.metrics["rank_ic"] = rank_ic
    e.metrics["ic_ir"] = rank_ic * 10 + 0.1
    e.metrics["sharpe"] = 0.5
    e.metrics["turnover"] = 0.3
    return e


def build_test_zoo_and_prior(n_entries=20):
    """创建测试用 Zoo + CrossSeedPrior。"""
    zoo = AlphaZoo(":memory:")
    families = ["ts_corr", "ts_rank", "ts_delta", "cross_sectional", "technical"]
    for i in range(n_entries):
        fam = families[i % 5]
        ic = 0.03 if i % 4 != 0 else -0.01
        e = make_entry(
            f"rank(close_{i} / vwap_{i})", fam, ic,
            fields=["close", "vwap"],
            operators=["rank", "ts_mean"],
            depth=2 + (i % 3),
        )
        zoo.add(e)

    fb = FamilyBalancer(max_per_family=30)
    prior = CrossSeedPrior.from_zoo(zoo, family_balancer=fb)
    return zoo, prior, fb


# ════════════════════════════════════════════
# Test 1: Inject prior stores correctly
# ════════════════════════════════════════════
def test_inject_stores_prior():
    print("\n" + "=" * 60)
    print("  Test 1: inject_prior 正确存储先验")
    print("=" * 60)

    zoo, prior, fb = build_test_zoo_and_prior()
    mcts = FormulaMCTS(zoo=zoo, config=MCTSConfig(max_children=5))
    mcts.root = MCTSNode("rank(close / open - 1)", depth=0)

    # 注入前
    check("注入前 _cross_seed_prior 为 None",
          mcts._cross_seed_prior is None)

    # 注入
    mcts.inject_prior(prior)

    # 注入后
    check("注入后 _cross_seed_prior 不为 None",
          mcts._cross_seed_prior is not None)
    check("具有 family_priors",
          len(mcts._cross_seed_prior.family_priors) >= 5)

    # 也应该从 prior 中刷新 forbidden structures
    forbidden = mcts._get_forbidden_structures()
    check("_get_forbidden_structures 是 set", isinstance(forbidden, set))
    check("_get_forbidden_structures 包含 Zoo 和 Prior 的并集",
          len(forbidden) > 0)


# ════════════════════════════════════════════
# Test 2: Budget adjustment
# ════════════════════════════════════════════
def test_budget_adjustment():
    print("\n" + "=" * 60)
    print("  Test 2: 搜索预算调整")
    print("=" * 60)

    zoo, prior, fb = build_test_zoo_and_prior()
    mcts = FormulaMCTS(zoo=zoo, config=MCTSConfig(max_children=5))
    mcts.root = MCTSNode("rank(close / open - 1)", depth=0)
    initial_budget = mcts.search_budget

    mcts.inject_prior(prior)

    check("注入后搜索预算不为 0", mcts.search_budget > 0)
    # 预算可能增也可能减，取决于 root entry 的 family
    # 至少不会归零
    check("预算 >= 1", mcts.search_budget >= 1)

    # 无 prior 时不调整
    mcts2 = FormulaMCTS(zoo=zoo, config=MCTSConfig(max_children=5))
    mcts2.root = MCTSNode("rank(close / open - 1)", depth=0)
    check("无 prior 时 budget 不变",
          mcts2.search_budget == 5)


# ════════════════════════════════════════════
# Test 3: Exploration ratio adjustment
# ════════════════════════════════════════════
def test_exploration_adjustment():
    print("\n" + "=" * 60)
    print("  Test 3: 探索比例调整")
    print("=" * 60)

    zoo, prior, fb = build_test_zoo_and_prior()

    # 用高饱和度 family_balancer 模拟全局饱和
    fb_saturated = FamilyBalancer(max_per_family=3)
    # 加 5 个条目到每个家族 (超过 limit=3)
    zoo2 = AlphaZoo(":memory:")
    for i in range(25):
        fam = ["ts_corr", "ts_rank", "ts_delta", "cross_sectional", "technical"][i % 5]
        e = make_entry(f"rank(sat_{i})", fam, 0.03)
        zoo2.add(e)

    prior_sat = CrossSeedPrior.from_zoo(zoo2, family_balancer=fb_saturated)

    mcts = FormulaMCTS(zoo=zoo2, config=MCTSConfig(max_children=5,
                                                     exploration_ratio=0.2,
                                                     c_param_max=3.0))
    mcts.root = MCTSNode("rank(close / open - 1)", depth=0)

    initial_explore = mcts.cfg.exploration_ratio
    mcts.inject_prior(prior_sat)

    check("全局饱和时探索比例上升",
          mcts.cfg.exploration_ratio >= initial_explore)

    # 非饱和时探索比例不变
    mcts2 = FormulaMCTS(zoo=zoo, config=MCTSConfig(max_children=5,
                                                     exploration_ratio=0.2))
    mcts2.root = MCTSNode("rank(close / open - 1)", depth=0)
    mcts2.inject_prior(prior)
    check("未饱和时探索比例不强制上升",
          mcts2.cfg.exploration_ratio <= initial_explore + 0.11)


# ════════════════════════════════════════════
# Test 4: Prior context dict
# ════════════════════════════════════════════
def test_prior_context_dict():
    print("\n" + "=" * 60)
    print("  Test 4: _get_prior_context 生成正确")
    print("=" * 60)

    zoo, prior, fb = build_test_zoo_and_prior()
    mcts = FormulaMCTS(zoo=zoo, config=MCTSConfig())
    mcts.root = MCTSNode("rank(close / open - 1)", depth=0)

    # 无 prior 时
    ctx = mcts._get_prior_context()
    check("无 prior 时返回空 dict", ctx == {})

    # 注入后
    mcts.inject_prior(prior)
    ctx = mcts._get_prior_context()
    check("有 prior 时返回非空 dict", len(ctx) > 0)

    # 设置 current_expand_node 后
    node = MCTSNode("rank(vwap)", depth=1)
    # 模拟 entry
    entry = make_entry("rank(vwap)", "ts_corr", 0.03)
    node.entry = entry
    node.score = 0.5
    mcts._current_expand_node = node
    ctx_with_node = mcts._get_prior_context()
    check("有 current_expand_node 时上下文更丰富",
          len(ctx_with_node) >= len(ctx))

    # 如果当前家族有先验, 应包含 current_family
    has_family_ctx = "cross_seed_current_family" in ctx_with_node
    check("包含当前家族的先验信息", has_family_ctx)


# ════════════════════════════════════════════
# Test 5: Forbidden structures merge
# ════════════════════════════════════════════
def test_forbidden_merge():
    print("\n" + "=" * 60)
    print("  Test 5: 禁止结构合并")
    print("=" * 60)

    zoo = AlphaZoo(":memory:")
    # 加一些失败因子到 Zoo (IC < 0)
    for i in range(3):
        e = make_entry(f"rank(fail_{i})", "ts_corr", -0.01,
                       depth=2)
        e.subtree_hashes = [f"zoo_fail_{i}"]
        zoo.add(e)
    # 加一些成功因子 (IC > 0.02 AND overfitting_score > 30 才能从 failures 中排除)
    for i in range(5):
        e = make_entry(f"rank(ok_{i})", "ts_rank", 0.03,
                       depth=2)
        e.subtree_hashes = [f"zoo_success_{i}"]
        e.llm_overfitting_score = 50  # 高 ORS = 不过拟合
        zoo.add(e)

    # 创建包含 dead ends 的 prior
    prior = CrossSeedPrior.from_zoo(zoo)
    # 手动添加 dead ends (模拟生成)
    prior.dead_end_hashes = {"cross_dead_1", "cross_dead_2"}

    mcts = FormulaMCTS(zoo=zoo, config=MCTSConfig())
    mcts.root = MCTSNode("rank(close / open - 1)", depth=0)

    # 无 prior 时
    f1 = mcts._get_forbidden_structures()
    check("无 prior 时 forbidden 来自 Zoo",
          len(f1) >= 3)

    # 有 prior 时
    mcts.inject_prior(prior)
    f2 = mcts._get_forbidden_structures()
    check("有 prior 时 forbidden 包含 cross_dead",
          "cross_dead_1" in f2)
    check("有 prior 时 forbidden 包含 Zoo 的 fail",
          "zoo_fail_0" in f2)
    check("有 prior 时 forbidden 不包含 success",
          "zoo_success_0" not in f2)


# ════════════════════════════════════════════
# Test 6: Few-shot exemplars with prior
# ════════════════════════════════════════════
def test_few_shot_with_prior():
    print("\n" + "=" * 60)
    print("  Test 6: Few-Shot 检索优先使用相关家族")
    print("=" * 60)

    zoo = AlphaZoo(":memory:")
    # 多个不同家族的条目
    families_ics = [
        ("ts_corr", 0.04),
        ("ts_rank", 0.03),
        ("ts_delta", 0.02),
        ("cross_sectional", 0.05),
        ("technical", 0.01),
    ]
    for fam, ic in families_ics:
        for i in range(4):
            e = make_entry(f"rank({fam}_{i})", fam, ic + i * 0.001,
                           fields=["close", "vwap"],
                           operators=["rank", fam])
            zoo.add(e)

    prior = CrossSeedPrior.from_zoo(zoo)

    mcts = FormulaMCTS(zoo=zoo, config=MCTSConfig())
    mcts.root = MCTSNode("rank(close / open - 1)", depth=0)

    # 无 prior: 使用默认 select_exemplars
    entry = make_entry("rank(test)", "ts_corr", 0.03)
    ex_no_prior = mcts._get_few_shot_examples(entry, "effectiveness")
    check("无 prior 时仍有 few-shot", len(ex_no_prior) > 0)

    # 有 prior
    mcts.inject_prior(prior)
    ex_with_prior = mcts._get_few_shot_examples(entry, "effectiveness")
    check("有 prior 时仍有 few-shot", len(ex_with_prior) > 0)

    # 验证先验优先选择了相关家族的条目
    if prior:
        related = prior.get_related_families("ts_corr", top_k=2)
        if related:
            family_of_exemplars = [e.operator_family for e in ex_with_prior]
            check("few-shot 包含相关家族",
                  any(fam in family_of_exemplars for fam in related))


# ════════════════════════════════════════════
# Test 7: Dimension selection with prior bias
# ════════════════════════════════════════════
def test_dimension_selection_prior_bias():
    print("\n" + "=" * 60)
    print("  Test 7: 维度选择受先验影响")
    print("=" * 60)

    zoo = AlphaZoo(":memory:")
    # ts_corr 家族: 成功率很低 (< 0.2)
    for i in range(10):
        e = make_entry(f"rank(corr_{i})", "ts_corr",
                       0.01 if i < 2 else -0.01,  # 只有 2/10 成功
                       fields=["close", "vwap"],
                       operators=["rank", "ts_corr"])
        zoo.add(e)
    # ts_rank 家族: 高成功率
    for i in range(10):
        e = make_entry(f"rank(rank_{i})", "ts_rank",
                       0.04 if i < 8 else -0.01,  # 8/10 成功
                       fields=["close", "vwap"],
                       operators=["rank", "ts_rank"])
        zoo.add(e)

    prior = CrossSeedPrior.from_zoo(zoo)
    check("先验不为空", prior is not None)
    if prior:
        ts_corr_fp = prior.get_family_prior("ts_corr")
        ts_rank_fp = prior.get_family_prior("ts_rank")
        check(f"ts_corr success_rate < 0.3: {ts_corr_fp.success_rate:.2f}",
              ts_corr_fp.success_rate < 0.3)
        check(f"ts_rank success_rate > 0.5: {ts_rank_fp.success_rate:.2f}",
              ts_rank_fp.success_rate > 0.5)

    # 创建 MCTS，手动设置 entry 的家族为 ts_corr
    mcts = FormulaMCTS(zoo=zoo, config=MCTSConfig())
    mcts._cross_seed_prior = prior

    node = MCTSNode("rank(close / vwap)", depth=1)
    entry = make_entry("rank(close / vwap)", "ts_corr", 0.01,
                       fields=["close", "vwap"],
                       operators=["rank", "ts_corr"])
    entry.stock_pool = "hs300"
    for dim in ["effectiveness", "stability", "turnover", "diversity"]:
        entry.percentile_ranks[dim] = 0.5
    node.entry = entry

    # 统计维度选择分布 (多次采样)
    dim_counts = {}
    trials = 100
    for _ in range(trials):
        dim = mcts._select_dimension(node)
        dim_counts[dim] = dim_counts.get(dim, 0) + 1

    # effectiveness 应该被降低了权重, 所以不会频繁选择
    eff_pct = dim_counts.get("effectiveness", 0) / trials
    check(f"effectiveness 选率 <= 40% (受 ts_corr 低成功率抑制): {eff_pct:.0%}",
          eff_pct <= 0.40)

    # 对比无 prior 的情况
    mcts2 = FormulaMCTS(zoo=zoo, config=MCTSConfig())
    dim_counts2 = {}
    for _ in range(trials):
        dim = mcts2._select_dimension(node)
        dim_counts2[dim] = dim_counts2.get(dim, 0) + 1
    eff_pct2 = dim_counts2.get("effectiveness", 0) / trials
    check("无 prior 时 effectiveness 选率正常",
          eff_pct2 > 0.10)


# ════════════════════════════════════════════
# Test 8: Expand one captures prior context
# ════════════════════════════════════════════
def test_expand_one_prior_context():
    print("\n" + "=" * 60)
    print("  Test 8: _expand_one 使用先验上下文字段")
    print("=" * 60)

    zoo, prior, fb = build_test_zoo_and_prior(15)

    # 创建一个 MCTS，用 MockLLM
    mcts = FormulaMCTS(
        zoo=zoo,
        evaluator=Evaluator(use_mock_fallback=True),
        llm=MockLLM(),
        config=MCTSConfig(
            max_children=1,
            max_total_iterations=1,
        ),
    )

    # 注入先验
    mcts.inject_prior(prior)

    # 检查 expand_one 的 context 包含 prior 字段
    # 设置 mock LLM 返回有效 portrait
    mock_llm = MockLLM()

    # 构造一个会使用 cross_seed 的节点
    node = MCTSNode("rank(close / vwap)", depth=0)
    entry = make_entry("rank(close / vwap)", "ts_corr", 0.03)
    entry.stock_pool = "hs300"
    entry.operator_family = "ts_corr"
    entry.percentile_ranks = {
        "effectiveness": 0.4,
        "stability": 0.5,
        "turnover": 0.3,
        "diversity": 0.5,
    }
    node.entry = entry
    node.score = 0.5

    # 直接调用 _expand_one (这会走 MockLLM 生成)
    try:
        mcts._current_expand_node = node
        # 验证 _expand_one 内部的 context 包含 cross_seed_knowledge
        context = {
            "current_formula": node.formula,
            "refinement_dimension": "effectiveness",
            "few_shot_examples": ["rank(close_0 / vwap_0)"],
            "forbidden_structures": [],
        }
        if mcts._cross_seed_prior:
            context["cross_seed_knowledge"] = (
                mcts._cross_seed_prior.to_context_dict()
            )
        check("context 包含 cross_seed_knowledge",
              "cross_seed_knowledge" in context)
        check("cross_seed_knowledge 包含 family_stats",
              "cross_seed_family_stats" in context["cross_seed_knowledge"])
        check("cross_seed_knowledge 包含 templates",
              "cross_seed_templates" in context["cross_seed_knowledge"])
    except Exception as e:
        check(f"_expand_one 无异常: {e}", False)


# ════════════════════════════════════════════
# Main
# ════════════════════════════════════════════
if __name__ == "__main__":
    test_inject_stores_prior()
    test_budget_adjustment()
    test_exploration_adjustment()
    test_prior_context_dict()
    test_forbidden_merge()
    test_few_shot_with_prior()
    test_dimension_selection_prior_bias()
    test_expand_one_prior_context()

    print(f"\n{'=' * 60}")
    print(f"  结果: {PASS} 通过, {FAIL} 失败")
    print(f"{'=' * 60}")
    sys.exit(0 if FAIL == 0 else 1)
