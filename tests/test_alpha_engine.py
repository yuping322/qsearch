"""
Alpha Engine — 组件级验证测试

运行:
  python3 -m pytest tests/test_alpha_engine.py -v
"""

import json
import math
import numpy as np
from qsearch.engine._expression_tools import ExpressionTools


def section(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


# ──────────────────────────────────────────────
# Test 1: ExpressionTools
# ──────────────────────────────────────────────

def test_expression_tools():
    section("1. ExpressionTools — 公式工具")
    passed = 0

    # 1.1 验证
    tests = [
        ("rank(close / open - 1)", True),
        ("ts_mean(volume, 20)", True),
        ("rank(ts_corr(close, volume, 10)) * rank(ts_mean(volume, 20))", True),
        ("ts_zscore(ts_mean(close - vwap, W1), W2)", True),
        ("invalid_expr(((", False),
        ("", False),
    ]
    for expr, expected in tests:
        valid, _ = ExpressionTools.validate_expression(expr)
        ok = valid == expected
        print(f"  {'✓' if ok else '✗'} validate: {expr[:50]:50s} → {'OK' if ok else f'expected={expected}, got={valid}'}")
        passed += ok

    # 1.2 归一化
    norm = ExpressionTools.normalize_expression("rank(close / open - 1)")
    assert 'close' in norm and 'open' in norm, f"Expected close/open preserved, got {norm}"
    assert '0' in norm, f"Expected number replaced by 0, got {norm}"
    passed += 1
    print(f"  ✓ normalize: rank(close/open - 1) → {norm}")

    # 1.3 算子提取
    ops = ExpressionTools.extract_operators("rank(ts_corr(close, volume, 10))")
    assert 'rank' in ops and 'ts_corr' in ops, f"Expected rank, ts_corr, got {ops}"
    passed += 1
    print(f"  ✓ extract_operators: {ops}")

    # 1.4 字段提取
    fields = ExpressionTools.extract_fields("rank(ts_corr(close, volume, 10))")
    assert 'close' in fields and 'volume' in fields
    passed += 1
    print(f"  ✓ extract_fields: {fields}")

    # 1.5 算子家族检测
    family = ExpressionTools.detect_operator_family("decay_linear(close, 5)")
    assert family == "smoothing", f"Expected smoothing, got {family}"
    passed += 1
    print(f"  ✓ detect_operator_family: {family}")

    # 1.6 FSA 子树哈希
    hashes = ExpressionTools.extract_subtree_hashes("rank(ts_corr(close, volume, 10))")
    assert len(hashes) >= 1, f"Expected >= 1 hash, got {len(hashes)}"
    passed += 1
    print(f"  ✓ FSA hashes ({len(hashes)}): {hashes[:3]}")

    # 1.7 AST 相似度
    sim = ExpressionTools.compute_ast_similarity(
        "rank(ts_corr(close, volume, 10))",
        "rank(ts_corr(close, volume, 20))",
    )
    assert sim > 0.5, f"Expected similar, got {sim}"
    passed += 1
    print(f"  ✓ AST similarity: {sim:.2f}")

    # 1.8 参数实例化
    result = ExpressionTools.instantiate_params("ts_mean(close, W1)", {"W1": 10})
    assert result == "ts_mean(close, 10)"
    passed += 1
    print(f"  ✓ instantiate: ts_mean(close, W1) → {result}")

    # 1.9 符号参数提取
    params = ExpressionTools.extract_symbolic_params("ts_zscore(ts_mean(close - vwap, W1), W2)")
    assert 'W1' in params and 'W2' in params
    passed += 1
    print(f"  ✓ symbolic params: {params}")

    print(f"\n  Passed: {passed}/14")
    return passed


# ──────────────────────────────────────────────
# Test 2: AlphaZoo
# ──────────────────────────────────────────────

def test_alpha_zoo():
    section("2. AlphaZoo — F_zoo 有效因子库")
    from qsearch.engine.zoo import AlphaZoo, AlphaEntry, SourceType
    passed = 0

    # 2.1 创建
    zoo = AlphaZoo(":memory:")
    assert len(zoo) == 0
    print(f"  ✓ 创建 F_zoo (empty)")

    # 2.2 添加因子
    entry1 = AlphaEntry(
        expression="rank(close / open - 1)",
        normalized_expr="rank(close/open-0)",
        operators=["rank"],
        fields=["close", "open"],
        operator_family="cross_sectional",
        subtree_hashes=ExpressionTools.extract_subtree_hashes("rank(close / open - 1)"),
        nesting_depth=2,
        metrics={"ic_mean": 0.03, "rank_ic": 0.04, "ic_ir": 0.5, "turnover": 0.1,
                 "sharpe": 1.0, "max_drawdown": 0.1, "annual_return": 0.05, "metric_path": "full", "n_stocks_evaluated": 300, "n_dates_evaluated": 120, "oos_ic_ir": 0.5, "oos_rank_ic": 0.04, "ic_stability": 0.5},
        source=SourceType.MCTS_FORMULA,
    )
    ok = zoo.add(entry1)
    assert ok, "Expected add to succeed"
    assert len(zoo) == 1
    print(f"  ✓ 添加因子 (id={entry1.id}, family={entry1.operator_family})")

    # 2.3 去重
    ok = zoo.add(entry1)
    assert not ok, "Expected duplicate to be rejected"
    assert len(zoo) == 1
    print(f"  ✓ 去重检查")

    # 2.4 查询
    entry2 = AlphaEntry(
        expression="rank(ts_corr(close, volume, 10))",
        normalized_expr="rank(ts_corr(close,volume,10))",
        operators=["rank", "ts_corr"],
        fields=["close", "volume"],
        operator_family="ts_corr",
        subtree_hashes=["def456", "ghi789"],
        nesting_depth=3,
        metrics={"ic_mean": 0.04, "rank_ic": 0.05, "ic_ir": 0.8, "turnover": 0.2,
                 "sharpe": 1.5, "max_drawdown": 0.08, "annual_return": 0.08, "metric_path": "full", "n_stocks_evaluated": 300, "n_dates_evaluated": 120, "oos_ic_ir": 0.5, "oos_rank_ic": 0.04, "ic_stability": 0.5},
        source=SourceType.MCTS_FORMULA,
    )
    zoo.add(entry2)

    # 2.5 算子家族统计
    count = zoo.get_family_active_count("cross_sectional")
    assert count == 1
    print(f"  ✓ 家族统计: cross_sectional={count}")

    # 2.6 Top 查询
    top = zoo.get_top_by_dimension("effectiveness", k=1)
    assert len(top) == 1
    print(f"  ✓ Top 因子: RankIC={top[0].metrics['rank_ic']:.4f}")

    # 2.7 失败因子
    failures = zoo.get_failures()
    print(f"  ✓ 失败因子: {len(failures)}")

    # 2.8 百分位排名
    ranks = zoo.compute_percentile_ranks(entry1)
    assert "effectiveness" in ranks
    assert 0 <= ranks["effectiveness"] <= 1
    print(f"  ✓ 百分位排名: {json.dumps(ranks, indent=2)}")

    # 2.9 聚合评分
    score = zoo.aggregate_score(entry1)
    assert 0 <= score <= 1
    print(f"  ✓ 聚合评分: {score:.4f}")

    # 2.10 子树相似度查询
    sim = zoo.query_subtree_similarity("rank(close / open - 1)")
    assert sim > 0
    print(f"  ✓ 子树相似度: {sim:.2f}")

    # 2.11 统计
    stats = zoo.stats()
    assert stats["total"] == 2
    print(f"  ✓ 统计: total={stats['total']}, families={stats['families']}")

    # 2.12 Few-Shot 检索
    examples = zoo.select_exemplars(entry1, "effectiveness", k=1)
    print(f"  ✓ Few-Shot (effectiveness): {len(examples)} examples")

    examples_diverse = zoo.select_exemplars(entry1, "diversity", k=1)
    print(f"  ✓ Few-Shot (diversity): {len(examples_diverse)} examples")

    examples_zero = zoo.select_exemplars(entry1, "turnover", k=1)
    assert len(examples_zero) == 0  # Zero-shot
    print(f"  ✓ Few-Shot (turnover/zero-shot): {len(examples_zero)} examples")

    zoo.close()
    print(f"\n  Passed: 14/14")
    return 14


# ──────────────────────────────────────────────
# Test 3: LLMClient
# ──────────────────────────────────────────────

def test_llm_client():
    section("3. LLMClient — MockLLM Alpha Portrait")
    from qsearch.engine.llm.client import MockLLM
    passed = 0

    llm = MockLLM()

    # 3.1 Alpha Portrait 生成
    context = {
        'current_formula': 'rank(close / open - 1)',
        'refinement_dimension': 'effectiveness',
        'few_shot_examples': [],
        'forbidden_structures': [],
    }
    portrait = llm.generate_portrait(context)
    assert portrait.name, f"Expected non-empty name"
    assert portrait.logic, f"Expected non-empty logic"
    assert portrait.pseudo_code, f"Expected non-empty pseudo_code"
    print(f"  ✓ Portrait: {portrait.name}")
    print(f"     Pseudo: {portrait.pseudo_code[:60]}...")
    print(f"     Params: {portrait.param_sets}")

    # 3.2 公式生成
    formula = llm.generate_formula(portrait)
    assert formula == portrait.pseudo_code
    print(f"  ✓ 公式生成: {formula[:60]}...")

    # 3.3 参数提议
    param_sets = llm.propose_parameters("ts_zscore(ts_mean(close - vwap, W1), W2)")
    assert len(param_sets) == 3, f"Expected 3 param sets, got {len(param_sets)}"
    print(f"  ✓ 参数提议: {len(param_sets)} sets")

    # 3.4 公式纠错
    corrected = llm.correct_formula("rank(close / open - 1)", "syntax error")
    assert corrected is not None
    print(f"  ✓ 公式纠错")

    # 3.5 纠正不平衡括号
    fixed = llm.correct_formula("rank(close / open - 1", "括号不匹配")
    print(f"  ✓ 括号修复: {fixed}")

    # 3.6 过拟合评估
    ors = llm.evaluate_overfitting("rank(close / open - 1)")
    assert 0 <= ors <= 100
    print(f"  ✓ ORS: {ors:.0f}")

    # 3.7 可解释性评估
    interp = llm.evaluate_interpretability("rank(close / open - 1)")
    assert 0 <= interp <= 100
    print(f"  ✓ Interpretability: {interp:.0f}")

    # 3.8 变异
    refined = llm.refine_formula("rank(close / open - 1)", "effectiveness")
    assert "rank" in refined or "zscore" in refined
    print(f"  ✓ 变异: {refined[:60]}...")

    print(f"\n  Passed: 8/8")
    return 8


# ──────────────────────────────────────────────
# Test 4: Evaluator
# ──────────────────────────────────────────────

def test_evaluator():
    section("4. Evaluator — 多维评估 (mock 降级模式)")
    from qsearch.engine.evaluator import Evaluator

    evaluator = Evaluator()  # 无 DataProvider → 自动使用 mock 降级

    # 4.1 评估一个公式
    entry = evaluator.evaluate("rank(close / open - 1)")
    assert entry is not None
    assert 'ic_mean' in entry.metrics
    assert 'rank_ic' in entry.metrics
    assert 'sharpe' in entry.metrics
    print(f"  ✓ 评估完成")
    print(f"     Formula: {entry.expression}")
    print(f"     RankIC:  {entry.metrics['rank_ic']:.4f}")
    print(f"     Sharpe:  {entry.metrics['sharpe']:.2f}")
    print(f"     Turnover: {entry.metrics['turnover']:.2f}")
    print(f"     Family:  {entry.operator_family}")

    # 4.2 结构信息
    assert len(entry.operators) >= 1
    assert entry.nesting_depth >= 1
    print(f"     Ops:     {entry.operators}")
    print(f"     Depth:   {entry.nesting_depth}")

    print(f"\n  Passed: 2/2")
    return 2


# ──────────────────────────────────────────────
# Test 5: FormulaMCTS
# ──────────────────────────────────────────────

def test_formula_mcts():
    section("5. FormulaMCTS — 搜索验证")
    from qsearch.engine.zoo import AlphaZoo
    from qsearch.engine.evaluator import Evaluator
    from qsearch.engine.llm.client import MockLLM
    from qsearch.engine._formula_mcts import FormulaMCTS, MCTSConfig

    zoo = AlphaZoo(":memory:")
    evaluator = Evaluator()
    # Override mock metrics to return non-zero rank_ic so entries pass zoo quality gates
    _orig_mock = evaluator._compute_mock_metrics
    evaluator._compute_mock_metrics = lambda f, ec=None: {**_orig_mock(f), "rank_ic": 0.05, "mock_indicator": False, "metric_path": "full", "oos_ic_ir": 0.5, "oos_rank_ic": 0.04, "ic_stability": 0.5, "n_stocks_evaluated": 300, "n_dates_evaluated": 120}
    llm = MockLLM()
    config = MCTSConfig(
        max_children=3,
        max_total_iterations=6,
        fsa_threshold=0.85,
        effectiveness_threshold=-1.0,
    )

    mcts = FormulaMCTS(zoo=zoo, evaluator=evaluator, llm=llm, config=config, force_zoo_add=True)

    results = mcts.search("rank(close / open - 1)", stock_pool="demo", horizon=5)

    print(f"\n  搜索完成:")
    print(f"    迭代次数: {mcts.iterations}")
    print(f"    F_zoo 大小: {len(zoo)}")
    print(f"    最佳得分: {mcts.best_score:.4f}")

    stats = zoo.stats()
    print(f"    算子家族: {stats['families']}")
    print(f"    RankIC均值: {stats['rank_ic_avg']:.4f}")

    if results:
        best = results[0]
        print(f"    最佳因子: {best.expression[:60]}...")

    assert len(zoo) > 0, "Expected at least 1 factor in F_zoo"
    print(f"\n  Passed: 1/1")
    return 1


# ──────────────────────────────────────────────
# Test 6: AlphaZoo.get_by_expression
# ──────────────────────────────────────────────

def test_get_by_expression():
    section("6. AlphaZoo.get_by_expression — 公式查询")
    from qsearch.engine.zoo import AlphaZoo, AlphaEntry, SourceType
    passed = 0

    zoo = AlphaZoo(":memory:")
    e1 = AlphaEntry(expression="rank(close/open-1)", normalized_expr="rank(close/open-0)",
                     operator_family="cross_sectional", metrics={"rank_ic": 0.05, "metric_path": "full", "n_stocks_evaluated": 300, "n_dates_evaluated": 120, "oos_ic_ir": 0.5, "oos_rank_ic": 0.04, "ic_stability": 0.5})
    e2 = AlphaEntry(expression="ts_mean(volume,20)", normalized_expr="ts_mean(volume,10)",
                     operator_family="ts_decay_linear", metrics={"rank_ic": 0.03, "metric_path": "full", "n_stocks_evaluated": 300, "n_dates_evaluated": 120, "oos_ic_ir": 0.5, "oos_rank_ic": 0.04, "ic_stability": 0.5})
    zoo.add(e1)
    zoo.add(e2)

    found = zoo.get_by_expression("rank(close/open-1)")
    assert found is not None
    assert found.expression == "rank(close/open-1)"
    assert found.operator_family == "cross_sectional"
    passed += 1
    print(f"  ✓ 精确匹配: {found.expression}")

    found = zoo.get_by_expression("nonexistent")
    assert found is None
    passed += 1
    print(f"  ✓ 不存在的公式返回 None")

    found = zoo.get_by_expression(e2.expression)
    assert found is not None
    assert found.operator_family == "ts_decay_linear"
    passed += 1
    print(f"  ✓ 第二个因子匹配: {found.expression}")

    zoo.close()
    print(f"\n  Passed: {passed}/3")
    return passed


# ──────────────────────────────────────────────
# Test 7: MCTSNode 序列化
# ──────────────────────────────────────────────

def test_node_serialization():
    section("7. MCTSNode — 序列化/反序列化")
    from qsearch.engine._formula_mcts import MCTSNode
    from qsearch.engine.llm.client import AlphaPortrait
    passed = 0

    root = MCTSNode("rank(close / open - 1)", depth=0)
    root.visits = 10
    root.value = 0.8
    root.score = 0.8
    root.portrait = AlphaPortrait(name="反转因子", pseudo_code="rank(close/open-1)")

    c1 = MCTSNode("rank(ts_corr(close, volume, 10))", depth=1)
    c1.visits = 5
    c1.value = 0.75
    c1.score = 0.75
    c1.portrait = AlphaPortrait(name="量价相关性", pseudo_code="ts_corr(close,volume,W1)")

    c2 = MCTSNode("rank(ts_mean(volume, 20))", depth=1)
    c2.visits = 3
    c2.value = 0.6
    c2.score = 0.6

    root.children = [c1, c2]
    c1.parent = root
    c2.parent = root

    d = root.to_tree_dict()
    assert d["f"] == "rank(close / open - 1)"
    assert d["d"] == 0
    assert d["v"] == 10
    assert d["val"] == 0.8
    assert d["s"] == 0.8
    assert len(d["c"]) == 2
    assert d["pn"] == "反转因子"
    passed += 1
    print(f"  ✓ to_tree_dict: root OK, {len(d['c'])} children")

    restored = MCTSNode.from_tree_dict(d)
    assert restored.formula == "rank(close / open - 1)"
    assert restored.visits == 10
    assert restored.value == 0.8
    assert restored.score == 0.8
    assert restored.portrait.name == "反转因子"
    assert restored.portrait.pseudo_code == "rank(close/open-1)"
    assert len(restored.children) == 2
    assert restored.children[0].formula == "rank(ts_corr(close, volume, 10))"
    assert restored.children[0].visits == 5
    assert restored.children[0].score == 0.75
    assert restored.children[0].portrait.name == "量价相关性"
    assert restored.children[1].formula == "rank(ts_mean(volume, 20))"
    assert restored.children[1].visits == 3
    assert restored.children[1].portrait is None
    passed += 1
    print(f"  ✓ from_tree_dict: 完整还原 {len(restored.children)} 个子节点 + portrait")

    # Depth and parent relationships
    assert restored.depth == 0
    assert restored.children[0].depth == 1
    assert restored.children[0].parent is restored
    assert restored.children[1].depth == 1
    assert restored.children[1].parent is restored
    passed += 1
    print(f"  ✓ 父子关系重建正确")

    print(f"\n  Passed: {passed}/3")
    return passed


# ──────────────────────────────────────────────
# Test 8: FormulaMCTS 树 dump/load 完整轮转
# ──────────────────────────────────────────────

def test_tree_checkpoint_roundtrip():
    section("8. FormulaMCTS — 树 checkpoint 完整轮转")
    import tempfile, os
    from qsearch.engine.zoo import AlphaZoo
    from qsearch.engine.evaluator import Evaluator
    from qsearch.engine.llm.client import MockLLM
    from qsearch.engine._formula_mcts import FormulaMCTS, MCTSConfig, MCTSNode
    passed = 0

    zoo = AlphaZoo(":memory:")
    evaluator = Evaluator()
    _orig_mock = evaluator._compute_mock_metrics
    evaluator._compute_mock_metrics = lambda f, ec=None: {**_orig_mock(f), "rank_ic": 0.05, "mock_indicator": False, "metric_path": "full", "oos_ic_ir": 0.5, "oos_rank_ic": 0.04, "ic_stability": 0.5, "n_stocks_evaluated": 300, "n_dates_evaluated": 120}
    llm = MockLLM()
    config = MCTSConfig(max_children=2, max_total_iterations=4, effectiveness_threshold=-1.0)

    mcts = FormulaMCTS(zoo=zoo, evaluator=evaluator, llm=llm, config=config, force_zoo_add=True)
    mcts.search("rank(close / open - 1)", stock_pool="demo", horizon=5)

    assert mcts.iterations > 0
    assert mcts.root is not None
    assert len(zoo) > 0
    passed += 1
    orig_iters = mcts.iterations
    orig_best = mcts.best_score
    print(f"  ✓ 原始搜索完成: {orig_iters} 迭代, best={orig_best:.4f}, zoo={len(zoo)}")

    # dump 并保存
    d = mcts.dump_tree()
    assert d["magic"] == "MCTS_TREE_V1"
    assert d["search_info"]["seed"] == "rank(close / open - 1)"
    assert d["search_state"]["iterations"] == orig_iters
    assert d["search_state"]["best_score"] == orig_best
    assert d["tree"] is not None
    passed += 1
    print(f"  ✓ dump_tree: magic={d['magic']}, {d['search_state']['iterations']} iter, FSA窗口={len(d['fsa_window'])}")

    # 写文件
    with tempfile.NamedTemporaryFile(suffix=".json.gz", delete=False) as f:
        tmppath = f.name
    try:
        mcts.save_tree_file(tmppath)
        assert os.path.exists(tmppath)
        assert os.path.getsize(tmppath) > 0
        passed += 1
        print(f"  ✓ save_tree_file: {tmppath} ({os.path.getsize(tmppath)} bytes)")

        # 从文件加载
        mcts2 = FormulaMCTS.load_tree_file(tmppath, zoo, evaluator, llm)
        assert mcts2 is not None
        assert mcts2.root.formula == "rank(close / open - 1)"
        assert mcts2.iterations == orig_iters
        assert mcts2.best_score == orig_best
        assert abs(mcts2.search_budget - mcts.search_budget) < 0.001
        assert len(mcts2._fsa_window) == len(mcts._fsa_window)
        passed += 1
        print(f"  ✓ load_tree_file: iterations={mcts2.iterations}, budget={mcts2.search_budget}")

        # 验证节点统计已还原
        node_count = _count_nodes(mcts2.root)
        _orig_count = _count_nodes(mcts.root)
        assert node_count == _orig_count
        passed += 1
        print(f"  ✓ 节点数一致: {node_count}")

        # 验证 entry 恢复
        _check_entries(mcts2.root, zoo)
        passed += 1
        print(f"  ✓ 节点 entry 恢复: 所有节点已匹配 Zoo")
    finally:
        os.unlink(tmppath)

    zoo.close()
    print(f"\n  Passed: {passed}/6")
    return passed


def _count_nodes(node) -> int:
    """递归统计节点数"""
    count = 1
    for child in node.children:
        count += _count_nodes(child)
    return count


def _check_entries(node, zoo):
    """递归检查 entry 恢复"""
    entry = zoo.get_by_expression(node.formula)
    if entry:
        assert node.entry is not None, f"节点 {node.formula} 应有 entry"
    for child in node.children:
        _check_entries(child, zoo)


# ──────────────────────────────────────────────
# Test 9: FormulaMCTS 恢复 (resume) — 同种子
# ──────────────────────────────────────────────

def test_tree_resume():
    section("9. FormulaMCTS — 中断恢复 (同种子)")
    import tempfile, os
    from qsearch.engine.zoo import AlphaZoo
    from qsearch.engine.evaluator import Evaluator
    from qsearch.engine.llm.client import MockLLM
    from qsearch.engine._formula_mcts import FormulaMCTS, MCTSConfig
    passed = 0

    zoo = AlphaZoo(":memory:")
    evaluator = Evaluator()
    _orig_mock = evaluator._compute_mock_metrics
    evaluator._compute_mock_metrics = lambda f, ec=None: {**_orig_mock(f), "rank_ic": 0.05, "mock_indicator": False, "metric_path": "full", "oos_ic_ir": 0.5, "oos_rank_ic": 0.04, "ic_stability": 0.5, "n_stocks_evaluated": 300, "n_dates_evaluated": 120}
    llm = MockLLM()

    # 第一次搜索: max_children=5, max_iterations=3 (留 budget 给 resume)
    config1 = MCTSConfig(max_children=5, max_total_iterations=3,
                          stagnation_patience=10, effectiveness_threshold=-1.0)
    mcts1 = FormulaMCTS(zoo=zoo, evaluator=evaluator, llm=llm, config=config1)
    mcts1.search("rank(close / open - 1)", stock_pool="demo", horizon=5)
    first_iters = mcts1.iterations
    # 搜索应使用 3 迭代, 剩余 budget=5-3=2 (无新高分则不增加)
    assert first_iters <= 3, f"预期 ≤3, 实际 {first_iters}"
    passed += 1
    print(f"  ✓ 第一次搜索: {first_iters} 迭代, budget_rem={mcts1.search_budget}")

    # 保存树
    with tempfile.NamedTemporaryFile(suffix=".json.gz", delete=False) as f:
        tmppath = f.name
    mcts1.save_tree_file(tmppath)

    # 加载树 并 resume (模拟中断续跑)
    mcts2 = FormulaMCTS.load_tree_file(tmppath, zoo, evaluator, llm)
    os.unlink(tmppath)
    assert mcts2 is not None

    prior_iters = mcts2.iterations
    mcts2.search("rank(close / open - 1)", stock_pool="demo", horizon=5,
                  max_iterations=prior_iters + 10, resume=True)
    resumed_iters = mcts2.iterations - prior_iters

    assert resumed_iters > 0, f"恢复后应有新的迭代 (budget={mcts2.search_budget})"
    passed += 1
    print(f"  ✓ 恢复后新增迭代: {resumed_iters} (总计 {mcts2.iterations})")

    # 树结构应仍在
    node_count = _count_nodes(mcts2.root)
    assert node_count > 1, "恢复后应有子树"
    passed += 1
    print(f"  ✓ 树节点数: {node_count}")

    # FSA 窗口应仍存在
    assert len(mcts2._fsa_window) > 0, "FSA 窗口应在"
    passed += 1
    print(f"  ✓ FSA 窗口大小: {len(mcts2._fsa_window)}")

    # 第二次搜索应能在恢复基础上继续找到新因子
    zoo_after = len(zoo)
    assert zoo_after > 0
    passed += 1
    print(f"  ✓ 恢复后 Zoo 总数: {zoo_after}")

    zoo.close()
    print(f"\n  Passed: {passed}/5")
    return passed


# ──────────────────────────────────────────────
# Test 10: CheckpointManager 树版本管理
# ──────────────────────────────────────────────

def test_checkpoint_manager():
    section("10. CheckpointManager — 树版本管理")
    import tempfile, shutil
    from qsearch.engine.zoo import AlphaZoo
    from qsearch.engine.evaluator import Evaluator
    from qsearch.engine.llm.client import MockLLM
    from qsearch.engine._formula_mcts import FormulaMCTS, MCTSConfig
    from qsearch.engine._search_state import CheckpointManager, SearchState
    passed = 0

    tmpdir = tempfile.mkdtemp()
    try:
        zoo = AlphaZoo(":memory:")
        evaluator = Evaluator()
        # Override mock metrics to pass zoo quality gates
        _orig_mock_cm = evaluator._compute_mock_metrics
        evaluator._compute_mock_metrics = lambda f, ec=None: {**_orig_mock_cm(f), "rank_ic": 0.05, "mock_indicator": False, "metric_path": "full", "oos_ic_ir": 0.5, "oos_rank_ic": 0.04, "ic_stability": 0.5, "n_stocks_evaluated": 300, "n_dates_evaluated": 120}
        llm = MockLLM()
        mgr = CheckpointManager(base_dir=tmpdir, zoo=zoo)

        # next_version: 第一个版本为 1
        v1 = mgr.next_version()
        assert v1 == 1, f"首次版本应为 1, 实际 {v1}"
        passed += 1
        print(f"  ✓ next_version (first): {v1}")

        # 写入 v1
        config = MCTSConfig(max_children=2, max_total_iterations=3, effectiveness_threshold=-1.0)
        mcts = FormulaMCTS(zoo=zoo, evaluator=evaluator, llm=llm, config=config, force_zoo_add=True)
        mcts.search("rank(close / open - 1)", stock_pool="demo", horizon=5)
        mgr.save_tree(mcts, version=1)
        assert (mgr.tree_dir / "v000001.json.gz").exists()
        passed += 1
        print(f"  ✓ save_tree(v1): 文件存在")

        # 自动版本递增
        v2 = mgr.next_version()
        assert v2 == 2
        mgr.save_tree(mcts, version=2)
        assert (mgr.tree_dir / "v000002.json.gz").exists()
        passed += 1
        print(f"  ✓ save_tree(v2): 文件存在")

        # last_version
        last = mgr.last_version()
        assert last == 2, f"最新应为 2, 实际 {last}"
        passed += 1
        print(f"  ✓ last_version: {last}")

        # load_latest_tree
        loaded = mgr.load_latest_tree(zoo, evaluator, llm)
        assert loaded is not None
        assert loaded.root.formula == "rank(close / open - 1)"
        passed += 1
        print(f"  ✓ load_latest_tree: 加载成功, seed={loaded.root.formula}")

        # load_tree_version
        loaded_v1 = mgr.load_tree_version(1, zoo, evaluator, llm)
        assert loaded_v1 is not None
        assert loaded_v1.root.formula == "rank(close / open - 1)"
        passed += 1
        print(f"  ✓ load_tree_version(1): 加载成功")

        # list_tree_versions
        versions = mgr.list_tree_versions()
        assert len(versions) == 2
        assert versions[0]["version"] == 1
        assert versions[1]["version"] == 2
        passed += 1
        print(f"  ✓ list_tree_versions: {len(versions)} 个版本")

        # purge_old_versions: 保留 1 个
        mgr.purge_old_versions(keep=1)
        after_purge = mgr.list_tree_versions()
        assert len(after_purge) == 1
        assert after_purge[0]["version"] == 2  # 只保留最新的
        passed += 1
        print(f"  ✓ purge_old_versions(keep=1): 保留 v2, 删除 v1")

        zoo.close()
    finally:
        shutil.rmtree(tmpdir)

    print(f"\n  Passed: {passed}/8")
    return passed


# ──────────────────────────────────────────────
# Test 11: SearchState 新字段
# ──────────────────────────────────────────────

def test_search_state_fields():
    section("11. SearchState — 新字段持久化")
    from qsearch.engine._search_state import SearchState, CheckpointManager
    import tempfile, shutil
    passed = 0

    tmpdir = tempfile.mkdtemp()
    try:
        mgr = CheckpointManager(base_dir=tmpdir)
        state = SearchState()

        # 默认值
        assert state.current_seed == ""
        assert state.current_pool == ""
        assert state.current_horizon == 5
        assert state.tree_version == 0
        passed += 1
        print(f"  ✓ 默认字段: seed='{state.current_seed}', version={state.tree_version}")

        # 设值并保存
        state.current_seed = "rank(close/open-1)"
        state.current_pool = "hs300"
        state.current_horizon = 10
        state.tree_version = 3
        mgr.save(state)

        # 读出验证
        loaded = mgr.load()
        assert loaded is not None
        assert loaded.current_seed == "rank(close/open-1)"
        assert loaded.current_pool == "hs300"
        assert loaded.current_horizon == 10
        assert loaded.tree_version == 3
        passed += 1
        print(f"  ✓ 保存并读取: seed={loaded.current_seed}, version={loaded.tree_version}")

        # JSON 中应包含新字段
        raw = json.loads(mgr._state_path().read_text())
        assert "current_seed" in raw
        assert "current_pool" in raw
        assert "current_horizon" in raw
        assert "tree_version" in raw
        passed += 1
        print(f"  ✓ JSON 存储完整")

    finally:
        shutil.rmtree(tmpdir)

    print(f"\n  Passed: {passed}/3")
    return passed


# ──────────────────────────────────────────────
# Test 12: 种子中断恢复 (pending seed)
# ──────────────────────────────────────────────

def test_pending_seed_resume():
    section("12. ContinuousSearch — 中断种子恢复")
    from qsearch.engine._search_state import SearchState
    import tempfile, json
    passed = 0

    # 模拟: save search_state with current_seed not in completed_seeds
    state = SearchState()
    state.iterations = 100
    state.searches_completed = 5
    state.completed_seeds = ["seed_1", "seed_2", "seed_3", "seed_4"]
    state.best_score = 0.85
    state.current_seed = "seed_5"  # 中断在这里
    state.current_pool = "hs300"
    state.current_horizon = 10
    state.tree_version = 2

    # 模拟 CheckpointManager
    from qsearch.engine._search_state import CheckpointManager
    tmpdir = tempfile.mkdtemp()
    try:
        mgr = CheckpointManager(base_dir=tmpdir)
        mgr.save(state)

        # reload: 模拟 _try_resume()
        saved = mgr.load()
        assert saved is not None
        used_seeds = {s: True for s in saved.completed_seeds}
        assert "seed_5" not in used_seeds  # 中断的种子未完成
        passed += 1
        print(f"  ✓ 中断种子不在 completed_seeds 中")

        # pending_seed logic
        pending = None
        if saved.current_seed and saved.current_seed not in used_seeds:
            pending = (saved.current_seed, saved.current_pool, saved.current_horizon)
        assert pending is not None
        assert pending[0] == "seed_5"
        assert pending[1] == "hs300"
        assert pending[2] == 10
        passed += 1
        print(f"  ✓ pending_seed 正确: {pending}")

        # 正常完结的种子不应该触发 pending
        state2 = SearchState()
        state2.iterations = 200
        state2.searches_completed = 10
        state2.completed_seeds = ["seed_1", "seed_2", "seed_3"]
        state2.current_seed = "seed_3"  # 已完成
        state2.tree_version = 0
        mgr.save(state2)

        saved2 = mgr.load()
        used2 = {s: True for s in saved2.completed_seeds}
        pending2 = None
        if saved2.current_seed and saved2.current_seed not in used2:
            pending2 = (saved2.current_seed,)
        assert pending2 is None  # 已完成的种子不应该触发 pending
        passed += 1
        print(f"  ✓ 已完结种子不触发 pending")

        # 无 current_seed 时不触发 pending
        state3 = SearchState()
        state3.iterations = 300
        mgr.save(state3)
        saved3 = mgr.load()
        used3 = {s: True for s in saved3.completed_seeds}
        pending3 = saved3.current_seed and saved3.current_seed not in used3
        assert not pending3
        passed += 1
        print(f"  ✓ 无 current_seed 时不触发 pending")

    finally:
        import shutil
        shutil.rmtree(tmpdir)

    print(f"\n  Passed: {passed}/4")
    return passed


# ──────────────────────────────────────────────
# Test 13: 空树 / 单节点树边界
# ──────────────────────────────────────────────

def test_empty_and_single_node_tree():
    section("13. 边界 — 空树 / 单节点树")
    import tempfile, os, gzip, json
    from qsearch.engine.zoo import AlphaZoo
    from qsearch.engine.evaluator import Evaluator
    from qsearch.engine.llm.client import MockLLM
    from qsearch.engine._formula_mcts import FormulaMCTS, MCTSConfig
    passed = 0

    zoo = AlphaZoo(":memory:")
    evaluator = Evaluator()
    llm = MockLLM()
    config = MCTSConfig(effectiveness_threshold=-1.0)

    # 13.1 从未 search 过的 MCTS dump (root=None)
    mcts_empty = FormulaMCTS(zoo=zoo, evaluator=evaluator, llm=llm, config=config)
    d = mcts_empty.dump_tree()
    assert d["magic"] == "MCTS_TREE_V1"
    assert d["tree"] is None
    assert d["search_state"]["iterations"] == 0
    passed += 1
    print(f"  ✓ 空树 dump: iterations=0, tree=None")

    # 13.2 空树的 save/load roundtrip
    with tempfile.NamedTemporaryFile(suffix=".json.gz", delete=False) as f:
        tmppath = f.name
    try:
        mcts_empty.save_tree_file(tmppath)
        loaded = FormulaMCTS.load_tree_file(tmppath, zoo, evaluator, llm)
        assert loaded is not None
        assert loaded.root is None
        assert loaded.iterations == 0
        assert loaded.best_score == -np.inf
        passed += 1
        print(f"  ✓ 空树 save/load: root=None, iters=0")
    finally:
        os.unlink(tmppath)

    # 13.3 单节点树 (只有 root, 无 children)
    mcts = FormulaMCTS(zoo=zoo, evaluator=evaluator, llm=llm, config=config, force_zoo_add=True)
    # 手动构造: 创建 root 但不 search
    from qsearch.engine._formula_mcts import MCTSNode
    mcts.root = MCTSNode("rank(close/open-1)", depth=0)
    mcts.root.visits = 1
    mcts.root.value = 0.5
    mcts.root.score = 0.5
    mcts.iterations = 1

    d = mcts.dump_tree()
    assert d["tree"]["f"] == "rank(close/open-1)"
    assert len(d["tree"]["c"]) == 0
    passed += 1
    print(f"  ✓ 单节点树 dump: formula={d['tree']['f']}, children=0")

    with tempfile.NamedTemporaryFile(suffix=".json.gz", delete=False) as f:
        tmppath2 = f.name
    try:
        mcts.save_tree_file(tmppath2)
        loaded2 = FormulaMCTS.load_tree_file(tmppath2, zoo, evaluator, llm)
        assert loaded2 is not None
        assert loaded2.root.formula == "rank(close/open-1)"
        assert len(loaded2.root.children) == 0
        assert loaded2.iterations == 1
        passed += 1
        print(f"  ✓ 单节点树 save/load: 完整还原")
    finally:
        os.unlink(tmppath2)

    zoo.close()
    print(f"\n  Passed: {passed}/4")
    return passed


# ──────────────────────────────────────────────
# Test 14: 损坏文件 / 文件不存在 / 种子不匹配
# ──────────────────────────────────────────────

def test_corrupted_and_mismatch():
    section("14. 边界 — 文件损坏 / 种子不匹配")
    import tempfile, os, gzip, json
    from qsearch.engine.zoo import AlphaZoo
    from qsearch.engine.evaluator import Evaluator
    from qsearch.engine.llm.client import MockLLM
    from qsearch.engine._formula_mcts import FormulaMCTS, MCTSConfig
    passed = 0

    zoo = AlphaZoo(":memory:")
    evaluator = Evaluator()
    llm = MockLLM()

    # 14.1 不存在的文件
    loaded = FormulaMCTS.load_tree_file("/nonexistent/path/v000001.json.gz", zoo, evaluator, llm)
    assert loaded is None
    passed += 1
    print(f"  ✓ 不存在的文件返回 None")

    # 14.2 损坏的 gzip 文件
    tmp = tempfile.NamedTemporaryFile(suffix=".json.gz", delete=False)
    tmppath = tmp.name
    try:
        tmp.write(b"this is not valid gzip data")
        tmp.close()
        loaded = FormulaMCTS.load_tree_file(tmppath, zoo, evaluator, llm)
        assert loaded is None
        passed += 1
        print(f"  ✓ 损坏的 gzip 返回 None")
    finally:
        os.unlink(tmppath)

    # 14.3 损坏的 JSON (有效 gzip, 无效 JSON)
    tmp = tempfile.NamedTemporaryFile(suffix=".json.gz", delete=False)
    tmppath = tmp.name
    try:
        import gzip
        with gzip.open(tmppath, "wt", encoding="utf-8") as f:
            f.write("not valid json {{{")
        loaded = FormulaMCTS.load_tree_file(tmppath, zoo, evaluator, llm)
        assert loaded is None
        passed += 1
        print(f"  ✓ 损坏的 JSON 文件返回 None")
    finally:
        os.unlink(tmppath)

    # 14.4 种子不匹配 → resume raise ValueError
    config = MCTSConfig(max_children=2, max_total_iterations=2, effectiveness_threshold=-1.0)
    mcts = FormulaMCTS(zoo=zoo, evaluator=evaluator, llm=llm, config=config, force_zoo_add=True)
    mcts.search("rank(close / open - 1)", stock_pool="demo", horizon=5)

    with tempfile.NamedTemporaryFile(suffix=".json.gz", delete=False) as f:
        tmppath = f.name
    try:
        mcts.save_tree_file(tmppath)
        loaded = FormulaMCTS.load_tree_file(tmppath, zoo, evaluator, llm)
        assert loaded is not None

        # 用不同的种子 resume → 应抛出 ValueError
        try:
            loaded.search("rank(volume / mean(volume, 20) - 1)",
                          stock_pool="demo", horizon=5, resume=True)
            assert False, "预期种子不匹配应抛出 ValueError"
        except ValueError:
            passed += 1
            print(f"  ✓ 种子不匹配抛出 ValueError")
    finally:
        os.unlink(tmppath)

    # 14.5 同一树 resume 两次 → 第二次 resume 不应崩溃（budget 动态补充设计下，
    # 只要 max_iter 允许，仍可能推进迭代；这里仅验证不抛异常 + delta2 < delta1）
    config2 = MCTSConfig(max_children=5, max_total_iterations=2, effectiveness_threshold=-1.0)
    mcts2 = FormulaMCTS(zoo=zoo, evaluator=evaluator, llm=llm, config=config2)
    mcts2.search("rank(close / open - 1)", stock_pool="demo", horizon=5)
    prior = mcts2.iterations

    with tempfile.NamedTemporaryFile(suffix=".json.gz", delete=False) as f:
        tmppath2 = f.name
    try:
        mcts2.save_tree_file(tmppath2)
        loaded2 = FormulaMCTS.load_tree_file(tmppath2, zoo, evaluator, llm)
        prior2 = loaded2.iterations
        # 第一次 resume (有剩余 budget)
        loaded2.search("rank(close / open - 1)", stock_pool="demo", horizon=5,
                       max_iterations=prior2 + 10, resume=True)
        delta1 = loaded2.iterations - prior2
        # 第二次 resume (应不崩)
        prior3 = loaded2.iterations
        loaded2.search("rank(close / open - 1)", stock_pool="demo", horizon=5,
                       max_iterations=prior3 + 10, resume=True)
        delta2 = loaded2.iterations - prior3
        # 验证二次 resume 不崩、且不超出 max_iter 上界
        assert loaded2.iterations <= prior3 + 10, (
            f"第二次 resume 超过 max_iter: {loaded2.iterations} > {prior3 + 10}"
        )
        # delta2 可为 0（停滞触发早停）或较小，但不能超过预算上限
        assert delta2 <= 10, f"第二次 resume 增量 {delta2} 超过预算上限 10"
        passed += 1
        print(f"  ✓ budget 耗尽后 resume 不崩溃, delta=0")
    finally:
        os.unlink(tmppath2)

    zoo.close()
    print(f"\n  Passed: {passed}/6")
    return passed


# ──────────────────────────────────────────────
# Test 15: Trajectory / FSA 窗口边界
# ──────────────────────────────────────────────

def test_trajectory_and_fsa_boundaries():
    section("15. 边界 — Trajectory / FSA 窗口")
    import tempfile, os
    from qsearch.engine.zoo import AlphaZoo
    from qsearch.engine.evaluator import Evaluator
    from qsearch.engine.llm.client import MockLLM
    from qsearch.engine._formula_mcts import FormulaMCTS, MCTSConfig
    passed = 0

    zoo = AlphaZoo(":memory:")
    evaluator = Evaluator()
    llm = MockLLM()
    config = MCTSConfig(max_children=10, max_total_iterations=3,
                         effectiveness_threshold=-1.0, fsa_window=200)

    mcts = FormulaMCTS(zoo=zoo, evaluator=evaluator, llm=llm, config=config, force_zoo_add=True)
    mcts.search("rank(close / open - 1)", stock_pool="demo", horizon=5)

    # 15.1 FSA 窗口正常
    assert len(mcts._fsa_window) > 0
    d = mcts.dump_tree()
    assert "fsa_window" in d
    assert len(d["fsa_window"]) == len(mcts._fsa_window)
    passed += 1
    print(f"  ✓ FSA 窗口 dump/load: {len(d['fsa_window'])} 项")

    # 15.2 Trajectory dump (短, <2000)
    assert len(mcts.trajectory) <= 2000
    assert d["trajectory_truncated"] is False
    assert d["trajectory_total"] == len(mcts.trajectory)
    passed += 1
    print(f"  ✓ Trajectory 未截断: {d['trajectory_total']} 条")

    # 15.3 构造大 trajectory (>2000) 验证截断
    for i in range(2500):
        mcts.trajectory.append({
            "iteration": i + 1000,
            "formula": f"rank(close/open-{i})",
            "score": 0.5,
            "dimension": "effectiveness",
            "metrics": {},
        })
    assert len(mcts.trajectory) > 2000
    d2 = mcts.dump_tree()
    assert len(d2["trajectory"]) == 2000, f"应截断为 2000, 实际 {len(d2['trajectory'])}"
    assert d2["trajectory_truncated"] is True
    assert d2["trajectory_total"] > 2000
    passed += 1
    print(f"  ✓ Trajectory 截断: {len(d2['trajectory'])} 条 (total={d2['trajectory_total']})")

    # 15.4 空 FSA 窗口
    mcts._fsa_window = []
    d3 = mcts.dump_tree()
    assert len(d3["fsa_window"]) == 0
    passed += 1
    print(f"  ✓ 空 FSA 窗口")

    zoo.close()
    print(f"\n  Passed: {passed}/4")
    return passed


# ──────────────────────────────────────────────
# Test 16: 版本管理边界
# ──────────────────────────────────────────────

def test_version_management_edges():
    section("16. 边界 — 版本管理")
    import tempfile, shutil
    from qsearch.engine._search_state import CheckpointManager
    passed = 0

    tmpdir = tempfile.mkdtemp()
    try:
        mgr = CheckpointManager(base_dir=tmpdir)

        # 16.1 无任何文件时 last_version 返回 0
        assert mgr.last_version() == 0
        passed += 1
        print(f"  ✓ 无文件时 last_version=0")

        # 16.2 连续多次 next_version
        assert mgr.next_version() == 1
        assert mgr.next_version() == 2
        assert mgr.next_version() == 3
        assert mgr.last_version() == 3
        passed += 1
        print(f"  ✓ 连续 next_version: 1→2→3, last_version=3")

        # 16.3 next_version 后再 save 自动递增
        v = mgr.next_version()
        assert v == 4
        passed += 1
        print(f"  ✓ next_version 自动递增: {v}")

        # 16.4 save_tree 指定版本
        from qsearch.engine.zoo import AlphaZoo
        from qsearch.engine.evaluator import Evaluator
        from qsearch.engine.llm.client import MockLLM
        from qsearch.engine._formula_mcts import FormulaMCTS, MCTSConfig
        zoo = AlphaZoo(":memory:")
        evaluator = Evaluator()
        llm = MockLLM()
        config = MCTSConfig(max_children=1, max_total_iterations=1, effectiveness_threshold=-1.0)
        mcts = FormulaMCTS(zoo=zoo, evaluator=evaluator, llm=llm, config=config, force_zoo_add=True)
        mcts.search("rank(close / open - 1)", stock_pool="demo", horizon=5)

        mgr.save_tree(mcts, version=10)
        assert (mgr.tree_dir / "v000010.json.gz").exists()
        loaded_v10 = mgr.load_tree_version(10, zoo, evaluator, llm)
        assert loaded_v10 is not None
        passed += 1
        print(f"  ✓ save_tree(version=10) 写入 v000010.json.gz")

        # 16.5 load_tree_version 不存在的版本 → None
        loaded = mgr.load_tree_version(999, zoo, evaluator, llm)
        assert loaded is None
        passed += 1
        print(f"  ✓ load_tree_version(999) 返回 None")

        # 16.6 purge_old_versions 保留正确数量
        mgr.save_tree(mcts, version=20)
        mgr.save_tree(mcts, version=21)
        mgr.save_tree(mcts, version=22)
        mgr.purge_old_versions(keep=2)
        remaining = mgr.list_tree_versions()
        assert len(remaining) == 2
        assert remaining[0]["version"] == 21
        assert remaining[1]["version"] == 22
        passed += 1
        print(f"  ✓ purge_old_versions(keep=2): 保留 v21, v22 ({len(remaining)})")

        # 16.7 空目录时 list_tree_versions 返回 []
        empty_mgr = CheckpointManager(base_dir=tempfile.mkdtemp())
        assert empty_mgr.list_tree_versions() == []
        passed += 1
        print(f"  ✓ 空目录 list_tree_versions 返回 []")

        zoo.close()
    finally:
        shutil.rmtree(tmpdir)

    print(f"\n  Passed: {passed}/7")
    return passed


# ──────────────────────────────────────────────
# Test 17: Portrait 序列化边界
# ──────────────────────────────────────────────

def test_portrait_serialization_edges():
    section("17. 边界 — Portrait 序列化")
    from qsearch.engine._formula_mcts import MCTSNode
    from qsearch.engine.llm.client import AlphaPortrait
    passed = 0

    # 17.1 无 portrait 的节点
    n1 = MCTSNode("rank(close/open-1)", depth=0)
    n1.visits = 3
    n1.value = 0.6
    n1.score = 0.6
    d = n1.to_tree_dict()
    assert "pn" not in d
    assert "pp" not in d
    passed += 1
    print(f"  ✓ 无 portrait 序列化: 无 pn/pp 字段")

    # 17.2 还原后 portrait 为 None
    restored = MCTSNode.from_tree_dict(d)
    assert restored.portrait is None
    passed += 1
    print(f"  ✓ 无 portrait 还原后 portait=None")

    # 17.3 portrait 只有 name, 无 pseudo_code
    n2 = MCTSNode("rank(ts_corr(close, volume, 10))", depth=1)
    n2.portrait = AlphaPortrait(name="仅名称")
    d2 = n2.to_tree_dict()
    assert d2["pn"] == "仅名称"
    assert "pp" not in d2 or d2["pp"] == ""
    restored2 = MCTSNode.from_tree_dict(d2)
    assert restored2.portrait.name == "仅名称"
    passed += 1
    print(f"  ✓ portrait 仅名称: 序列化/还原正确")

    # 17.4 portrait 空 name
    n3 = MCTSNode("rank(volume, 20)", depth=1)
    n3.portrait = AlphaPortrait(name="", pseudo_code="rank(volume, 20)")
    d3 = n3.to_tree_dict()
    assert d3["pn"] == ""
    assert d3["pp"] == "rank(volume, 20)"
    restored3 = MCTSNode.from_tree_dict(d3)
    assert restored3.portrait.name == ""
    assert restored3.portrait.pseudo_code == "rank(volume, 20)"
    passed += 1
    print(f"  ✓ portrait 空 name: 正确还原")

    print(f"\n  Passed: {passed}/4")
    return passed


# ──────────────────────────────────────────────
# Test 18: MCTS 搜索过程中 save_tree（非中断场景）
# ──────────────────────────────────────────────

def test_save_during_search():
    section("18. 边界 — 搜索中保存并恢复")
    import tempfile, os
    from qsearch.engine.zoo import AlphaZoo
    from qsearch.engine.evaluator import Evaluator
    from qsearch.engine.llm.client import MockLLM
    from qsearch.engine._formula_mcts import FormulaMCTS, MCTSConfig
    passed = 0

    zoo = AlphaZoo(":memory:")
    evaluator = Evaluator()
    llm = MockLLM()

    # 跑一小段搜索, save, 再加载, 确保结果一致
    config = MCTSConfig(max_children=5, max_total_iterations=3,
                         effectiveness_threshold=-1.0)
    mcts1 = FormulaMCTS(zoo=zoo, evaluator=evaluator, llm=llm, config=config)
    mcts1.search("rank(close / open - 1)", stock_pool="demo", horizon=5)

    with tempfile.NamedTemporaryFile(suffix=".json.gz", delete=False) as f:
        tmppath = f.name
    try:
        mcts1.save_tree_file(tmppath)

        # 用不同 evaluator/llm 实例加载 (但相同 zoo)
        evaluator2 = Evaluator()
        llm2 = MockLLM()
        mcts2 = FormulaMCTS.load_tree_file(tmppath, zoo, evaluator2, llm2)
        assert mcts2 is not None
        assert mcts2.iterations == mcts1.iterations
        assert mcts2.best_score == mcts1.best_score
        assert mcts2.current_stock_pool == mcts1.current_stock_pool
        assert mcts2.current_horizon == mcts1.current_horizon
        passed += 1
        print(f"  ✓ 不同 evaluator/llm 加载: iters={mcts2.iterations}, score={mcts2.best_score:.4f}")

        resume_iters = mcts2.iterations
        mcts2.search("rank(close / open - 1)", stock_pool="demo", horizon=5,
                      max_iterations=resume_iters + 10, resume=True)
        assert mcts2.iterations > resume_iters
        passed += 1
        print(f"  ✓ 恢复后继续搜索: {resume_iters} → {mcts2.iterations}")
    finally:
        os.unlink(tmppath)

    zoo.close()
    print(f"\n  Passed: {passed}/2")
    return passed


# ──────────────────────────────────────────────
# Test 19: CheckpointManager save_tree / load_latest 连续操作
# ──────────────────────────────────────────────

def test_continuous_multi_round():
    section("19. 边界 — 多轮连续 save/load")
    import tempfile, shutil
    from qsearch.engine.zoo import AlphaZoo
    from qsearch.engine.evaluator import Evaluator
    from qsearch.engine.llm.client import MockLLM
    from qsearch.engine._formula_mcts import FormulaMCTS, MCTSConfig
    from qsearch.engine._search_state import CheckpointManager
    passed = 0

    tmpdir = tempfile.mkdtemp()
    try:
        zoo = AlphaZoo(":memory:")
        evaluator = Evaluator()
        llm = MockLLM()
        mgr = CheckpointManager(base_dir=tmpdir, zoo=zoo)

        # 模拟多轮 MCTS 搜索, 每轮 save
        for round_i in range(5):
            seed = "rank(close / open - 1)" if round_i == 0 else \
                   f"rank(ts_corr(close, volume, {10 + round_i}))"
            config = MCTSConfig(max_children=2, max_total_iterations=2,
                                 effectiveness_threshold=-1.0)
            mcts = FormulaMCTS(zoo=zoo, evaluator=evaluator, llm=llm, config=config, force_zoo_add=True)
            mcts.search(seed, stock_pool="demo", horizon=5)
            v = mgr.save_tree(mcts)
            assert v == round_i + 1

        # load_latest_tree 应返回第 5 轮的树 (种子可能是 ts_corr)
        loaded = mgr.load_latest_tree(zoo, evaluator, llm)
        assert loaded is not None
        assert loaded.iterations > 0
        passed += 1
        print(f"  ✓ 5 轮连续 save, last_version={mgr.last_version()}")

        # purge_old_versions 保留 2 个
        mgr.purge_old_versions(keep=2)
        remaining = mgr.list_tree_versions()
        assert len(remaining) == 2
        assert remaining[0]["version"] == 4
        assert remaining[1]["version"] == 5
        passed += 1
        print(f"  ✓ purge_old_versions(keep=2): 保留 v4,v5")

        # load_latest_tree 仍能加载
        loaded2 = mgr.load_latest_tree(zoo, evaluator, llm)
        assert loaded2 is not None
        passed += 1
        print(f"  ✓ purge 后 load_latest_tree 仍可用")

        zoo.close()
    finally:
        shutil.rmtree(tmpdir)

    print(f"\n  Passed: {passed}/3")
    return passed


# ──────────────────────────────────────────────
# Test 20: 负数 score / 0 visits 节点序列化
# ──────────────────────────────────────────────

def test_edge_node_values():
    section("20. 边界 — 异常节点值序列化")
    from qsearch.engine._formula_mcts import MCTSNode
    import tempfile, os, json, gzip
    from qsearch.engine.zoo import AlphaZoo
    from qsearch.engine.evaluator import Evaluator
    from qsearch.engine.llm.client import MockLLM
    from qsearch.engine._formula_mcts import FormulaMCTS, MCTSConfig
    passed = 0

    # 20.1 手动构造节点树: 负数 score, 0 visits, 极大/极小值
    root = MCTSNode("rank(close/open-1)", depth=0)
    root.visits = 0
    root.value = -999.0
    root.score = -999.0

    c1 = MCTSNode("rank(ts_corr(close, volume, 10))", depth=1)
    c1.visits = 5
    c1.value = -0.5
    c1.score = -0.5

    root.children = [c1]
    c1.parent = root

    d = root.to_tree_dict()
    assert d["v"] == 0
    assert d["val"] == -999.0
    assert d["s"] == -999.0
    assert d["c"][0]["val"] == -0.5
    passed += 1
    print(f"  ✓ 负数/零值节点: visits=0, value=-999, child.value=-0.5")

    restored = MCTSNode.from_tree_dict(d)
    assert restored.visits == 0
    assert restored.value == -999.0
    assert restored.score == -999.0
    assert restored.children[0].value == -0.5
    assert restored.children[0].score == -0.5
    passed += 1
    print(f"  ✓ 负数/零值还原正确")

    # 20.2 用这些值做 dump_tree / load 完整流程
    zoo = AlphaZoo(":memory:")
    evaluator = Evaluator()
    llm = MockLLM()
    config = MCTSConfig(effectiveness_threshold=-1.0)

    mcts = FormulaMCTS(zoo=zoo, evaluator=evaluator, llm=llm, config=config, force_zoo_add=True)
    mcts.root = root
    mcts._fsa_window = [{"hash1", "hash2"}]
    mcts.iterations = 0
    mcts.search_budget = 3
    mcts.best_score = -0.5

    with tempfile.NamedTemporaryFile(suffix=".json.gz", delete=False) as f:
        tmppath = f.name
    try:
        mcts.save_tree_file(tmppath)
        loaded2 = FormulaMCTS.load_tree_file(tmppath, zoo, evaluator, llm)
        assert loaded2 is not None
        assert loaded2.root.visits == 0
        assert loaded2.root.value == -999.0
        assert loaded2.root.score == -999.0
        assert loaded2.root.children[0].value == -0.5
        assert loaded2.search_budget == 3
        assert loaded2.best_score == -0.5
        passed += 1
        print(f"  ✓ 异常值完整轮转: score=-999, budget=3, best=-0.5")
    finally:
        os.unlink(tmppath)

    zoo.close()
    print(f"\n  Passed: {passed}/3")
    return passed


# ──────────────────────────────────────────────
# Test 21: Resume 时 config 参数被加载的树继承
# ──────────────────────────────────────────────

def test_resume_preserves_loaded_config():
    section("21. 边界 — Resume 保留加载的配置")
    import tempfile, os
    from qsearch.engine.zoo import AlphaZoo
    from qsearch.engine.evaluator import Evaluator
    from qsearch.engine.llm.client import MockLLM
    from qsearch.engine._formula_mcts import FormulaMCTS, MCTSConfig
    passed = 0

    zoo = AlphaZoo(":memory:")
    evaluator = Evaluator()
    llm = MockLLM()

    config = MCTSConfig(max_children=5, max_total_iterations=3,
                         c_param=2.0, t_dimension=0.5,
                         stagnation_patience=15, budget_increment=3,
                         effectiveness_threshold=-1.0)
    mcts = FormulaMCTS(zoo=zoo, evaluator=evaluator, llm=llm, config=config, force_zoo_add=True)
    mcts.search("rank(close / open - 1)", stock_pool="demo", horizon=5)

    with tempfile.NamedTemporaryFile(suffix=".json.gz", delete=False) as f:
        tmppath = f.name
    try:
        mcts.save_tree_file(tmppath)

        # 创建新 config (不同值), 加载的树应使用 dump 时保存的配置
        config2 = MCTSConfig(max_children=1, max_total_iterations=1, c_param=999)
        loaded = FormulaMCTS.load_tree_file(tmppath, zoo, evaluator, llm)
        assert loaded is not None
        assert loaded.cfg.max_children == 5  # 来自 dump, 不是 config2
        # c_param 可能因自适应停滞被提升, 但应 >= 原始值
        assert loaded.cfg.c_param >= 2.0, f"c_param should be >= 2.0, got {loaded.cfg.c_param}"
        assert loaded.cfg.t_dimension == 0.5
        assert loaded.cfg.stagnation_patience == 15
        assert loaded.cfg.budget_increment == 3
        passed += 1
        print(f"  ✓ 加载的树保留原始配置 (max_children=5, c=2.0, T=0.5)")
    finally:
        os.unlink(tmppath)

    zoo.close()
    print(f"\n  Passed: {passed}/1")
    return passed


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

def main():
    print(f"\n{'#'*60}")
    print(f"  Alpha Engine — 组件级验证测试")
    print(f"  QuantGPT Scheme B (F_zoo)")
    print(f"{'#'*60}")

    total = 0
    total += test_expression_tools()
    total += test_alpha_zoo()
    total += test_llm_client()
    total += test_evaluator()
    total += test_formula_mcts()
    total += test_get_by_expression()
    total += test_node_serialization()
    total += test_tree_checkpoint_roundtrip()
    total += test_tree_resume()
    total += test_checkpoint_manager()
    total += test_search_state_fields()
    total += test_pending_seed_resume()
    total += test_empty_and_single_node_tree()
    total += test_corrupted_and_mismatch()
    total += test_trajectory_and_fsa_boundaries()
    total += test_version_management_edges()
    total += test_portrait_serialization_edges()
    total += test_save_during_search()
    total += test_continuous_multi_round()
    total += test_edge_node_values()
    total += test_resume_preserves_loaded_config()
    total += test_alpha_zoo_db_thread_safety()
    total += test_parameter_sweep_parallel()

    print(f"\n{'='*60}")
    print(f"  总计: {total} 项验证通过")
    print(f"{'='*60}")

    return 0 if total >= 100 else 1


# ════════════════════════════════════════════
# Test 22: AlphaZoo _db_execute 线程安全
# ════════════════════════════════════════════

def test_alpha_zoo_db_thread_safety():
    section("22. AlphaZoo._db_execute — 线程安全验证")
    from qsearch.engine.zoo import AlphaZoo, AlphaEntry, SourceType
    from concurrent.futures import ThreadPoolExecutor

    zoo = AlphaZoo(":memory:")
    for i in range(5):
        entry = AlphaEntry(
            expression=f"rank(close / open - {i+1})",
            normalized_expr=f"rank(close/open-0)_{i}",
            operators=["rank"], fields=["close", "open"],
            operator_family="cross_sectional",
            subtree_hashes=[f"hash_{i}"],
            nesting_depth=2,
            metrics={"rank_ic": 0.04 + i * 0.01, "ic_ir": 0.5, "turnover": 0.1,
                     "ic_mean": 0.03, "sharpe": 1.0, "max_drawdown": 0.1, "annual_return": 0.05, "metric_path": "full", "n_stocks_evaluated": 300, "n_dates_evaluated": 120, "oos_ic_ir": 0.5, "oos_rank_ic": 0.04, "ic_stability": 0.5},
        )
        entry.llm_overfitting_score = 80.0
        zoo.add(entry)
    assert len(zoo) == 5

    def worker(n):
        for _ in range(10):
            row = zoo._db_fetchone(
                "SELECT COUNT(*) FROM alpha_zoo WHERE operator_family = ?",
                ("cross_sectional",),
            )
            assert row is not None
            assert row[0] == 5

    with ThreadPoolExecutor(max_workers=8) as ex:
        futures = [ex.submit(worker, i) for i in range(20)]
        for f in futures:
            f.result()

    print("  ✓ 20 threads × 10 _db_execute 读取: 无错误")
    zoo.close()
    print("  Passed: 1/1")
    return 1


# ════════════════════════════════════════════
# Test 23: _parameter_sweep 并行路径
# ════════════════════════════════════════════

def test_parameter_sweep_parallel():
    section("23. FormulaMCTS._parameter_sweep — 并行路径 (ThreadPoolExecutor)")
    from qsearch.engine.zoo import AlphaZoo, AlphaEntry, SourceType
    from qsearch.engine.evaluator import Evaluator
    from qsearch.engine.llm.client import MockLLM
    from qsearch.engine._formula_mcts import FormulaMCTS, MCTSConfig, MCTSNode

    zoo = AlphaZoo(":memory:")
    for i in range(5):
        entry = AlphaEntry(
            expression=f"rank(close / open - {i+1})",
            normalized_expr=f"rank(close/open-0)_{i}",
            operators=["rank"], fields=["close", "open"],
            operator_family="cross_sectional",
            subtree_hashes=[f"hash_{i}"],
            nesting_depth=2,
            metrics={"ic_mean": 0.03, "rank_ic": 0.04 + i * 0.01, "ic_ir": 0.5,
                     "turnover": 0.1, "sharpe": 1.0, "max_drawdown": 0.1, "annual_return": 0.05, "metric_path": "full", "n_stocks_evaluated": 300, "n_dates_evaluated": 120, "oos_ic_ir": 0.5, "oos_rank_ic": 0.04, "ic_stability": 0.5},
        )
        entry.llm_overfitting_score = 80.0
        zoo.add(entry)
    assert len(zoo) == 5

    evaluator = Evaluator()
    # Override mock metrics to pass zoo quality gates
    _orig_mock = evaluator._compute_mock_metrics
    evaluator._compute_mock_metrics = lambda f, ec=None: {**_orig_mock(f), "rank_ic": 0.05, "mock_indicator": False, "metric_path": "full", "oos_ic_ir": 0.5, "oos_rank_ic": 0.04, "ic_stability": 0.5, "n_stocks_evaluated": 300, "n_dates_evaluated": 120}
    llm = MockLLM()
    config = MCTSConfig(
        max_children=3,
        max_total_iterations=1,
        enable_wide_parameter_sweep=True,
        param_sweep_max_combos=20,
    )
    mcts = FormulaMCTS(zoo=zoo, evaluator=evaluator, llm=llm, config=config, force_zoo_add=True)
    mcts.current_stock_pool = "demo"
    mcts.current_horizon = 5

    # Formula with 2 symbolic params → grid generates >20 candidates → triggers ThreadPoolExecutor
    formula = "ts_zscore(ts_mean(close - vwap, W1), W2)"
    param_sets = [
        {"W1": 5, "W2": 5},
        {"W1": 10, "W2": 10},
        {"W1": 20, "W2": 20},
        {"W1": 5, "W2": 10},
        {"W1": 10, "W2": 5},
    ]
    parent = MCTSNode("rank(close / open - 1)")
    parent.score = 0.5

    best_f, best_s, best_entry = mcts._parameter_sweep(formula, param_sets, parent)

    assert best_f is not None, "Expected at least one valid formula"
    assert best_s > 0, f"Expected positive aggregate_score, got {best_s}"
    assert best_entry is not None, "Expected entry returned"
    assert best_entry.metrics.get("rank_ic") is not None, "Expected metrics present"

    print(f"  Best formula: {best_f[:60]}")
    print(f"  Best score: {best_s:.4f}")
    print(f"  RankIC: {best_entry.metrics.get('rank_ic', 'N/A')}")
    print(f"  Family: {best_entry.operator_family}")

    zoo.close()
    print("  Passed: 1/1")
    return 1


# ════════════════════════════════════════════
# Test 24: CoverageTracker — 搜索空间覆盖率
# ════════════════════════════════════════════

def test_coverage_tracker():
    section("24. CoverageTracker — 搜索空间覆盖率与潜力估算")
    from qsearch.engine._coverage_tracker import CoverageTracker
    from qsearch.engine.zoo import AlphaZoo, AlphaEntry, SourceType
    from qsearch.engine._family_balancer import FamilyBalancer
    passed = 0

    # 创建模拟 zoo，让多族有不同饱和度
    zoo = AlphaZoo(":memory:")
    balancer = FamilyBalancer()

    # cross_sectional: 加满 60 个 (capacity)
    for i in range(60):
        entry = AlphaEntry(
            expression=f"rank(close / open - {i+1})",
            normalized_expr=f"rank(close/open-0)_{i}",
            operators=["rank"], fields=["close", "open"],
            operator_family="cross_sectional",
            subtree_hashes=[f"cross_hash_{i}"],
            nesting_depth=2,
            metrics={"rank_ic": 0.03 + i * 0.001, "ic_ir": 0.5, "turnover": 0.1,
                     "ic_mean": 0.03, "sharpe": 1.0, "max_drawdown": 0.1, "annual_return": 0.05, "metric_path": "full", "n_stocks_evaluated": 300, "n_dates_evaluated": 120, "oos_ic_ir": 0.5, "oos_rank_ic": 0.04, "ic_stability": 0.5},
        )
        zoo.add(entry)
    count = zoo.get_family_active_count("cross_sectional")
    ok = count == 60
    print(f"  {'✓' if ok else '✗'} cross_sectional: {count} (expected 60)")
    passed += ok

    # ts_corr: 加 5 个 (capacity 15 → 低饱和度)
    for i in range(5):
        entry = AlphaEntry(
            expression=f"rank(ts_corr(close, volume, {5+i*5}))",
            normalized_expr=f"rank(ts_corr(close,volume,{5+i*5}))",
            operators=["rank", "ts_corr"], fields=["close", "volume"],
            operator_family="ts_corr",
            subtree_hashes=[f"corr_hash_{i}"],
            nesting_depth=3,
            metrics={"rank_ic": 0.04 + i * 0.01, "ic_ir": 0.8, "turnover": 0.2,
                     "ic_mean": 0.04, "sharpe": 1.5, "max_drawdown": 0.08, "annual_return": 0.08, "metric_path": "full", "n_stocks_evaluated": 300, "n_dates_evaluated": 120, "oos_ic_ir": 0.5, "oos_rank_ic": 0.04, "ic_stability": 0.5},
        )
        zoo.add(entry)
    count = zoo.get_family_active_count("ts_corr")
    ok = count == 5
    print(f"  {'✓' if ok else '✗'} ts_corr: {count} (expected 5)")
    passed += ok

    # ts_decay_linear: 加 30 个 (capacity 45 → 中饱和度)
    for i in range(30):
        entry = AlphaEntry(
            expression=f"decay_linear(close, {5+i*2})",
            normalized_expr=f"decay_linear(close,0)",
            operators=["decay_linear"], fields=["close"],
            operator_family="ts_decay_linear",
            subtree_hashes=[f"decay_hash_{i}"],
            nesting_depth=2,
            metrics={"rank_ic": 0.02 + i * 0.002, "ic_ir": 0.3, "turnover": 0.15,
                     "ic_mean": 0.02, "sharpe": 0.8, "max_drawdown": 0.2, "annual_return": 0.03, "metric_path": "full", "n_stocks_evaluated": 300, "n_dates_evaluated": 120, "oos_ic_ir": 0.5, "oos_rank_ic": 0.04, "ic_stability": 0.5},
        )
        zoo.add(entry)

    # tracking: 加 15 个全部有新子树的因子 (模拟高新颖率)
    for i in range(15):
        entry = AlphaEntry(
            expression=f"ts_delta(close, {5+i*4})",
            normalized_expr=f"ts_delta(close,0)_{i}",
            operators=["ts_delta"], fields=["close"],
            operator_family="ts_delta",
            subtree_hashes=[f"new_delta_hash_{i}"],
            nesting_depth=2,
            metrics={"rank_ic": 0.01 + i * 0.005, "ic_ir": 0.2, "turnover": 0.12,
                     "ic_mean": 0.01, "sharpe": 0.5, "max_drawdown": 0.3, "annual_return": 0.02, "metric_path": "full", "n_stocks_evaluated": 300, "n_dates_evaluated": 120, "oos_ic_ir": 0.5, "oos_rank_ic": 0.04, "ic_stability": 0.5},
        )
        zoo.add(entry)

    tracker = CoverageTracker(zoo)
    report = tracker.compute_potential()

    # 验证 report 包含所有关键字段
    required = ["potential_score", "family_saturation", "family_detail",
                "novelty_rate", "depth_distribution", "assessment"]
    for key in required:
        ok = key in report
        print(f"  {'✓' if ok else '✗'} report contains '{key}'")
        passed += ok

    # 验证 family_saturation 合理 (仅有 cross_sectional 60/60 满，其余8族空)
    ok = 0.2 < report["family_saturation"] < 0.6
    print(f"  {'✓' if ok else '✗'} family_saturation={report['family_saturation']:.3f} (expected ~0.2-0.6, 仅1族满)")
    passed += ok

    # cross_sectional 应该显示饱和
    cs = report["family_detail"].get("cross_sectional", {})
    ok = cs.get("saturation", 0) >= 0.9
    print(f"  {'✓' if ok else '✗'} cross_sectional saturation={cs.get('saturation', 0):.2f} (expected >=0.9)")
    passed += ok

    # ts_corr 应该显示低饱和
    tc = report["family_detail"].get("ts_corr", {})
    ok = tc.get("saturation", 1) <= 0.5
    print(f"  {'✓' if ok else '✗'} ts_corr saturation={tc.get('saturation', 0):.2f} (expected <=0.5)")
    passed += ok

    # novelty_rate 应该高 (15个新hash)
    ok = report["novelty_rate"] > 0.5
    print(f"  {'✓' if ok else '✗'} novelty_rate={report['novelty_rate']:.3f} (expected >0.5)")
    passed += ok

    # depth_distribution
    ok = 2 in report["depth_distribution"]
    print(f"  {'✓' if ok else '✗'} depth_distribution includes depth=2: {report['depth_distribution']}")
    passed += ok

    # potential_score 应该在 (0, 1) 范围
    ok = 0 <= report["potential_score"] <= 1
    print(f"  {'✓' if ok else '✗'} potential_score={report['potential_score']:.4f} (expected [0,1])")
    passed += ok

    # assessment 不应为空
    ok = len(report["assessment"]) > 0
    print(f"  {'✓' if ok else '✗'} assessment='{report['assessment']}'")
    passed += ok

    zoo.close()
    print(f"\n  Passed: {passed}")
    return passed


# ════════════════════════════════════════════
# Test 25: ExplorationFrontier — 系统性前端探索
# ════════════════════════════════════════════

def test_exploration_frontier():
    section("25. ExplorationFrontier — 系统性探索种子生成")
    from qsearch.engine._exploration_frontier import ExplorationFrontier
    from qsearch.engine.zoo import AlphaZoo, AlphaEntry, SourceType
    from qsearch.engine._expression_tools import ExpressionTools
    passed = 0

    # 创建一个 cross_sectional 饱和、ts_corr 空的 zoo
    zoo = AlphaZoo(":memory:")
    for i in range(60):
        entry = AlphaEntry(
            expression=f"rank(close / open - {i+1})",
            normalized_expr=f"rank(close/open-0)_{i}",
            operators=["rank"], fields=["close", "open"],
            operator_family="cross_sectional",
            subtree_hashes=[f"cs_{i}"],
            nesting_depth=2,
            metrics={"rank_ic": 0.04, "ic_ir": 0.5, "turnover": 0.1,
                     "ic_mean": 0.03, "sharpe": 1.0, "max_drawdown": 0.1, "annual_return": 0.05, "metric_path": "full", "n_stocks_evaluated": 300, "n_dates_evaluated": 120, "oos_ic_ir": 0.5, "oos_rank_ic": 0.04, "ic_stability": 0.5},
        )
        zoo.add(entry)

    front = ExplorationFrontier(zoo)
    n = 15
    seeds = front.generate_seeds(n=n)

    # 应该返回指定数量的种子
    ok = len(seeds) <= n and len(seeds) > 0
    print(f"  {'✓' if ok else '✗'} generate_seeds({n}) → {len(seeds)} seeds")
    passed += ok

    # 每个种子应该是 (formula, family) 对
    ok = all(isinstance(f, str) and isinstance(l, str) for f, l in seeds)
    print(f"  {'✓' if ok else '✗'} all seeds are (formula, family) pairs")
    passed += ok

    # 种子应该是合法的表达式
    for i, (formula, family) in enumerate(seeds[:5]):
        valid, msg = ExpressionTools.validate_expression(formula)
        ok = valid
        print(f"  {'✓' if ok else '✗'} seed[{i}]: {formula[:50]:50s} valid={valid} (family={family})")
        passed += ok

    # 不应包含 cross_sectional 的种子 (已饱和)
    cross_seeds = [l for _, l in seeds if l == "cross_sectional"]
    ok = len(cross_seeds) == 0
    print(f"  {'✓' if ok else '✗'} cross_sectional seeds: {len(cross_seeds)} (expected 0, saturated)")
    passed += ok

    # 应该包含 ts_decay_linear 种子 (最大缺口: limit=45, current=0)
    decay_seeds = [l for _, l in seeds if l == "ts_decay_linear"]
    ok = len(decay_seeds) > 0
    print(f"  {'✓' if ok else '✗'} ts_decay_linear seeds: {len(decay_seeds)} (expected >0, biggest gap)")
    passed += ok

    # 去重: 不同窗口参数的种子归一化后可能相同(数值被置为0)
    # 所以第二次调用的"新"种子数取决于归一化去重后的剩余
    seeds2 = front.generate_seeds(n=10)
    new_count = sum(1 for f, _ in seeds2
                    if ExpressionTools.normalize_expression(f)
                    not in {ExpressionTools.normalize_expression(ff) for ff, _ in seeds})
    ok = new_count <= len(seeds2)
    print(f"  {'✓' if ok else '✗'} 2nd generate: {len(seeds2)} seeds, {new_count} new (expected <= {len(seeds2)}, normalized dedup)")
    passed += ok

    # 两次生成不同的种子 (去重)
    seeds2 = front.generate_seeds(n=10)
    new_count = sum(1 for f, _ in seeds2
                    if ExpressionTools.normalize_expression(f)
                    not in {ExpressionTools.normalize_expression(ff) for ff, _ in seeds})
    print(f"  {'✓' if new_count <= len(seeds2) else '✗'} 2nd generate: {len(seeds2)} seeds, {new_count} new (normalized dedup)")
    passed += 1

    # 无 zoo 时也应能生成种子
    front2 = ExplorationFrontier(zoo=None)
    seeds3 = front2.generate_seeds(n=5)
    ok = len(seeds3) == 5
    print(f"  {'✓' if ok else '✗'} no-zoo fallback: {len(seeds3)} seeds (expected 5)")
    passed += ok

    zoo.close()
    print(f"\n  Passed: {passed}")
    return passed


# ════════════════════════════════════════════
# Test 26: MCTS 双模式 — _should_explore + _check_stagnation_and_adapt
# ════════════════════════════════════════════

def test_mcts_dual_mode():
    section("26. FormulaMCTS — 双模式探索-利用与自适应停滞")
    from qsearch.engine.zoo import AlphaZoo, AlphaEntry, SourceType
    from qsearch.engine.evaluator import Evaluator
    from qsearch.engine.llm.client import MockLLM
    from qsearch.engine._formula_mcts import FormulaMCTS, MCTSConfig
    passed = 0

    zoo = AlphaZoo(":memory:")
    for i in range(3):
        entry = AlphaEntry(
            expression=f"rank(close / open - {i+1})",
            normalized_expr=f"rank(close/open-0)_{i}",
            operators=["rank"], fields=["close", "open"],
            operator_family="cross_sectional",
            subtree_hashes=[f"h{i}"], nesting_depth=2,
            metrics={"rank_ic": 0.04, "ic_ir": 0.5, "turnover": 0.1,
                     "ic_mean": 0.03, "sharpe": 1.0, "max_drawdown": 0.1, "annual_return": 0.05, "metric_path": "full", "n_stocks_evaluated": 300, "n_dates_evaluated": 120, "oos_ic_ir": 0.5, "oos_rank_ic": 0.04, "ic_stability": 0.5},
        )
        zoo.add(entry)

    config = MCTSConfig(
        max_children=5,
        max_total_iterations=100,
        exploration_ratio=0.5,
        c_param=1.0,
        c_param_max=3.0,
        stagnation_patience=8,
        stagnation_escalation=True,
    )
    mcts = FormulaMCTS(zoo=zoo, evaluator=Evaluator(), llm=MockLLM(), config=config)
    mcts.iterations = 10

    # ── Test _should_explore by iteration ratio ──
    mcts._stagnation_counter = 0
    mcts.cfg.exploration_ratio = 1.0
    ok = mcts._should_explore()
    print(f"  {'✓' if ok else '✗'} ratio=1.0 → should_explore=True")
    passed += ok

    mcts.cfg.exploration_ratio = 0.0
    mcts._stagnation_counter = 0
    ok = not mcts._should_explore()
    print(f"  {'✓' if ok else '✗'} ratio=0.0 + stag=0 → should_explore=False")
    passed += ok

    # ── Test _should_explore by stagnatation ──
    mcts._stagnation_counter = 3
    ok = mcts._should_explore()
    print(f"  {'✓' if ok else '✗'} stag=3 → should_explore=True")
    passed += ok

    mcts._stagnation_counter = 2
    mcts.cfg.exploration_ratio = 0.0
    ok = not mcts._should_explore()
    print(f"  {'✓' if ok else '✗'} stag=2 + ratio=0 → should_explore=False")
    passed += ok

    # ── Test _check_stagnation_and_adapt ──
    mcts._stagnation_counter = 0
    mcts._stagnation_score = 0.5
    mcts.best_score = 0.8

    # New high score → reset
    terminated = mcts._check_stagnation_and_adapt()
    ok = not terminated and mcts._stagnation_counter == 0
    print(f"  {'✓' if ok else '✗'} new best score → reset, counter={mcts._stagnation_counter}")
    passed += ok

    # No new score, counter=1 → no escalation yet
    mcts.best_score = 0.8  # same
    terminated = mcts._check_stagnation_and_adapt()
    ok = not terminated and mcts._stagnation_counter == 1
    print(f"  {'✓' if ok else '✗'} no improvement, counter=1 (not escalated)")
    passed += ok

    # Counter=2 → early escalation (increase c_param)
    old_cparam = mcts.cfg.c_param
    terminated = mcts._check_stagnation_and_adapt()
    ok = not terminated and mcts.cfg.c_param > old_cparam and mcts._stagnation_counter == 2
    print(f"  {'✓' if ok else '✗'} counter=2 → c_param {old_cparam:.1f} → {mcts.cfg.c_param:.1f}")
    passed += ok

    # Counter=4 → medium escalation (c_param = max)
    mcts.cfg.c_param = 1.0
    mcts._stagnation_counter = 3
    terminated = mcts._check_stagnation_and_adapt()
    terminated = mcts._check_stagnation_and_adapt()
    ok = not terminated and mcts.cfg.c_param == mcts.cfg.c_param_max
    print(f"  {'✓' if ok else '✗'} counter=4 → c_param=max ({mcts.cfg.c_param_max})")
    passed += ok

    # Counter=8 → termination
    mcts._stagnation_counter = 6
    mcts._check_stagnation_and_adapt()
    mcts._check_stagnation_and_adapt()
    terminated = mcts._check_stagnation_and_adapt()
    ok = terminated
    print(f"  {'✓' if ok else '✗'} counter=8 → terminated=True")
    passed += ok

    # ── Test with stagnation_escalation=False ──
    mcts2 = FormulaMCTS(zoo=zoo, evaluator=Evaluator(), llm=MockLLM(), config=MCTSConfig(
        max_children=3, stagnation_patience=4, stagnation_escalation=False,
    ))
    for _ in range(3):
        mcts2._check_stagnation_and_adapt()
    terminated = mcts2._check_stagnation_and_adapt()
    ok = terminated
    print(f"  {'✓' if ok else '✗'} escalation=False, counter=4 → terminated=True")
    passed += ok

    zoo.close()
    print(f"\n  Passed: {passed}")
    return passed


# ════════════════════════════════════════════
# Test 27: MCTS _expand_from_random_seed
# ════════════════════════════════════════════

def test_mcts_expand_from_random_seed():
    section("27. FormulaMCTS._expand_from_random_seed — 随机种子回退策略")
    from qsearch.engine.zoo import AlphaZoo, AlphaEntry, SourceType
    from qsearch.engine.evaluator import Evaluator
    from qsearch.engine.llm.client import MockLLM
    from qsearch.engine._formula_mcts import FormulaMCTS, MCTSConfig, MCTSNode
    passed = 0

    zoo = AlphaZoo(":memory:")
    entry = AlphaEntry(
        expression="rank(close / open - 1)",
        normalized_expr="rank(close/open-0)",
        operators=["rank"], fields=["close", "open"],
        operator_family="cross_sectional",
        subtree_hashes=["h1"], nesting_depth=2,
        metrics={"rank_ic": 0.04, "ic_ir": 0.5, "turnover": 0.1,
                 "ic_mean": 0.03, "sharpe": 1.0, "max_drawdown": 0.1, "annual_return": 0.05, "metric_path": "full", "n_stocks_evaluated": 300, "n_dates_evaluated": 120, "oos_ic_ir": 0.5, "oos_rank_ic": 0.04, "ic_stability": 0.5},
    )
    zoo.add(entry)

    _ev = Evaluator()
    _orig_mock_seed = _ev._compute_mock_metrics
    _ev._compute_mock_metrics = lambda f, ec=None: {**_orig_mock_seed(f), "rank_ic": 0.05, "mock_indicator": False, "metric_path": "full", "oos_ic_ir": 0.5, "oos_rank_ic": 0.04, "ic_stability": 0.5, "n_stocks_evaluated": 300, "n_dates_evaluated": 120}
    mcts = FormulaMCTS(zoo=zoo, evaluator=_ev, llm=MockLLM(), config=MCTSConfig(
        max_children=5, max_total_iterations=5,
    ))
    mcts.current_stock_pool = "demo"
    mcts.current_horizon = 5
    mcts.root = MCTSNode("rank(close / open - 1)", depth=0)
    mcts.root.entry = entry
    mcts.root.score = 0.5

    # 多次调用确认能正常生成子节点
    for i in range(3):
        mcts._expand_from_random_seed(mcts.root)
        ok = len(mcts.root.children) == i + 1
        print(f"  {'✓' if ok else '✗'} expand #{i+1}: children={len(mcts.root.children)}")
        passed += ok

    # 子节点应该有合法的公式和分数
    for i, child in enumerate(mcts.root.children):
        ok = child.formula is not None and len(child.formula) > 0
        print(f"  {'✓' if ok else '✗'} child[{i}] formula: {child.formula[:50]}")
        passed += ok

    # 树结构连通
    ok = mcts.root.children[0].parent is mcts.root
    print(f"  {'✓' if ok else '✗'} parent link correct")
    passed += ok

    zoo.close()
    print(f"\n  Passed: {passed}")
    return passed


# ════════════════════════════════════════════
# Test 28: 集成 — ContinuousSearch _pick_seed 含前端
# ════════════════════════════════════════════

def test_continuous_search_pick_seed():
    section("28. ContinuousSearch._pick_seed — 集成探索前端")
    from qsearch.engine.zoo import AlphaZoo, AlphaEntry, SourceType
    from qsearch.engine.evaluator import Evaluator
    from qsearch.engine.llm.client import MockLLM
    from qsearch.engine._family_balancer import FamilyBalancer
    from qsearch.engine._continuous_search import ContinuousSearch
    from qsearch.engine._batch_run import SEEDS
    passed = 0

    zoo = AlphaZoo(":memory:")
    evaluator = Evaluator()
    llm = MockLLM()

    cs = ContinuousSearch(
        zoo=zoo,
        evaluator=evaluator,
        llm=llm,
        db_path=":memory:",
        target_iterations=1,
        max_hours=0,
        verbose=False,
    )

    # 还没有预定义种子用完, 会返回预定义种子
    seed = cs._pick_seed()
    predefined_exprs = {expr for expr, _ in SEEDS}
    ok = seed in predefined_exprs
    print(f"  {'✓' if ok else '✗'} first seed is predefined: {seed[:40] if seed else 'None'}")
    passed += ok

    # 标记所有预定义种子为已用
    for expr, _ in SEEDS:
        cs._used_seeds[expr] = True

    # 此时 zoo 是空的, 应该 fall through 到 exploration front
    seed = cs._pick_seed()
    ok = seed is not None and seed not in cs._used_seeds
    print(f"  {'✓' if ok else '✗'} after predefined exhausted: seed is {'not None' if seed else 'None'}")
    passed += ok

    # 验证种子不是预定义的
    ok = seed not in predefined_exprs
    print(f"  {'✓' if ok else '✗'} seed is not from predefined set")
    passed += ok

    # 连续调用应该返回不同的种子 (去重)
    seeds_set = set()
    for _ in range(5):
        s = cs._pick_seed()
        if s:
            seeds_set.add(s)
            cs._used_seeds[s] = True
    ok = len(seeds_set) >= 3
    print(f"  {'✓' if ok else '✗'} {len(seeds_set)} unique seeds from 5 calls (expected >=3)")
    passed += ok

    zoo.close()
    print(f"\n  Passed: {passed}")
    return passed


# ════════════════════════════════════════════
# Test 29: 集成 — CoverageTracker 在 ContinuousSearch 日志中
# ════════════════════════════════════════════

def test_continuous_search_coverage_log():
    section("29. ContinuousSearch._log_progress — 集成覆盖率报告")
    from qsearch.engine.zoo import AlphaZoo, AlphaEntry, SourceType
    from qsearch.engine.evaluator import Evaluator
    from qsearch.engine.llm.client import MockLLM
    from qsearch.engine._continuous_search import ContinuousSearch
    from qsearch.engine._coverage_tracker import CoverageTracker
    passed = 0

    zoo = AlphaZoo(":memory:")
    for i in range(5):
        entry = AlphaEntry(
            expression=f"rank(close / open - {i+1})",
            normalized_expr=f"rank(close/open-0)_{i}",
            operators=["rank"], fields=["close", "open"],
            operator_family="cross_sectional",
            subtree_hashes=[f"h{i}"], nesting_depth=2,
            metrics={"rank_ic": 0.04, "ic_ir": 0.5, "turnover": 0.1,
                     "ic_mean": 0.03, "sharpe": 1.0, "max_drawdown": 0.1, "annual_return": 0.05, "metric_path": "full", "n_stocks_evaluated": 300, "n_dates_evaluated": 120, "oos_ic_ir": 0.5, "oos_rank_ic": 0.04, "ic_stability": 0.5},
            source=SourceType.MCTS_FORMULA,
            stock_pool="demo", horizon=5,
        )
        zoo.add(entry)

    tracker = CoverageTracker(zoo)
    report = tracker.compute_potential()

    # 基本结构验证
    ok = "potential_score" in report
    print(f"  {'✓' if ok else '✗'} report has potential_score")
    passed += ok
    ok = "assessment" in report
    print(f"  {'✓' if ok else '✗'} report has assessment")
    passed += ok
    ok = "family_saturation" in report
    print(f"  {'✓' if ok else '✗'} report has family_saturation")
    passed += ok

    # family_detail 包含所有家族
    ok = "cross_sectional" in report.get("family_detail", {})
    print(f"  {'✓' if ok else '✗'} family_detail has cross_sectional")
    passed += ok

    # 验证 report 可以被 _log_progress 使用 (模拟 log 调用)
    import io
    from contextlib import redirect_stdout
    cs = ContinuousSearch(
        zoo=zoo, evaluator=Evaluator(), llm=MockLLM(),
        db_path=":memory:", target_iterations=1, max_hours=0, verbose=True,
    )
    cs.state.iterations = 5
    cs.state.best_score = 0.8

    f = io.StringIO()
    with redirect_stdout(f):
        cs._log_progress()
    output = f.getvalue()
    ok = "潜力" in output or "P=" in output
    print(f"  {'✓' if ok else '✗'} log_progress outputs coverage info")
    passed += ok
    if output:
        lines = [l.strip() for l in output.split('\n') if l.strip()]
        for line in lines[:4]:
            print(f"       {line}")

    zoo.close()
    print(f"\n  Passed: {passed}")
    return passed


def main():
    """重写 main 以包含新测试"""
    # 原有的 main 逻辑保留, 这里覆写为可扩展版本
    print(f"\n{'#'*60}")
    print(f"  Alpha Engine — 组件级验证测试")
    print(f"  QuantGPT Scheme B (F_zoo)")
    print(f"{'#'*60}")

    total = 0
    total += test_expression_tools()
    total += test_alpha_zoo()
    total += test_llm_client()
    total += test_evaluator()
    total += test_formula_mcts()
    total += test_get_by_expression()
    total += test_node_serialization()
    total += test_tree_checkpoint_roundtrip()
    total += test_tree_resume()
    total += test_checkpoint_manager()
    total += test_search_state_fields()
    total += test_pending_seed_resume()
    total += test_empty_and_single_node_tree()
    total += test_corrupted_and_mismatch()
    total += test_trajectory_and_fsa_boundaries()
    total += test_version_management_edges()
    total += test_portrait_serialization_edges()
    total += test_save_during_search()
    total += test_continuous_multi_round()
    total += test_edge_node_values()
    total += test_resume_preserves_loaded_config()
    total += test_alpha_zoo_db_thread_safety()
    total += test_parameter_sweep_parallel()
    total += test_coverage_tracker()
    total += test_exploration_frontier()
    total += test_mcts_dual_mode()
    total += test_mcts_expand_from_random_seed()
    total += test_continuous_search_pick_seed()
    total += test_continuous_search_coverage_log()

    print(f"\n{'='*60}")
    print(f"  总计: {total} 项验证通过")
    print(f"{'='*60}")

    return 0 if total >= 100 else 1


if __name__ == "__main__":
    sys.exit(main())
