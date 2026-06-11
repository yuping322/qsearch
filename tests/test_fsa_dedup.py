"""
全局 FSA 去重增强 单元测试

覆盖:
  1. AlphaZoo.fast_subtree_similarity()    — 全局快速预筛
  2. FormulaMCTS._get_fsa_threshold()      — 动态阈值
  3. FormulaMCTS._fsa_check_global()       — 防线①预筛
  4. FormulaMCTS._fsa_check()              — 防线② (融入全局查表)
  5. FormulaMCTS._prime_fsa_window_from_zoo() — 窗口预热
  6. MCTSConfig 新字段的默认值

运行:
  python -m pytest tests/test_fsa_dedup.py -v
  python tests/test_fsa_dedup.py
"""

import sys
import time

import numpy as np

from qsearch.engine.zoo import AlphaZoo, AlphaEntry, SourceType
from qsearch.engine._expression_tools import ExpressionTools
from qsearch.engine._formula_mcts import FormulaMCTS, MCTSConfig, MCTSNode
from qsearch.engine._cross_seed_prior import CrossSeedPrior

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


def make_entry(expr, family="cross_sectional", rank_ic=0.05, pool="hs300"):
    """创建带有实际子树哈希的测试用 AlphaEntry。"""
    hashes = ExpressionTools.extract_subtree_hashes(expr)
    norm = ExpressionTools.normalize_expression(expr)
    e = AlphaEntry(
        id=f"test_{expr[:20]}_{time.time_ns()}",
        expression=expr,
        normalized_expr=norm,
        operators=ExpressionTools.extract_operators(expr),
        fields=ExpressionTools.extract_fields(expr),
        operator_family=family,
        subtree_hashes=hashes,
        nesting_depth=ExpressionTools.count_nesting_depth(expr),
        stock_pool=pool,
        horizon=5,
        source=SourceType.MCTS_FORMULA,
    )
    e.metrics["rank_ic"] = rank_ic
    e.metrics["ic_ir"] = rank_ic * 10
    e.metrics["sharpe"] = 0.5
    e.metrics["turnover"] = 0.3
    e.metrics["metric_path"] = "full"
    return e


def populate_zoo(zoo, formulas_with_family):
    """向 zoo 批量添加测试因子。返回 (success_count, fail_count)。"""
    success = 0
    fail = 0
    for expr, family in formulas_with_family:
        entry = make_entry(expr, family)
        if zoo.add(entry):
            success += 1
        else:
            fail += 1
    return success, fail


def create_mcts(zoo, config=None):
    """创建测试用 FormulaMCTS 实例（跳过 evaluator/llm 的解析依赖）。"""
    cfg = config or MCTSConfig()
    mcts = FormulaMCTS(zoo=zoo, config=cfg)
    # 给 root 一个假 entry 以便后续方法不爆炸
    dummy_entry = make_entry("rank(close/open-1)")
    mcts.root = MCTSNode("rank(close/open-1)", depth=0)
    mcts.root.entry = dummy_entry
    return mcts


# ════════════════════════════════════════════
# Test 1: AlphaZoo.fast_subtree_similarity
# ════════════════════════════════════════════
def test_fast_subtree_similarity():
    print("\n" + "=" * 60)
    print("  Test 1: AlphaZoo.fast_subtree_similarity")
    print("=" * 60)

    zoo = AlphaZoo(":memory:")

    # 1a: 空 zoo → 0.0
    sim = zoo.fast_subtree_similarity(["abc", "def"])
    check("空 zoo 返回 0.0", sim == 0.0)

    # 1b: 空列表 → 0.0
    sim = zoo.fast_subtree_similarity([])
    check("空列表返回 0.0", sim == 0.0)

    # 1c: None 的 _subtree_index → 0.0 (虽然不会发生,但防御)
    zoo._subtree_index = {}
    sim = zoo.fast_subtree_similarity(["abc"])
    check("空 _subtree_index 返回 0.0", sim == 0.0)

    # 填充新鲜 zoo
    # 注意: 表达式解析器不支持 func(args)-other 形式(ts_mean(x,20)-ts_mean(x,5) 会被截断)
    zoo2 = AlphaZoo(":memory:")
    formulas = [
        ("rank(close / open - 1)", "cross_sectional"),
        ("rank(close * volume)", "cross_sectional"),
        ("rank(volume / ts_mean(volume, 20))", "volume"),
    ]
    s, f = populate_zoo(zoo2, formulas)
    check(f"填充 zoo: {s} 成功, {f} 失败", s == 3 and f == 0)

    # 1d: 完全命中 — 与已入库公式完全相同的哈希
    hashes = ExpressionTools.extract_subtree_hashes("rank(close * volume)")
    sim = zoo2.fast_subtree_similarity(hashes)
    check(f"完全命中 sim={sim:.3f} → 1.0", abs(sim - 1.0) < 1e-6)

    # 1e: 零命中 — 完全不同的公式结构 (indneutralize, pe, industry 都不在上面的 zoo 中)
    hashes = ExpressionTools.extract_subtree_hashes("indneutralize(rank(pe), industry)")
    sim = zoo2.fast_subtree_similarity(hashes)
    check(f"零命中 sim={sim:.3f} → 0.0", sim == 0.0)

    # 1f: 部分命中 — 只有部分子树在 zoo 中
    # zoo2 里有: rank(close/open-1), rank(close*volume), rank(volume/ts_mean(volume,20))
    # rank(close/open+vwap) 的子树: close/open, close, open, vwap (depth 2+)
    # → close/open, close, open 在 zoo 中, vwap 不在 → 3/4=0.75
    hashes = ExpressionTools.extract_subtree_hashes("rank(close / open + vwap)")
    sim = zoo2.fast_subtree_similarity(hashes)
    check(f"部分命中 sim={sim:.3f} → 0<sim<1", 0 < sim < 1.0)

    # 1g: 符号参数公式 (W1, W2) — 与具体参数公式部分重叠
    hashes_sym = ExpressionTools.extract_subtree_hashes("rank(ts_mean(close, W1) - ts_mean(close, W2))")
    hashes_concrete = ExpressionTools.extract_subtree_hashes("rank(ts_mean(close, 20) - ts_mean(close, 5))")
    check("符号参数 vs 具体参数: 哈希数相同",
          len(hashes_sym) == len(hashes_concrete))
    sim = zoo2.fast_subtree_similarity(hashes_sym)
    check(f"符号参数部分命中 zoo sim={sim:.3f} → >0", sim > 0)


# ════════════════════════════════════════════
# Test 2: MCTSConfig 新字段默认值
# ════════════════════════════════════════════
def test_mcts_config_defaults():
    print("\n" + "=" * 60)
    print("  Test 2: MCTSConfig 新字段默认值")
    print("=" * 60)

    cfg = MCTSConfig()
    check("enable_global_fsa_prescreen 默认 True", cfg.enable_global_fsa_prescreen is True)
    check("enable_global_fsa_in_local_check 默认 True", cfg.enable_global_fsa_in_local_check is True)
    check("prime_fsa_from_zoo 默认 True", cfg.prime_fsa_from_zoo is True)
    check("prime_fsa_count 默认 50", cfg.prime_fsa_count == 50)

    # 兼容性: 原有字段不受影响
    check("max_children 默认 3", cfg.max_children == 3)
    check("fsa_window 默认 200", cfg.fsa_window == 200)
    check("fsa_threshold 默认 0.85", cfg.fsa_threshold == 0.85)

    # 可单独覆盖新字段
    cfg2 = MCTSConfig(enable_global_fsa_prescreen=False, prime_fsa_count=10)
    check("enable_global_fsa_prescreen=False 生效", cfg2.enable_global_fsa_prescreen is False)
    check("enable_global_fsa_in_local_check 仍为 True", cfg2.enable_global_fsa_in_local_check is True)
    check("prime_fsa_count=10 生效", cfg2.prime_fsa_count == 10)


# ════════════════════════════════════════════
# Test 3: _get_fsa_threshold
# ════════════════════════════════════════════
def test_get_fsa_threshold():
    print("\n" + "=" * 60)
    print("  Test 3: _get_fsa_threshold 动态阈值")
    print("=" * 60)

    zoo = AlphaZoo(":memory:")
    mcts = create_mcts(zoo)

    # 阈值应该反映 len(zoo) 的分段函数
    thresholds_expected = [
        (0, 0.90), (1, 0.90), (10, 0.90), (20, 0.90),
        (21, 0.85), (30, 0.85), (50, 0.85),
        (51, 0.80), (80, 0.80), (100, 0.80),
        (101, 0.75), (200, 0.75), (1000, 0.75),
    ]

    for zoo_size, expected in thresholds_expected:
        # 模拟 zoo 大小: 通过把 mcts.zoo 换成具有正确 _entries 长度的临时 zoo
        # 但不能直接改 len(zoo), 我们 mock 一下 z
        # 方法: 创建带 n 个条目的 zoo 副本
        test_zoo = AlphaZoo(":memory:")
        for i in range(zoo_size):
            e = make_entry(f"rank(dummy_{i})")
            # 用内部方法直接填充，跳过 quality gate
            test_zoo._entries[e.id] = e
        test_mcts = create_mcts(test_zoo)
        threshold = test_mcts._get_fsa_threshold()
        check(f"zoo_size={zoo_size} → threshold={threshold} (expect {expected})",
              abs(threshold - expected) < 1e-6)


# ════════════════════════════════════════════
# Test 4: _fsa_check_global
# ════════════════════════════════════════════
def test_fsa_check_global():
    print("\n" + "=" * 60)
    print("  Test 4: _fsa_check_global 全局预筛")
    print("=" * 60)

    zoo = AlphaZoo(":memory:")
    formulas = [
        ("rank(close / open - 1)", "cross_sectional"),
        ("rank(close / ts_mean(close, 10))", "ts_cross"),
        ("rank(volume * ts_corr(close, volume, 20))", "volume"),
    ]
    populate_zoo(zoo, formulas)

    mcts = create_mcts(zoo)

    # 4a: 与 zoo 中公式完全相同 → 拦截 (True)
    result = mcts._fsa_check_global("rank(close / open - 1)")
    check(f"完全匹配 → 拦截={result}", result is True)

    # 4b: 新公式, 无重叠 → 不拦截 (False)
    result = mcts._fsa_check_global("indneutralize(rank(pe / pb), industry)")
    check(f"零匹配 → 不拦截={result}", result is False)

    # 4c: 子结构完全在 zoo 中 → 拦截
    # rank(close/ts_mean(close,10)) 已在 zoo, 其所有子树都在全局 hash 集中
    result = mcts._fsa_check_global("rank(close / ts_mean(close, 10))")
    check(f"子结构全命中 → 拦截={result}", result is True)

    # 4d: 空 zoo → 不拦截
    empty_zoo = AlphaZoo(":memory:")
    empty_mcts = create_mcts(empty_zoo)
    result = empty_mcts._fsa_check_global("rank(close / open - 1)")
    check("空 zoo → 不拦截", result is False)

    # 4e: 恶意输入 (空字符串) → 不拦截
    result = mcts._fsa_check_global("")
    check("空字符串 → 不拦截", result is False)

    # 4f: 单个 token → 不拦截 (没有深度>=2的子树)
    result = mcts._fsa_check_global("close")
    check("单 token → 不拦截", result is False)


# ════════════════════════════════════════════
# Test 5: _fsa_check (Enhanced with global)
# ════════════════════════════════════════════
def test_fsa_check_enhanced():
    print("\n" + "=" * 60)
    print("  Test 5: _fsa_check 增强版 (融入全局查表)")
    print("=" * 60)

    zoo = AlphaZoo(":memory:")
    formulas = [
        ("rank(close / open - 1)", "cross_sectional"),
        ("rank(close / ts_mean(close, 10))", "ts_cross"),
    ]
    populate_zoo(zoo, formulas)

    # 5a: 全局查表启用 + 公式全局命中 → 即使窗口为空也应拦截
    mcts = create_mcts(zoo)
    mcts._fsa_window = []  # 清空窗口
    mcts.cfg.enable_global_fsa_in_local_check = True
    result = mcts._fsa_check("rank(close / open - 1)")
    check("5a: 空窗口+全局命中 → 拦截", result is True)

    # 5b: 全局查表禁用 → 恢复纯窗口行为 (此时窗口空 → 不拦截)
    mcts.cfg.enable_global_fsa_in_local_check = False
    result = mcts._fsa_check("rank(close / open - 1)")
    check("5b: 禁用全局+空窗口 → 不拦截", result is False)

    # 5c: 窗口匹配 → 即使全局禁用也拦截
    hashes = ExpressionTools.extract_subtree_hashes("rank(close / open - 1)")
    mcts._fsa_window = [set(hashes)]
    result = mcts._fsa_check("rank(close / open - 1)")
    check("5c: 窗口命中 → 拦截", result is True)

    # 5d: 窗口清理后再测: 只有全局匹配 + 全局启用 → 拦截
    mcts._fsa_window = []
    mcts.cfg.enable_global_fsa_in_local_check = True
    result = mcts._fsa_check("rank(close / open - 1)")
    check("5d: 全局匹配 (清理窗口后) → 拦截", result is True)

    # 5e: 全新公式, 无任何匹配 → 不拦截
    result = mcts._fsa_check("indneutralize(rank(pe), industry)")
    check("5e: 全新公式 → 不拦截", result is False)

    # 5f: 窗口中有相似但不完全相同的公式 → 纯窗口 Jaccard 检查
    # 关闭全局查表以隔离测试窗口行为
    mcts.cfg.enable_global_fsa_in_local_check = False
    alt_hashes = ExpressionTools.extract_subtree_hashes("rank(close * volume)")
    mcts._fsa_window = [set(alt_hashes)]
    result = mcts._fsa_check("rank(close / open - 1)")  # 只有 rank/close 重叠
    # rank(close*volume) 和 rank(close/open-1) 共享 rank( 和 close 但不共享其它
    # threshold=0.85, 只有约 2/5=0.4 的 Jaccard → 不拦截
    check("5f: 窗口低相似度 → 不拦截", result is False)

    # 5g: 关闭全局, 确保纯窗口 Jaccard 仍然工作
    mcts.cfg.enable_global_fsa_in_local_check = False
    identical_hashes = ExpressionTools.extract_subtree_hashes("rank(close / open - 1)")
    mcts._fsa_window = [set(identical_hashes)]
    result = mcts._fsa_check("rank(close / open - 1)")
    check("5g: 禁用全局+窗口精确匹配 → 拦截", result is True)


# ════════════════════════════════════════════
# Test 6: _prime_fsa_window_from_zoo
# ════════════════════════════════════════════
def test_prime_fsa_window_from_zoo():
    print("\n" + "=" * 60)
    print("  Test 6: _prime_fsa_window_from_zoo 窗口预热")
    print("=" * 60)

    zoo = AlphaZoo(":memory:")
    mcts = create_mcts(zoo)

    # 6a: 空 zoo → 窗口不变
    mcts._prime_fsa_window_from_zoo("cross_sectional")
    check("6a: 空 zoo 不预热", len(mcts._fsa_window) == 0)

    # 填充 zoo: 3 个 cross_sectional, 2 个 ts_cross
    formulas = [
        ("rank(close / open - 1)", "cross_sectional"),
        ("rank(close / vwap)", "cross_sectional"),
        ("rank(close - vwap)", "cross_sectional"),
        ("rank(ts_mean(close, 20))", "ts_cross"),
        ("rank(close / ts_delta(close, 5))", "ts_cross"),
    ]
    populate_zoo(zoo, formulas)

    # 6b: 预热 cross_sectional 家族 → 优先取同家族
    mcts._prime_fsa_window_from_zoo("cross_sectional")
    check("6b: 窗口有预热条目", len(mcts._fsa_window) > 0)
    check("6b: 窗口不超过总容量一半", len(mcts._fsa_window) <= mcts.cfg.fsa_window // 2)

    # 6c: 预热另一个家族 → ts_cross 只有2个, 应补充全局 top
    fresh_mcts = create_mcts(zoo)
    fresh_mcts._prime_fsa_window_from_zoo("ts_cross")
    check("6c: ts_cross 预热后有条目", len(fresh_mcts._fsa_window) > 0)

    # 6d: prime_fsa_count 限制
    tiny_cfg = MCTSConfig(prime_fsa_from_zoo=True, prime_fsa_count=2)
    tiny_mcts = create_mcts(zoo, config=tiny_cfg)
    tiny_mcts._prime_fsa_window_from_zoo("cross_sectional")
    check(f"6d: prime_fsa_count=2 限制生效 (实际={len(tiny_mcts._fsa_window)})",
          len(tiny_mcts._fsa_window) <= 2)


# ════════════════════════════════════════════
# Test 7: 集成 — MCTS.search 中预热触发
# ════════════════════════════════════════════
def test_search_primes_window():
    print("\n" + "=" * 60)
    print("  Test 7: MCTS.search 中自动触发窗口预热")
    print("=" * 60)

    zoo = AlphaZoo(":memory:")
    formulas = [
        ("rank(close / open - 1)", "cross_sectional"),
        ("rank(close / vwap)", "cross_sectional"),
        ("rank(ts_mean(close, 20))", "ts_cross"),
    ]
    populate_zoo(zoo, formulas)

    mcts = create_mcts(zoo)
    mcts.cfg.prime_fsa_from_zoo = True

    # 手动触发 search 中的预热逻辑 (不真正跑搜索)
    seed_family = (mcts.root.entry.operator_family
                   if mcts.root and mcts.root.entry else "unknown")
    mcts._prime_fsa_window_from_zoo(seed_family)

    check("search 预热后有窗口条目", len(mcts._fsa_window) > 0)
    check("search 预热条目不超过一半容量",
          len(mcts._fsa_window) <= mcts.cfg.fsa_window // 2)

    # 验证窗口条目都是 set[str] (子树哈希集合)
    for w in mcts._fsa_window:
        check(f"窗口条目类型: {type(w).__name__}", isinstance(w, set))
        if w:
            check("窗口条目元素类型: str", isinstance(next(iter(w)), str))


# ════════════════════════════════════════════
# Test 8: 跨树重复拦截场景模拟
# ════════════════════════════════════════════
def test_cross_tree_dedup_scenario():
    print("\n" + "=" * 60)
    print("  Test 8: 跨树重复拦截场景 (全局 pre-screen)")
    print("=" * 60)

    # 注意: 表达式解析器不支持 func(args)-other 形式(ts_mean(x,20)-ts_mean(x,5) 会被截断)
    # 因此测试使用 binary_op 在 left 侧的公式
    zoo = AlphaZoo(":memory:")
    tree_a_formulas = [
        ("rank(close / ts_mean(close, 10))", "ts_momentum"),
        ("rank(close / ts_std(close, 20) + volume)", "ts_momentum"),
        ("rank(volume * ts_corr(close, volume, 20))", "volume_corr"),
    ]
    populate_zoo(zoo, tree_a_formulas)

    # 树 B (新树) 试图生成相似公式
    mcts_b = create_mcts(zoo)
    mcts_b.cfg.enable_global_fsa_prescreen = True

    # 8a: 同结构不同参数 → 预筛拦截
    # rank(close/ts_mean(close,30)) 与 rank(close/ts_mean(close,10)) 共享所有子树
    # (ts_mean(close,0), close, 0 都在 zoo 中)
    result = mcts_b._fsa_check_global("rank(close / ts_mean(close, 30))")
    check("8a: 同结构不同参数 → 预筛拦截",
          result is True)

    # 8b: 大部分重叠 → 预筛拦截
    # rank(close * ts_mean(close,10)) 与 rank(close/ts_mean(close,10)) 的
    # 子树一致 (close, ts_mean(close,0), 0), 仅顶层算子不同 → 1.0 命中
    result = mcts_b._fsa_check_global("rank(close * ts_mean(close, 10))")
    check("8b: 同操作数不同算子 → 预筛拦截",
          result is True)

    # 8c: 全新家族 → 不拦截
    result = mcts_b._fsa_check_global("indneutralize(rank(roe / pe), industry)")
    check("8c: 全新家族 → 不拦截",
          result is False)


# ════════════════════════════════════════════
# Test 9: 边界 — W1/W2 符号参数 vs 具体参数
# ════════════════════════════════════════════
def test_symbolic_vs_concrete():
    print("\n" + "=" * 60)
    print("  Test 9: 符号参数 (W1/W2) vs 具体参数")
    print("=" * 60)

    zoo = AlphaZoo(":memory:")
    # zoo 中已有用具体参数的公式
    formulas = [
        ("rank(ts_mean(close, 20) - ts_mean(close, 5))", "ts_cross"),
    ]
    populate_zoo(zoo, formulas)

    mcts = create_mcts(zoo)

    # LLM 初始生成的公式含符号参数 W1, W2
    # normalize_expression 不会替换 W1 (它不是整数), 但 ts_mean 和 close 等结构部分会匹配
    result = mcts._fsa_check_global("rank(ts_mean(close, W1) - ts_mean(close, W2))")
    # 应该至少部分匹配 (close, ts_mean, rank, - 等子树)
    hashes = ExpressionTools.extract_subtree_hashes("rank(ts_mean(close, W1) - ts_mean(close, W2))")
    sim = zoo.fast_subtree_similarity(hashes)
    print(f"  符号参数公式: 全局相似度 {sim:.3f}")
    check("9: 符号参数格式不会崩溃", True)  # 至少不抛异常


# ════════════════════════════════════════════
# Test 10: 配置关闭时的向后兼容
# ════════════════════════════════════════════
def test_config_off_backward_compat():
    print("\n" + "=" * 60)
    print("  Test 10: 关闭新功能后的向后兼容")
    print("=" * 60)

    zoo = AlphaZoo(":memory:")
    formulas = [
        ("rank(close / open - 1)", "cross_sectional"),
    ]
    populate_zoo(zoo, formulas)

    # 10a: 全部关闭
    cfg = MCTSConfig(
        enable_global_fsa_prescreen=False,
        enable_global_fsa_in_local_check=False,
        prime_fsa_from_zoo=False,
    )
    mcts = create_mcts(zoo, config=cfg)
    check("10a: 关闭全局预筛, _fsa_check_global 仍可调用",
          mcts._fsa_check_global("rank(close/open-1)") is True)

    # 10b: 关闭全局查表, _fsa_check 退化为纯窗口逻辑
    mcts._fsa_window = []
    result = mcts._fsa_check("rank(close / open - 1)")
    check("10b: 关闭全局+空窗口 = 原窗口行为", result is False)

    # 10c: 关闭窗口预热, FSA 窗口保持搜索内填充
    mcts2 = create_mcts(zoo, config=cfg)
    check("10c: 关闭预热后窗口为空",
          len(mcts2._fsa_window) == 0)


# ════════════════════════════════════════════
# Main
# ════════════════════════════════════════════
if __name__ == "__main__":
    test_fast_subtree_similarity()
    test_mcts_config_defaults()
    test_get_fsa_threshold()
    test_fsa_check_global()
    test_fsa_check_enhanced()
    test_prime_fsa_window_from_zoo()
    test_search_primes_window()
    test_cross_tree_dedup_scenario()
    test_symbolic_vs_concrete()
    test_config_off_backward_compat()

    print(f"\n{'=' * 60}")
    print(f"  结果: {PASS} 通过, {FAIL} 失败")
    print(f"{'=' * 60}")
    sys.exit(0 if FAIL == 0 else 1)
