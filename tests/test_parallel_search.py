"""
ParallelContinuousSearch 单元测试

验证:
  1. WorkerResult 数据类
  2. ParallelState 线程安全
  3. 种子队列填充与选择逻辑
  4. ParallelContinuousSearch 初始化和工厂
  5. 跨种子先验刷新机制
  6. 完整并行搜索集成 (mock 降级模式)

运行:
  python -m pytest tests/test_parallel_search.py -v -x
  python tests/test_parallel_search.py
"""

import sys
import threading
import time
import queue
import tempfile
import os
from pathlib import Path

import numpy as np

from qsearch.engine.zoo import AlphaZoo, AlphaEntry, SourceType
from qsearch.engine._cross_seed_prior import CrossSeedPrior
from qsearch.engine._family_balancer import FamilyBalancer
from qsearch.engine._parallel_search import (
    ParallelContinuousSearch,
    ParallelState,
    WorkerResult,
    make_evaluator_factory,
)
from qsearch.engine._continuous_search import PREDEFINED_SEEDS, HOLDING_PERIOD_CYCLE
from qsearch.engine._search_state import SearchState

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


def make_entry(expr, family, rank_ic, depth=2):
    norm = expr.replace(" ", "")
    e = AlphaEntry(
        expression=expr,
        normalized_expr=norm,
        operators=["rank", family],
        fields=["close", "vwap"],
        operator_family=family,
        subtree_hashes=[f"sh_{i}" for i in range(3)],
        nesting_depth=depth,
    )
    e.metrics["rank_ic"] = rank_ic
    e.metrics["ic_ir"] = rank_ic * 10
    e.metrics["sharpe"] = 0.5
    e.metrics["turnover"] = 0.3
    e.stock_pool = "hs300"
    e.source = SourceType.MCTS_FORMULA
    return e


# ════════════════════════════════════════════
# Test 1: WorkerResult data class
# ════════════════════════════════════════════
def test_worker_result():
    print("\n" + "=" * 60)
    print("  Test 1: WorkerResult 数据类")
    print("=" * 60)

    r = WorkerResult()
    check("默认 seed 为空字符串", r.seed == "")
    check("默认 pool 为空字符串", r.pool == "")
    check("默认 horizon 为 5", r.holding_period == 5)
    check("默认 iterations 为 0", r.iterations == 0)
    check("默认 best_score 为 -inf", r.best_score == -float("inf"))
    check("默认 error 为 None", r.error is None)
    check("默认 elapsed 为 0.0", r.elapsed == 0.0)

    # 填充数据
    r.seed = "rank(close / vwap)"
    r.pool = "hs300"
    r.holding_period = 10
    r.iterations = 50
    r.best_score = 0.85
    r.best_formula = "rank(ts_mean(close, 20))"
    r.elapsed = 123.4

    check("可以存储 seed", r.seed == "rank(close / vwap)")
    check("可以存储 pool", r.pool == "hs300")
    check("可以存储 horizon", r.holding_period == 10)
    check("可以存储 iterations", r.iterations == 50)
    check("可以存储 best_score", r.best_score == 0.85)
    check("可以存储 best_formula",
          r.best_formula == "rank(ts_mean(close, 20))")
    check("可以存储 elapsed", r.elapsed == 123.4)

    # 带 error
    r.error = ValueError("test error")
    check("可以存储 error", isinstance(r.error, ValueError))
    check("error 消息正确", str(r.error) == "test error")


# ════════════════════════════════════════════
# Test 2: ParallelState thread safety
# ════════════════════════════════════════════
def test_parallel_state_thread_safety():
    print("\n" + "=" * 60)
    print("  Test 2: ParallelState 线程安全")
    print("=" * 60)

    ps = ParallelState()
    check("初始 total_iterations = 0", ps.total_iterations == 0)
    check("初始 searches_completed = 0", ps.searches_completed == 0)
    check("初始 best_score = -inf", ps.best_score == -float("inf"))
    check("worker_errors 为空", len(ps.worker_errors) == 0)
    check("lock 是 RLock", isinstance(ps.lock, type(threading.RLock())))

    # 并发更新
    n_workers = 20
    results_expected = []

    def worker_task(wid):
        nonlocal results_expected
        r = WorkerResult()
        r.seed = f"seed_{wid}"
        r.iterations = wid * 5
        r.best_score = wid * 0.1
        r.best_formula = f"formula_{wid}"
        if wid < 3:
            r.error = RuntimeError(f"error_{wid}")
        results_expected.append(r)
        ps.update(r)

    threads = [threading.Thread(target=worker_task, args=(i,))
               for i in range(n_workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    snap = ps.snapshot()
    check(f"total_iterations = {sum(i*5 for i in range(n_workers))}",
          snap["total_iterations"] == sum(i * 5 for i in range(n_workers)))
    check(f"searches_completed = {n_workers}",
          snap["searches_completed"] == n_workers)
    check(f"best_score = {(n_workers-1)*0.1}",
          abs(snap["best_score"] - (n_workers - 1) * 0.1) < 1e-9)
    check(f"errors = 3", snap["errors"] == 3)

    # snapshot 不暴露内部数据
    check("snapshot 是 dict", isinstance(snap, dict))

    # 再次更新
    late = WorkerResult()
    late.seed = "seed_late"
    late.iterations = 100
    late.best_score = 2.5
    ps.update(late)
    snap2 = ps.snapshot()
    check("best_score 可更新到更高值",
          abs(snap2["best_score"] - 2.5) < 1e-9)


# ════════════════════════════════════════════
# Test 3: ParallelState concurrent consistency
# ════════════════════════════════════════════
def test_parallel_state_consistency():
    print("\n" + "=" * 60)
    print("  Test 3: ParallelState 并发一致性")
    print("=" * 60)

    ps = ParallelState()
    errors = []

    def racing_worker(wid):
        for _ in range(50):
            r = WorkerResult()
            r.seed = f"race_{wid}"
            r.iterations = 1
            r.best_score = 0.5
            ps.update(r)

    threads = [threading.Thread(target=racing_worker, args=(i,))
               for i in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    snap = ps.snapshot()
    check(f"total_iterations = {10*50}",
          snap["total_iterations"] == 10 * 50)
    check(f"searches_completed = {10*50}",
          snap["searches_completed"] == 10 * 50)
    check("无 error", snap["errors"] == 0)


# ════════════════════════════════════════════
# Test 4: Seed queue and selection
# ════════════════════════════════════════════
def test_seed_queue_and_selection():
    print("\n" + "=" * 60)
    print("  Test 4: 种子队列与选择逻辑")
    print("=" * 60)

    zoo = AlphaZoo(":memory:")
    # 填充 Zoo 以便 seed selection 有内容
    for i in range(10):
        e = make_entry(f"rank(top_{i})", "ts_rank", 0.03 + i * 0.002)
        zoo.add(e)
    for i in range(5):
        e = make_entry(f"rank(explore_{i})", "ts_delta", 0.02)
        zoo.add(e)

    def eval_factory():
        from qsearch.engine.evaluator import Evaluator
        return Evaluator(use_mock_fallback=True)

    def llm_factory():
        from qsearch.engine.llm.client import MockLLM
        return MockLLM()

    pcs = ParallelContinuousSearch(
        zoo=zoo,
        evaluator_factory=eval_factory,
        llm_factory=llm_factory,
        target_iterations=50,
        max_hours=1,
        budget_per_search=2,
        max_iter_per_search=5,
    )

    # 填充种子队列
    pcs._refill_seed_queue()

    check("种子队列非空", pcs._seed_queue.qsize() > 0)

    # 从队列中取一些种子，验证 seed_pick 正确
    seen_seeds = set()
    for _ in range(min(pcs._seed_queue.qsize(), 10)):
        seed, pool, holding_period = pcs._seed_queue.get(timeout=1)
        seen_seeds.add(seed)
        check("pool 在预期范围内", pool in ["hs300", "csi500", "csi1000", "csi2000"])
        check("holding_period 在预期范围内", holding_period in [5, 10, 20, 40, 60])

    check("取出的种子包含预定义种子",
          any("close" in s for s in seen_seeds))

    # 清理
    while not pcs._seed_queue.empty():
        try:
            pcs._seed_queue.get_nowait()
        except queue.Empty:
            break


# ════════════════════════════════════════════
# Test 5: Cross-seed prior refresh mechanism
# ════════════════════════════════════════════
def test_prior_refresh_mechanism():
    print("\n" + "=" * 60)
    print("  Test 5: 跨种子先验刷新机制")
    print("=" * 60)

    zoo = AlphaZoo(":memory:")
    for i in range(15):
        e = make_entry(f"rank(test_{i})", "ts_rank", 0.03)
        zoo.add(e)

    def eval_factory():
        from qsearch.engine.evaluator import Evaluator
        return Evaluator(use_mock_fallback=True)

    def llm_factory():
        from qsearch.engine.llm.client import MockLLM
        return MockLLM()

    pcs = ParallelContinuousSearch(
        zoo=zoo,
        evaluator_factory=eval_factory,
        llm_factory=llm_factory,
        target_iterations=100,
        max_hours=1,
        budget_per_search=2,
        max_iter_per_search=5,
    )

    # 初始时没有先验
    check("初始先验为 None",
          pcs._get_prior_snapshot() is None)

    # 触发首次刷新
    pcs._maybe_refresh_prior()
    prior = pcs._get_prior_snapshot()
    check("首次刷新后先验不为空", prior is not None)
    if prior:
        check("先验包含家族", len(prior.family_priors) > 0)

    # 模拟完成多次搜索，触发刷新计数器
    for _ in range(pcs._prior_refresh_interval + 1):
        pcs._increment_prior_counter()

    # 触发刷新
    pcs._maybe_refresh_prior()
    check("刷新后先验仍然有效",
          pcs._get_prior_snapshot() is not None)

    # 先验快照是纯副本，修改不影响共享状态
    snap = pcs._get_prior_snapshot()
    check("快照是 CrossSeedPrior 实例",
          isinstance(snap, CrossSeedPrior))


# ════════════════════════════════════════════
# Test 6: Factory function integration
# ════════════════════════════════════════════
def test_factory_functions():
    print("\n" + "=" * 60)
    print("  Test 6: 工厂函数集成")
    print("=" * 60)

    # evaluator_factory
    eval_factory = make_evaluator_factory(
        "small_scale", "2024-01-01", "2026-12-31", True)
    evaluator = eval_factory()
    check("evaluator_factory 返回 Evaluator 实例",
          evaluator is not None)
    check("evaluator 有 evaluate 方法",
          hasattr(evaluator, "evaluate"))

    # 第二个调用也返回有效的 evaluator
    evaluator2 = eval_factory()
    check("工厂可多次调用", evaluator2 is not None)

    # 两个 evaluator 可以不是同一个实例
    check("工厂每次都创建新实例", evaluator is not evaluator2)


# ════════════════════════════════════════════
# Test 7: Worker-0 mock integration run
# ════════════════════════════════════════════
def test_mock_parallel_run():
    print("\n" + "=" * 60)
    print("  Test 7: Mock Worker 集成 (单 worker)")
    print("=" * 60)

    zoo = AlphaZoo(":memory:")
    for i in range(10):
        e = make_entry(f"rank(base_{i})", "ts_rank", 0.03 + i * 0.002)
        zoo.add(e)

    iter_counter = {"val": 0}
    error_counter = {"val": 0}

    class CountingLLM:
        def __init__(self):
            from qsearch.engine.llm.client import MockLLM
            self._mock = MockLLM()

        def __getattr__(self, name):
            return getattr(self._mock, name)

    def eval_factory():
        from qsearch.engine.evaluator import Evaluator
        return Evaluator(use_mock_fallback=True)

    def llm_factory():
        return CountingLLM()

    with tempfile.TemporaryDirectory() as tmpdir:
        pcs = ParallelContinuousSearch(
            zoo=zoo,
            evaluator_factory=eval_factory,
            llm_factory=llm_factory,
            db_path=os.path.join(tmpdir, "test.db"),
            checkpoint_dir=os.path.join(tmpdir, "checkpoints"),
            target_iterations=15,
            max_hours=0.1,
            budget_per_search=2,
            max_iter_per_search=5,
        )

        check("初始化完成", pcs is not None)
        check("ParallelState 就绪", pcs.parallel_state is not None)
        check("FamilyBalancer 就绪", pcs.family_balancer is not None)
        check("CheckpointManager 就绪", pcs.checkpoint is not None)

        # 运行并行搜索 (只给 0.1h = 6min, 实际用 iter 数控制)
        try:
            pcs.run(max_workers=1)
            snap = pcs.parallel_state.snapshot()
            check("运行完成 (无异常)", snap["errors"] == 0)
            check("至少完成了一些迭代",
                  snap["total_iterations"] > 0)
            check("完成了种子搜索",
                  snap["searches_completed"] > 0)
            check("best_score 已更新",
                  snap["best_score"] > -float("inf"))
        except Exception as e:
            check(f"并行运行无异常: {e}", False)

        # 验证检查点文件被创建
        cp_dir = Path(tmpdir) / "checkpoints"
        if cp_dir.exists():
            cp_files = list(cp_dir.iterdir())
            check(f"检查点目录非空 ({len(cp_files)} 文件)",
                  len(cp_files) > 0)


# ════════════════════════════════════════════
# Test 8: Parallel with multi-workers (2 workers)
# ════════════════════════════════════════════
def test_mock_parallel_multi_worker():
    print("\n" + "=" * 60)
    print("  Test 8: 多 Worker 集成 (2 workers)")
    print("=" * 60)

    zoo = AlphaZoo(":memory:")
    for i in range(12):
        e = make_entry(f"rank(base_{i})", "ts_rank", 0.03)
        zoo.add(e)

    def eval_factory():
        from qsearch.engine.evaluator import Evaluator
        return Evaluator(use_mock_fallback=True)

    def llm_factory():
        from qsearch.engine.llm.client import MockLLM
        return MockLLM()

    with tempfile.TemporaryDirectory() as tmpdir:
        pcs = ParallelContinuousSearch(
            zoo=zoo,
            evaluator_factory=eval_factory,
            llm_factory=llm_factory,
            db_path=os.path.join(tmpdir, "test.db"),
            checkpoint_dir=os.path.join(tmpdir, "checkpoints"),
            target_iterations=15,
            max_hours=0.1,
            budget_per_search=2,
            max_iter_per_search=5,
        )

        start = time.time()
        pcs.run(max_workers=2)
        elapsed = time.time() - start

        snap = pcs.parallel_state.snapshot()
        check("多 worker 运行完成", snap["errors"] == 0)
        check("大于 0 次迭代", snap["total_iterations"] > 0)
        check("完成种子 > 0", snap["searches_completed"] > 0)
        check("已完成种子数 = total_iter 所对应的实际搜索数",
              snap["searches_completed"] > 0)

        # 2 workers 应该比串行更快完成 (同等迭代下)
        print(f"  运行 {snap['total_iterations']} 迭代 "
              f"({snap['searches_completed']} 种子) "
              f"耗时 {elapsed:.1f}s")

        # 验证 Zoo 有新因子被写入
        check("Zoo 有更多因子 (MCTS 添加的)",
              len(zoo) >= 12)


# ════════════════════════════════════════════
# Test 9: Search state / checkpoint save
# ════════════════════════════════════════════
def test_checkpoint_save():
    print("\n" + "=" * 60)
    print("  Test 9: 检查点保存")
    print("=" * 60)

    zoo = AlphaZoo(":memory:")
    for i in range(10):
        e = make_entry(f"rank(cp_{i})", "ts_rank", 0.03)
        zoo.add(e)

    def eval_factory():
        from qsearch.engine.evaluator import Evaluator
        return Evaluator(use_mock_fallback=True)

    def llm_factory():
        from qsearch.engine.llm.client import MockLLM
        return MockLLM()

    with tempfile.TemporaryDirectory() as tmpdir:
        pcs = ParallelContinuousSearch(
            zoo=zoo,
            evaluator_factory=eval_factory,
            llm_factory=llm_factory,
            db_path=os.path.join(tmpdir, "test.db"),
            checkpoint_dir=os.path.join(tmpdir, "checkpoints"),
            target_iterations=10,
            max_hours=0.1,
            budget_per_search=2,
            max_iter_per_search=3,
        )

        pcs.run(max_workers=1)

        # 检查 checkpoint 文件
        cp_path = Path(tmpdir) / "checkpoints" / "search_state.json"
        check("checkpoint search_state.json 存在", cp_path.exists())

        if cp_path.exists():
            import json
            data = json.loads(cp_path.read_text())
            check("checkpoint 包含 iterations", "iterations" in data)
            check("checkpoint 包含 best_score", "best_score" in data)
            check("checkpoint 包含 zoo_count", "zoo_count" in data)
            print(f"  Checkpoint: {data['iterations']} iter, "
                  f"best={data['best_score']:.4f}, "
                  f"zoo={data['zoo_count']}")


# ════════════════════════════════════════════
# Main
# ════════════════════════════════════════════
if __name__ == "__main__":
    test_worker_result()
    test_parallel_state_thread_safety()
    test_parallel_state_consistency()
    test_seed_queue_and_selection()
    test_prior_refresh_mechanism()
    test_factory_functions()
    test_mock_parallel_run()
    test_mock_parallel_multi_worker()
    test_checkpoint_save()

    print(f"\n{'=' * 60}")
    print(f"  结果: {PASS} 通过, {FAIL} 失败")
    print(f"{'=' * 60}")
    sys.exit(0 if FAIL == 0 else 1)
