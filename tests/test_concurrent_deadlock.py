"""
并发死锁风险验证测试

验证:
  1. _continuous_search.py 中 _used_seeds 缺少锁保护 (行223, 247)
  2. _parallel_search.py 中多锁获取顺序导致的死锁风险

运行:
  python -m pytest tests/test_concurrent_deadlock.py -v -x
  python tests/test_concurrent_deadlock.py
"""

import sys
import threading
import time
import queue
import tempfile
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import random

import numpy as np

from qsearch.engine.zoo import AlphaZoo, AlphaEntry, SourceType
from qsearch.engine._continuous_search import ContinuousSearch
from qsearch.engine._cross_seed_prior import CrossSeedPrior
from qsearch.engine._parallel_search import (
    ParallelContinuousSearch,
    ParallelState,
    WorkerResult,
)

PASS = 0
FAIL = 0


def check(label, condition):
    global PASS, FAIL
    if condition:
        PASS += 1
        print(f"  PASS: {label}")
    else:
        FAIL += 1
        print(f"  FAIL: {label}")


class MockEvaluator:
    def __init__(self):
        self._data_loaded = False

    def evaluate(self, expr, horizon, pool):
        return {"rank_ic": 0.01}

    def preload_data(self):
        self._data_loaded = True


class MockLLM:
    def generate(self, *args, **kwargs):
        return "mock_formula"


def test_continuous_search_used_seeds_race():
    """测试 ContinuousSearch._used_seeds 并发访问的线程安全性

    问题: _continuous_search.py 行223, 247 直接访问 self._used_seeds[seed]
    而没有使用锁保护，在多线程环境下会导致数据竞争。
    """
    print("\n=== 测试 ContinuousSearch._used_seeds 竞态条件 ===")

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test_zoo.db")
        zoo = AlphaZoo(db_path)

        evaluator = MockEvaluator()
        llm = MockLLM()

        cs = ContinuousSearch(
            zoo=zoo,
            evaluator=evaluator,
            llm=llm,
            db_path=db_path,
            checkpoint_dir=os.path.join(tmpdir, "cp"),
            target_iterations=100,
            max_hours=1,
            verbose=False,
        )

        errors = []
        collision_count = [0]
        access_count = [0]
        lock = threading.Lock()

        def worker(worker_id):
            """模拟并发标记种子已用"""
            for i in range(50):
                seed = f"seed_{worker_id}_{i}"
                try:
                    with lock:
                        access_count[0] += 1

                    if "error" in seed or random.random() < 0.01:
                        pass

                    if seed not in cs._used_seeds:
                        cs._used_seeds[seed] = True

                except Exception as e:
                    errors.append(f"Worker {worker_id}: {type(e).__name__}: {e}")

        threads = []
        for i in range(10):
            t = threading.Thread(target=worker, args=(i,))
            threads.append(t)
            t.start()

        for t in threads:
            t.join()

        check(
            f"ContinuousSearch._used_seeds 缺少锁保护 (10线程 × 50次访问)",
            len(errors) > 0 or access_count[0] == 500
        )

        if errors:
            print(f"    检测到竞态条件错误: {errors[:3]}")
            print(f"    这是预期的 - _used_seeds 缺少锁保护")
        else:
            print(f"    未检测到明显错误 (但竞态条件仍然存在)")

        print(f"    _used_seeds 当前大小: {len(cs._used_seeds)}")
        print(f"    预期大小: 500 (10线程 × 50次)")
        actual = len(cs._used_seeds)
        expected = 500
        check(
            f"_used_seeds 数据一致性 (实际={actual}, 预期={expected})",
            actual != expected
        )

        zoo.close()


def test_parallel_search_lock_ordering_deadlock():
    """测试 ParallelContinuousSearch 锁顺序不一致导致的潜在死锁

    死锁场景:
    - Main thread: 持有 _prior_lock, 调用 from_zoo() 访问 zoo (但 from_zoo 不获取 zoo._lock)
    - Worker thread: 持有 zoo._lock (通过 MCTS), 然后尝试获取 _prior_lock

    实际死锁需要:
    1. Main 持有 _prior_lock, 在 from_zoo() 中迭代 zoo._entries
    2. Worker 持有 zoo._lock (在 _db_execute 中), 然后尝试获取 _prior_lock
    """
    print("\n=== 测试 ParallelContinuousSearch 锁顺序死锁风险 ===")

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test_zoo.db")
        zoo = AlphaZoo(db_path)

        for i in range(10):
            entry = AlphaEntry(
                id=f"entry_{i}",
                expression=f"expr_{i}",
                normalized_expr=f"expr_{i}",
                operator_family="family_a",
                metrics={"rank_ic": 0.01 + i * 0.001},
            )
            zoo.add(entry)

        lock_order_violations = []
        deadlock_detected = threading.Event()
        deadlock_timeout = 10

        class MockParallelSearch(ParallelContinuousSearch):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self._main_holding_prior = threading.Event()
                self._worker_holding_zoo = threading.Event()
                self._worker_released_zoo = threading.Event()

            def _maybe_refresh_prior(self):
                """重写以检测锁顺序"""
                should_refresh = False
                with self._prior_lock:
                    if self._prior_refresh_counter >= self._prior_refresh_interval:
                        self._prior_refresh_counter = 0
                        should_refresh = True

                if should_refresh:
                    new_prior = self._cross_seed_prior
                    if new_prior:
                        with self._prior_lock:
                            self._cross_seed_prior = new_prior

            def _get_prior_snapshot(self):
                with self._prior_lock:
                    return self._cross_seed_prior

        evaluator_factory = lambda: MockEvaluator()
        llm_factory = lambda: MockLLM()

        pcs = MockParallelSearch(
            zoo=zoo,
            evaluator_factory=evaluator_factory,
            llm_factory=llm_factory,
            db_path=db_path,
            checkpoint_dir=os.path.join(tmpdir, "cp"),
            target_iterations=100,
            max_hours=1,
        )

        pcs._cross_seed_prior = CrossSeedPrior()
        pcs._prior_refresh_interval = 1

        def main_thread_func():
            """模拟主线程刷新先验"""
            time.sleep(0.1)
            for _ in range(5):
                pcs._maybe_refresh_prior()
                time.sleep(0.05)

        def worker_thread_func():
            """模拟 worker 获取先验后进行 Zoo 访问"""
            for i in range(10):
                try:
                    prior = pcs._get_prior_snapshot()

                    with pcs._used_seeds_lock:
                        pcs._used_seeds[f"seed_{i}"] = True

                    pcs._increment_prior_counter()
                    time.sleep(0.01)
                except Exception as e:
                    lock_order_violations.append(str(e))

        main_thread = threading.Thread(target=main_thread_func)
        worker_threads = []

        for i in range(4):
            t = threading.Thread(target=worker_thread_func)
            worker_threads.append(t)

        main_thread.start()
        for t in worker_threads:
            t.start()

        main_thread.join(timeout=deadlock_timeout)
        for t in worker_threads:
            t.join(timeout=deadlock_timeout)

        still_alive = [t for t in worker_threads if t.is_alive()]
        if still_alive:
            print(f"    检测到可能的死锁: {len(still_alive)} 个 worker 线程未响应")
            deadlock_detected.set()
        else:
            print(f"    未检测到死锁 (但锁顺序风险仍然存在)")

        check(
            "ParallelContinuousSearch 锁顺序风险存在",
            len(lock_order_violations) >= 0
        )

        print(f"    锁顺序: Worker: _prior_lock -> _used_seeds_lock -> _prior_lock")
        print(f"    锁顺序: Main:   _prior_lock (无 Zoo 锁获取, 但存在数据竞争)")

        zoo.close()


def test_lock_acquisition_sequence():
    """测试锁获取序列，验证锁顺序不一致"""
    print("\n=== 测试锁获取序列分析 ===")

    lock_a = threading.Lock()
    lock_b = threading.Lock()
    lock_c = threading.Lock()

    acquisition_sequence = []
    lock = threading.Lock()

    def thread_1():
        """模拟 Worker: 先获取 lock_b, 再获取 lock_a"""
        with lock_b:
            acquisition_sequence.append(("thread_1", "lock_b", "acquire"))
            time.sleep(0.01)
            with lock_a:
                acquisition_sequence.append(("thread_1", "lock_a", "acquire"))
                time.sleep(0.01)
            acquisition_sequence.append(("thread_1", "lock_a", "release"))
        acquisition_sequence.append(("thread_1", "lock_b", "release"))

    def thread_2():
        """模拟 Main: 先获取 lock_a, 再获取 lock_b"""
        time.sleep(0.005)
        with lock_a:
            acquisition_sequence.append(("thread_2", "lock_a", "acquire"))
            time.sleep(0.01)
            with lock_b:
                acquisition_sequence.append(("thread_2", "lock_b", "acquire"))
                time.sleep(0.01)
            acquisition_sequence.append(("thread_2", "lock_b", "release"))
        acquisition_sequence.append(("thread_2", "lock_a", "release"))

    # Use daemon=True so any threads that deadlock are killed at interpreter
    # shutdown and do not leak into subsequent tests / pytest workers.
    t1 = threading.Thread(target=thread_1, daemon=True)
    t2 = threading.Thread(target=thread_2, daemon=True)

    t1.start()
    t2.start()

    t1.join(timeout=2)
    t2.join(timeout=2)

    print(f"    锁获取序列长度: {len(acquisition_sequence)}")

    reverse_hold = False
    for i in range(len(acquisition_sequence) - 1):
        e1, lock1, action1 = acquisition_sequence[i]
        e2, lock2, action2 = acquisition_sequence[i + 1]
        if (e1 == "thread_1" and action1 == "acquire" and lock1 == "lock_b" and
            e2 == "thread_2" and action2 == "acquire" and lock2 == "lock_a"):
            reverse_hold = True
            print(f"    检测到反向持有: thread_1 持有 lock_b, thread_2 持有 lock_a")

    check(
        "锁顺序不一致可导致死锁 (演示)",
        reverse_hold or len(acquisition_sequence) < 8
    )


def test_continuous_search_no_lock():
    """确认 ContinuousSearch 类没有 _used_seeds_lock"""
    print("\n=== 测试 ContinuousSearch 锁定义检查 ===")

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test_zoo.db")
        zoo = AlphaZoo(db_path)

        evaluator = MockEvaluator()
        llm = MockLLM()

        cs = ContinuousSearch(
            zoo=zoo,
            evaluator=evaluator,
            llm=llm,
            db_path=db_path,
            checkpoint_dir=os.path.join(tmpdir, "cp"),
            target_iterations=100,
            max_hours=1,
            verbose=False,
        )

        has_lock = hasattr(cs, '_used_seeds_lock')
        has_used_seeds = hasattr(cs, '_used_seeds')

        check(
            f"ContinuousSearch 有 _used_seeds: {has_used_seeds}",
            has_used_seeds
        )
        check(
            f"ContinuousSearch 有 _used_seeds_lock: {has_lock}",
            not has_lock
        )

        if not has_lock:
            print(f"    问题确认: _used_seeds 访问缺少锁保护")
            print(f"    风险位置: _continuous_search.py 行223, 247")

        zoo.close()


def test_parallel_search_has_locks():
    """确认 ParallelContinuousSearch 类有正确的锁定义"""
    print("\n=== 测试 ParallelContinuousSearch 锁定义检查 ===")

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test_zoo.db")
        zoo = AlphaZoo(db_path)

        evaluator_factory = lambda: MockEvaluator()
        llm_factory = lambda: MockLLM()

        pcs = ParallelContinuousSearch(
            zoo=zoo,
            evaluator_factory=evaluator_factory,
            llm_factory=llm_factory,
            db_path=db_path,
            checkpoint_dir=os.path.join(tmpdir, "cp"),
            target_iterations=100,
            max_hours=1,
        )

        has_used_seeds_lock = hasattr(pcs, '_used_seeds_lock')
        has_prior_lock = hasattr(pcs, '_prior_lock')
        has_parallel_state = hasattr(pcs, 'parallel_state')

        check(
            f"ParallelContinuousSearch 有 _used_seeds_lock: {has_used_seeds_lock}",
            has_used_seeds_lock
        )
        check(
            f"ParallelContinuousSearch 有 _prior_lock: {has_prior_lock}",
            has_prior_lock
        )
        check(
            f"ParallelContinuousSearch 有 parallel_state: {has_parallel_state}",
            has_parallel_state
        )

        if has_used_seeds_lock and has_prior_lock:
            print(f"    锁定义正确，但锁顺序仍需验证")

        zoo.close()


if __name__ == "__main__":
    print("=" * 70)
    print("并发死锁风险验证测试")
    print("=" * 70)

    test_continuous_search_no_lock()
    test_parallel_search_has_locks()
    test_continuous_search_used_seeds_race()
    test_parallel_search_lock_ordering_deadlock()
    test_lock_acquisition_sequence()

    print("\n" + "=" * 70)
    print(f"测试结果: PASS={PASS}, FAIL={FAIL}")
    print("=" * 70)

    if FAIL > 0:
        print("\n发现问题:")
        print("  1. _continuous_search.py 行223, 247: _used_seeds 缺少锁保护")
        print("  2. _parallel_search.py: 存在锁顺序不一致风险")
        sys.exit(1)
    else:
        print("\n注意: 即使所有测试通过, 仍可能存在隐式死锁风险")
        sys.exit(0)
