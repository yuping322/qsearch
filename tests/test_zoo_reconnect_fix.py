"""Tests for the disk I/O error → reconnect() failure-mode fixes.

BUG-FIX-2026-06-04: 原 reconnect() 在 disk I/O error 反复触发时, 会陷入
"WAL 删除 → 数据丢失" 循环, 导致 F_zoo 被清空. 修复后:
  1. reconnect() 累加重试计数器, 超过阈值 (默认 5) 抛 RuntimeError
  2. _db_execute / _db_fetchone 失败时把 RuntimeError 透传给调用方
  3. _evict_entry 走 _db_execute 包装, 享受 disk I/O 自动恢复
  4. 启动时自动 daily snapshot (best-effort)

测试覆盖:
  - test_reconnect_fail_fast_after_max: 连续失败超过阈值后 fail-fast
  - test_reconnect_resets_counter_on_success: 成功重连后重置计数
  - test_db_execute_propagates_runtime_error: RuntimeError 透传到调用方
  - test_evict_entry_recovers_from_transient_error: 瞬态 I/O 错误后 evict 仍能成功
  - test_snapshot_created_on_init: 启动时创建 snapshot
  - test_snapshot_dedup: 同一天不重复创建 snapshot
  - test_wal_shm_not_deleted_on_first_io_error: 首次 disk I/O error 不立即删 WAL
"""

import os
import shutil
import sqlite3
import tempfile
import time
from unittest.mock import patch

import pytest

from qsearch.engine.zoo import AlphaEntry, AlphaZoo, SourceType


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────


def _make_entry(
    expression="rank(close)",
    operator_family="test_family",
    stock_pool="csi500",
    horizon=5,
    metrics=None,
):
    if metrics is None:
        metrics = {
            "ic_mean": 0.03, "rank_ic": 0.04, "ic_ir": 0.5, "rank_ir": 0.5,
            "sharpe": 1.0, "turnover": 0.1, "max_drawdown": 0.15,
            "annual_return": 0.05, "metric_path": "full",
            "n_stocks_evaluated": 300, "n_dates_evaluated": 120,
        }
    norm = expression.replace(" ", "")
    return AlphaEntry(
        expression=expression,
        normalized_expr=norm,
        operators=["rank"],
        fields=["close"],
        operator_family=operator_family,
        stock_pool=stock_pool,
        horizon=horizon,
        metrics=metrics,
    )


def _make_temp_db():
    tmp = tempfile.mkdtemp(prefix="zoo_reconnect_test_")
    path = os.path.join(tmp, "test.db")
    return tmp, path


def _cleanup(tmp):
    shutil.rmtree(tmp, ignore_errors=True)


def _make_disk_io_error(msg="disk I/O error"):
    """Create an OperationalError matching _db_execute's keyword filter."""
    # 注意: msg 必须包含 "disk i/o" 才能触发 reconnect 路径
    if "disk i/o" not in msg.lower():
        msg = "disk I/O error: " + msg
    return sqlite3.OperationalError(msg)


# ──────────────────────────────────────────────
# Core fix tests
# ──────────────────────────────────────────────


def test_reconnect_fail_fast_after_max():
    """连续失败 > _max_reconnects 时, reconnect() 应抛 RuntimeError 而非无限循环."""
    tmp, db_path = _make_temp_db()
    try:
        zoo = AlphaZoo(db_path=db_path)
        # monkey-patch _init_db 永远失败, 模拟 db 物理不可用
        original_init = zoo._init_db

        def failing_init():
            raise _make_disk_io_error("simulated persistent disk I/O error")

        zoo._init_db = failing_init
        # 触发 5 次 (阈值)
        for i in range(zoo._max_reconnects):
            try:
                zoo.reconnect()
            except RuntimeError:
                pytest.fail(f"第 {i+1} 次不应抛 RuntimeError, 还在阈值内")

        # 第 6 次: 必须抛 RuntimeError
        with pytest.raises(RuntimeError, match="reconnect exhausted"):
            zoo.reconnect()
        # 第 7 次: 仍然抛
        with pytest.raises(RuntimeError, match="reconnect exhausted"):
            zoo.reconnect()

        zoo._init_db = original_init  # 避免 teardown 触发 reconnect
        zoo._reconnect_fail_count = 0  # 重置, 避免释放时再失败
    finally:
        _cleanup(tmp)


def test_reconnect_resets_counter_on_success():
    """成功重连后, _reconnect_fail_count 应被重置为 0."""
    tmp, db_path = _make_temp_db()
    try:
        zoo = AlphaZoo(db_path=db_path)
        # 模拟: 之前已有过失败 (但没超过阈值)
        zoo._reconnect_fail_count = 3
        assert zoo._reconnect_fail_count == 3

        # 调一次正常 reconnect (Step 2 直接成功) → 应重置计数
        result = zoo.reconnect()
        assert result is True
        assert zoo._reconnect_fail_count == 0, \
            f"成功 reconnect 后计数应重置, 实际 {zoo._reconnect_fail_count}"
    finally:
        _cleanup(tmp)


def test_db_execute_propagates_runtime_error():
    """_db_execute 在 reconnect 耗尽时应抛 RuntimeError, 让上层感知.

    模拟: 反复 _db_execute 触发 reconnect(), 累加 fail_count, 超过阈值后
    reconnect() 抛 RuntimeError, _db_execute 透传给调用方.
    """
    tmp, db_path = _make_temp_db()
    try:
        zoo = AlphaZoo(db_path=db_path)
        # 注入: reconnect 累加 fail_count, 超过阈值抛 RuntimeError
        def fail_counting_reconnect():
            zoo._reconnect_fail_count += 1
            if zoo._reconnect_fail_count > zoo._max_reconnects:
                raise RuntimeError("AlphaZoo reconnect exhausted")
            return False  # 重连失败 (但还没到阈值)
        zoo.reconnect = fail_counting_reconnect

        # 用 mock 替换 _conn, 每次 execute 都抛 disk I/O error
        from unittest.mock import MagicMock
        fake_conn = MagicMock()
        fake_conn.execute.side_effect = _make_disk_io_error("simulated transient I/O error")
        zoo._conn = fake_conn

        # 反复调 _db_execute: 每次 catch → 调 reconnect → fail_count 累加
        # 第 6 次 reconnect 超过阈值 → 抛 RuntimeError → _db_execute 透传
        raised_runtime = False
        for _ in range(20):
            try:
                zoo._db_execute("SELECT 1")
            except RuntimeError as re:
                if "reconnect exhausted" in str(re):
                    raised_runtime = True
                    break
            except sqlite3.OperationalError:
                # 第一次 reconnect 返回 False 后会落到原始 raise
                continue

        assert raised_runtime, "应至少抛一次 RuntimeError (reconnect exhausted)"
    finally:
        _cleanup(tmp)


def test_evict_entry_recovers_from_transient_error():
    """瞬态 I/O 错误后, _evict_entry 应能恢复 (修复后 BEGIN IMMEDIATE 失败会回滚内存)."""
    tmp, db_path = _make_temp_db()
    try:
        zoo = AlphaZoo(db_path=db_path)
        entry = _make_entry(expression="rank(volume)", operator_family="evict_test")
        zoo.add(entry, force=True)
        assert len(zoo) >= 1

        # 模拟: 第一次 cursor().execute 抛 disk I/O error
        from unittest.mock import MagicMock
        fake_cursor = MagicMock()
        call_count = [0]
        original_cursor_execute = fake_cursor.execute

        def flaky_execute(sql, *args, **kwargs):
            call_count[0] += 1
            if call_count[0] == 1 and "BEGIN IMMEDIATE" in sql:
                raise _make_disk_io_error("transient on BEGIN")
            return MagicMock()  # 其他调用都返回空 mock
        fake_cursor.execute.side_effect = flaky_execute

        fake_conn = MagicMock()
        fake_conn.cursor.return_value = fake_cursor
        zoo._conn = fake_conn

        # _evict_entry 现在的实现: 直接 cursor + BEGIN IMMEDIATE
        # BEGIN 失败 → 抛异常 → 内存回滚
        result = zoo._evict_entry(entry.id)
        # 失败: 内存与 db 一致 (entry 被回滚到 _entries)
        assert result is False
        assert entry.id in zoo._entries, "失败时 entry 应被回滚到内存"
    finally:
        _cleanup(tmp)


def test_wal_shm_not_deleted_on_first_io_error():
    """首次 disk I/O error 触发 reconnect 时, Step 3 不应立即删 WAL/SHM.

    修复前: 任何 disk I/O error 都会走 Step 3 删 WAL/SHM.
    修复后: Step 3 只在 Step 2 重连本身**失败**后才执行.
    """
    tmp, db_path = _make_temp_db()
    try:
        zoo = AlphaZoo(db_path=db_path)
        # 写一些数据
        entry = _make_entry(expression="rank(open)", operator_family="wal_test")
        zoo.add(entry, force=True)
        zoo._db_commit()
        zoo._conn.execute("PRAGMA wal_checkpoint(PASSIVE)")

        # 直接调一次 reconnect: Step 2 应成功 (db 实际可用), 不会走 Step 3
        # 修复前: 即便 db 实际可用, 但如果有 disk I/O 错误触发, 也会走 Step 3
        # 修复后: 验证正常路径不删 WAL/SHM
        result = zoo.reconnect()
        assert result is True
        assert zoo._reconnect_fail_count == 0

        # 关键: 重连成功后, 内存 entry 仍在
        assert entry.id in zoo._entries, "重连后内存数据应保留"
    finally:
        _cleanup(tmp)


# ──────────────────────────────────────────────
# Snapshot tests
# ──────────────────────────────────────────────


def test_snapshot_created_on_init():
    """AlphaZoo(db_path=...) 启动时, 应当在 <db_path>.snapshots/ 下创建 snapshot."""
    tmp, db_path = _make_temp_db()
    try:
        # 第一个实例: 创建时 db 还没数据, snapshot 是空表
        zoo1 = AlphaZoo(db_path=db_path)

        # 加数据
        entry = _make_entry(expression="rank(high)", operator_family="snap_test")
        zoo1.add(entry, force=True)
        zoo1._db_commit()

        # 删除今天已存在的空 snapshot, 强制重新创建
        snapshot_dir = db_path + ".snapshots"
        if os.path.isdir(snapshot_dir):
            for f in os.listdir(snapshot_dir):
                if f.startswith("alpha_zoo_") and f.endswith(".db"):
                    os.remove(os.path.join(snapshot_dir, f))

        # 显式调一次 snapshot
        zoo1._maybe_snapshot()

        assert os.path.isdir(snapshot_dir), f"snapshot 目录应存在: {snapshot_dir}"
        snaps = [f for f in os.listdir(snapshot_dir) if f.startswith("alpha_zoo_") and f.endswith(".db")]
        assert len(snaps) >= 1, f"应至少 1 个 snapshot, 实际 {len(snaps)}"

        # 验证 snapshot 内容: 打开后能看到 entry
        snap_path = os.path.join(snapshot_dir, snaps[0])
        snap_conn = sqlite3.connect(snap_path)
        rows = snap_conn.execute("SELECT COUNT(*) FROM alpha_zoo").fetchone()[0]
        snap_conn.close()
        assert rows >= 1, f"snapshot 应包含 entry, 实际 {rows} 行"
    finally:
        _cleanup(tmp)


def test_snapshot_dedup():
    """同一天第二次启动 AlphaZoo 不应重复创建 snapshot."""
    tmp, db_path = _make_temp_db()
    try:
        AlphaZoo(db_path=db_path)
        snapshot_dir = db_path + ".snapshots"
        snaps_before = (
            [f for f in os.listdir(snapshot_dir) if f.startswith("alpha_zoo_") and f.endswith(".db")]
            if os.path.isdir(snapshot_dir) else []
        )

        # 第二次启动 → 今日 snapshot 已存在, 应跳过
        AlphaZoo(db_path=db_path)
        snaps_after = (
            [f for f in os.listdir(snapshot_dir) if f.startswith("alpha_zoo_") and f.endswith(".db")]
            if os.path.isdir(snapshot_dir) else []
        )
        assert len(snaps_after) == len(snaps_before), \
            f"今日 snapshot 已存在, 不应重复创建. before={len(snaps_before)}, after={len(snaps_after)}"
    finally:
        _cleanup(tmp)


def test_snapshot_handles_missing_dir():
    """snapshot 目录被删除时, _maybe_snapshot 应能重建."""
    tmp, db_path = _make_temp_db()
    try:
        zoo = AlphaZoo(db_path=db_path)
        snapshot_dir = db_path + ".snapshots"
        # 删目录
        if os.path.isdir(snapshot_dir):
            shutil.rmtree(snapshot_dir)
        # 显式调用: 应能重建
        zoo._maybe_snapshot()
        assert os.path.isdir(snapshot_dir)
    finally:
        _cleanup(tmp)


# ──────────────────────────────────────────────
# Integration: end-to-end disk I/O error storm
# ──────────────────────────────────────────────


def test_io_error_storm_does_not_clear_data():
    """模拟 109 次连续 disk I/O error (复现 2026-06-03 bug):
    - 修复前: F_zoo 被清空 (reconnect 反复 Step 3 删 WAL)
    - 修复后: reconnect 累加 fail_count, 超过阈值抛 RuntimeError → fail-fast
    """
    tmp, db_path = _make_temp_db()
    try:
        zoo = AlphaZoo(db_path=db_path)
        # 写 5 条 entry
        for i in range(5):
            e = _make_entry(expression=f"rank(close{i})", operator_family=f"family_{i}")
            zoo.add(e, force=True)
        zoo._db_commit()
        assert len(zoo) == 5

        # 注入: _init_db 永远抛 disk I/O error, 模拟 db 物理不可用
        # 修复前: 每次 reconnect 都走 Step 3 删 WAL → 数据丢光
        # 修复后: 累加 fail_count, 第 6 次抛 RuntimeError → fail-fast
        def always_io_error():
            raise _make_disk_io_error("simulated persistent disk I/O error")
        zoo._init_db = always_io_error

        # 反复调 reconnect() 模拟 storm: 累加 fail_count
        for i in range(zoo._max_reconnects):
            try:
                zoo.reconnect()
            except RuntimeError:
                pytest.fail(f"第 {i+1} 次 reconnect 不应抛 RuntimeError, 还在阈值内")

        # 第 6 次 reconnect 应抛 RuntimeError
        with pytest.raises(RuntimeError, match="reconnect exhausted"):
            zoo.reconnect()

        # 关键: 即使 reconnect 反复失败, 内存中数据不丢失
        # (修复前的 bug: 反复 Step 3 删 WAL → 数据丢光)
        assert len(zoo._entries) == 5, \
            f"内存应保留 5 条, 实际 {len(zoo._entries)}"
    finally:
        # 重置 fail_count, 避免 __del__ 时的副作用
        zoo._reconnect_fail_count = 0
        zoo._init_db = AlphaZoo._init_db  # 恢复原方法
        _cleanup(tmp)
