# 并发 Pipeline 测试设计

## 现状

```
                     fcntl per-resource lock         SQLite WAL + busy_timeout
                    ┌────────────────────┐           ┌─────────────────────────┐
  checkpoints/ ────▶ resource_lock()     │           │  ger.db                 │
  docs/knowledge/ ─▶ try_resource_lock() │           │  hypothesis_zoo.db      │
                    └────────────────────┘           └─────────────────────────┘

  Pipeline-level: single_instance_lock(scope_id=config.db_path)
    → alpha_zoo_<ts>_<pid>.db 每实例不同 → 永不冲突
```

### 共享资源及保护方式

| 资源 | 保护方式 | 说明 |
|------|----------|------|
| alpha_zoo_{ts}_{pid}.db | 实例独占（每实例新建） | 永不冲突 |
| ger.db | WAL + busy_timeout=5000 + _retry_sqlite_io (10次重试) | 无 fcntl 锁 |
| hypothesis_zoo.db | WAL + busy_timeout=5000 | 无 fcntl 锁 |
| checkpoints/ | try_resource_lock("checkpoints", timeout=15s) | 超时跳过 |
| docs/knowledge/ | try_resource_lock("knowledge", timeout=15s) | 超时跳过 |

### 已验证 (前次测试通过)
- N=2 mock → 87.6s ✓
- N=3 mock → 131.6s ✓
- N=5 mock → 219.2s ✓
- resource_lock unit tests (7) → PASS ✓

---

## 待测试场景

### 阶段 A: 交错启动

模拟真实场景：多个用户在不同时间点启动 pipeline。

```
A1 (梯度启动):
  t=0s  启动 P0
  t=10s 启动 P1  
  t=20s 启动 P2
  → 验证 P0,P1,P2 全部正常完成
  → 验证 P1/P2 启动时不会破坏 P0 正在使用的共享资源

A2 (延迟加入):
  t=0s  启动 P0
  t=30s 启动 P1
  → 验证 P1 在已有实例运行的情况下正常启动并完成
  → 验证共享资源 integrity
```

### 阶段 B: 共享数据库压力

直接对 ger.db 和 hypothesis_zoo.db 进行高并发读写，测试 WAL + busy_timeout 的极限。

```
B1 (ger.db 并发读写 — 8 workers):
  4 writers: 持续 INSERT + COMMIT (50 ops each)
  4 readers: 持续 SELECT COUNT + PRAGMA integrity_check
  → 验证无 disk I/O error, 无 database is locked

B2 (ger.db 高并发 — 16 workers):
  8 writers + 8 readers
  验证 WAL 模式在更高压下仍稳定
```

### 阶段 C: 并发 Pipeline (用户要求的核心)

已在基础 N=2/3/5 验证通过，增加变体：

```
C1 (N=3 mock, 重复 2 轮):
  两次运行 N=3 场景，验证结果可重现

C2 (N=5 mock, 含 knowledge + checkpoint 交互):
  监督日志确认 lock contention 实际发生（至少部分实例出现 try_resource_lock timeout）
```

### 阶段 D: 失败恢复

```
D1 (一个实例被 kill):
  N=3 启动，30s 后 kill 其中一个
  → 验证剩余 2 个正常完成
  → 验证共享资源 integrity

D2 (OOM 模拟):
  N=3 启动，对一个实例 RLIMIT_AS 设置极低
  → 验证该实例优雅退出 (exit code 4)
  → 验证其他实例不受影响
```

---

## 实现计划

1. 增强 `test_pipeline_concurrent.py`:
   - 添加 `--staggered` 模式 (阶段 A)
   - 添加 `--stress-ger` 子命令 (阶段 B)
   - 添加 `--repeat N` 参数 (阶段 C)
   - 添加 `--kill-one` 参数 (阶段 D)

2. 创建新的 `test_concurrent_comprehensive.py`:
   - 依次执行 A1, A2, B1, C1, D1, D2
   - 每个子场景独立报告 PASS/FAIL
   - 任何子场景失败则整体失败 (exit 1)

3. 验证执行:
   - 运行 comprehensive suite
   - 检查每个场景的日志确认 lock contention 行为符合预期
