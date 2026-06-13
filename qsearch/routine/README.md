# QSearch Routine Scheduler

`qsearch.routine` 是 QSearch 的例行调度器包，将 Factor Governor Phase 1-4 + Layer 7 (PortfolioBuilder) + Layer 8 (Monitor/Feedback) 合并为统一的每日/每周/每月例行程序。

## 架构

```
qsearch/routine/
  __init__.py          # 统一导出 GovernorRoutine / EndToEndRoutine
  __main__.py          # python -m qsearch.routine 入口
  _base.py             # 共享基类 + 工具函数（factor loader, timeout, state mgmt）
  _governor.py         # GovernorRoutine — 纯 Phase 1-4 因子治理
  _e2e.py              # EndToEndRoutine — 继承 GovernorRoutine + Portfolio/Monitor/Feedback
  _cli.py              # 统一 CLI 入口（argparse + 10 个子命令）
```

### 模块关系

```
_base.py (共享工具)
    │
    ├──▶ GovernorRoutine (_governor.py)
    │     Phase 1-4 因子治理
    │
    ├──▶ EndToEndRoutine (_e2e.py)
    │     继承 GovernorRoutine + Layer 7-8
    │
    └──▶ OnlineRoutine (_online.py)
          在线因子治理: 扫描候选 + 打分排序 + 监控报告
          独立于 Phase 1-4，聚焦在线系统因子管理
```

### 继承关系

```
_base.py (共享工具)
    │
    ▼
GovernorRoutine (_governor.py)
  - run_daily_momentum()    Phase 2: IC/velocity 更新
  - run_daily_ensemble()    Phase 4: Adaptive Ensemble + PoisonGuard + ConvictionFilter
  - run_weekly_lifecycle()  Phase 2: LifecycleClassifier
  - run_weekly_frontier()   Phase 3: Frontier Miner
  - run_monthly_atlas()     Phase 1: Regime Atlas
  - run_monthly_proposer()  Phase 3: DataDimensionProposer
    │
    ▼
EndToEndRoutine (_e2e.py)  ← 继承 GovernorRoutine，叠加 Layer 7-8
  - _run_portfolio()        Layer 7: PortfolioBuilder
  - _run_close_loop()       Layer 8: PerformanceTracker + PnLAttribution + FeedbackLoop
```

## 频率设计

| 频次 | 触发时机 | 执行内容 |
|------|---------|---------|
| **每日** | 收盘后 | Online: 扫描候选因子 + 打分排序 + 监控报告 |
| | | Phase 2: Factor Momentum (IC/velocity 更新) |
| | | Phase 4: Adaptive Ensemble (今日信号 + 选股) |
| | | Phase 4: PoisonGuard (全因子崩塌检测) |
| | | Phase 4: ConvictionFilter (共识评估) |
| | | Layer 7: PortfolioBuilder (组合构建) |
| | | Layer 8: PerformanceTracker + PnLAttribution + FeedbackLoop |
| **每周** | 周末 | 每日全部 + |
| | | Phase 2: LifecycleClassifier (因子生命周期更新) |
| | | Phase 3: Frontier Miner (覆盖盲区分析) |
| **每月** | 月末 | 每周全部 + |
| | | Phase 1: Regime Atlas (全量重建) |
| | | Phase 3: DataDimensionProposer (新数据维度建议) |

## 使用方式

### 在线因子治理

```bash
# 每日: 扫描候选因子 + 综合打分排序 + 监控报告
python -m qsearch.routine online-daily

# 仅评估 FACTOR_INVENTORY 因子 (L1+L3)
python -m qsearch.routine online-daily --inventory

# 每周: 每日全部 + 全量因子状态快照
python -m qsearch.routine online-weekly
```

### 端到端（推荐）

```bash
# 每日收盘后运行
python -m qsearch.routine daily

# 每周运行
python -m qsearch.routine weekly

# 每月运行
python -m qsearch.routine monthly
```

### Governor 专用（仅因子治理，不含组合构建和监控）

```bash
python -m qsearch.routine governor-daily
python -m qsearch.routine governor-weekly
python -m qsearch.routine governor-monthly
```

### 自动模式

自动检测所有到期任务并运行：

```bash
python -m qsearch.routine auto
```

### 查看状态

```bash
python -m qsearch.routine status
```

输出示例：
```
============================================================
  Routine Status
  2026-06-12 18:00:00
============================================================

  ── E2E Routine ──
    daily      last=2026-06-11 16:30  elapsed=1d 01h  [OK]
    weekly     last=2026-06-06 16:30  elapsed=6d 01h  [DUE]
    monthly    last=2026-05-31 16:30  elapsed=12d 01h  [OK]

  ── Governor Routine ──
    daily      never run  [DUE]
    weekly     never run  [DUE]
    monthly    never run  [DUE]
```

### 守护模式

每 30 分钟检查一次到期任务：

```bash
python -m qsearch.routine daemon
python -m qsearch.routine daemon --interval 600   # 每 10 分钟
```

### 设置定时任务

生成 crontab 配置：

```bash
python -m qsearch.routine setup-cron
```

建议添加到 crontab：
```
0 9 * * * /path/to/python -m qsearch.routine auto >> output/routine_cron.log 2>&1
```

## 输出文件

所有输出写入 `output/` 目录：

| 文件 | 内容 |
|------|------|
| `routine_state.json` | 各频次上次运行时间（统一 state 文件） |
| `routine_daily_report.json` | 端到端每日报告 |
| `routine_weekly_report.json` | 端到端每周报告 |
| `routine_monthly_report.json` | 端到端每月报告 |
| `routine_governor_daily_report.json` | Governor 每日报告 |
| `routine_governor_weekly_report.json` | Governor 每周报告 |
| `routine_governor_monthly_report.json` | Governor 每月报告 |
| `routine_online_daily_report.json` | 在线因子治理每日报告 |
| `routine_online_weekly_report.json` | 在线因子治理每周报告 |
| `routine.log` | 守护模式日志（自动轮转，保留 7 天） |

## 因子来源（按优先级）

1. `--factors` CLI 参数覆盖
2. `--factors-file` 文件覆盖
3. AlphaZoo top 因子（3 次指数退避重试 + 快照读）
4. `governor.db` momentum 记录
5. `factors_master.yaml`（排除 pending）
6. `factors_master.yaml`（全部，冷启动）
7. 硬编码 fallback（4 个经典因子）

## 冷启动降级

| 阶段 | 冷启动行为 |
|------|-----------|
| Phase 1: Regime Atlas | 跳过（无历史数据） |
| Phase 2: Factor Momentum | 限制 top-K 因子，conviction=0.5 |
| Phase 3: Frontier Miner | 跳过（无 atlas 数据） |
| Phase 3: DataDimensionProposer | 跳过（无 atlas 数据） |
| Phase 4: Adaptive Ensemble | 等权组合 |
| Layer 7: PortfolioBuilder | 依赖信号状态，PoisonGuard critical 时跳过 |
| Layer 8: Close Loop | 空反馈（无历史 P&L） |

## 迁移说明

从旧版 `strategies/run_governor_routine.py` / `strategies/run_e2e_routine.py` 迁移：

```bash
# 旧命令 → 新命令
python strategies/run_governor_routine.py daily  →  python -m qsearch.routine governor-daily
python strategies/run_e2e_routine.py daily       →  python -m qsearch.routine daily
python strategies/run_governor_routine.py auto   →  python -m qsearch.routine auto
python strategies/run_governor_routine.py status →  python -m qsearch.routine status
```

> **注意**：旧版 `strategies/` 下的调度器文件已删除。请使用 `python -m qsearch.routine` 统一入口。
> State 文件已合并为 `output/routine_state.json`（旧版 `governor_state.json` / `e2e_state.json` 不再使用）。
