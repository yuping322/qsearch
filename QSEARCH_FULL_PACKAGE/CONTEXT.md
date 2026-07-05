# QSearch — 量化因子研究与搜索平台

QSearch 是一个 Agent-Native 的 A 股量化因子研究与搜索平台，提供因子发现、评估、治理、自适应集成和闭环迭代的全链路能力。

## 语言

### 基础概念

**因子 (Factor)**：
一个可计算的表达式，对股票池中每只股票产生一个数值，用于预测未来收益。例如 `rank(close / ts_mean(close, 20))`。
_Avoid_: Alpha（Alpha 特指通过 WQ BRAIN 提交到实盘的因子）

**表达式 (Expression)**：
因子的字符串表示形式，由算子、字段和常数组成。例如 `rank(ts_delta(close, 10) / ts_std(returns, 20))`。
_Avoid_: Formula, 公式

**算子 (Operator)**：
表达式中的基本计算单元，分为一元算子（rank, zscore）、时序算子（ts_mean, ts_std）、截面算子（group_rank）、技术指标（ema, rsi）等。

**字段 (Field)**：
原始数据列，如 close, volume, returns, pe, roe 等。统一在 `field_registry.py` 中管理。

### 分层架构（依赖方向：上→下，禁止下层依赖上层）

**基础库层 (lib/)**：
不依赖任何业务模块的纯计算能力。包含以下模块：
- `expression.py` — 表达式解析、语法验证、因子值计算
- `_neutralize_core.py` — 市值中性化、行业中性化的纯 pandas/numpy 版本（SSOT，ADR-0004）
- `neutralize.py` — **已废弃**，保留为 deprecated shim（含 `get_industry_data()` 外部 API 调用，违反纯计算契约，待清理）
- `industry.py` — 行业分类与信号计算
- `_dataframe.py` — DataFrame/Series 形状转换工具（`to_wide` 等）
- `_coverage.py` — 算子覆盖度分析（`OperatorCoverageMap`，ADR-0005）
- `_utils.py` — 纯工具函数（JSON序列化、安全因子计算、表达式清理）
- `_trajectory.py` — 轨迹分析（TrajectoryMetrics、analyze_trajectory）
- `_ic_utils.py` — IC 计算工具（ICSummary、decay_adjusted_ir、lightweight_filter、_cross_sectional_ic_numpy）
- `_evolution.py` — 进化策略类型与选择器（EvolutionStrategy、select_strategy、InsightSignal）
是系统的最底层依赖，所有业务模块从 lib/ 导入纯计算能力。
_Avoid_: services/（历史位置，已废弃）

**核心层 (core/)**：
共享语义层，SSOT（Single Source of Truth）。包含阈值、算子注册表、字段注册表、市场状态机、配置 Schema、知识库类型。
- `_kb_types.py` — 知识库纯数据类（`KBFailure`），供 lib/ 和 services/ 使用，不依赖任何业务模块
- `operators.py` — 算子注册表，`FAMILY_TO_OPERATORS` 定义在此，所有消费方应直接从此导入
_Note_: `FAMILY_TO_OPERATORS` 的消费方（如 `services/online/coverage.py`）已全部改为直接从 `core/operators` 导入。

**引擎层 (engine/)**：
搜索与评估引擎。包含 FormulaMCTS、GA、DiffSearch 三条搜索线，以及 Evaluator、AlphaZoo、三层反过拟合门禁。
- `_seed_manager.py` — 种子管理（从 pipeline/knowledge_loader 迁移至此，ADR-0003）
_Allowed dependencies_: lib/, core/, data/, infra/

**治理层 (governor/)**：
因子治理与自适应集成框架。Phase 1: Regime Atlas → Phase 2: Factor Momentum → Phase 3: Frontier Miner → Phase 4: Adaptive Ensemble。
_Allowed dependencies_: lib/, core/, engine/, data/, infra/

**管线层 (pipeline/)**：
智能编排层。Smart Pipeline (P0-P7) 融合多种搜索范式，Governor Routine 调度每日/每周/每月治理流程。
_Allowed dependencies_: lib/, core/, engine/, governor/, data/, infra/

**组合层 (portfolio/)**：
将 Adaptive Ensemble 信号转化为可执行订单，叠加上风险预算约束和交易时机决策。
_Allowed dependencies_: lib/, core/, engine/, data/, infra/

**监控层 (monitor/)**：
执行监控。滑点估计、绩效跟踪、归因分析、PoisonGuard 崩塌检测。
_Allowed dependencies_: lib/, core/, engine/, data/, infra/

**反馈层 (feedback/)**：
搜索偏置生成，驱动 Smart Pipeline 自优化。
_Allowed dependencies_: lib/, core/, engine/, data/, infra/

**在线服务 (services/online/)**：
因子信号计算、市场制度推导、归因分析、衰减监控等在线/实时计算服务。不包含编排逻辑。
- `signals.py` — 因子信号计算
- `composite.py` — 多因子组合引擎
- `attribution.py` — 归因分析
- `regime.py` — 市场制度推导
- `decay_monitor.py` — 因子衰减监控
- `meta_evolution.py` — 进化策略 DB 查询（get_insights_for_decision），纯策略逻辑在 lib/_evolution.py
- `coverage.py` — **已废弃**，保留为 deprecated shim（ADR-0005），新代码从 `lib._coverage` 导入
_Allowed dependencies_: lib/, core/, engine/, data/, infra/

**离线服务 (services/offline/)**：
回测引擎、批量 IC 计算、因子迭代优化等离线/批处理服务。不包含编排逻辑。
- `backtest.py` — 回测引擎
- `batch_ic.py` — 批量 Rank IC 计算（batch_rank_ic、batch_rank_ic_fast、single_factor_ic）
- `iteration.py` — 因子迭代优化（compute_factor_score、generate_iteration_candidates）
- `family_failures.py` — 因子家族失败分析（直接读取 markdown KB，不依赖 pipeline/）
- `miner.py` — 因子挖掘
- `trajectory.py` — 向后兼容重导出（实际实现在 lib/_trajectory.py）
_Allowed dependencies_: lib/, core/, engine/, data/, infra/
_Violations_ (已修复):
  - ~~`iteration.py` 从 services/online/meta_evolution 导入~~ → 已内联 `_get_insights_for_decision`
  - ~~`family_failures.py` 从 pipeline/knowledge_loader 导入~~ → 已改为直接读取 markdown KB
  - ~~`miner.py` 从 services/online/coverage 导入~~ → 已改为从 `lib._coverage` 导入
_Avoid_: iteration（编排逻辑已移至 pipeline/）, miner（独立应用形态）

**数据层 (data/)**：
数据接入。Provider、Market、Fundamentals、TushareFetcher 等。
_Allowed dependencies_: lib/, core/, infra/

**基础设施层 (infra/)**：
认证、数据库、任务队列、缓存、Rust 桥接等。
_Allowed dependencies_: lib/, core/（仅 settings）

**输出层 (output/)**：
报告生成与输出。包含 QuantStats HTML 报告、每日市场总结、每周报告。
- `report.py` — 因子回测报告生成（依赖 quantstats）
- `daily_summary.py` — 每日市场总结
- `weekly_report.py` — 每周报告
_Allowed dependencies_: lib/, core/, engine/, data/, infra/
_Note_: 被 api/ 和 services/offline/iteration.py 引用，依赖方向正确（output/ 在下层）。

**策略层 (strategy/)**：
因子策略管理与分层评估。包含因子分类、多层管线、监控与降级。
_Allowed dependencies_: lib/, core/, engine/, data/, infra/
_Note_: 当前定位为**遗留兼容层**（Option B）。新功能统一走 `engine/zoo + pipeline/ + monitor/`。`strategy/` 中的 `_monitor.py` 与 `monitor/` 重复，`_pipeline.py` 与 `pipeline/` 重复，`_registry.py` 与 `engine/zoo` 重复。未来应逐步废弃。

**例行调度层 (routine/)**：
GovernorRoutine、OnlineRoutine、EndToEndRoutine 的编排入口。依赖 governor/、pipeline/、services/online/。
_Allowed dependencies_: 所有下层模块。
_Note_: 职责清晰，无违规依赖。

**API 层 (api/)**：
REST API 与 MCP Server。依赖所有下层模块，是系统的对外入口。
_Allowed dependencies_: 所有下层模块。
_Note_: 职责清晰，无违规依赖。

## 治理相关

**Regime Atlas (Phase 1)**：
因子-环境适配矩阵。记录每个因子在不同市场状态（趋势/波动/流动性等）下的表现。

**Factor Momentum (Phase 2)**：
因子动量跟踪。计算 IC 速度/加速度/CUSUM/conviction，识别因子生命周期阶段。

**Frontier Miner (Phase 3)**：
前沿挖掘。覆盖盲区分析、边际 IC 贡献、新数据维度建议。

**Adaptive Ensemble (Phase 4)**：
自适应集成。根据市场状态动态选择因子并分配权重，生成最终交易信号。

## 评估相关

**RankIC**：
截面秩相关系数，衡量因子预测能力。核心评估指标。

**IC_IR**：
RankIC 的均值与标准差之比，衡量因子稳定性的核心指标。

**三层门禁 (L0/L1/L2)**：
L0: 样本内 IC/IR 最低门槛；L1: Rust 回测 + FDR 控制；L2: OOS walk-forward 验证。

**AlphaZoo**：
SQLite 持久化的因子注册表/仓库，支持百分位排名评分、Few-Shot 检索、多样性检测。

## 数据相关

**池子 (Pool)**：
股票池。hs300（沪深300）、csi500（中证500）、csi1000（中证1000）、csi2000（中证2000）。

**WQ BRAIN**：
外部量化平台，用于美股因子实盘模拟提交。通过 `qsearch/wq/` 模块集成。

**SSOT (Single Source of Truth)**：
核心设计原则。阈值、算子、字段等共享知识只在一个地方定义，所有模块从那里导入。

## 已执行的 ADR

- **ADR-0001**: 创建 lib/ 包
- **ADR-0002**: 清理 deprecated shim 和 thin wrapper
- **ADR-0003**: SeedManager 从 pipeline/knowledge_loader → engine/_seed_manager
- **ADR-0004**: neutralize 合并，engine/_neutralize → lib/_neutralize_core
- **ADR-0005**: OperatorCoverageMap 从 services/online/coverage → lib/_coverage

## 已废弃

**online/**：
旧在线模块，已迁移至 governor/。保留 shim 仅用于向后兼容。

**foundation/**：
旧拆分包（alpha-data/alpha-engine/alpha-search），已完全被 qsearch/ 替代。

**pipeline/governor/**：
旧 Governor 位置，已迁移至 qsearch/governor/。

**services/**（顶层）：
旧 services 目录（services/attribution.py, services/backtest.py 等），已全部迁移至 services/online/ 和 services/offline/。

## Hybrid 层 (qsearch/hybrid/)

因子合成与深度分析工具包。提供因子分组回测、Deflated Sharpe Ratio (DSR)、因子归因 (Shapley)、压力测试、日历效应、Purged Walk-Forward CV、Markowitz 优化等分析能力。

- `_group_backtest.py` — 分组回测引擎，替代 QuantGPT 的 `run_factor_backtest`。使用 full-panel 表达式计算优化。依赖 `qsearch.lib.expression.parse_expression` 和 `qsearch.data.provider.DataProvider`。
- `_deflated_sharpe.py` — Bailey & Lopez de Prado (2014) DSR + 多重假设检验校正
- `_attribution.py` — 因子 Shapley 近似值 (MC 采样) + Leave-One-Out 归因
- `_stress_test.py` — 压力测试场景 (2018熊市/2022震荡/COVID冲击/2024微盘股)
- `_calendar_effect.py` — 日历效应独立回测 (月末/节前)
- `_purged_cv.py` — Purged Walk-Forward Cross-Validation
- `_markowitz.py` — Markowitz Mean-Variance + L2 正则优化

`strategies/hybrid_mixed_strategy_v7.py` — 基于上述模块的完整复合策略回测脚本，迁移自 QuantGPT。
