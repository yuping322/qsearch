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
表达式中的基本计算单元，分为一元算子（rank, zscore）、时序算子（ts_mean, ts_std）、截面算子（group_rank）、技术指标（ema, rsi）等。完整注册表见 `core/operators.py`。

**字段 (Field)**：
原始数据列，如 close, volume, returns, pe, roe 等。统一在 `core/field_registry.py` 中管理。

### 分层架构

完整分层设计见 `docs/QSEARCH_ARCHITECTURE.md §3`。核心依赖规则：上→下，禁止下层依赖上层。

快速索引：
- **lib/** — 不依赖业务模块的纯计算（表达式解析、中性化、行业分类、IC 计算等）
- **core/** — 共享语义层 SSOT（阈值、算子注册表、字段注册表、市场状态机）
- **engine/** — 搜索与评估引擎（FormulaMCTS、GA、DiffSearch、Evaluator、AlphaZoo）
- **governor/** — 因子治理与自适应集成（Phase 1-4）
- **pipeline/** — 智能编排（Smart Pipeline P0-P7）
- **portfolio/** — 组合构建（信号→订单）
- **monitor/** — 执行监控（PoisonGuard、滑点估计、绩效跟踪）
- **feedback/** — 搜索偏置生成，驱动自优化
- **services/online/** — 在线实时计算服务（信号、组合、归因、衰减监控）
- **services/offline/** — 离线批处理服务（回测、批量 IC、因子迭代）
- **hybrid/** — 因子合成与深度分析工具包（分组回测、DSR、Shapley 归因、压力测试、Purged CV、Markowitz 优化）
- **data/** — 数据接入层
- **infra/** — 基础设施（认证、DB、任务队列、Rust 桥接）
- **strategy/** — 遗留兼容层（`_monitor.py` 与 `monitor/` 重复，`_pipeline.py` 与 `pipeline/` 重复，`_registry.py` 与 `engine/zoo` 重复，逐步废弃）
- **routine/** — GovernorRoutine、OnlineRoutine、EndToEndRoutine 编排入口
- **api/** — REST API 与 MCP Server

## 生产部署 (2026-06-17 修订)

**生产配置 SSOT**: `qsearch/production/config/portfolio_config.json`
- 所有生产链路从此配置加载, 无竞品, 无历史残留
- `qsearch/core/config/portfolio.py:PortfolioConfig.from_json()` 是唯一加载入口
- `qsearch/portfolio/_config.py` 已废弃 (deprecation shim)
- 每个因子必须携带 `oos_certificate` 才能参与周度选股

**OOS 门禁 (Fix 6)**:
- `qsearch/production/pipeline.py:_check_oos_gate()` 在周度选股前硬拦截
- 阈值: Sharpe≥0.3, IC衰减≤70%, 窗口≥3, 有效因子≥5
- 未通过门禁 → 不产生任何持仓, 状态码 `OOS_GATE_FAILED`

**K<10 硬保护 (Fix 7)**:
- 有效因子 <5 或 持仓数 <10 → pool 级跳过
- 对应弯路: K=3 幻象追逐

**熊市现金控制 (Fix 10)**:
- `dd_cash_start=-0.05`, `dd_cash_peak=-0.12`, `max_cash_ratio=0.5`
- 线性插值: 回撤在 [0, -5%] → 0% 现金, [-5%, -12%] → [0%, 50%] 现金, < -12% → 50% 现金

**未来数据泄漏防护 (Fix 8)**:
- `_enrich_data()` 现在接受 `cutoff_date` 参数
- OOS/回测路径必须传入窗口截止日期, 禁止全局 forward-fill

**因子接入门禁 (P1.2)**:
- `qsearch/governor/ingestion.py:add_factor()` 检查 OOS 证书
- 无证书或证书未通过 → `status='unvalidated'` (不再自动 active)
- 仅 `oos_certificate.pass_gate=True` 的因子标记为 `active`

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

详见 `docs/adr/` 下的完整文档。

- **ADR-0001**: 创建 lib/ 包
- **ADR-0002**: 清理 deprecated shim 和 thin wrapper
- **ADR-0003**: SeedManager 从 pipeline/knowledge_loader → engine/_seed_manager
- **ADR-0004**: neutralize 合并，engine/_neutralize → lib/_neutralize_core
- **ADR-0005**: OperatorCoverageMap 从 services/online/coverage → lib/_coverage

## 已废弃

- **online/** — 旧在线模块，已迁移至 governor/
- **foundation/** — 旧拆分包，已完全被 qsearch/ 替代
- **pipeline/governor/** — 旧 Governor，已迁移至 qsearch/governor/
- **services/**（顶层） — 已全部迁移至 services/online/ 和 services/offline/
- **`lib/neutralize.py`** — 已删除，功能迁至 `lib/industry.py`（ADR-0004）
- **`services/online/coverage.py`** — 已删除，功能迁至 `lib/_coverage.py`（ADR-0005）
