# 系统架构图

## 1. 总体架构

```mermaid
flowchart TD
  A["Candidate Strategy / Signal"] --> B["Strategy Card Registry"]
  B --> C["Signal Adapter Layer"]
  C --> D["Unified signal_board"]

  D --> E["Point-in-time / Known-time Check"]
  E --> F["Tradability Filter"]
  F --> G["Execution + Tranche Accounting"]
  G --> H["daily_strategy_pnl"]

  H --> I["Single Strategy Review"]
  H --> J["Gate Review"]
  H --> K["Overlap Risk Review"]
  H --> L["Style Attribution"]
  H --> M["Combo Marginal Review"]

  I --> N["Decision Engine"]
  J --> N
  K --> N
  L --> N
  M --> N

  N --> O["Core / Window / Overlay / Watch / Reject"]
  O --> P["Paper / Shadow / Small Live / Scale"]
  P --> Q["Live Decay Monitor"]
  Q --> R["Degrade / Kill / Retired"]
```

## 2. 数据流

```mermaid
flowchart LR
  subgraph Inputs["Inputs"]
    I1["qsearch data/stocks"]
    I2["qsearch output/d1d3_alpha_poc"]
    I3["qsearch output/short_alpha_review"]
    I4["analysis_v2 factor cache"]
    I5["analysis_v2 backtesting/evaluation"]
    I6["Tushare/LHB/Moneyflow caches"]
  end

  subgraph Admission["Short Alpha Admission"]
    A1["Adapters"]
    A2["Schema Validation"]
    A3["Execution Filters"]
    A4["Daily PnL Builder"]
    A5["Review Boards"]
    A6["Decision Memo"]
  end

  subgraph Outputs["Outputs"]
    O1["signal_board"]
    O2["daily_strategy_pnl"]
    O3["review csv boards"]
    O4["decision_table"]
    O5["decision_memo"]
    O6["strategy lifecycle status"]
  end

  Inputs --> A1
  A1 --> A2
  A2 --> O1
  O1 --> A3
  A3 --> A4
  A4 --> O2
  O2 --> A5
  A5 --> O3
  A5 --> A6
  A6 --> O4
  A6 --> O5
  O4 --> O6
```

## 3. 模块边界

### 3.1 Adapter Layer

职责：

- 读取已有策略输出；
- 转成统一 `signal_board`；
- 不做终审判断；
- 不在 adapter 内调参。

第一批 adapter：

| adapter | 来源 |
|---|---|
| `E5cAdapter` | `analysis_v2/data_cache/factors` + E5c 配置 |
| `IndustryHeatAdapter` | `output/d1d3_alpha_poc/focused_*` |
| `MoneyflowRepairAdapter` | `data/stocks` + `data/tushare/moneyflow` |
| `LHBOverlayAdapter` | `data/tushare/lhb_detail` / `data/lhb_full.parquet` |

### 3.2 Schema Layer

职责：

- 校验字段；
- 校验日期、代码、权重；
- 校验 `known_time`；
- 检查是否有泄漏风险；
- 输出 schema error table。

### 3.3 Execution Layer

职责：

- 成本；
- T+1 entry；
- open gap；
- limit open；
- suspension / ST；
- 成交额限量；
- fill ratio；
- raw vs tradable。

### 3.4 Accounting Layer

职责：

- 把 signal return 转成 tranche return；
- 把 tranche return 转成 daily portfolio return；
- 处理 D1/D3/D5/D10 混合持有期；
- 计算资金占用。

### 3.5 Review Layer

职责：

- 单策略表现；
- 分年 / 分阶段表现；
- 成本与执行敏感；
- gate on/off；
- 风格归因；
- 相关与同亏；
- 组合边际贡献。

### 3.6 Decision Layer

职责：

- 把 review boards 变成策略标签；
- 记录失败原因；
- 记录准入状态；
- 生成 memo。

## 4. 运行模式

### Research Mode

用途：

- 快速接入新策略；
- 允许 proxy；
- 允许缺失部分执行字段；
- 输出 `Watch` 上限。

### Admission Mode

用途：

- 正式准入；
- 必须有 strategy_card；
- 必须有 tradability；
- 必须有 daily PnL；
- 必须有 lockbox。

### Live Readiness Mode

用途：

- Paper / Shadow / Small Capital 前检查；
- 强制输出 fill ratio、滑点、容量、降级规则。

## 5. 与现有脚本关系

当前已有：

```text
scripts/short_alpha_review.py
```

它是第一版 research/admission 混合入口。

后续不是推倒重写，而是逐步把它内部函数拆成：

```text
adapter -> schema -> execution -> accounting -> review -> decision
```

每拆一层，都要保证旧产物仍能生成。

## 6. 一次 Admission Run 的时序

```mermaid
sequenceDiagram
  participant CLI
  participant Runner
  participant Registry
  participant Adapter
  participant Schema
  participant Execution
  participant Accounting
  participant Review
  participant Decision
  participant Reporter

  CLI->>Runner: config + strategy ids + run mode
  Runner->>Registry: load cards and experiment lineage
  Registry-->>Runner: validated cards
  loop each strategy version
    Runner->>Adapter: build or load signals
    Adapter-->>Schema: candidate signal board
    Schema-->>Runner: valid rows + rejected rows
    Runner->>Execution: enrich T+1 market state and fills
    Execution-->>Accounting: executable orders and prices
    Accounting-->>Review: trades, holdings, daily PnL
  end
  Review->>Decision: evidence boards
  Decision-->>Reporter: decision + reasons + confidence
  Reporter-->>CLI: immutable run directory + manifest
```

运行顺序是强约束：Review 不允许直接读取 adapter 原始文件；Decision 不允许重新计算收益；Reporter 不允许修改决策。

## 7. 数据对象流转

| 阶段 | 输入对象 | 输出对象 | 主键 |
|---|---|---|---|
| Registry | YAML card | `StrategyCard` | `strategy_id + version` |
| Adapter | 原始研究产物/行情 | `CandidateSignal` | `strategy_id + version + signal_date + stock_code` |
| Schema/PIT | CandidateSignal | `SignalRecord` + rejection | 同上 |
| Execution | SignalRecord + T+1 市场数据 | `ExecutionRecord` | `signal_key + entry_model` |
| Accounting | ExecutionRecord + 持有期价格 | `Trade/Tranche/Holding` | `tranche_id/trade_id` |
| Daily PnL | Holdings + prices + benchmark | `DailyStrategyPnl` | `strategy_id + version + trade_date + run_id` |
| Review | PnL/holdings/cards | Review boards | 每张表独立定义 |
| Decision | Review boards | `AdmissionDecision` | `strategy_id + version + run_id` |

所有对象都携带 `run_id`、`strategy_version` 和 `source_fingerprint`。只保留 `strategy_id` 会导致同名策略不同公式被错误拼接。

## 8. analysis_v2 边界

```mermaid
flowchart LR
  A["short_alpha_admission domain"] --> B["AnalysisV2Bridge interface"]
  B --> C["Pinned analysis_v2 wheel/commit"]
  B --> D["Local fallback implementation"]
  C --> E["Contract tests"]
  D --> E
  E --> A
```

只有 `integrations/analysis_v2_bridge.py` 可以 import `analysis_v2`。adapter、review 和 runner 只能依赖本项目定义的 bridge contract。外部实现变化后，contract tests 先失败，主流程不会静默改变。

## 9. 失败和降级路径

| 故障 | Research mode | Admission mode | Live readiness |
|---|---|---|---|
| strategy card 缺字段 | 失败 | 失败 | 失败 |
| 部分信号 schema 错误 | 落 rejection 表，可继续 | 超过阈值失败 | 任一关键错误失败 |
| analysis_v2 不可用 | 可用明确声明的 fallback | 仅已验证 fallback 可继续 | 失败或固定 wheel 恢复 |
| T+1 VWAP 缺失 | 可降级 next_open 并标记 | 按 card 规则失败/降级 | 失败 |
| limit 数据缺失 | 输出 DataBlocked | 失败 | 失败 |
| lockbox 为空 | 可输出 Watch | 失败 | 失败 |
| benchmark 缺失 | 只报绝对收益 | Core/Window 不得 Promote | 失败 |
| 某策略失败 | 其余策略继续，整体 partial | 该策略失败，整体生成报告 | 失败策略不能上线 |

## 10. 模式权限矩阵

| 能力 | Research | Admission | Live readiness |
|---|---:|---:|---:|
| proxy source | 允许 | 只允许作为辅助证据 | 禁止 |
| vendor forward return | 允许但强制标红 | 禁止作为收益输入 | 禁止 |
| fallback metrics | 允许 | contract 验证后允许 | 固定版本 |
| 修改 lockbox 定义 | 新研究版本可改 | 本次运行禁止 | 禁止 |
| 自动 Promote | 禁止 | 规则可给建议，需记录审批 | 禁止绕过审批 |
| latest 输入 | 允许探索 | 必须解析为明确 run ID | 禁止 |

## 11. 可观测和可复现性

每次运行必须保存：

- qsearch git SHA 和 dirty 状态；
- analysis_v2 锁定版本、wheel hash 和 bridge contract 版本；
- 每个输入文件的路径、大小、mtime，关键输入保存 sha256；
- strategy card 内容 hash；
- 配置 hash；
- schema 版本和 decision rule 版本；
- rejected rows 数量与原因；
- warning/error 列表和降级路径。

同一 manifest 在输入文件仍存在时，应能重放出同一主键集合和容差内相同指标。
