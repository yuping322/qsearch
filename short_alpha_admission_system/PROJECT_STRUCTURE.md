# 项目文件与产物结构

## 1. 目录目标

`short_alpha_admission_system/` 是一个独立方案包，用来沉淀短周期进攻策略准入系统。

它不直接承载大体量数据和回测结果，主要承载：

- 系统设计；
- schema 约定；
- 子调研任务；
- 提示词约束；
- 已有代码复用地图；
- 后续开发计划；
- 策略准入制度。

大规模运行结果仍然放在：

```text
output/short_alpha_review/
```

正式代码入口仍然优先放在：

```text
scripts/short_alpha_review.py
```

后续从单脚本升级为包，正式代码放在本独立项目内：

```text
short_alpha_admission_system/src/short_alpha_admission/
```

## 2. 当前方案包结构

```text
short_alpha_admission_system/
  README.md
  CURRENT_STATE.md
  MIGRATION_PLAN.md
  PROJECT_STRUCTURE.md
  ARCHITECTURE.md
  TECHNICAL_DESIGN.md
  SUB_RESEARCH_GUIDE.md
  ANALYSIS_V2_REUSE_MAP.md

  schema/
    strategy_card.schema.md
    signal_board.schema.md
    daily_pnl.schema.md
    review_outputs.schema.md
    research_delivery.schema.md

  sub_research/
    README.md
    TASK_TEMPLATE.md
    INTEGRATION_CHECKLIST.md
    jk2bt_strategy_inventory.md
    jk2bt_first_batch_cards.todo.yaml

  dependency/
    analysis_v2.lock.yaml
    analysis_v2_api_contract.md

  config/
    admission.example.yaml

  strategy_cards/
    e5c.yaml
    industry_heat.yaml
    moneyflow_repair.yaml
    lhb_overlay.yaml

  src/short_alpha_admission/
    strategies/

  research/workstreams/
    lhb_inst_buy_pit/           # 完整子调研示例
```

上述文件已构成设计基线。后续新增任务文档和示例不能改变既有 schema 语义；schema 变更走版本升级和 change request。

## 3. 目标代码结构

```text
short_alpha_admission_system/src/short_alpha_admission/
  __init__.py
  api.py                         # 稳定的程序入口，不放业务实现
  config.py                      # YAML -> 强类型运行配置
  constants.py                   # enum 和固定列名
  errors.py                      # Schema/PIT/Dependency/AdmissionError

  domain/
    strategy_card.py             # StrategyCard
    signal.py                    # SignalRecord / schema validator
    execution.py                 # ExecutionRecord
    ledger.py                    # Tranche/Trade/Holding/DailyPnl
    review.py                    # ReviewResult / Decision

  registry/
    strategy_registry.py         # 发现、校验和版本化策略卡
    experiment_registry.py       # search_count、失败版本、研究 lineage
    lifecycle.py                 # research -> retired 状态机

  adapters/
    base.py                      # StrategyAdapter Protocol
    e5c.py
    industry_heat.py
    moneyflow_repair.py
    lhb_overlay.py
    external.py                  # 子调研标准产物接入器

  data/
    catalog.py                   # 数据逻辑名 -> 物理路径
    loaders.py                   # qsearch 本地数据读取
    point_in_time.py             # known_at、发布日期校验
    universe.py                  # 股票池和交易日历

  execution/
    tradability.py
    cost_model.py
    price_model.py
    capacity.py
    tranche_accounting.py

  review/
    metrics.py
    periods.py
    benchmark.py
    overlap.py
    gate.py
    attribution.py
    overfitting.py
    combination.py
    decision.py

  integrations/
    analysis_v2_bridge.py        # 唯一允许 import analysis_v2 的模块
    analysis_v2_contract.py      # 桥接返回值的本地稳定类型

  reporting/
    tables.py
    memo.py
    manifest.py

  orchestration/
    admission_runner.py
    research_runner.py
    live_readiness_runner.py

  runner.py
```

CLI 保持很薄：

```text
scripts/run_short_alpha_admission.py
```

`scripts/short_alpha_review.py` 在迁移期间保留，只调用新 runner 或运行 `legacy_compat`，迁移完成后标记 deprecated，不立即删除。

## 3.1 配置和登记文件

```text
config/short_alpha_admission/
  research.yaml
  admission.yaml
  live_readiness.yaml
  periods.yaml
  execution_a_share.yaml

short_alpha_admission_system/strategy_cards/
  e5c.yaml
  industry_heat.yaml
  moneyflow_repair.yaml
  lhb_overlay.yaml

short_alpha_admission_system/
  dependency/
    analysis_v2.lock.yaml
    analysis_v2_api_contract.md
  schema/
  sub_research/
  examples/
```

配置负责“本次怎么跑”，strategy card 负责“策略是什么”。两者不得混用：调成本不产生策略新版本，改信号公式必须产生新版本。

## 3.2 测试目录

```text
tests/short_alpha_admission/
  unit/
    test_strategy_card.py
    test_signal_schema.py
    test_point_in_time.py
    test_tradability.py
    test_tranche_accounting.py
    test_metrics.py
    test_decision.py
  contract/
    test_analysis_v2_bridge.py
    test_external_adapter.py
    test_output_schema.py
  integration/
    test_industry_heat_end_to_end.py
    test_legacy_compat.py
  fixtures/
    signals_small.parquet
    prices_small.parquet
    limits_small.parquet
```

单元测试不能读取全量本地数据；端到端测试用固定小样本。真实数据 smoke 作为显式命令运行，不放进默认 `pytest`。

## 4. 运行产物结构

建议运行结果固定到：

```text
output/short_alpha_review/
  latest/
    manifest.json
    strategy_cards.jsonl
    signal_board.parquet
    daily_strategy_pnl.parquet
    tranche_ledger.parquet
    trade_ledger.parquet

    single_strategy_board.csv
    period_yearly_board.csv
    execution_cost_board.csv
    tradability_board.csv
    overlap_risk_board.csv
    gate_review_board.csv
    style_attribution_board.csv
    combo_marginal_board.csv
    decision_table.csv
    decision_memo.md

  runs/
    2026-07-11_1730/
      ...
```

`latest/` 用来快速阅读。

`runs/` 用来保留每次终审的可追溯快照。

## 5. 策略登记文件

后续每个策略都应该有一张登记卡：

```text
strategy_cards/
  e5c.yaml
  industry_heat_low_turn.yaml
  moneyflow_repair_flow_stable_value_turn.yaml
  lhb_inst_net_buy_overlay.yaml
```

登记卡必须先于终审表存在。

核心字段：

```yaml
strategy_id:
version:
role:
hypothesis:
expected_regime:
expected_defects:
forbidden_use:
data_sources:
known_time:
search_count:
owner_notes:
status:
```

## 6. 子调研文件

并行子调研不直接改主 runner。

每个子调研先输出一份独立研究卡：

```text
sub_research/{topic}.md
```

并生成：

```text
output/short_alpha_review/sub_research/{topic}/
```

只有子调研结论进入 `Promote`，才合并进主终审 runner。

## 7. 当前最小可交付

第一版最小可交付不是完整包化，而是：

```text
1. 有 strategy_card schema
2. 有 signal_board schema
3. 有 daily PnL 统一口径
4. 有 tradability filter
5. 有 lockbox split
6. 有 gate review
7. 能复跑 E5c 全流程
```

等 E5c 跑通，再接其他策略。

## 8. 目录所有权规则

| 目录 | 可以放什么 | 禁止放什么 |
|---|---|---|
| `adapters/` | 输入读取和字段转换 | 收益门槛、组合决策、调参 |
| `domain/` | 稳定数据类型和不变量 | 文件路径、全量 IO |
| `execution/` | 成交、成本、资金会计 | 策略信号构造 |
| `review/` | 只读评测和准入证据 | 修改原始信号 |
| `integrations/` | 外部项目隔离 | 业务规则扩散到外部包 |
| `orchestration/` | 编排步骤和失败传播 | 指标公式细节 |
| `reporting/` | 表和 memo 渲染 | 重新计算核心指标 |

## 9. 新策略接入后的文件落点

一个子调研 Promote 后，最多新增四类文件：

```text
short_alpha_admission_system/strategy_cards/{strategy_id}.yaml
short_alpha_admission_system/src/short_alpha_admission/strategies/{strategy_id}.py
tests/short_alpha_admission/contract/test_{strategy_id}_adapter.py
output/short_alpha_review/runs/{run_id}/...
```

如果子调研已按标准导出统一 `signal_board.parquet`，优先使用 `ExternalSignalAdapter`，不必为每个策略写定制 adapter。只有需要从原始数据稳定重建信号时才新增 adapter。

## 10. 数据与代码禁止混放

- `short_alpha_admission_system/src/short_alpha_admission/` 不放 parquet/csv 研究结果；
- `short_alpha_admission_system/` 不放运行产生的大表；
- `output/short_alpha_review/runs/` 不作为代码输入的隐式 latest；
- 生产运行必须通过 manifest 指向明确的输入 run ID；
- 外部绝对路径只允许出现在配置或数据 catalog，不写死在模块中。
