# Sub Research Task

## Identity

```yaml
task_id:
owner:
artifact_type: strategy_candidate|execution_component|review_component
strategy_id:
strategy_version:
created_at:
deadline:
```

## Fixed Question

写成一个可证伪问题，开始后不能改。

## Frozen Hypothesis

写经济逻辑、预期有效状态、预期失败状态和最小有效幅度。

## Allowed Changes

列出允许编辑的目录、离散参数和最大试验数。

## Forbidden Changes

列出禁止改动的主框架文件、lockbox、信号公式和数据口径。

## Inputs

| logical_name | path/run_id | schema | known_at | fingerprint |
|---|---|---|---|---|

## Fixed Periods

```yaml
research: [2021-01-01, 2023-12-31]
validation: [2024-01-01, 2024-12-31]
lockbox: [2025-01-01, 2026-12-31]
```

## Execution Contract

```yaml
entry: next_open|next_vwap
hold_days: 1|3|5|10
costs: [0.0, 0.001, 0.0015, 0.003]
participation_rate: 0.02
open_gap_rule:
limit_rule:
benchmark:
```

## Commands

写出 validate、run、test、package 四条可直接执行命令。

## Required Artifacts

逐项列出文件名、schema version、主键和允许为空条件。

## Acceptance Tests

- [ ] 输入覆盖和 PIT 校验通过
- [ ] 统一信号 schema 通过
- [ ] 收益由独立行情重建
- [ ] daily PnL 使用统一资金会计
- [ ] research/validation/lockbox 齐全
- [ ] 成本和可成交性齐全
- [ ] 失败版本和 search_count 齐全
- [ ] integration manifest 可解析
- [ ] reproduce command 在干净进程成功

## Stop Conditions

明确 DataBlocked、Reject 和停止调参条件。

## Integration Target

说明 Promote 后由 `ExternalSignalAdapter` 读取哪些文件，以及是否需要 schema change request。
