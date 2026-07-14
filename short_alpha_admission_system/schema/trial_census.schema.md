# Trial Census Schema 1.0

## 1. 目的和边界

`trial_census` 是外部策略研发在正式迁入时提供的最小搜索历史说明，用于判断选择偏差，并给 DSR/PBO/FDR 提供可信输入边界。它不要求把失败代码、notebook、缓存或完整研发目录复制进本项目。

一个最终候选对应一个 `experiment_family + census_as_of`。同一经济假设下改 TopN、阈值、持有期、entry、gate、股票池或组合公式，原则上都属于该 family 的已尝试变体，不能只统计最后留下的赢家。

## 2. 必需的 `trial_census.json`

```text
schema_version: trial_census/1.0
external_project
experiment_family
census_as_of
research_window
search_started_at
search_ended_at
trial_count_total
trial_count_evaluated
trial_count_discarded
trial_count_selected
parameter_dimensions
selection_procedure
final_experiment_ids
evidence_source
completeness: complete|partial|unknown
known_omissions
prepared_by
created_at
```

约束：

- `trial_count_total >= trial_count_evaluated >= trial_count_selected >= 1`；
- selected、discarded 和因运行失败未得到指标的试验要分别计数；
- `parameter_dimensions` 说明搜索过的维度和范围，不要求保存每段探索代码；
- 手工看图、临时 notebook 和被删除的参数版本如果影响过候选选择，也应计入或写进 `known_omissions`；
- `completeness != complete` 时，不能输出“已精确校正”的过拟合结论。

## 3. 条件 Artifact：`trial_metrics.parquet`

如果迁入报告声称计算 DSR、PBO、FDR 或其他依赖全部试验分布的统计量，必须同时提供逐试验指标：

```text
experiment_id
experiment_family
parent_experiment_id
strategy_variant
parameter_hash
research_metric
validation_metric
sample_start
sample_end
n_observations
selected
run_status: completed|failed|aborted
failure_reason
```

`trial_metrics` 可以只保存参数 hash 和指标，不必暴露外部私有策略源码。只有成功试验可用于指标分布，但失败/中止试验仍必须保留计数，避免选择性遗漏。

## 4. 证据等级

| 条件 | `overfitting_evidence_status` | 允许的结论 |
|---|---|---|
| census complete 且逐试验指标完整 | `ok` | 可计算并引用 DSR/PBO/FDR |
| 只有可信总数和搜索范围 | `summary_only` | 只能做搜索次数惩罚和定性降级 |
| census partial | `insufficient_sample` | 只能提示选择偏差，不能给精确校正值 |
| census 缺失或 unknown | `blocked` | Core/Window 不得以过拟合统计作为正面证据 |

## 5. Lineage 对接

`strategy_card.evidence.external_evidence_id`、`signal_board.experiment_id` 和 import manifest 的最终候选 ID 必须能映射到 `final_experiment_ids`。同一 family 的多个持有期或小改版在 overlap/combo 评审中必须作为家族内变体单独报告，不能当成完全独立策略。
