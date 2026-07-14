# Review Outputs Schema 1.1

## 1. 必需终审表

| 文件 | 主键/粒度 | 核心用途 |
|---|---|---|
| `single_strategy_board.csv` | strategy version + scenario + period | 收益、风险、活跃度 |
| `period_board.csv` | strategy version + scenario + period label | research/validation/lockbox |
| `execution_cost_board.csv` | strategy version + entry + cost | 执行敏感性 |
| `tradability_board.csv` | strategy version + reason | 买不到、部分成交和衰减 |
| `overlap_risk_board.csv` | strategy pair + regime | PnL/回撤/同亏/持仓重叠 |
| `gate_review_board.csv` | strategy + gate + period | gate on/off 与误判 |
| `style_attribution_board.csv` | strategy + exposure + period | 风格暴露和残差收益 |
| `combo_marginal_board.csv` | base combo + candidate + scenario | 边际贡献 |
| `decision_table.csv` | strategy version + run ID | 标签、置信度、原因 |

## 1.1 最低指标要求

`single_strategy_board` 除常规 return/Sharpe/drawdown/turnover/active/empty/capacity 指标外，必须包含：

```text
best_year_contribution
ex_best_year_return
ex_best_year_sharpe
top_5_day_contribution
top_10_name_contribution
weak_period_regime_tags
```

`overlap_risk_board` 必须同时包含：

```text
pnl_corr, drawdown_corr, same_crash_day_ratio, stress_corr,
position_jaccard, weight_overlap, active_day_overlap,
same_experiment_family, family_variant_corr
```

`combo_marginal_board` 必须报告候选加入前后的 Sharpe、return、max drawdown、crash-day loss、capital usage 及其 delta。不能只输出一个优化后的最终权重。

Gate 记录使用 `gate_id + gate_version + target_strategy_id`；Gate 不是 admission role。

## 2. 所有表共同字段

```text
run_id, schema_version, strategy_id, strategy_version,
source_quality, execution_scenario, period_label, n_observations,
evidence_status, warning_codes
```

数值为空必须有 `evidence_status`：`ok/not_applicable/data_missing/insufficient_sample/blocked`，不能留空让读者猜。

## 3. Decision Table

必需字段：

```text
decision: Promote|Watch|DataBlocked|Reject
admission_role: Core|Window|Overlay|None
confidence: low|medium|high
hard_block_codes
positive_evidence_codes
defect_tags
tradable_decay
lockbox_result
combo_delta_sharpe
combo_delta_max_drawdown
same_crash_overlap
experiment_family
overfitting_evidence_status
trial_count_total
dependency_version
rule_version
review_note
```

decision engine 只能读取已有 review outputs，不能在生成决策时临时读取原始行情或重算另一套收益。

## 4. Manifest

`manifest.json` 必须记录代码、配置、cards、输入 fingerprint、依赖 lock、schema、规则版本、运行警告、完整 artifact 列表及各 artifact hash。存在外部搜索历史时，还必须记录 trial census 和逐试验指标的 artifact hash、完整性等级及 overfitting evidence status。

`latest/` 只能是指向某个 immutable run 的展示副本或软链接；正式复核引用 run ID，不能引用 latest。
