# 行业热度 Beta + Alpha 操作清单

这是一页版的执行清单，只回答“今天先干什么、干到哪一步停”。

## 1. 今天先干什么

### A. 数据体检

先出：

- `output/industry_heat_research/industry_heat_data_gap_report.csv`
- `output/industry_heat_research/industry_heat_panel.parquet`

先看：

- 股票日频基础表
- 行业 PIT 映射表
- 行业热度日频表

先确认：

1. `vwap` / `turnover` / `float_mv` 能不能用；
2. `industry_l1` / `industry_l2` 是否 PIT；
3. `next_open_ret` / `next_vwap_ret` 是否能直接验执行。

没过就停。

## 2. 通过后再干什么

### B. 行业 beta gate

先出：

- `output/industry_heat_research/beta_gate_report.csv`
- `output/industry_heat_research/heat_year_report.csv`
- `output/industry_heat_research/heat_group_report.csv`

先看：

1. `diffusion` 是否稳定优于 `climax / retreat`；
2. 热行业未来 `D3 / D5 / D10` 是否跑赢市场；
3. 是否只靠单一年份撑住。

过了再往下。

## 3. 再往下做什么

### C. 行业内 alpha

只在 `diffusion` 样本里做。

先出：

- `output/industry_heat_research/candidate_factor_board.csv`
- `output/industry_heat_research/candidate_factor_year_report.csv`
- `output/industry_heat_research/basket_backtest.csv`

先看：

1. `low_turn_strong` 是否正向；
2. `pullback_strong` 是否正向；
3. 成本后是否还在；
4. Top 组是否优于行业均值。

如果这里不行，不要急着上支持层。

## 4. 再往下做什么

### D. 支持层 / 退潮过滤

按顺序加：

1. `HSGT`
2. `moneyflow`
3. `margin_detail`
4. `THS`

先看：

- `output/industry_heat_research/decision_memo.md`
- `output/industry_heat_research/research_summary.md`

先确认：

1. 弱年回撤有没有下降；
2. 好窗口有没有被误杀；
3. 误入 `retreat` 的频率有没有下降。

## 5. 最后做什么

### E. 组合与互补性

先出：

- `output/short_alpha_review/latest/single_strategy_board.csv`
- `output/short_alpha_review/latest/combo_board.csv`
- `output/short_alpha_review/latest/pnl_correlation_matrix.csv`
- `output/short_alpha_review/latest/holding_overlap_matrix.csv`
- `output/short_alpha_review/latest/drawdown_correlation_matrix.csv`
- `output/short_alpha_review/latest/crash_day_overlap_matrix.csv`
- `output/short_alpha_review/latest/cost_sensitivity.csv`
- `output/short_alpha_review/latest/decision_memo.md`

先看：

1. 相关性够不够低；
2. 回撤是不是同一时点一起坏；
3. 容量是不是比事件票更大；
4. 是否真的能补 `E5c`。

## 6. 停止规则

任何一层没过，就先停在那层，不要用后面的层硬盖前面的失败。

## 7. 入口

先从这里进：

- [industry_heat_index.md](/Users/yuping/Downloads/git/qsearch/docs/industry_heat_index.md)
- [industry_heat_execution_sequence.md](/Users/yuping/Downloads/git/qsearch/docs/industry_heat_execution_sequence.md)
- [industry_heat_execution_output_template.md](/Users/yuping/Downloads/git/qsearch/docs/industry_heat_execution_output_template.md)

