# 行业热度 Beta + Alpha 执行顺序

这份文档只做一件事：把行业热度这条线的验证顺序压成可直接执行的步骤。

它不是解释文件，而是跑数时的顺序表。

## 1. 先做什么

### Step 0: 数据体检

先确认三张核心表能拼通：

- 股票日频基础表
- 行业 PIT 映射表
- 行业热度日频表

先看这些文件：

- `output/industry_heat_research/industry_heat_data_gap_report.csv`
- `output/industry_heat_research/industry_heat_panel.parquet`

先回答三个问题：

1. `vwap` / `turnover` / `float_mv` 是否够用；
2. `industry_l1` / `industry_l2` 是否 PIT；
3. `next_open_ret` / `next_vwap_ret` 是否能直接做执行检验。

如果这里没过，后面先不跑。

## 2. 再做什么

### Step 1: 行业 beta gate

先只验证 `diffusion`。

看这些文件：

- `output/industry_heat_research/beta_gate_report.csv`
- `output/industry_heat_research/heat_year_report.csv`
- `output/industry_heat_research/heat_group_report.csv`

先回答：

1. 热行业未来 `D3 / D5 / D10` 是否跑赢市场；
2. `diffusion` 是否稳定优于 `climax / retreat`；
3. 是否只靠某一年撑住。

通过后再往下走。

## 3. 接着做什么

### Step 2: 行业内 alpha

只在 `diffusion` 样本里做。

主候选：

- `low_turn_strong`
- `pullback_strong`

看这些文件：

- `output/industry_heat_research/candidate_factor_board.csv`
- `output/industry_heat_research/candidate_factor_year_report.csv`
- `output/industry_heat_research/basket_backtest.csv`

先回答：

1. 行业内 `D3 / D5` Rank IC 是否为正；
2. 成本后是否仍为正；
3. Top 组是否跑赢行业均值。

如果这里不行，就不要急着加支持层。

## 4. 然后做什么

### Step 3: 支持层 / 退潮过滤

按顺序加：

1. `HSGT`
2. `moneyflow`
3. `margin_detail`
4. `THS`

看这些文件：

- `output/industry_heat_research/decision_memo.md`
- `output/industry_heat_research/research_summary.md`

先回答：

1. 弱年回撤有没有下降；
2. 好窗口有没有被误杀；
3. 误入 `retreat` 的频率有没有下降。

## 5. 最后做什么

### Step 4: 组合与互补性

把这条线和 `E5c` 放一起看。

看这些文件：

- `output/short_alpha_review/latest/single_strategy_board.csv`
- `output/short_alpha_review/latest/combo_board.csv`
- `output/short_alpha_review/latest/pnl_correlation_matrix.csv`
- `output/short_alpha_review/latest/holding_overlap_matrix.csv`
- `output/short_alpha_review/latest/drawdown_correlation_matrix.csv`
- `output/short_alpha_review/latest/crash_day_overlap_matrix.csv`
- `output/short_alpha_review/latest/cost_sensitivity.csv`
- `output/short_alpha_review/latest/decision_memo.md`

先回答：

1. 相关性是否够低；
2. 回撤是否不是同一时点一起坏；
3. 容量是否比事件票更大；
4. 是否真的能补 `E5c`。

## 6. 最小可行路径

如果只跑一版，顺序就是：

1. 数据体检；
2. `diffusion` gate；
3. `low_turn_strong + pullback_strong`；
4. `HSGT / moneyflow / margin_detail`；
5. `E5c` 对照。

## 7. 停止规则

任何一层没过，就先停在那层，不要用后面的层硬盖前面的失败。

