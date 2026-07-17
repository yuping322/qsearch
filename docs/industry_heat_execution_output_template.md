# 行业热度 Beta + Alpha 执行输出模板

这份模板只做一件事：把验证过程里每一步要交什么结果写死。

它不是研究说明书，而是执行时的交付清单。

## 1. 输出总览

本轮验证按四层交付：

1. 数据体检；
2. 行业 beta gate；
3. 行业内 alpha；
4. 组合与互补性。

每一层都要有独立结果文件，不能只留一句结论。

## 2. 数据体检输出

### 必交文件

- `output/industry_heat_research/industry_heat_data_gap_report.csv`
- `output/industry_heat_research/industry_heat_panel.parquet`

### 关键字段

- `trade_date`
- `stock_code`
- `industry_l1`
- `industry_l2`
- `open`
- `close`
- `high`
- `low`
- `vwap`
- `amount`
- `volume`
- `turnover`
- `float_mv`
- `total_mv`
- `limit_up`
- `limit_down`
- `next_open_ret`
- `next_vwap_ret`

### 需要回答的问题

- 三张核心表能否拼通；
- PIT 行业映射是否可用；
- 执行价字段是否足够；
- 是否存在明显缺失日期或缺失股票。

### 通过线

- 数据覆盖足够支撑 D3 / D5 回测；
- `next_open_ret` / `next_vwap_ret` 可直接用于执行检验；
- 行业映射无穿越。

## 3. 行业 beta gate 输出

### 必交文件

- `output/industry_heat_research/beta_gate_report.csv`
- `output/industry_heat_research/heat_year_report.csv`
- `output/industry_heat_research/heat_group_report.csv`

### 核心字段

- `heat_state`
- `heat_score`
- `ind_ret_1d`
- `ind_ret_3d`
- `ind_ret_5d`
- `ind_excess_ret`
- `up_ratio`
- `ret_gt_3pct_ratio`
- `ret_gt_5pct_ratio`
- `new_high_ratio`
- `limit_up_count`
- `limit_down_count`
- `amount_change`
- `turnover_change`
- `median_ret`
- `dispersion_top_bottom`

### 需要回答的问题

- `diffusion` 是否稳定优于 `climax / retreat`；
- 高热组是否单调更强；
- 是否只是某一年特别强；
- 弱年是不是明显失效。

### 通过线

- `diffusion` 稳定最好；
- 分组单调；
- 分年不靠单一年份撑住；
- 2024 / 2025 / 2026 不明显反向。

## 4. 行业内 alpha 输出

### 必交文件

- `output/industry_heat_research/candidate_factor_board.csv`
- `output/industry_heat_research/candidate_factor_year_report.csv`
- `output/industry_heat_research/basket_backtest.csv`

### 核心字段

- `factor_name`
- `hold_days`
- `rank_ic`
- `rank_ic_yearly`
- `mean_excess`
- `win_rate`
- `turnover`
- `capacity`
- `cost_net_excess`
- `cost_net_sharpe`

### 候选因子

- `low_turn_strong`
- `pullback_strong`

### 需要回答的问题

- 在 `diffusion` 行业里，alpha 是否还存在；
- 成本后是否仍为正；
- Top 组是否仍优于行业均值；
- 是不是只是行业 beta 的换皮。

### 通过线

- `low_turn_strong` D3 / D5 正向；
- `pullback_strong` D3 / D5 正向；
- 成本后仍有优势；
- 行业内排序优于全市场裸排序。

## 5. 组合与互补性输出

### 必交文件

- `output/short_alpha_review/latest/single_strategy_board.csv`
- `output/short_alpha_review/latest/combo_board.csv`
- `output/short_alpha_review/latest/pnl_correlation_matrix.csv`
- `output/short_alpha_review/latest/holding_overlap_matrix.csv`
- `output/short_alpha_review/latest/drawdown_correlation_matrix.csv`
- `output/short_alpha_review/latest/crash_day_overlap_matrix.csv`
- `output/short_alpha_review/latest/cost_sensitivity.csv`
- `output/short_alpha_review/latest/decision_memo.md`

### 核心字段

- `strategy_id`
- `hold_days`
- `mean`
- `ann_return`
- `sharpe`
- `max_drawdown`
- `win_rate`
- `total_return`
- `avg_names`
- `signal_days`
- `signal_rows`
- `avg_capacity_2pct_cny_m`

### 需要回答的问题

- 这条线是否真能补 `E5c`；
- 相关性是否够低；
- 回撤是否不是同一时点一起坏；
- 容量是否能比涨停 / LHB 类策略更大。

### 通过线

- 成本后 Sharpe > 0.5；
- 与 `E5c` 的相关性 < 0.5；
- 回撤重叠不高；
- `avg_names` 不低到无法实用。

## 6. 最终决策输出

### 必交文件

- `output/industry_heat_research/decision_memo.md`
- `output/industry_heat_research/research_summary.md`

### 需要写清楚的结论

- Promote / Watch / Reject；
- 最强 gate 是不是 `diffusion`；
- 主 alpha 是不是 `low_turn_strong`；
- `pullback_strong` 是不是 backup；
- `HSGT / moneyflow / margin_detail / THS` 是否只适合作确认层。

## 7. 最小执行顺序

1. 先出数据体检；
2. 再出行业 beta gate；
3. 再出行业内 alpha；
4. 最后出组合与互补性。

如果中间任何一层失败，就先停在那层，不要用后面的层硬盖前面的失败。
