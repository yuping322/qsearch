# 行业热度 beta+alpha 执行级验收清单

这份清单只做一件事：把“先判断哪个行业正在扩散，然后只在这些行业里做 alpha 选股”落成可验收的步骤。

它不是研究提纲，而是验收表。

## 1. 目标定义

本轮只验三件事：

1. 行业 `beta gate` 是否真的成立；
2. 板块内 `alpha rank` 是否真的成立；
3. 这条线是否能在执行层面补 `E5c`，而不是只在纸面上好看。

## 2. 必须先有的三张表

### 2.1 股票日频基础表

必须字段：

- `trade_date`
- `stock_code`
- `open` / `close` / `high` / `low` / `vwap`
- `amount` / `volume` / `turnover`
- `float_mv` / `total_mv`
- `is_st` / `suspend` / `new_stock`
- `limit_up` / `limit_down`
- `fwd_ret_1d` / `fwd_ret_3d` / `fwd_ret_5d` / `fwd_ret_10d`
- `next_open_ret` / `next_vwap_ret`

验收点：

- 能做可交易过滤；
- 能做 D1 / D3 / D5 标签；
- 能做 T+1 执行验证。

### 2.2 行业 PIT 映射表

必须字段：

- `trade_date`
- `stock_code`
- `industry_l1`
- `industry_l2`

验收点：

- 必须是 PIT；
- 不能用未来行业分类回填历史；
- 行业内排序不能穿越。

### 2.3 行业热度日频表

必须字段：

- `ind_ret_1d` / `ind_ret_3d` / `ind_ret_5d`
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
- `moneyflow_net_inflow` if available

验收点：

- 能区分“少数龙头涨”与“多数股票扩散”；
- 能区分 `ignition / diffusion / climax / retreat`；
- 能做年份拆分。

## 3. 行业 beta gate 验收

### 要回答的问题

热行业未来 3 / 5 / 10 天是否真的继续跑赢？

### 验收动作

1. 每日计算 heat score。
2. 按热度分 5 组或 10 组。
3. 看未来行业超额收益。
4. 按年份拆分 2021-2026。
5. 单独观察 2024 / 2025 / 2026。

### 通过线

- 高热组未来收益显著高于低热组；
- `diffusion` 稳定优于 `climax` 和 `retreat`；
- 不只是 2025 一年贡献；
- 弱年份没有明显反向。

### 失败线

- `retreat` 经常和 `diffusion` 差不多；
- 分组收益不单调；
- 年度表现高度依赖某一年。

## 4. 行业内 alpha 验收

### 要回答的问题

在热行业里，能不能继续选出更好的股票？

### 候选 alpha

- `low_turn_strong`
- `pullback_strong`

### 验收动作

1. 只保留 `diffusion` 样本。
2. 在行业内部做 rank。
3. 看 D3 / D5 rank IC。
4. 对比全市场 rank 和行业内 rank。
5. 用行业超额收益而不是绝对收益评价。

### 通过线

- `low_turn_strong` 的 D3 / D5 IC 为正；
- `pullback_strong` 的 D3 / D5 IC 为正；
- 成本后仍有净收益；
- Top 组跑赢行业均值。

### 失败线

- 一加成本就没了；
- 行业内 rank 比全市场 rank 更差；
- 信号只是在重复行业 beta。

## 5. 支持层验收

支持层不允许抢主位，只能回答四个问题之一：

1. 能不能提高 gate 精度；
2. 能不能减少弱年回撤；
3. 能不能降低尾部损失；
4. 能不能提高与 `E5c` 的互补性。

### 顺序

1. `HSGT`
2. `moneyflow`
3. `margin_detail`
4. `THS`

### 通过线

- 单独加一层后，收益不塌；
- 回撤能下降；
- 误入 `retreat` 的频率下降；
- 和 `E5c` 的重叠不再更糟。

### 失败线

- 加了以后收益没改善，回撤还变差；
- 支持层把好窗口也关掉了；
- 复杂度上升，但证据没变强。

## 6. 与 E5c 的互补性验收

### 要回答的问题

这条线是不是能补 `E5c`，而不是只是另一个窗口策略？

### 看什么

- 日度 PnL 相关性；
- 回撤重叠；
- 持仓重叠；
- crash day overlap；
- 弱年是否同步失效。

### 通过线

- 相关性低到有意义；
- 回撤不是总在同一时点一起坏；
- 组合后整体更稳；
- 不是完全同质化。

### 失败线

- 一起赚钱也一起挨打；
- 回撤重叠太高；
- 没有明显的轮动价值。

## 7. 最小可行版本

如果只做一个版本，直接用：

- 行业：申万二级；
- gate：`diffusion`；
- alpha：`low_turn_strong + pullback_strong`；
- top 行业数：5；
- 每行业选股数：5 到 10；
- 持有：D3 / D5；
- 成本：单边 0.15%。

## 8. 最终判定

### Promote

同时满足：

- `diffusion` 稳定；
- 行业内 alpha 成立；
- 支持层改善风险或精度；
- 与 `E5c` 不是高度同质。

### Watch

满足：

- 方向成立；
- 但弱年、回撤或互补性还不够。

### Reject

满足任一：

- gate 不稳；
- alpha 不稳；
- 成本后消失；
- 和 `E5c` 高度重叠且无法改善。

## 9. 必须交付的输出

这一轮验证至少要留下下面这些结果文件，缺一个都算没跑完整。

### 9.1 数据体检

- `output/industry_heat_research/industry_heat_data_gap_report.csv`
- `output/industry_heat_research/industry_heat_panel.parquet`

用途：

- 证明三张核心表真能拼起来
- 证明 PIT 映射和执行字段可用

### 9.2 行业 beta gate

- `output/industry_heat_research/beta_gate_report.csv`
- `output/industry_heat_research/heat_year_report.csv`
- `output/industry_heat_research/heat_group_report.csv`

用途：

- 证明 `diffusion` 真比 `climax / retreat` 强
- 证明不是单一年份撑起来

### 9.3 板块内 alpha

- `output/industry_heat_research/candidate_factor_board.csv`
- `output/industry_heat_research/candidate_factor_year_report.csv`
- `output/industry_heat_research/basket_backtest.csv`

用途：

- 证明 `low_turn_strong / pullback_strong` 在热行业内真有 alpha
- 证明成本后还活着

### 9.4 组合与互补性

- `output/short_alpha_review/latest/single_strategy_board.csv`
- `output/short_alpha_review/latest/combo_board.csv`
- `output/short_alpha_review/latest/pnl_correlation_matrix.csv`
- `output/short_alpha_review/latest/holding_overlap_matrix.csv`
- `output/short_alpha_review/latest/drawdown_correlation_matrix.csv`
- `output/short_alpha_review/latest/crash_day_overlap_matrix.csv`
- `output/short_alpha_review/latest/cost_sensitivity.csv`
- `output/short_alpha_review/latest/decision_memo.md`

用途：

- 证明这条线和 `E5c` 不是同一腿
- 证明回撤和相关性确实被压下来
- 证明最终能给出 Promote / Watch / Reject
