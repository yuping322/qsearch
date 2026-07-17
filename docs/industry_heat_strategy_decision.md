# 行业热度扩散策略当前决策

这页记录截至当前为止，行业热度线最值得保留的策略形态。

## 1. 当前最优版本

当前最值得保留的不是单独的板块因子，而是这个组合版：

- `legacy beta`：行业热度扩散，`beta_mom5` + `limit_hot`
- `legacy alpha`：`low_turn_strong`
- `current research skeleton`：`diffusion` + `low_turn_strong` + `pullback_strong`
- `holding`：D3 为主，D5 做补充观察

在 `output/d1d3_alpha_poc/focused_nonoverlap_d3_yearly_report.csv` 里，对应的当前最优组合是：

- `focused_beta_mom5_limit_hot_low_turnover`

这代表的是现有实现口径下的 legacy 结果，不是当前研究已经收口的正式骨架。

## 2. 为什么它先保留

这个组合在 2021-2026 都有正向年表现，且不是单一年份贡献。

按当前年度汇总：

- 2021: mean_excess `0.0513`
- 2022: mean_excess `0.0415`
- 2023: mean_excess `-0.0134`
- 2024: mean_excess `0.0119`
- 2025: mean_excess `0.0047`
- 2026: mean_excess `0.0328`

对应的年内 Sharpe 也大体维持在正区间，尤其 2021、2022、2026 很强。

## 3. 它的优点

- 比纯涨停 / LHB 更有容量上限
- 不靠单个事件票
- 先筛热板块，再做板块内选股
- 行业热度 gate 和 alpha 分层都能看到正向信号

## 4. 它的缺点

- 2023 有明显弱化
- 2025 不算极强，说明它不是“全年都猛”
- 需要行业热度状态正确，否则容易把 beta 当 alpha
- 仍然会受行业分类粗细影响

## 5. 当前次优版本

板块内单因子里，当前可保留的是：

- `low_turn_strong`：主因子
- `pullback_strong`：副因子

`moneyflow_hold` 暂时不进入主版本。

如果按当前研究收口版本看，主骨架应写成：

- beta gate: `diffusion`
- alpha: `low_turn_strong`
- backup alpha: `pullback_strong`

## 6. 现在还没补完的验证

- 与 E5c 的日度 PnL 相关性
- 与 E5c 的回撤重叠
- 与 E5c 的持仓重叠
- 更严格的容量上限与滑点压测

## 7. 当前建议

1. 把 `focused_beta_mom5_limit_hot_low_turnover` 作为当前主候选。
2. 把 `low_turn_strong` 固定为主 alpha。
3. 把 `pullback_strong` 作为备选 alpha。
4. 下一步只做 E5c 对照和容量压测，不再扩新因子。

补一句：这四步适合复现 legacy 结果；如果要和当前研究骨架对齐，第一步应先把 gate 迁到 `diffusion`，再重跑门内 alpha。
