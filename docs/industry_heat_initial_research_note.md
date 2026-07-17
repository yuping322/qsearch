# 行业热度扩散 + 板块内选股 初轮研究记录

本页记录的是 `scripts/industry_heat_research.py` 的第一轮小窗口结果，目的不是定论，而是快速筛掉明显不合适的方向。

## 1. 本轮跑法

- 窗口：`2026-01-01` 到 `2026-06-30`
- 股票池：全量本地股票缓存
- 行业层级：`industry_l2`
- 热度状态：按行业热度分数 + 扩散特征粗分
- 选股逻辑：只在 `diffusion` 行业里做板块内候选排序

## 2. 已产出物

- `output/industry_heat_assets/industry_heat_data_gap_report.csv`
- `output/industry_heat_research/industry_heat_panel.parquet`
- `output/industry_heat_research/heat_group_report.csv`
- `output/industry_heat_research/candidate_factor_board.csv`
- `output/industry_heat_research/basket_backtest.csv`

## 3. 第一轮读数

### 3.1 行业热度本身是有梯度的

在小窗口内，行业热度分层表现出比较清晰的单调性：

- 热度高的组，`ind_excess_ret` 更高
- 热度高的组，`ind_up_ratio` 更高
- 热度高的组，`ind_limit_up_count` 更高

这说明“先找热板块”不是空话，beta gate 有基本可用性。

### 3.2 板块内 alpha 里，`pullback_strong` 和 `low_turn_strong` 都冒头了

初轮因子板里：

- `pullback_strong` 对 `ind_alpha_3d` 为正
- `pullback_strong_5d` 也为正
- `low_turn_strong` 在重定义后转正，而且短窗里强度更高
- `low_turn_strong_5d` 也为正
- `moneyflow_hold` 为负
- `moneyflow_hold_5d` 为负

这意味着：

1. “强势回踩”是可用的。
2. “低换手强势”在改造后更像主攻因子，而且在短窗口里更亮。
3. 资金流承接不是完全没价值，但不适合作为主攻因子。

### 3.3 分年以后，`low_turn_strong` 更稳

长窗口分年结果更清楚：

- 2024 年最佳因子是 `low_turn_strong`
- 2025 年最佳因子是 `low_turn_strong`
- 2026 年最佳因子还是 `low_turn_strong`

对应的 Rank IC 大致是：

- 2024: `0.0389`
- 2025: `0.0603`
- 2026: `0.0774`

这说明它不是靠某一年硬撑出来的，而是这条线里最稳定的主攻候选。

`pullback_strong` 仍然正向，但整体次于 `low_turn_strong`，更像备胎或补充版本。

`moneyflow_hold` 继续偏弱，仍不建议主攻。

### 3.3 组合层面先有形状

在 `diffusion` 行业里做的简单篮子回测已经能吐出正负分化。

这说明：

- 这条线值得继续做
- 不是所有信号都一样强
- 行业热度 gate 后，板块内排序确实能把结果拉开

## 4. 目前更值得继续验证的候选

### 优先保留

- `low_turn_strong`
- `low_turn_strong_5d`
- `pullback_strong`
- `pullback_strong_5d`

### 需要改造后再看

- `moneyflow_hold`

## 5. 目前不该急着加的东西

第一轮先不要马上加：

- 概念热度
- 新闻热度
- 更复杂的非线性模型
- 过重的资金流拼装

原因很直接：当前最先能验证的是行业扩散和板块内相对强弱，而不是把所有辅助数据一股脑堆上去。

## 6. 下一步建议

1. 把 `low_turn_strong` 固化成主版本，不要再频繁改口径。
2. 把 `pullback_strong` 保留为副版本，后面只做轻微修饰。
3. 把 `moneyflow_hold` 暂时降级到观察层。
4. 做 E5c 对照，重点看相关性和回撤重叠，不只看收益。
