# 行业热度 beta+alpha 当前读数

主入口请先看 [industry_heat_canonical_execution_order.md](/Users/yuping/Downloads/git/qsearch/docs/industry_heat_canonical_execution_order.md)；
这页只保留当前已经站住、且后续值得继续测的结论。

## 当前结论

这条线是可信的，方向也对：

- 不是全市场裸选股
- 是先做行业热度 gate，再在热行业里做 alpha 排序
- 容量理论上比涨停 / LHB 更好

但它不是全天候主仓，更像一个热板块里的进攻窗口。

## 已站住的证据

### 1. 行业 beta gate 有效

热度分层有单调性：

- `diffusion` 最强
- `climax` 居中偏谨慎
- `retreat` 最弱

分年看，`diffusion` 一直优于 `retreat`，不是单一年份撑起来的。

大致表现：

- 2021 `diffusion` 行业超额收益约 `0.0114`
- 2022 约 `0.0133`
- 2023 约 `0.0094`
- 2024 约 `0.0143`
- 2025 约 `0.0111`
- 2026 约 `0.0148`

### 2. 板块内 alpha 也存在

当前最有用的两个因子是：

- `low_turn_strong`
- `pullback_strong`

它们在热行业内部的 `D3` / `D5` 超额标签上是正的，说明不是纯粹的全市场裸选股。

大致表现：

- `low_turn_strong` 的行业内 `D3` Rank IC 约 `0.061`
- `low_turn_strong` 的行业内 `D5` Rank IC 约 `0.047`
- `pullback_strong` 的行业内 `D3` Rank IC 约 `0.044`
- `pullback_strong` 的行业内 `D5` Rank IC 约 `0.044`

### 3. E5c 不是同一类窗口

现有 moneyflow / heat 对照里，E5c 和这类结构不强同向，部分对照甚至有明显负相关。

这意味着：

- 这条线有机会当 E5c 的互补入口
- 但它不是 E5c 的复刻

## 当前最小可行版本

最稳的骨架可以先定成：

1. 申万二级行业热度
2. 选 `diffusion` 状态
3. 行业内只留 `low_turn_strong + pullback_strong`
4. 持有 `D3 / D5`

如果只保留一个最稳版本，就是：

**`diffusion` 热行业 + `low_turn_strong` 主攻 + `pullback_strong` 备选**

## 主要缺点

- 退潮期容易一起回撤
- 容量不是无限的，仍依赖热点行业里有足够多的可交易票
- 现在的行业映射还是静态版，PIT 版本更理想
- `2024/2025/2026` 还需要继续分年看，防止某一年主导结论
- `moneyflow_hold` 不强，不能硬扶成主因子

## 数据补充优先级

1. `THS theme/index + member`
2. `HSGT north/south`
3. `Stock moneyflow`
4. `Margin detail`

用途：

- `THS` 补题材扩散
- `HSGT` 做市场 regime gate
- `moneyflow` 做承接确认
- `margin_detail` 做拥挤度确认

## 下一轮只做三件事

1. 验证 `THS` 能不能把行业 gate 再做细一点
2. 验证 `HSGT + moneyflow` 能不能降低弱年回撤
3. 验证和 `E5c` 的回撤重叠是否真的比全市场裸选低

## `analysis_v2` 的短名单

如果要从 `analysis_v2` 里先试一小组，建议优先：

- `rank_1m`
- `price_1m`
- `price_3m`
- `fifty_two_week_close_rank`
- `bull_power`
- `percentile_20`
- `distance_to_high_20`
- `north_momentum`
- `turnover_volatility`

## 一句话结论

这条线不是“完美 alpha”，但已经像一个能继续往下做的框架：

**先判断行业有没有扩散，再在扩散行业里找低换手强势或强势回踩的票。**

## 当前可直接复用的策略短语

- `diffusion` 热行业
- `low_turn_strong` 主攻
- `pullback_strong` 备选
- `rank_1m / price_1m / price_3m` 作为位置补强
- `north_momentum` 作为市场确认
- `turnover_volatility` 作为退潮过滤

## 下一步最该做的三件事

1. 用 `THS` 看能不能把热行业 gate 再抬准一点
2. 用 `HSGT + moneyflow` 看能不能把弱年回撤压下来
3. 看这条线和 `E5c` 的回撤是否真的错开

## 下一轮的最小实验顺序

### 实验 A: 热行业 gate

看什么：

- `diffusion` / `climax` / `retreat` 的分层是否仍然单调
- 选前 5 热行业后，未来 `D3 / D5 / D10` 是否持续跑赢行业平均

通过标准：

- `diffusion` 组显著优于 `climax` 和 `retreat`
- 分年后结论不被单一年份主导

### 实验 B: 板块内 alpha

看什么：

- `low_turn_strong`
- `pullback_strong`
- `rank_1m / price_1m / price_3m`

通过标准：

- 热行业内部 `D3 / D5` Rank IC 为正
- 成本后还能保留净收益
- 选股数量不至于太稀疏

### 实验 C: 退潮 / 互补性

看什么：

- `north_momentum`
- `turnover_volatility`
- `HSGT + moneyflow`
- 和 `E5c` 的日度相关性、回撤重叠

通过标准：

- 弱年回撤能下降
- 与 `E5c` 的重叠明显低于全市场裸选

## 当前可直接引用的表述

如果要一句话描述现在这条线，可以直接说：

**先找 `diffusion` 热行业，再在里面用 `low_turn_strong + pullback_strong` 做板块内 alpha，`rank_1m / price_1m / price_3m` 用来补位置，`north_momentum` 和 `turnover_volatility` 用来做确认和退潮过滤。**

## 当前不要做的事

- 不要把 `moneyflow_hold` 硬扶成主因子
- 不要把事件票逻辑搬成主线
- 不要先加复杂模型把问题变成多因子黑盒
- 不要在 `retreat` 里硬追主攻

## 这个项目现在的状态

- 已经有一条可复用的主线
- 已经知道先看什么、后看什么
- 还没有进入最终定稿，仍然需要下一轮验证
- 现在最有价值的不是再扩因子池，而是按实验顺序把 gate、alpha、退潮/互补性跑实

## 直接可用的当前版本

可以直接拿去描述当前版本的一句话是：

**这是一条“行业 beta gate + 行业内 alpha rank”的短周期进攻线，核心是先找 `diffusion`，再用 `low_turn_strong` / `pullback_strong` 选股，位置和确认用 `rank_1m / price_1m / price_3m`、`north_momentum`、`turnover_volatility` 补。**

## 当前能引用的两个最短结论

- 热行业里，`diffusion` 最值得做
- 行业内，`low_turn_strong` 和 `pullback_strong` 最值得先试

## 如果现在只做一件事

先把下面这组实验跑实：

1. `diffusion / climax / retreat` 的热行业分层
2. `low_turn_strong + pullback_strong` 的行业内 Rank IC
3. `HSGT + moneyflow` 和 `E5c` 的回撤重叠

## 最终要保留的主线

如果只保留一条最稳的主线，还是：

**`diffusion` 热行业 + `low_turn_strong` 主攻 + `pullback_strong` 备选**
