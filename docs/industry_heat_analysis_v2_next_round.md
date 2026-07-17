# 行业热度策略的 `analysis_v2` 下一轮实验表

这份文档把前面桥接清单再压一层，只保留**真正该先试**的因子与组合方式。

目标是：在现有 `diffusion + low_turn_strong + pullback_strong` 骨架上，判断 `analysis_v2` 的因子能否带来以下三类增量：

1. 更准的热板块 gate
2. 更稳的板块内排序
3. 更低的退潮 / 拥挤回撤

## 1. 第一优先级：直接可试的因子

### A. 板块内 alpha 主候选

这组最贴近当前已验证的 `low_turn_strong` / `pullback_strong`。

候选因子：

- `rank_1m`
- `price_1m`
- `price_3m`
- `fifty_two_week_close_rank`
- `bull_power`
- `bear_power`
- `percentile_20`
- `distance_to_high_20`
- `distance_to_low_20`

建议用途：

- 在 `diffusion` 热行业内部排序
- 做低位补涨、强势回踩的补充信号

判断标准：

- 行业内 `D3 / D5` Rank IC 是否为正
- 是否比单纯的 `low_turn_strong` 更稳
- 是否能提升选股覆盖率，减少“选不满”

### B. 情绪 / 量价状态因子

这组更适合做 `heat_state` 的辅助判别，尤其是识别 `diffusion` 和 `climax` 的边界。

候选因子：

- `boll_up_ratio`
- `std(boll_up_ratio, 20)`
- `trix_5`
- `trix_10`
- `cci_10`
- `cci_20`
- `cci_88`
- `turnover_volatility`
- `average_turnover_20d`
- `average_turnover_60d`

建议用途：

- 判断扩散是否进入高潮
- 识别热行业里的过热追涨风险

判断标准：

- 能否把 `climax` 的后续收益压下去
- 能否提高 `diffusion` 的相对胜率

## 2. 第二优先级：辅助 gate

### C. 市场确认 / 风险偏好

候选因子：

- `north_momentum`
- `north_net_inflow`
- `north_flow_ratio`
- `north_stock_flow`

建议用途：

- 作为市场 regime gate
- 用来筛掉弱市里的伪扩散

判断标准：

- 加入后是否能减少弱年回撤
- 是否改善 2024 / 2025 / 2026 的稳定性

### D. 质量 / 规模 / 拥挤过滤

候选因子：

- `market_cap`
- `circulating_market_cap`
- `natural_log_of_market_cap`
- `turnover_ratio`
- `average_share_turnover_quarterly`
- `roe_ttm`
- `roic_ttm`
- `revenue_growth`

建议用途：

- 过滤掉太小、太挤、太虚的票
- 做热板块内部的轻度质量层

判断标准：

- 是否减少回撤和踩踏
- 是否提升容量

## 3. 第三优先级：只做对照，不抢位

### E. 事件 / 复合 / 偏中期因子

候选因子：

- `money_flow` 相关衍生
- `news_sentiment`
- `events`
- `industry` 派生类
- `compound` 类

建议用途：

- 只做对照组
- 不进入第一轮主策略

原因：

- 这条线的短周期主逻辑已经清楚
- 再加事件层，容易把问题重新变复杂

## 4. 建议的实验顺序

### 实验 1: 热板块 gate 强化

输入：

- 申万二级 `heat_state`
- `rank_1m`
- `price_1m`
- `north_momentum`
- `turnover_volatility`

输出：

- `diffusion` 是否被更准地识别
- `climax` 是否更容易被剔除

### 实验 2: 板块内 alpha 替换 / 补强

输入：

- `diffusion` 行业内部
- `low_turn_strong`
- `pullback_strong`
- `percentile_20`
- `distance_to_high_20`
- `bull_power`

输出：

- `D3 / D5` Rank IC
- Top 分组净超额
- 成本后表现

### 实验 3: 退潮过滤

输入：

- `north_momentum`
- `turnover_volatility`
- `average_turnover_20d`
- `distance_to_high_20`
- `max_drawdown_20`

输出：

- 弱年回撤是否下降
- 组合相关性是否降低

## 5. 推荐的短名单

如果只能先试 8 个，我建议先试：

1. `rank_1m`
2. `price_1m`
3. `price_3m`
4. `fifty_two_week_close_rank`
5. `bull_power`
6. `percentile_20`
7. `north_momentum`
8. `turnover_volatility`

这 8 个最适合先回答一个问题：

**热板块里，能不能把“热”与“真强”再分开一层。**

## 6. 这轮最重要的判断

不要问这些因子是不是“单因子很强”。

要问的是：

- 它们能不能让 `diffusion` 更准
- 它们能不能让 `low_turn_strong / pullback_strong` 更稳
- 它们能不能让退潮期少亏一点

如果这三件事做不到，就不值得把它们抬进主版本。
