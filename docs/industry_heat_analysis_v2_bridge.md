# 行业热度策略与 `analysis_v2` 因子桥接清单

这份备忘只做一件事：把 `行业 beta gate + 行业内 alpha rank` 这条线，和 `analysis_v2` 里已有的可复用因子/数据能力接上。

目标不是把 `analysis_v2` 里的全部因子都搬进来，而是只挑**能增强热板块识别、板块内排序、拥挤过滤**的部分。

## 1. 当前已验证的主骨架

从 `qsearch` 侧现有研究看，主骨架已经成立：

- `beta gate`: `diffusion`
- `alpha`: `low_turn_strong`
- `backup alpha`: `pullback_strong`
- `holding`: `D3 / D5`

因此 `analysis_v2` 的角色不是重做整套多因子，而是给这条线补三类能力：

1. 更准的热板块识别
2. 更稳的板块内 alpha 排序
3. 更好的退潮 / 拥挤过滤

## 2. 最值得接入的因子族

### P0: 直接服务短周期进攻线

#### 价格位置 / 动量

优先关注：

- `rank_1m`
- `price_1m`
- `price_3m`
- `price_1y`
- `fifty_two_week_close_rank`
- `bull_power`
- `bear_power`

用途：

- 热板块里的强弱排序
- 低位补涨与强势回踩的基础骨架

为什么值得接：

- 这类因子和 `low_turn_strong`、`pullback_strong` 的语义最接近
- 它们通常适合做板块内 rank，而不是单独做全市场裸选股

#### 量价 / 技术合成

优先关注：

- `boll_up_ratio`
- `std(boll_up_ratio, 20)`
- `MACDC`
- `TRIX`
- `CCI`
- `VR`
- `WVAD`

用途：

- 判断热板块是否真的在扩散
- 辅助判断短线情绪是继续发酵还是已经过热

为什么值得接：

- 这类因子适合做 `diffusion / climax / retreat` 的辅助状态判别
- 对“追在尾部”这件事有帮助

### P1: 适合做辅助 gate

#### 北向 / 市场确认

优先关注：

- `northbound` 相关因子
- `north_momentum`
- 北向净流入动量类

用途：

- 市场 regime gate
- 弱市里过滤伪扩散

当前判断：

- 这类因子更适合做“是否开仓”的过滤层
- 不适合直接当主 alpha

#### 成交额 × 基本面

优先关注：

- `amount * roe`
- `amount * roic_ttm`
- `amount / roe`
- `cash_earnings_to_price_ratio * amount`

用途：

- 做板块内质量筛选
- 区分“纯情绪热”与“有质量支撑的热”

当前判断：

- 更像过滤器，不像短周期主攻因子

### P2: 不抢主位，但可做补充验证

#### 基本面波动 / 风险类

优先关注：

- `std(revenue_growth, 5)`
- `std(ema(market_cap, 20), 20)`
- `std(ema(sqrt(inc_net_profit_yoy), 5), 10)`

用途：

- 识别弹性 / 关注度 / 结构波动
- 作为中短周期的辅助确认

当前判断：

- 更适合做二阶筛选，不适合先做主线

## 3. 对这条线最有用的数据补充

如果要为这条策略专门补数，优先级建议如下：

1. `THS theme/index + member`
2. `HSGT north/south`
3. `stock moneyflow`
4. `margin_detail`

对应关系：

- `THS`: 把行业热度升级成主题扩散
- `HSGT`: 给热板块加市场确认
- `moneyflow`: 给板块内 alpha 加承接确认
- `margin_detail`: 给退潮和拥挤加过滤

## 4. 最小可行实验

第一轮不做大模型，只做三组实验：

### 实验 A: 热板块 gate

输入：

- 申万二级行业热度
- `diffusion` 状态
- 可选：`HSGT`

看什么：

- 热行业未来 `3D / 5D / 10D` 是否显著跑赢
- `diffusion` 是否稳定优于 `climax` / `retreat`

### 实验 B: 板块内 alpha

输入：

- 只在 top 热行业里选股
- 候选因子先用 `low_turn_strong`、`pullback_strong`
- 再接 `rank_1m`、`price_1m`、`boll_up_ratio` 这类可迁移因子

看什么：

- 行业内 `D3 / D5` Rank IC
- 成本后净收益
- 是否明显强于全市场裸选

### 实验 C: 互补性

看什么：

- 与 `E5c` 的日度相关性
- 与 `E5c` 的回撤重叠
- 弱年表现是否还能站住

## 5. 当前建议的研究顺序

1. 先把 `THS + HSGT` 接进来，强化 gate
2. 再用 `moneyflow` 验证板块内承接
3. 再试 `analysis_v2` 里的价格位置 / 动量因子，看看能否替代部分手写 alpha
4. 最后用 `margin_detail` 做退潮过滤

## 6. 一句话结论

`analysis_v2` 里最值得借的，不是“更多多因子”，而是：

- **价格位置 / 动量**
- **量价合成**
- **北向确认**
- **基本面 × 成交额过滤**

它们更适合成为这条短周期行业热度策略的补强层，而不是主线替代。
