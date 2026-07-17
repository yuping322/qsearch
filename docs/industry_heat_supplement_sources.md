# 行业热度策略的新增数据源补充

这条线已经有了最小可行版本的价格、行业、涨停和资金流骨架。要把它从“能用”往“更像真实板块扩散”推进，最值得补的不是更多价格因子，而是补充三个方向的数据层。

如果把目标进一步收窄成 `beta + alpha` 框架，那么新增数据源的优先级应该围绕四件事：

1. 行业 beta 门控是否更准
2. 板块内 alpha 是否更强
3. 退潮和拥挤是否能更早过滤
4. 低频基本面确认是否能提升留存

## 1. 优先级最高

### `THS` 题材 / 主题指数 + 成分

- 现有资产：`data/tushare/ths_index/static.parquet`、`data/tushare/ths_member/static.parquet`
- 作用：把行业 beta 再往“题材扩散”靠一层，解决申万行业太粗的问题
- 最适合做：热板块识别、题材广度、板块内扩散速度
- 结论：这是最应该优先接入的新增层

### 行业 PIT 映射 / 历史行业成员

- 现有资产：`industry_map_pit`、历史行业变更表、成分变更快照
- 作用：避免“今天看起来属于某行业”的静态映射，掺进未来信息
- 最适合做：真实可回测的行业扩散、板块内排序、行业轮动
- 结论：这是 beta gate 的底座，优先级和 `THS` 同档，甚至更基础

### 北向资金 `HSGT`

- 现有资产：`data/tushare/hsgt/all.parquet`、`data/tushare/hsgt_top10/hsgt_top10.parquet`
- 作用：给行业热度加一个市场级确认，判断是不是有更大资金在配合
- 最适合做：市场 regime gate、热板块确认、龙头确认
- 结论：第二优先级，价值很高

### 指数日频 / 权重 / 成分

- 现有资产：`data/tushare/index_daily/all.parquet`、`data/tushare/index_weight/all.parquet`
- 作用：判断板块扩散是不是已经得到指数层确认，还是只是在个股层打转
- 最适合做：板块宽度、指数强弱、成分扩散确认
- 结论：很适合和 `THS` 一起做 beta gate 的第二视角

## 2. 事件层补充

### `LHB` 龙虎榜

- 现有资产：`data/tushare/lhb_detail/*.parquet`
- 作用：不是主线，而是短线催化剂与事件过滤器
- 最适合做：识别“热板块里被机构/游资确认的名字”
- 结论：适合做加分项，不适合作底层

### 逐股资金流 `moneyflow`

- 现有资产：`data/tushare/moneyflow/*.parquet`
- 作用：判断板块内部是否真的在吸筹、承接、换手
- 最适合做：行业内 alpha 的第二层确认
- 结论：主攻数据源之一，尤其适合配合 `low_turn_strong`

### 融资融券 `margin_detail`

- 现有资产：`data/tushare/margin_detail/*.parquet`
- 作用：看资金是否愿意继续加杠杆接力，尤其适合判断强势板块是不是还在扩张
- 最适合做：拥挤度过滤、退潮预警、趋势延续确认
- 结论：非常值得加入，和 `moneyflow` 一起做板块内承接判断

## 3. 信息层补充

### 关键词 / 新闻

- 现有资产：`data/tushare/keyword/*.parquet`
- 作用：更像事件过滤器和情绪信号
- 局限：覆盖看起来偏窄，且偏股票级，不一定天然适合做板块级主信号
- 结论：可补，但优先级低于 `THS`、`HSGT`、`moneyflow`

## 4. 推荐接入顺序

1. `THS` 题材/主题指数 + 成分
2. 北向资金 `HSGT`
3. 逐股资金流 `moneyflow`
4. `LHB`
5. 关键词 / 新闻

## 4.1 新补进来的可用数据

### 融资融券 `margin_detail`

- 现有资产：`data/tushare/margin_detail/*.parquet`
- 作用：判断市场和个股是否有杠杆资金持续接力
- 最适合做：板块热度确认、拥挤度确认、趋势是否被融资继续推升
- 结论：非常值得加入，优先级高于 `LHB`

### 大宗交易 `block_trade`

- 现有资产：`data/tushare/block_trade/all.parquet`
- 作用：更偏事件型和低频确认
- 最适合做：判断是否有机构/大额资金在某些股票上做定向交换
- 结论：适合作补充过滤，不适合作主信号

### 业绩预告 `forecast`

- 现有资产：`data/tushare/forecast/*.parquet`
- 作用：板块加速时，业绩预告往往是中期确认信号
- 最适合做：强势板块里的基本面加速确认
- 结论：很值得加入，尤其适合筛掉纯情绪票

### 业绩快报 `express`

- 现有资产：`data/tushare/express/*.parquet`
- 作用：确认业绩预告是否开始兑现，帮助区分“真加速”和“只炒预期”
- 最适合做：板块内 alpha 的中期确认层
- 结论：和 `forecast` 一起看更有用，单独使用价值一般

### 财务指标 `fina_indicator`

- 现有资产：`data/tushare/fina_indicator/*.parquet`
- 作用：补充 ROE、利润率、负债、资产周转等中长期质量信息
- 结论：适合做行业内 alpha 的“质量过滤器”，不是短线主信号

### 股东集中度 / 大股东结构

- 现有资产：`data/tushare/stk_holdernumber/*.parquet`、`data/tushare/top10_holders/*.parquet`、`data/tushare/top10_floatholders/*.parquet`、`data/tushare/stk_holdertrade/*.parquet`
- 作用：看筹码是不是足够集中，能不能支撑板块里最强的那几只票持续被资金推
- 最适合做：`low_turn_strong` 的过滤器和容量判断
- 结论：对短周期 alpha 很实用，属于“少但很管用”的补充层

### 申万指数分类 `index_classify`

- 现有资产：`data/tushare/index_classify/static.parquet`
- 作用：把行业层级和申万指数体系串起来，便于标准化行业 / 二级行业 / 指数之间的映射
- 结论：是结构性底座，应该先接

### 指数日频 / 权重 / 成分

- 现有资产：`data/tushare/index_daily/all.parquet`、`data/tushare/index_weight/all.parquet`
- 作用：给板块、题材、指数本身做日频强弱和成分扩散确认
- 最适合做：热板块强弱跟踪、指数宽度、龙头确认
- 结论：非常值得加入，优先级和 `THS` 同一档

### 质押 / 回购 / 分红

- 现有资产：`data/tushare/pledge_detail/*.parquet`、`data/tushare/repurchase/*.parquet`、`data/tushare/dividend/*.parquet`
- 作用：判断是否有财务压力、回购支撑和股东回报
- 最适合做：中期质量过滤、退潮风险过滤
- 结论：适合做质量层，不适合抢主信号位

### 收入 / 现金流 / 资产负债表

- 现有资产：`data/tushare/income/*.parquet`、`data/tushare/cashflow/*.parquet`、`data/tushare/balancesheet/*.parquet`
- 作用：把板块内强势股和“有业绩、有现金流”的票区分开
- 最适合做：中期质量确认、热板块里的留存筛选
- 结论：非常值得加入，和 `forecast` / `express` 一起构成基本面确认层

### ESG / 管理层 / 新股

- 现有资产：`data/tushare/esg/*.parquet`、`data/tushare/stk_managers/*.parquet`、`data/tushare/new_share/all.parquet`
- 作用：补充治理、管理层变化和 IPO 过滤
- 最适合做：长期质量过滤、新股排除、机构偏好筛选
- 结论：适合作为辅助过滤层，优先级低于财务三表，但高于纯事件层

### 基金基本信息

- 现有资产：`data/tushare/fund_basic/static.parquet`
- 作用：更多是研究资金风格、主题基金偏好，不是直接交易信号
- 结论：偏研究辅助，可选

### ETF 基本信息

- 现有资产：`data/tushare/etf_basic/static.parquet`
- 作用：识别主题/行业 ETF 的载体，帮助判断热度是否有“可交易的承接工具”
- 结论：适合作为板块确认和资金承接研究的辅助层，不建议单独作为主信号

## 5. 当前最实用的组合

如果只加一层新数据，我会先加 `THS` 主题/成分。

如果加两层，我会优先加 `THS` + `HSGT`。

如果再往上加，就接 `moneyflow`，用来验证行业内的承接与吸筹。

## 6. 一句话结论

行业热度这条线最值得补的，不是更复杂的价格因子，而是“题材层 + 北向层 + 资金层”三段式确认。

如果再往前走一层，最值得再加的是“融资融券 + 业绩预告/快报 + 财务指标”这三类，用来把板块扩散从纯情绪，往“有资金、有基本面确认”的方向再拧一下。

再往下，还有一层特别实用的是“指数日频/权重 + 股东集中度 + 质押/回购/分红”，它们能把热板块里的“能走得久”的票筛出来。

如果希望再把中期质量做得更稳，就把 `income` / `cashflow` / `balancesheet` 放进来，配合 `ESG`、`new_share`、`stk_managers` 做更完整的过滤。

如果再想补一个“主题可交易载体”层，`etf_basic` 值得加入，用来把热板块和对应 ETF / 指数工具对上，便于研究板块扩散后是否存在更稳定的承接路径。
