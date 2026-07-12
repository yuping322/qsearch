# jk2bt 策略接入盘点

来源目录：`/Users/yuping/Downloads/git/jk2bt-main/strategies`

本文件只做接入梳理，不做收益验证。目录内原始回测收益、年化、回撤全部视为来源备注，不能作为本框架准入结论。

## 1. 目录概况

本次只看一级文件，目录内共有 532 个文件：

| 类型 | 数量 | 接入意义 |
|---|---:|---|
| txt | 451 | 主要是聚宽策略源码，最适合抽取 strategy card |
| ipynb | 69 | 研究 notebook，可作为因子素材或子调研线索 |
| md | 4 | 汇总文档和策略说明 |
| py | 3 | 可直接参考的函数库或示例 |
| pdf | 2 | 研报线索 |
| csv | 1 | 外部标签/辅助数据，需检查可复现性 |
| no_ext / gitkeep | 2 | 暂不接入 |

可用方式不是直接搬收益曲线，而是抽取：

- 信号逻辑；
- 已知时间；
- 入场/出场时点；
- 持仓天数；
- 需要的数据链；
- 预期进攻窗口；
- 同亏簇；
- 缺点标签；
- 准入前必须补测项。

## 2. 能放进框架吗

可以，但要分三层放。

| 层级 | 放什么 | 是否进 `signal_board` | 原因 |
|---|---|---:|---|
| `strategy_card` 候选库 | 大多数源码策略 | 可以登记 | 即使暂时不能复现，也能先记录逻辑、缺点和阻塞项 |
| `sub_research` 子调研 | 需要分钟/竞价/tick/外部数据的策略簇 | 暂不直接进 | 先解决数据链、PIT、撮合真实性 |
| `signal_board` 统一信号 | 日频或已能明确还原的策略 | 有条件进入 | 必须满足已知时间、可成交性、持仓会计 |

最适合马上进入 `strategy_card` 的，是“源码里信号逻辑清楚、已知时间清楚、缺点也清楚”的策略。最不适合直接进入 `signal_board` 的，是依赖 9:24-9:25 tick、盘中排板、人工标签、爬虫 IOPV 的策略。

## 3. 策略簇盘点

### 3.1 D 簇：打板 / 竞价 / 题材情绪

同亏簇：退潮亏。

这组最贴合“短周期进攻型”的目标，但也是执行假设最危险的一组。很多策略收益来自开盘抢、排板、盘中封板、午盘卖，不能用普通日频 close-to-close 代替。

优先候选：

| 候选 ID | 来源文件 | 可抽取逻辑 | 接入判断 |
|---|---|---|---|
| `jk2bt_d01_first_limit_low_open` | `78 首板低开策略-终极版 最大回撤15%，年化50%.txt` / `01 首板低开策略.txt` / `04 首板低开策略.txt` | 昨日首板，次日开盘分歧后买入，午盘/尾盘退出 | 先入 strategy card；要支持同日开盘信号和午盘退出后才能进 signal_board |
| `jk2bt_d02_first_limit_mix_auction` | `13 首板高开-低开-弱转强混合策略（今年收益1138.61%）.txt` / `16 集合竞价三合一，今年收益1067%，年化198%.txt` | 首板次日高开、低开、弱转强组合，竞价决策 | 与 D-01 高度同质，作为候补；必须做竞价撮合验证 |
| `jk2bt_d05_leading_limit_board` | `02 连板龙头策略.txt` / `07 连板龙头策略.txt` | 最高连板股，次日开盘买入或排板 | 能做 D1/D3 情绪动量候选；涨停不可买过滤是核心 |
| `jk2bt_d14_lhb_first_second_board` | `96 首版+2版龙虎榜挖掘V2.0，年化1400.txt` | 龙虎榜净买入、买入占比、概念共振、首板/二板过滤 | 可与现有 LHB overlay 合并为事件增强；先补 PIT 和 T+1 可成交 |
| `jk2bt_d13_yesterday_broken_board` | `50 昨日炸板股策略.txt` | 昨日炸板，次日修复 | 可作为 LIMIT-ECO 退潮/修复子策略 |
| `jk2bt_d04_weak_to_strong_auction` | `21 【原创】年化123%最大回撤14%涨停弱转强竞价战法.txt` | 昨日涨停，次日竞价弱转强 | 需要竞价数据，先做子调研 |

统一缺点标签：

```text
容量小、成本敏感、退潮失效、换手高、选不满、样本稀疏、竞价撮合风险、涨停不可买
```

接入方式：

- `role_tier`: 多数为 `S2` 或 `S3`，整簇共享仓位额度；
- `signal_type`: `window` 或 `overlay`；
- `known_time`: 不能统一写 `T_close`，必须区分 `T1_0915`、`T1_0926`、`same_day_intraday`；
- `entry_assumption`: 使用 `same_day_0930` / `same_day_auction` / `same_day_intraday`，不能冒充 `next_open`；
- 准入前必须做“过滤前 vs 过滤后”：开盘涨停不可买、封单排队、成交额容量、涨跌停无法成交。

### 3.2 R 簇：恐慌反转 / 错杀修复

同亏簇：阴跌亏。

这组不是全天候，而是在 D 簇退潮或市场恐慌后吃修复。它和现有“资金流背离修复”方向很接近，可以作为反转类主线。

优先候选：

| 候选 ID | 来源文件 | 可抽取逻辑 | 接入判断 |
|---|---|---|---|
| `jk2bt_r01_mispricing_rebound` | `30 错杀反弹，掌握人性规律，开启投资新纪元.txt` | 小票池多数个股齐跌、指数回撤触发恐慌信号后买入低市值候选 | 最值得先登记，日频+少量盘中字段即可复现 |
| `jk2bt_r02_oversold_confirmed_rebound` | `93 【超跌反弹v1.0】3年2.3倍的超跌反弹小牛股.txt` | 超跌后右侧确认 | 作为 R-01 的保守对照 |
| `jk2bt_r04_bottom_fishing` | `61 抄底神器2.0，低回撤，高成功率.txt` | 极端超跌/情绪底部共振 | 先做候补素材 |

统一缺点标签：

```text
接飞刀、阴跌亏、选不满、窗口爆发、样本稀疏、与小市值风险重叠
```

接入方式：

- `role_tier`: `S1/S2` 候选；
- 可与现有 `moneyflow_repair` 同台比较；
- 重点不是全时段有效，而是恐慌窗口是否锋利；
- 必须报告“触发天数占比”和“无信号空仓比例”。

### 3.3 E 簇：事件日历

同亏簇：独立。

这组不是典型 D1/D3，但很适合“多个有缺点策略组合成平滑曲线”的思想，因为它的收益窗口来自财报/公告，不直接依赖题材情绪。

优先候选：

| 候选 ID | 来源文件 | 可抽取逻辑 | 接入判断 |
|---|---|---|---|
| `jk2bt_e01_profit_gap_pead` | `73 实现净利润跳空策略.txt` | 净利润增长 + 价格跳空 + 行业聚集，持有约 30 日 | 低相关候选；先放 strategy card，不作为短 D3 主攻 |
| `jk2bt_e02_earnings_forecast_tool` | 业绩预告相关工具文件 | 财报预告先于正式财报 | 先做数据链调研 |

统一缺点标签：

```text
样本稀疏、窗口爆发、PIT财报风险、空窗期资金闲置
```

接入方式：

- `signal_type`: `window`；
- `asset_type`: `stock`；
- `holding_period`: `D20-D30`；
- 必须补 `announcement_date` / `known_time`，不能用事后财报字段。

### 3.4 A 簇：结构套利

同亏簇：结构亏。

优先候选：

| 候选 ID | 来源文件 | 可抽取逻辑 | 接入判断 |
|---|---|---|---|
| `jk2bt_a01_fund_premium_discount` | `62 基金溢价（模拟效果好！）.txt` | ETF/基金折溢价偏离，开盘买卖 | 低相关但不是股票 alpha；可进独立资产策略池 |

统一缺点标签：

```text
容量小、结构亏、数据链、规则变化、爬虫断链
```

接入方式：

- 需要 `signal_board` 支持 `asset_type=fund/etf` 和 `security_code`；
- 当前股票策略框架可先登记，实盘前必须独立建 IOPV/净值数据链。

### 3.5 T/I 簇：趋势突破、日内方向、风格开关

同亏簇：震荡亏 / 切换亏。

这些策略不一定是最短周期，但能提供和打板/反转不同的风险来源。适合作为低相关腿、顶层 gate，或趋势窗口策略。

优先候选：

| 候选 ID | 来源文件 | 可抽取逻辑 | 接入判断 |
|---|---|---|---|
| `jk2bt_t01_ma_compression_breakout` | `41 均线黏合，突破前三十个交易日最高点选股法.txt` | 均线黏合后突破 N 日新高 | 可做趋势突破簇基准 |
| `jk2bt_t02_uptrend_weekly` | `15 2020年 267%年化 13%回撤 上涨趋势策略修改版.txt` | 周频趋势跟随，行业过滤 | 可做慢一点的趋势对照 |
| `jk2bt_i01_open_style_direction` | 开盘幅度决定日内方向相关 notebook/策略 | 开盘相对强弱预测当日 ETF 方向 | 需要 ETF 和日内字段 |
| `jk2bt_i03_size_style_switch` | 大小盘/外盘切换相关策略 | 大小盘风格动量 | 更适合做顶层 regime gate |

统一缺点标签：

```text
震荡磨损、弱期反向、切换亏、收益薄、成本敏感
```

接入方式：

- T 簇可以进入股票 `signal_board`；
- I 簇很多是 ETF/指数层，先作为 gate 或独立低相关策略登记；
- 必须按条件相关和同亏日看分散效果，不能只看普通相关。

### 3.6 X 簇：过滤器 / 开关 / 执行增强

这组不应作为独立 alpha 宣传，价值在于给短线或小票策略减亏。

优先候选：

| 候选 ID | 来源文件 | 可抽取逻辑 | 接入判断 |
|---|---|---|---|
| `jk2bt_x01_st_pre_filter` | `86 预判st并过滤避雷代码 740（50只）.txt` / `42 国九条：三年分红5千万以下且占净利润30%以下将被ST.txt` | 国九条/ST 风险提前过滤 | 应成为小票策略共用 gate |
| `jk2bt_x03_pass_jan_apr` | 国九小市值空仓月份相关策略 | 1 月/4 月小票风险规避 | 只能做 gate，必须逐年复核 |
| `jk2bt_x04_microcap_breadth` | `37 微盘股扩散指数双均线择时.txt` | 微盘扩散指数作为开关 | 与现有市场/情绪 gate 很契合 |
| `jk2bt_x07_low_open_execution` | `65 低开买入小市值策略高频交易法3.0 总结.txt` | 低开建仓改善执行价 | 执行增强，不独立持仓 |

统一缺点标签：

```text
踏空、规则变化、钝化、数据链、过度干预
```

接入方式：

- `signal_type`: `gate` 或 `execution`;
- `target_weight`: 一般为 0，或只改变其他策略权重；
- gate 必须单独评审，不能只展示“叠加后变好”。

### 3.7 F 簇：因子素材

这组先不登记为可交易策略，只进入子调研。

可用素材：

| 候选 ID | 来源文件 | 方向 | 接入判断 |
|---|---|---|---|
| `jk2bt_f01_tide_volume` | 方正“小镇做题家”成交量激增/潮汐相关 notebook | 分钟成交量结构 | 需要分钟数据和全样本重算 |
| `jk2bt_f02_high_vol_strength` | 方正“勇攀高峰” | 高波动中的强势延续 | 因子素材 |
| `jk2bt_f03_momentum_reversal_condition` | 方正“球队硬币” | 条件动量/反转 | 因子素材 |
| `jk2bt_f04_cgo_disposition` | `37 研究 处置效应的CGO因子...ipynb` | 行为金融错杀 | 可服务 R 簇 |
| `jk2bt_f05_hf_price_volume_corr` | `19/96 高频价量相关性...` | 高频价量背离 | 先做进攻版筛选 |
| `jk2bt_f07_auction_volume_ratio` | `96 集合竞价量比策略V1.txt` | 竞价抢筹 | 需要竞价数据链 |

## 4. 第一批建议登记清单

先不要把 532 个文件全登记。第一批只建 12 张 `strategy_card`，覆盖尽量不相关的亏损方式。

| 优先级 | strategy_id | 簇 | 角色 | 为什么先做 |
|---|---|---|---|---|
| P0 | `jk2bt_r01_mispricing_rebound` | R | S1/S2 | 和打板退潮亏不同，能补“情绪退潮后的修复” |
| P0 | `jk2bt_d05_leading_limit_board` | D | S2 | 情绪动量代表，能和现有 LIMIT-ECO 对齐 |
| P0 | `jk2bt_d01_first_limit_low_open` | D | S2 | 短线进攻最直接，但必须先解决开盘成交 |
| P0 | `jk2bt_x04_microcap_breadth` | X | S4 | 可作为小票/短线总开关 |
| P0 | `jk2bt_x01_st_pre_filter` | X | S4 | 过滤器，收益不一定高但能避免硬伤 |
| P1 | `jk2bt_d14_lhb_first_second_board` | D | S3 | 能和现有 LHB overlay 合流 |
| P1 | `jk2bt_t01_ma_compression_breakout` | T | S1/S2 | 与打板、反转不同的趋势腿 |
| P1 | `jk2bt_e01_profit_gap_pead` | E | S1/S3 | 低相关事件日历腿 |
| P1 | `jk2bt_i03_size_style_switch` | I | S4 | 顶层风格开关 |
| P2 | `jk2bt_a01_fund_premium_discount` | A | S2 | 低相关，但数据链和资产类型不同 |
| P2 | `jk2bt_f04_cgo_disposition` | F | F | 给错杀反弹增强 |
| P2 | `jk2bt_f07_auction_volume_ratio` | F | F | 给竞价策略增强 |

## 5. 对 schema 的影响

### 5.1 `strategy_card`

需要保留外部来源和同亏信息。已补字段包括：

```text
external_source.source_repo,
external_source.source_path,
external_source.source_title,
external_source.source_claims,
external_source.strategy_family,
external_source.loss_cluster,
external_source.role_tier,
external_source.source_requires,
external_source.source_timing,
external_source.pre_admission_tests,
external_source.admission_blockers
```

这些字段用于先验登记，不等于验证通过。

### 5.2 `signal_board`

必须支持非收盘信号：

```text
known_at, decision_at,
entry_model=same_day_open/same_day_auction/same_day_intraday,
security_code, asset_type,
source_strategy_id, source_path,
strategy_family, loss_cluster, role_tier,
entry_time_hint, exit_time_hint,
requires_intraday_data, requires_external_data,
is_proxy_signal, admission_blocker
```

否则很多短线策略会被错误地伪装成日频信号。

### 5.3 `sub_research`

`jk2bt` 不应作为一个大任务处理，而应拆成几个并行子调研：

- D 簇打板/竞价真实成交；
- R 簇错杀反弹；
- X 簇过滤器和风控开关；
- LHB 与首板/二板合流；
- T/I 趋势与风格 gate；
- E/A 低相关事件和结构腿；
- F 簇因子素材复现。

## 6. 结论

这批策略能放进终审框架，但不能直接当可实盘策略。

最有价值的不是“谁标题收益最高”，而是它们提供了一批有明确缺点的策略原型：

- D 簇负责进攻，但同亏严重；
- R 簇负责恐慌后的修复，可能补 D 簇弱点；
- E/A 簇负责低相关窗口；
- T/I 簇负责趋势和风格状态；
- X 簇负责减少小票和短线策略的硬亏；
- F 簇提供后续 alpha 素材。

下一步建议只做第一批 12 张 `strategy_card`，先把逻辑登记清楚，再逐个进入统一信号和真实执行验证。
