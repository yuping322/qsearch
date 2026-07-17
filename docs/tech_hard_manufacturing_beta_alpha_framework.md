# 科技硬制造 Beta + Alpha 技术框架方案

## 1. 目标

目标不是做一个全市场、全时期都稳定有效的单一 alpha，而是搭建一个能识别窗口期的两层框架：

1. **Beta 层**：判断现在该不该进攻，进攻哪个方向。
2. **Alpha 层**：在选中的 beta 里面，挑更有胜率、更可交易的股票。

核心问题：

- 什么时候该做科技硬制造？
- 科技内部该做半导体、通信、电子、AI 算力、机器人，还是其他细分？
- 科技涨高后，是继续内部轮动，还是切创新药、红利防守、周期资源、小盘弹性？
- 每个 beta 内应该用哪些 alpha，而不是所有板块套同一套因子。

该框架的目标是“赌胜率”，不是“预测永远正确”。允许空仓、允许错过、允许某些阶段收益一般，但要求在可识别窗口里明显提高收益/回撤比。

## 2. 总体架构

```mermaid
flowchart TD
    A["Raw Data<br/>行情/行业/概念/ETF/资金/财务/事件"] --> B["Feature Store<br/>日频特征与标签"]
    B --> C["Market Regime Gate<br/>市场状态判断"]
    B --> D["Beta Selector<br/>行业/主题/风格打分"]
    C --> E["Allocation Engine<br/>进攻/防守/小盘开关"]
    D --> F["Sub-Beta Rotation<br/>科技内部细分轮动"]
    F --> G["Alpha Selector<br/>板块内选股"]
    G --> H["Portfolio Builder<br/>组合构建与风控"]
    E --> H
    H --> I["Backtest & Attribution<br/>回测/归因/互补性"]
    H --> J["Live Monitor<br/>实盘信号/预警/复盘"]
```

技术上分为 6 层：

| 层级 | 作用 | 输出 |
|---|---|---|
| 数据层 | 统一行情、行业、概念、ETF、资金、财务、事件 | 标准 panel |
| Regime 层 | 判断市场是否 risk-on、是否退潮、是否扩散 | `regime_state` |
| Beta 层 | 对科技、创新药、红利、周期、小盘等 beta 打分 | `beta_score` |
| Alpha 层 | 在 beta 内选股票 | `alpha_score` |
| 组合层 | 动态分仓、限制容量、控制回撤 | target weights |
| 评估层 | 验证 beta only / alpha only / beta+alpha / gate | 报告与策略卡 |

## 3. 现有资产复用

### 3.1 `/Users/yuping/Downloads/git/analysis_v2`

主要用作 alpha 和评估层。

| 模块 | 复用方式 |
|---|---|
| `analysis_v2/factors/*` | 价量、资金流、北向、情绪、事件、财务、Barra 等因子来源 |
| `analysis_v2/evaluation/family_map.py` | 9 大经济因子族映射，作为 alpha 因子分类基础 |
| `analysis_v2/evaluation/factor_correlation.py` | 检查新 alpha 是否和旧因子重复 |
| `analysis_v2/evaluation/ic_stability.py` | 因子稳定性检验 |
| `analysis_v2/evaluation/capacity_analysis.py` | 容量和流动性分析 |
| `analysis_v2/ml/v2/synthesis/cross_family.py` | 多家族 alpha 合成 |
| `analysis_v2/ml/v2/synthesis/residual_overlay.py` | 非线性残差增强，后期再开 |
| `analysis_v2/ml/v3` | 日频 ML + Rule + Portfolio 框架雏形 |
| `analysis_v2/ml/v4/strategy.py` | 周级 + 日级共识策略，可作为共识型进攻模板 |

### 3.2 `/Users/yuping/Downloads/git/jqdata_akshare_backtrader_utility/strategies`

主要用作 beta/gate 思路来源。

| 资产 | 复用方式 |
|---|---|
| `ETF轮动策略全面总结.md` | ETF/行业 beta 轮动方法汇总 |
| `market_sentiment_indicators.py` | 市场宽度、拥挤率、底部特征、GSISI 等 gate 指标 |
| `21 行业ETF轮动+择时...txt` | 大盘 gate + 行业 BBI 多头选择 |
| `27 根据动量模型切换大小盘...txt` | 大小盘风格切换模板 |
| `92 行业宽度轮动研究.txt` | 行业宽度选 beta 的模板 |

### 3.3 当前 qsearch 已有研究记录

| 文档 | 用法 |
|---|---|
| `docs/analysis_v2_factor_strategy_taxonomy.md` | 因子和策略分类底稿 |
| `docs/industry_heat_beta_alpha_plan.md` | 行业热度 beta+alpha 初始方案 |
| `docs/industry_heat_strategy_decision.md` | 已验证的行业热度 + 低换手强势 alpha 线索 |
| `docs/industry_heat_source_integration_path.md` | 数据补充路径 |
| `docs/beta_alpha_research_next_steps.md` | 后续验证顺序 |

## 4. Beta 宇宙设计

### 4.1 一级 Beta

| 一级 Beta | 角色 | 代表标的/股票池 |
|---|---|---|
| 科技硬制造 | 主进攻仓 | 半导体、通信、电子、AI 算力、机器人、PCB、设备材料 |
| 创新药 | 轮动进攻/科技外溢 | 创新药、CXO、医疗器械、出海药企 |
| 红利防守 | 防守仓 | 银行、公用事业、煤炭、运营商、央企红利 |
| 周期资源 | 修复进攻 | 有色、小金属、化工、电力设备、光伏锂电反内卷 |
| 小盘弹性 | 扩散行情仓 | 中证1000/2000、微盘、低市值但质量过滤 |
| 现金/货币 | 风险关闭仓 | 货币基金/现金 |

### 4.2 科技硬制造二级 Beta

| 二级 Beta | 逻辑 | 适合的 alpha |
|---|---|---|
| AI 算力/CPO/光模块 | AI 资本开支、算力基建、订单兑现 | 动量、资金流、成交额放大、业绩预增 |
| 通信设备 | 算力网络、数据中心传输、运营商资本开支 | 动量、趋势稳定性、低回撤、资金流 |
| PCB/电子元件 | AI 服务器、交换机、终端硬件 | 订单/中报、毛利率改善、资金流 |
| 半导体设备/材料 | 国产替代、先进制程、资本开支 | 成长、研发强度、质量、趋势 |
| 存储/芯片设计 | 周期复苏 + AI 需求 | 价格动量、盈利修复、资金流 |
| 机器人 | 主题弹性、政策和事件催化 | 事件、趋势、成交活跃、低负债 |
| 电力/液冷/IDC | AI 算力外溢基础设施 | 订单、现金流、趋势、低波 |
| 商业航天/军工电子 | 催化型高波 beta | 事件、动量、资金流，严格仓位上限 |

### 4.3 Beta 候选池来源

优先顺序：

1. 行业指数/申万行业：稳定、历史长，适合第一版。
2. ETF：可验证 beta only，适合观察轮动有效性。
3. THS/概念板块：更贴近交易现实，第二阶段接入。
4. 自定义主题 basket：例如 AI 算力链、PCB 链、机器人链，第三阶段精细化。

## 5. Regime Gate 设计

Regime Gate 先回答“今天能不能进攻”，再决定是否允许 beta selector 生效。

### 5.1 市场状态

| 状态 | 触发特征 | 行动 |
|---|---|---|
| `risk_on_trend` | 指数趋势向上、成交放大、宽度扩散 | 允许科技/周期/小盘进攻 |
| `tech_rotation` | 科技强但拥挤上升，子领域分化 | 科技内部轮动，降低追高 |
| `risk_off_defense` | 指数转弱、宽度下降、跌停增多 | 降进攻仓，切红利/低波/现金 |
| `smallcap_expansion` | 小盘强于大盘、市场宽度提升、跌停少 | 开小盘弹性仓 |
| `crowded_top` | 龙头滞涨、成交拥挤、宽度下降 | 不追强，做防守或低位轮动 |
| `bottom_repair` | 极低宽度、成交萎缩后修复 | 反转/修复策略小仓试探 |

### 5.2 Gate 指标

| 指标 | 计算 | 用途 |
|---|---|---|
| 市场趋势 | 沪深300/中证1000/创业板 20/60 日均线、RSRS | 判断是否 risk-on |
| 市场宽度 | 全市场/行业内站上 MA20 比例 | 判断扩散还是退潮 |
| 拥挤率 | 成交额前 5% 股票成交额 / 全市场成交额 | 识别拥挤和顶部风险 |
| 涨跌停生态 | 涨停数、跌停数、炸板率、连板高度 | 判断短线情绪 |
| 大小盘相对强弱 | 中证1000/2000 相对沪深300 | 决定小盘开关 |
| 北向/资金流 | 总量净流入、行业净流入 | 资金确认 |
| 波动/风险偏好 | QVIX/PCR/指数波动 | 风险预算 |

### 5.3 Gate 输出字段

```text
trade_date
regime_state
risk_on_score
tech_crowding_score
market_breadth_score
smallcap_open_flag
defense_flag
max_attack_weight
max_smallcap_weight
cash_weight_floor
```

## 6. Beta Selector 设计

### 6.1 BetaScore

每个 beta 每天输出一个分数：

```text
BetaScore =
  0.25 * relative_strength_20_60
+ 0.20 * slope_momentum_r2
+ 0.15 * breadth
+ 0.15 * volume_amount_expansion
+ 0.10 * flow_confirmation
+ 0.10 * catalyst_score
- 0.15 * crowding_penalty
- 0.10 * drawdown_break_penalty
```

第一版可以只实现可落地的简化版：

```text
BetaScore_v1 =
  0.35 * relative_strength_20
+ 0.25 * slope_momentum_r2_25
+ 0.20 * industry_breadth_ma20
+ 0.20 * amount_expansion_5_20
- 0.20 * crowding_penalty
```

### 6.2 Beta 状态分类

| 状态 | 条件 | 行动 |
|---|---|---|
| `promote` | `BetaScore >= 70` 且 gate 允许 | 可进入主仓 |
| `watch` | `50 <= BetaScore < 70` | 小仓或观察 |
| `avoid` | `BetaScore < 50` | 不做 |
| `crowded` | 分数高但拥挤惩罚高 | 不追高，只保留龙头或等待切换 |
| `breakdown` | 趋势破坏 + 宽度下降 | 退出 |

### 6.3 Beta 排名规则

每天选：

- 主 beta：`Top 1-2`
- 备选 beta：`Top 3-5`
- 科技内部二级 beta：`Top 2-3`

科技主升时，允许二级 beta 集中；科技拥挤时，要求低相关分散。

## 7. Alpha Selector 设计

Alpha 必须 beta-aware，不同 beta 用不同因子配方。

### 7.1 科技硬制造 Alpha

```text
AlphaTech =
  0.25 * industry_relative_momentum
+ 0.20 * amount_turnover_improvement
+ 0.20 * moneyflow_strength
+ 0.15 * growth_or_forecast_revision
+ 0.10 * quality_low_debt
+ 0.10 * drawdown_control
```

候选因子来源：

- `analysis_v2` 动量/技术：`momentum`, `technical`, `price_position`, `trend_efficiency`
- 资金情绪：`money_flow`, `northbound`, `sentiment`
- 成长质量：`style_growth`, `style_quality`, `financials`, `analyst`
- 风险过滤：`risk`, `volatility_extended`, `barra`

### 7.2 创新药 Alpha

```text
AlphaPharma =
  0.25 * event_catalyst
+ 0.20 * moneyflow_strength
+ 0.20 * trend_strength
+ 0.15 * cash_safety_or_quality
+ 0.10 * valuation_position
+ 0.10 * volatility_control
```

注意：创新药不能用传统低 PE 逻辑硬筛，更多看事件、管线、资金流、现金安全。

### 7.3 红利防守 Alpha

```text
AlphaDividend =
  0.30 * dividend_cashflow
+ 0.25 * low_volatility
+ 0.20 * quality_stability
+ 0.15 * valuation
+ 0.10 * trend_not_broken
```

红利仓的目标不是暴利，而是在科技退潮期降低组合回撤。

### 7.4 周期资源 Alpha

```text
AlphaCyclical =
  0.25 * commodity_or_price_momentum
+ 0.20 * earnings_repair
+ 0.20 * cashflow_improvement
+ 0.15 * industry_relative_strength
+ 0.10 * valuation_position
+ 0.10 * low_leverage
```

### 7.5 小盘弹性 Alpha

```text
AlphaSmallcap =
  0.20 * small_size
+ 0.20 * positive_profit_quality
+ 0.15 * low_debt
+ 0.15 * liquidity_enough
+ 0.15 * low_turnover_strong
+ 0.15 * recent_relative_strength
```

小盘必须强过滤：

- ST/退市风险排除
- 新股/次新谨慎
- 成交额下限
- 跌停/流动性风险过滤
- 财务质量过滤

## 8. 组合构建

### 8.0 稳定外壳与可进化内核

这个框架必须把两件事分开：

1. **稳定外壳**：regime、beta 选择、仓位预算、风控、回测评估、实盘监控。
2. **可进化内核**：每个 beta 里面用什么 alpha、什么策略、什么数据。

也就是说，系统不能假设“每个 beta 里面一定有现成有效因子”。很多方向一开始可能只有 beta 有效，alpha 暂时找不到。例如创新药需要管线、临床、BD、出海授权、现金消耗等专门数据；机器人需要订单、产业链位置、主题催化；半导体材料需要国产替代、客户验证、产能节奏。这些不是裸行情因子能完整表达的。

因此每个 beta 都允许三种运行模式：

| 模式 | 适用场景 | 做法 |
|---|---|---|
| `beta_only` | beta 有效，但 alpha 暂时找不到 | 买 ETF、行业指数代理、或 beta 内代表股篮子 |
| `beta_plus_simple_basket` | 有 beta，但个股因子弱 | 选流动性好、趋势不破、基本面风险低的 5-20 个核心票 |
| `beta_plus_alpha` | beta 内 alpha 经过验证有效 | 使用板块内专属 alpha 选股 |

这让框架更稳：即使某个 beta 的 alpha 失效，系统也不会崩，只是从 `beta_plus_alpha` 降级到 `beta_only` 或 `simple_basket`。

### 8.1 仓位模板

| Regime | 科技 | 创新药/周期 | 红利/低波 | 小盘 | 现金 |
|---|---:|---:|---:|---:|---:|
| 科技主升 | 55%-70% | 10%-15% | 10%-20% | 0%-10% | 0%-10% |
| 科技高位轮动 | 35%-50% | 20%-30% | 15%-25% | 0%-10% | 5%-15% |
| 科技退潮 | 10%-25% | 10%-20% | 40%-60% | 0%-5% | 10%-20% |
| 小盘扩散 | 30%-45% | 10%-15% | 15%-25% | 15%-25% | 0%-10% |
| 全市场风险 | 0%-15% | 0%-10% | 50%-70% | 0% | 20%-40% |

### 8.2 持仓数量

| 袖珍组合 | 持仓数 | 说明 |
|---|---:|---|
| 科技硬制造 | 20-40 | 容量中等，避免过度集中 |
| 科技二级 beta | 每个子领域 5-15 | 保留轮动弹性 |
| 创新药 | 10-20 | 事件风险高，适度分散 |
| 红利防守 | 20-50 | 容量和稳定性优先 |
| 周期资源 | 10-25 | 控制商品价格单边风险 |
| 小盘弹性 | 30-80 | 单票小仓，严格流动性过滤 |

### 8.3 调仓周期

| 层级 | 周期 | 原因 |
|---|---|---|
| Regime | 每日更新 | 风险开关需要及时 |
| Beta | 每日打分，2-3 日确认 | 降低来回切 |
| 科技二级 beta | D3/周度 | 适合轮动但避免过度交易 |
| Alpha 股票 | D3/周度 | 和短中周期 alpha 匹配 |
| 红利防守 | 周度/月度 | 降低换手 |
| 小盘弹性 | D3/周度 | 只在扩散期开放 |

### 8.4 风控规则

| 风控 | 规则 |
|---|---|
| 单 beta 上限 | 科技主升最高 70%，其他状态最高 50% |
| 单二级 beta 上限 | 30%-35% |
| 单股上限 | 2%-5%，视容量而定 |
| 行业/概念拥挤惩罚 | 拥挤高且宽度下降时禁止加仓 |
| 跌停风险 | 跌停数/炸板率升高时降低进攻仓 |
| 成本约束 | 日换手上限，成本压测 0.10%/0.15%/0.30% |
| 容量约束 | 单票成交参与率不超过可设阈值 |
| 止损 | 组合层以 regime 降仓为主，不鼓励单票频繁止损 |

## 8A. Beta 内策略插件设计

Beta 内部不只允许“因子打分”，也允许接入独立策略。尤其是 `/Users/yuping/Downloads/git/jqdata_akshare_backtrader_utility/strategies/` 里面已有很多轮动、择时、大小盘切换、行业宽度、ETF 策略，可以作为 beta 内策略插件参考。

### 8A.1 插件类型

| 插件类型 | 例子 | 输出 |
|---|---|---|
| `etf_rotation` | ETF 动量、RSRS、BBI、相关性最小 ETF | beta ETF 权重 |
| `industry_width` | 行业宽度、行业内 MA20 比例 | 热行业/强行业 |
| `style_switch` | 大小盘切换、成长价值切换 | 风格 beta |
| `core_basket` | 每个 beta 的核心代表股篮子 | 稳定持仓 |
| `factor_alpha` | analysis_v2 因子组合 | beta 内股票排名 |
| `event_alpha` | 创新药 BD、机器人订单、半导体催化 | 事件驱动排名 |
| `defense_rule` | 红利、低波、现金替代 | 防守权重 |

### 8A.2 策略插件统一接口

每个 beta 内策略不管来自因子、ETF 轮动、规则，统一输出：

```text
trade_date
beta_id
plugin_id
plugin_type
signal_strength
confidence
expected_holding_days
capacity_bucket
turnover_bucket
target_type        # etf / stock / basket / cash
target_code
target_weight_hint
reason_code
```

组合层只消费这些标准输出，不关心内部是 LightGBM、规则、ETF 轮动还是人工维护篮子。

### 8A.3 Beta 内 fallback 规则

每个 beta 每天按以下优先级选择内部实现：

1. 如果 `beta_plus_alpha` 最近 OOS 有效，且板块内候选数充足，使用 alpha 选股。
2. 如果 alpha 无效但 beta 强，使用 beta ETF 或代表股篮子。
3. 如果 beta 强但过度拥挤，使用低权重观察仓或等待回撤。
4. 如果 beta 弱或 gate 禁止，退出该 beta。

示例：

| Beta | Alpha 状态 | 执行方式 |
|---|---|---|
| AI 算力 | 动量/资金流有效 | beta 内选 20 只 |
| 创新药 | 缺管线/BD 数据，alpha 暂不可靠 | 先用创新药 ETF 或核心篮子 |
| 红利 | alpha 稳定但弹性低 | 按红利/低波/现金流选 30-50 只 |
| 小盘 | 只有扩散期有效 | gate 开启才用小盘 alpha，否则关闭 |

### 8A.4 插件准入和淘汰

插件可以持续迭代，但进入主组合要有准入标准：

| 状态 | 标准 |
|---|---|
| `candidate` | 逻辑成立，数据可计算，还没充分 OOS |
| `watch` | OOS 有正贡献，但样本不足或容量有限 |
| `promote` | 能提升 beta 内收益或降低回撤 |
| `fallback` | 单独不强，但 beta 强时可临时代替 alpha |
| `reject` | 成本后无效、重复、或显著过拟合 |

这保证框架稳定，策略和因子可以不停替换。

## 9. 数据设计

### 9.1 核心表

#### `market_regime_daily`

```text
trade_date
index_trend_score
market_breadth
crowding_rate
limit_up_count
limit_down_count
break_board_rate
smallcap_relative_strength
qvix_score
pcr_score
risk_on_score
regime_state
```

#### `beta_universe_daily`

```text
trade_date
beta_id
beta_name
beta_type              # tech/pharma/dividend/cyclical/smallcap/cash
parent_beta
benchmark_code
etf_code
stock_pool_id
is_active
```

#### `beta_features_daily`

```text
trade_date
beta_id
ret_5d
ret_20d
ret_60d
relative_strength_20
slope_momentum_r2_25
breadth_ma20
amount_expansion_5_20
flow_score
catalyst_score
crowding_penalty
drawdown_break_penalty
beta_score
beta_state
```

#### `stock_alpha_features_daily`

```text
trade_date
stock_code
beta_id
industry
concept_tags
tradable_flag
amount
float_mv
momentum_score
flow_score
growth_score
quality_score
value_score
lowvol_score
event_score
smallcap_score
alpha_score
```

#### `portfolio_signal_daily`

```text
trade_date
strategy_id
regime_state
beta_id
stock_code
alpha_score
target_weight
hold_days
reason_code
risk_flags
```

### 9.2 标签

必须同时准备：

- `fwd_ret_1d`
- `fwd_ret_3d`
- `fwd_ret_5d`
- `fwd_ret_10d`
- `open_to_open_ret`
- `open_to_vwap_ret`
- `vwap_to_vwap_ret`
- `excess_ret_vs_beta`
- `excess_ret_vs_market`

因为这个框架要区分：

- beta 本身有没有涨
- beta 内 alpha 有没有额外贡献
- 执行价格是否吃掉收益

## 10. 回测设计

### 10.1 四组必须对照

| 实验 | 目的 |
|---|---|
| `beta_only` | 只买最强 beta/ETF，看 beta 选择是否有效 |
| `alpha_only` | 全市场直接选股，看裸 alpha 有多弱 |
| `beta_alpha` | 先选 beta，再在 beta 内选股 |
| `beta_alpha_gate` | 加 regime/gate，看回撤是否下降 |

通过要求：

1. `beta_alpha` 必须强于 `alpha_only`，否则 beta 没价值。
2. `beta_alpha` 最好强于 `beta_only`，否则个股 alpha 没价值。
3. `beta_alpha_gate` 可以少赚一点，但回撤和亏损期要明显改善。
4. 科技主升阶段能抓住收益，科技退潮阶段不能把利润吐光。

### 10.2 年份与行情拆分

必须拆：

- 2021-2023：训练/参数选择
- 2024：弱期验证
- 2025-2026：测试
- 2026 单独复盘：科技硬制造主线能否抓住

行情状态拆：

- 科技主升
- 科技高位轮动
- 科技退潮
- 红利占优
- 小盘扩散
- 全市场风险

### 10.3 组合评估指标

| 指标 | 说明 |
|---|---|
| 年化收益 | 总收益能力 |
| Sharpe / Sortino | 风险调整收益 |
| 最大回撤 | 组合风险 |
| Calmar | 进攻/回撤比 |
| 月胜率 | 稳定性 |
| beta 内超额 | alpha 是否有效 |
| beta 命中率 | beta selector 是否有效 |
| regime 命中率 | gate 是否有效 |
| 换手率 | 成本敏感性 |
| 容量 | 实盘可做规模 |
| 持仓重叠 | 是否和已有策略重复 |
| co-drawdown | 是否能弥补其他策略回撤 |

## 11. 技术模块拆分

第一阶段不需要直接改 `analysis_v2`，建议在 qsearch 内用 PoC 脚本验证。后续稳定后再抽模块。

### 11.1 PoC 目录建议

```text
qsearch/
  beta_alpha_framework/
    config/
      beta_universe.yaml
      alpha_recipes.yaml
      regime_rules.yaml
      portfolio_rules.yaml
    data/
      build_market_regime.py
      build_beta_features.py
      build_alpha_features.py
      build_labels.py
    signals/
      beta_selector.py
      alpha_selector.py
      regime_gate.py
      allocation_engine.py
    backtest/
      run_beta_only.py
      run_alpha_only.py
      run_beta_alpha.py
      run_beta_alpha_gate.py
      attribution.py
    reports/
      make_strategy_cards.py
      make_regime_report.py
      make_decision_memo.py
```

### 11.2 核心接口

#### `RegimeGate`

```python
class RegimeGate:
    def score(trade_date) -> RegimeState:
        ...
```

输出：

```text
regime_state
max_attack_weight
max_smallcap_weight
cash_weight_floor
allowed_beta_types
blocked_beta_types
```

#### `BetaSelector`

```python
class BetaSelector:
    def rank(trade_date, allowed_beta_types) -> DataFrame:
        ...
```

输出：

```text
beta_id
beta_score
beta_state
target_beta_weight
reason_code
```

#### `AlphaSelector`

```python
class AlphaSelector:
    def select(trade_date, beta_id, recipe_name) -> DataFrame:
        ...
```

输出：

```text
stock_code
alpha_score
rank
risk_flags
```

#### `PortfolioBuilder`

```python
class PortfolioBuilder:
    def build(trade_date, beta_targets, stock_scores) -> DataFrame:
        ...
```

输出：

```text
stock_code
target_weight
beta_id
reason_code
```

## 12. 配置化设计

### 12.1 `beta_universe.yaml`

```yaml
tech_hard_manufacturing:
  type: tech
  children:
    - ai_compute
    - communication
    - semiconductor_equipment
    - pcb
    - robotics
    - power_liquid_cooling

dividend_defense:
  type: dividend
  children:
    - bank
    - utility
    - coal
    - telecom_operator
```

### 12.2 `alpha_recipes.yaml`

```yaml
tech_alpha:
  momentum_score: 0.25
  amount_turnover_improvement: 0.20
  moneyflow_strength: 0.20
  growth_or_forecast_revision: 0.15
  quality_low_debt: 0.10
  drawdown_control: 0.10

dividend_alpha:
  dividend_cashflow: 0.30
  low_volatility: 0.25
  quality_stability: 0.20
  valuation: 0.15
  trend_not_broken: 0.10
```

### 12.3 `regime_rules.yaml`

```yaml
risk_on_trend:
  market_trend_score_min: 60
  market_breadth_min: 55
  limit_down_count_max: 30

crowded_top:
  crowding_rate_min: 60
  breadth_slope_max: 0
  leader_momentum_slope_max: 0

smallcap_expansion:
  smallcap_relative_strength_min: 60
  market_breadth_min: 55
  limit_down_count_max: 20
```

## 13. 第一阶段最小可行版本

### 13.1 只做 4 个 beta

1. 科技硬制造
2. 创新药
3. 红利防守
4. 小盘弹性

科技内部先做 5 个二级 beta：

1. 半导体
2. 通信/AI 算力
3. 电子/PCB
4. 机器人
5. 电力设备/液冷/IDC

### 13.2 只做 3 个 alpha recipe

1. `tech_alpha`
2. `dividend_alpha`
3. `smallcap_alpha`

创新药第一版可先用 `tech_alpha` 的事件/资金流版本替代，等事件数据补齐后再独立。

### 13.3 只做 3 个 gate

1. `risk_on`
2. `crowded_top`
3. `smallcap_open`

### 13.4 最小交付物

| 交付物 | 内容 |
|---|---|
| `beta_score_board` | 每天各 beta 排名、状态、原因 |
| `alpha_pick_board` | 每个 beta 内选出的股票和原因 |
| `regime_board` | 市场状态和仓位上限 |
| `strategy_card` | 每条策略的收益、回撤、缺点、适用状态 |
| `decision_memo` | Promote / Watch / Reject |

## 14. 研发里程碑

### M0：数据审计，0.5-1 天

- 确认行业/概念映射是否可用
- 确认 ETF/指数行情是否可用
- 确认现有 alpha 因子覆盖率
- 确认 D3 标签和执行价格

### M1：Beta Only，1-2 天

- 实现 beta universe
- 计算 `BetaScore_v1`
- 跑 `beta_only`
- 判断科技/创新药/红利/小盘轮动是否有基础收益

### M2：Beta + Alpha，1-2 天

- 接入 `analysis_v2` 或当前 qsearch 因子
- 做板块内 alpha
- 跑 `beta_alpha`
- 和 `alpha_only`、`beta_only` 对照

### M3：Gate，1-2 天

- 加市场宽度、拥挤率、涨跌停生态
- 跑 `beta_alpha_gate`
- 观察回撤和弱期表现

### M4：策略卡与决策，0.5 天

- 输出每条策略的优缺点
- 明确哪些进入工程化
- 明确哪些只做观察

## 15. 验收标准

第一阶段不要求完美，只要求证明方向是否值得继续。

| 项目 | Promote 标准 |
|---|---|
| Beta selector | `beta_only` 在 2025-2026 有正贡献，且能抓住 2026 科技主线 |
| Alpha selector | `beta_alpha` 相比 `beta_only` 有稳定增益 |
| Gate | 加 gate 后最大回撤下降，弱期亏损减少 |
| 科技内部轮动 | 比单一科技 beta 更稳，或在拥挤期减少回吐 |
| 红利防守 | 科技退潮期有保护作用 |
| 小盘开关 | 常开不行，但条件期开启有增益 |
| Alpha fallback | 当 beta 内 alpha 暂不可用时，`beta_only` / ETF / 核心篮子不能显著拖累组合 |
| 插件迭代 | 新插件必须能替换旧插件而不改变上层组合接口 |

Reject 条件：

- beta 选错时无法及时退出
- alpha 只是 beta 的重复包装
- 成本后收益被吃光
- 只靠单一年份或单一月份贡献
- 容量过低且无法定位成小仓事件策略
- 某 beta 依赖的数据缺失，却强行用不相关的裸行情因子代替专属 alpha

## 16. 关键风险

| 风险 | 应对 |
|---|---|
| 科技 beta 拥挤 | 加宽度、拥挤率、龙头滞涨惩罚 |
| 概念板块数据不稳定 | 第一版先用行业/ETF，THS 第二阶段接入 |
| alpha 变成 beta 重复 | 必须看 beta 内超额 |
| 小盘风险 | 只在扩散期开，严格质量和流动性过滤 |
| 过度切换 | beta 状态需要 2-3 日确认，加入换手惩罚 |
| 过拟合 | 参数只在训练集定，2025-2026 只做测试 |
| 数据泄漏 | 所有信号按 T 日收盘后可知，执行用 T+1 open/VWAP |
| beta 内 alpha 暂时找不到 | 允许降级到 beta-only、ETF、核心篮子或策略插件，不强行上线伪 alpha |
| 内部策略频繁变化导致框架不稳 | 上层只依赖标准插件接口，插件通过 candidate/watch/promote/fallback/reject 流程迭代 |

## 17. 最终策略形态

最终不是一条策略，而是一组 sleeve：

```text
Master Portfolio
  - Tech Attack Sleeve
      - AI Compute
      - Communication
      - Semiconductor
      - PCB/Electronics
      - Robotics
  - Rotation Sleeve
      - Pharma
      - Cyclical/Resources
  - Defense Sleeve
      - Dividend
      - Low Vol
      - Cash
  - Smallcap Expansion Sleeve
      - Opens only when breadth/liquidity confirms
```

每天只回答 4 个问题：

1. 现在能不能进攻？
2. 如果能，哪个 beta 胜率最高？
3. 科技是否还在主升，还是进入内部轮动/拥挤退潮？
4. beta 内哪批股票 alpha 最强且可交易？

这就是当前最适合 2026 结构性行情的技术框架：用 beta 找对战场，用 alpha 挑选战场里的好股票，用 gate 控制什么时候撤退。
