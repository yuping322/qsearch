# analysis_v2 因子与 ML 策略分类方案

## 1. 总判断

`analysis_v2` 不是一个简单的裸因子仓库，它已经有三层雏形：

1. **因子层**：大量价量、基本面、情绪、资金流、北向、事件、日内、Barra、宏观、表达式/Alpha191/商业因子桥接。
2. **评估层**：已有 `family_map.py`、IC 稳定性、相关性、容量、质量门槛、过拟合检查、组合合成等工具。
3. **策略层**：已有 v2 周级打分、v3 天级 ML+Rule、v4 周级+日级共识策略，以及 residual/regime/horizon overlay 的设计。

所以更好的方向不是“继续堆更多因子”，而是把它们拆成几类可组合的策略角色：谁做底仓，谁做进攻，谁做事件，谁做防守，谁做 regime gate，谁专门补别人的亏损期。

## 2. 当前项目里已有的关键资产

### 2.1 因子资产

`analysis_v2/evaluation/family_map.py` 已经冻结了 9 个经济因子族，合计 393 个候选因子：

| 家族 | 数量 | 原始含义 | 组合角色 |
|---|---:|---|---|
| basics | 59 | 财务基础、规模、现金流、部分价格位置 | 底仓/容量/质量过滤 |
| emotion | 54 | 情绪、量价、资金流、北向 | 进攻/短周期/择时 |
| growth | 15 | 成长 | 中周期 alpha |
| momentum | 51 | 动量、BIAS、ROC、RSI | 进攻/趋势 |
| pershare | 18 | 每股指标 | 质量/估值补充 |
| quality | 84 | 质量、估值、PB/PE/PCF | 底仓/防守 |
| risk | 29 | 风险、波动、Sharpe/Sortino | 防守/回撤控制 |
| style | 45 | Barra 风格、PE_lag | 风格暴露/风险归因 |
| technical | 38 | KDJ、Aroon、MA 等技术指标 | 短中周期交易信号 |

此外，`analysis_v2/factors/` 里还有更细的来源分类：

| 来源模块 | 代表内容 | 建议用途 |
|---|---|---|
| `momentum.py`, `technical.py`, `price_position.py`, `trend_efficiency.py` | 趋势、反转、位置、效率 | D3-D20 进攻 alpha |
| `volume.py`, `volume_extended.py`, `money_flow.py`, `northbound.py` | 成交、换手、资金流、北向 | 情绪/流动性/短周期 |
| `sentiment.py`, `news_factors.py`, `news_sentiment_factor.py` | 新闻和情绪 | 事件/情绪状态 |
| `events.py`, `candlestick.py`, `intraday_*` | 公告、K线、日内结构 | D1/D3 事件和形态 |
| `style_value.py`, `style_growth.py`, `style_quality.py`, `financials.py`, `analyst.py` | 估值、成长、质量、分析师 | 周级/月级底仓 alpha |
| `risk.py`, `volatility_extended.py`, `barra.py` | 风险、波动、Barra | 风险预算/防守/暴露控制 |
| `industry.py`, `macro.py`, `macro_beta.py` | 行业、宏观 beta | beta gate / 行业轮动 |
| `qlib_alpha.py`, `qlib_factors.py`, `gs_quant_factors.py`, `champion_factors.py`, `ai_gen_factors.py` | 公式型和挖掘型因子 | 因子候选池，不宜直接全量进模型 |

### 2.2 ML / 策略资产

| 模块 | 实际定位 | 应归类为 |
|---|---|---|
| `ml/v2/live/predictor.py` | 周级家族打分、因子加权 | 中周期 cross-family alpha |
| `ml/v2/rule_library/` | YAML 规则搜索、候选策略、排雷 | 规则策略库/过滤器/策略种子 |
| `ml/v2/research/*` | ML vs Rule、ML+Rule、稳定带、止盈止损 | 策略对照实验层 |
| `ml/v2/synthesis/cross_family.py` | 家族分数滚动 ridge 合成 | 多家族组合器 |
| `ml/v2/synthesis/residual_overlay.py` | GBDT 拟合线性模型残差 | 非线性补充，不是主策略 |
| `ml/v2/synthesis/regime_overlay.py` | 全局 regime 调节 | 仓位/风险 gate |
| `ml/v2/synthesis/horizon_calibration.py` | 不同家族 horizon 校准 | D1/D3/周级对齐层 |
| `ml/v3/` | 天级 ML + Rule + Portfolio + Backtest | 日频 alpha 研究框架 |
| `ml/v4/strategy.py` | v2 周级 + v3 日级双阈值共识 | 共识型进攻策略 |

一个重要风险：v3 README 里明确写了 ML 模型还偏简化，回测换手率也有 MVP 近似；v2 research 的最优策略是 “ML+10%市值过滤+小市值前5”，2024-2026 年化约 16.24%、Sortino 0.75、最大回撤 -26.35%，但它集中、小市值、样本期短，不能当稳定底仓。

## 3. 推荐的双层分类法

### 3.1 第一层：按收益来源分类因子

以后不要只按文件名、因子名、模型来源分类，建议每个因子打这些标签：

| 收益来源 | 例子 | 典型周期 | 常见缺点 |
|---|---|---|---|
| 价值/质量 | quality、value、cashflow、ROE、低杠杆 | 周级到月级 | 慢，牛市后段可能跑输 |
| 成长/分析师 | growth、analyst consensus、业绩 surprise | 周级到月级 | 财报空窗期弱，拥挤时回撤 |
| 动量/趋势 | momentum、ROC、MA、trend efficiency | D3 到月级 | 反转市容易亏 |
| 反转/位置修复 | reversal、distance_to_low/high、percentile | D1 到 D10 | 下跌趋势里接刀 |
| 资金流/情绪 | money_flow、northbound、volume anomaly、turnover | D1 到 D10 | 容量有限，换手高 |
| 事件/形态 | LHB、涨跌停、news、candlestick、intraday | D1/D3 | 样本少，滑点大，容易选不出股 |
| 风险/低波 | volatility、Sortino、drawdown、low beta | 周级到月级 | 进攻不足，牛市弹性弱 |
| 行业/宏观/beta | industry、macro_beta、market regime | D3 到月级 | 更适合 gate，不适合单票 alpha |
| 公式挖掘/AI生成 | qlib alpha、champion、ai_gen | 不确定 | 容易过拟合，必须严格 OOS |

### 3.2 第二层：按组合用途分类策略

真正做组合时，策略要按“作用”分，而不是按算法名分：

| 策略角色 | 目标 | 可用模块 | 应验收的指标 |
|---|---|---|---|
| 底仓型 | 提供较稳定、可承载资金的基础收益 | quality/value/lowvol + v2 周级打分 | 回撤、容量、换手、长期分年稳定 |
| 进攻型 | 在有行情时放大收益 | momentum/emotion/v4 共识/E5c 类 beta+alpha | 牛市/反弹期贡献、错判损失 |
| 短打型 | 抓 D1/D3 高强度机会 | 资金流、涨停生态、LHB、日内、news | 单笔期望、成交可行性、选股频率 |
| 防守型 | 降低回撤和亏损月份 | risk/volatility/low beta/regime overlay | 亏损月保护、回撤缩短、机会成本 |
| gate 型 | 判断什么时候用哪个 alpha | macro、industry、limit_hot、regime overlay | 条件内外收益差、减少失效期亏损 |
| residual 型 | 补线性模型没解释的部分 | residual_overlay、GBDT、非线性模型 | OOS 增益、换手增幅、过拟合检验 |
| 组合器 | 把策略按风险预算合成 | cross_family、portfolio、weights | 策略相关性、co-drawdown、资金容量 |

## 4. 每个策略都要做 Strategy Card

建议为每个可交易策略输出一张卡，而不是只看一个总收益：

| 字段 | 含义 |
|---|---|
| `strategy_name` | 策略名 |
| `role` | 底仓/进攻/短打/防守/gate/residual |
| `factor_sources` | 用到哪些因子家族 |
| `horizon` | D1/D3/D5/weekly/monthly |
| `rebalance` | 调仓频率 |
| `capacity` | 可容纳资金：高/中/低 |
| `turnover` | 换手和成本敏感性 |
| `regime_good` | 哪类市场赚钱 |
| `regime_bad` | 哪类市场容易亏 |
| `main_drawdown_pattern` | 回撤来自追高、接刀、流动性、风格暴露还是模型失效 |
| `complements` | 能弥补哪些策略 |
| `avoid_pairing` | 不宜和哪些高度重复策略一起上 |
| `admission_gate` | 进入组合的最低门槛 |

这张卡的好处是很直接：一个策略即使不稳定，也可能有用；只要它在特定状态下非常强，并且能识别这个状态，就可以作为进攻袖珍策略。

## 5. 互补性比单策略 Sharpe 更重要

组合时优先看这些指标：

| 指标 | 解释 |
|---|---|
| 日/周收益相关性 | 两个策略是否同涨同跌 |
| co-drawdown | 是否经常一起回撤 |
| conditional return | A 策略亏损期，B 策略是否赚钱或少亏 |
| exposure overlap | 行业、市值、beta、风格暴露是否重复 |
| holding overlap | 持仓股票是否重复 |
| turnover overlap | 是否同时高换手，导致成本集中 |
| capacity overlap | 是否都挤在小市值/低流动性 |
| regime contribution | 每类市场状态下谁负责赚钱 |

一个比较实用的组合验收条件：

1. 单策略可以有明显缺点，但缺点要能命名。
2. 策略之间收益相关性最好低于 0.5。
3. A 的回撤期，B 至少不能显著同向大亏。
4. 组合后最大回撤下降，或同等回撤下收益提高。
5. 组合不是靠单一年份贡献绝大多数收益。

## 6. 推荐组合框架

### 6.1 稳定底仓，40%-50%

来源：

- quality/value/basics/risk/lowvol
- v2 周级 family scorer
- v3 fundamental factors

角色：

- 不要求很性感，要求容量、稳定、低换手。
- 用来承接大部分资金，降低整体回撤。

缺点：

- 进攻不足。
- 小盘强趋势或题材行情里可能跑输。

### 6.2 beta+alpha 进攻，20%-30%

来源：

- industry / macro_beta / limit_hot / market regime 找 beta
- momentum / emotion / money_flow / v4 consensus 找个股 alpha
- 可参考当前 qsearch 的 E5c 思路：先 beta gate，再 alpha 选股

角色：

- 市场或行业热的时候加速赚钱。
- 不追求全时期有效，关键是“有用的时候超额明显”。

缺点：

- regime 判断错会亏。
- 可能经常空仓或仓位很低。
- 容量通常不如底仓。

### 6.3 D1/D3 短打事件，5%-15%

来源：

- money_flow、northbound、LHB、涨停生态、intraday、news、candlestick

角色：

- 做高弹性补充。
- 特别适合捕捉局部短线行情。

缺点：

- 成本和滑点敏感。
- 样本稀疏，容易选不出股。
- 容量低，实盘体验会抖。

### 6.4 非线性 residual，10%-20%

来源：

- `ml/v2/synthesis/residual_overlay.py`
- LightGBM/GBDT 只拟合线性家族模型解释不了的残差

角色：

- 不替代主模型，只做边际增强。
- 适合发现交互项，例如“低波 + 行业热 + 资金流修复”。

缺点：

- 过拟合风险高。
- 必须限制 eta，并要求 OOS IR 提升、bootstrap 支持、换手增幅可控。

### 6.5 防守/gate，动态 0%-20%

来源：

- risk、volatility、macro、market breadth、limit_hot 退潮状态
- `regime_overlay.py`

角色：

- 减少旧 alpha 失效期亏损。
- 不是为了单独赚钱，而是控制组合暴露。

缺点：

- 可能错过反弹。
- gate 太强会让 ML 陪跑，所以需要 rule budget。

## 7. 对 analysis_v2 的具体改造建议

### 7.1 保留现有 9 大经济家族，但新增“组合角色标签”

建议在 `family_map.py` 外面另建一层 metadata，不要改动原始 family map：

| 标签 | 解释 |
|---|---|
| `source_family` | basics/emotion/growth/... |
| `alpha_role` | value/quality/momentum/reversal/flow/event/risk/beta |
| `portfolio_role` | core/attack/event/defense/gate/residual |
| `native_horizon` | D1/D3/D5/W/M |
| `capacity_bucket` | high/medium/low |
| `cost_sensitivity` | low/medium/high |
| `failure_mode` | 追高、接刀、拥挤、流动性、财报滞后、情绪退潮等 |

### 7.2 v2/v3/v4 应该按策略角色重命名

当前版本号分类不利于研究理解。建议逻辑上重命名为：

| 当前模块 | 研究命名 |
|---|---|
| v2 weekly scorer | `weekly_cross_family_core` |
| v3 daily ML+Rule | `daily_ml_ranker_with_rules` |
| v4 combined strategy | `weekly_daily_consensus_attack` |
| residual overlay | `nonlinear_residual_booster` |
| regime overlay | `soft_exposure_gate` |
| rule library | `rule_seed_and_filter_bank` |

### 7.3 不要直接全因子大模型

更推荐：

1. 先每个家族内部做 OOS family score。
2. 再用 `cross_family.py` 做家族之间的低自由度合成。
3. 最后 residual overlay 只吃残差，且 eta 很小。

这样比“393 个因子一起喂 LightGBM”更容易知道收益来自哪里，也更容易做组合互补。

## 8. 快速研究路线

### 阶段 A：因子库存与标签

输出：

- 因子列表
- 所属 source family
- 组合角色
- native horizon
- coverage、缺失率、更新频率
- 是否可交易

优先验证：

- emotion / momentum / technical 的 D1/D3
- quality / value / lowvol 的 weekly
- industry / macro_beta 的 beta gate

### 阶段 B：家族级有效性

不要先挑 300 个单因子。先验证每个家族的合成分数：

- Rank IC：D1/D3/D5/weekly
- 分年稳定性：2021-2023 / 2024 / 2025-2026
- 分市场状态：上涨、震荡、下跌、情绪扩散、情绪退潮
- 和现有 qsearch 因子/F7/F15/S8/E5c 的相关性

### 阶段 C：策略卡

每个候选策略只做极简版本：

- top 20/30/50
- 等权或分数权重
- 固定持有 D3/weekly
- 成本压测
- 输出 Strategy Card

### 阶段 D：互补性矩阵

对所有策略收益序列计算：

- return correlation
- co-drawdown
- A 回撤期 B 的表现
- 持仓重叠
- 行业/市值/beta 暴露重叠
- 成本和换手叠加

目标不是找到“单个完美策略”，而是找到 4-6 个缺点不同、赚钱时期不同的策略。

### 阶段 E：组合入选规则

建议分三档：

| 档位 | 标准 |
|---|---|
| Promote | 单独有效，或能显著改善组合回撤/收益 |
| Sleeve | 单独一般，但在特定 regime 强，适合小权重 |
| Reject | OOS 失效、和已有策略高度重复、或成本后无意义 |

## 9. 第一批最值得看的方向

1. **周级 core**：v2 family scorer + quality/value/risk，做底仓。
2. **日级 attack**：v3 price_volume + emotion/money_flow，做 D3 进攻。
3. **共识 attack**：v4 weekly+daily 双阈值，适合强信号但会选不出股。
4. **beta gate**：industry/macro_beta/limit_hot，先判断板块/市场状态。
5. **event sleeve**：events/news/intraday/candlestick，只做小权重。
6. **residual booster**：只在 OOS 明确提升时开启，不作为主模型。

## 10. 通俗结论

`analysis_v2` 里有用的不是某一个神奇因子，而是一套“因子家族 + ML 打分 + 规则过滤 + 组合/overlay”的骨架。

最可行的策略形态大概率不是全市场每天都赚钱，而是：

- 平时用质量/低波/估值做底仓；
- 行业或市场热的时候，用 beta gate 打开进攻仓；
- 个股层面再用日级 ML、资金流、动量、技术形态找机会；
- 事件和短打只给小仓位；
- residual ML 只补线性模型没抓到的那一点，不让它主导组合。

这条路线的缺点也很明确：会复杂、会有空仓、部分策略容量低、短周期成本敏感、v2/v3 的历史验证还不够长。但它比单纯“多因子堆模型”更可信，因为每个策略都有自己的用途、缺点和适用场景。

