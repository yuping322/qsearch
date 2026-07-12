# 短周期进攻策略准入系统方案

## 0. 项目文件索引

这个目录是短周期进攻策略准入系统的独立方案包。

核心文件：

| 文件 | 作用 |
|---|---|
| [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md) | 项目文件结构、阶段产物、目录职责 |
| [ARCHITECTURE.md](ARCHITECTURE.md) | 系统架构图、数据流、模块边界 |
| [TECHNICAL_DESIGN.md](TECHNICAL_DESIGN.md) | 详细技术设计，后续开发按这份落地 |
| [SUB_RESEARCH_GUIDE.md](SUB_RESEARCH_GUIDE.md) | 并行子调研要求、统一输出格式、提示词约束 |
| [ANALYSIS_V2_REUSE_MAP.md](ANALYSIS_V2_REUSE_MAP.md) | `/Users/yuping/Downloads/git/analysis_v2` 可复用组件映射 |
| [CURRENT_STATE.md](CURRENT_STATE.md) | 当前程序真实完成度、结果可信边界和已知技术债 |
| [MIGRATION_PLAN.md](MIGRATION_PLAN.md) | 把现有单脚本和研究成果迁入正式包的逐函数计划 |
| [sub_research/jk2bt_strategy_inventory.md](sub_research/jk2bt_strategy_inventory.md) | `jk2bt-main/strategies` 策略接入盘点 |
| [schema/](schema/) | strategy、signal、daily PnL、终审和子调研交付契约 |
| [strategy_cards/](strategy_cards/) | 四个现有策略的正式登记卡，不是示例配置 |
| [config/admission.example.yaml](config/admission.example.yaml) | Admission 模式配置示例 |

建议阅读顺序：

```text
README
  -> PROJECT_STRUCTURE
  -> ARCHITECTURE
  -> TECHNICAL_DESIGN
  -> SUB_RESEARCH_GUIDE
  -> ANALYSIS_V2_REUSE_MAP
  -> CURRENT_STATE
  -> MIGRATION_PLAN
  -> sub_research/jk2bt_strategy_inventory
```

当前定位：

```text
README = 目标和原则
PROJECT_STRUCTURE = 这个项目包以后怎么组织
ARCHITECTURE = 系统长什么样
TECHNICAL_DESIGN = 程序怎么写
SUB_RESEARCH_GUIDE = 多个子调研怎么并行
ANALYSIS_V2_REUSE_MAP = 哪些已有代码能复用
CURRENT_STATE = 今天已经能跑什么、哪些结果还不能信
MIGRATION_PLAN = 下一步具体移动哪些代码、怎么保持结果不变
jk2bt_strategy_inventory = 外部策略库如何拆成候选 strategy card 和子调研
```

## 0.1 当前基线（2026-07-12）

当前可运行入口是 `scripts/short_alpha_review.py`。最近一次完整运行已生成：

```text
output/short_alpha_review/latest/
  signal_board.parquet
  strategy_daily.parquet
  single_strategy_board.csv
  yearly_board.csv
  cost_sensitivity.csv
  capacity_board.csv
  pnl_correlation_matrix.csv
  drawdown_correlation_matrix.csv
  crash_day_overlap_matrix.csv
  holding_overlap_matrix.csv
  combo_board.csv
  marginal_contribution.csv
  decision_table.csv
  decision_memo.md
```

本次基线共接入 4 个策略、3,139 条策略日记录和 240,062 条信号记录。当前结论只能解释为研究基线：

| 策略 | 当前标签 | 可以相信的部分 | 还不能相信的部分 |
|---|---|---|---|
| `e5c` | Core（待真实执行） | 因子信号可重建、覆盖长 | 当前是 close-to-close D10 proxy，成本后结果不可作实盘结论 |
| `industry_heat` | Window | 已有非重叠 D3 信号与日收益、当前候选最强 | 真实重叠持仓、开盘可买性、弱期仍需终审 |
| `moneyflow_repair` | Reject（当前版本） | 当前统一重建版本成本后不通过 | 不能把“这个实现失败”扩大为“资金修复逻辑永远失败” |
| `lhb_overlay` | Watch | 机构买入/净买入事件有研究价值 | 使用供应商事件后收益，不是 T+1 真实交易收益 |

详细证据和字段差距见 [CURRENT_STATE.md](CURRENT_STATE.md)。

## 0.2 代码和策略卡的关系

`strategy_cards/*.yaml` 不是策略代码。它描述策略身份、公式、版本、数据、执行假设、缺点和准入状态，相当于策略的“身份证和合同”。

正式策略代码最终位于：

```text
src/short_alpha_admission/strategies/
```

探索中的代码位于：

```text
research/workstreams/{task_id}/
```

四个现有策略都要迁入正式代码目录，因为它们是第一批基线，即使 `moneyflow_repair` 当前是 Reject，也需要保留可复现实现。迁移的是信号构造和必要 adapter，不是把所有历史脚本原样复制进来。

## 1. 目标定位

这个目录用于承载一个独立目标：

> 构建短周期进攻策略准入系统，把 E5c、行业热度、资金流修复、LHB overlay，以及后续挖掘出的所有短周期策略，统一放进同一套评审、过滤、组合和上线纪律里。

它不是新的因子挖掘器，也不是新的大回测框架。

它的核心价值是：

- 不再追求单个全天候神因子；
- 接受每个短周期策略都有缺点；
- 只允许缺点清楚、收益窗口锋利、与现有策略低共振的策略进入组合；
- 把“研究上看起来有效”升级为“可准入、可试跑、可降级、可剔除”。

最终形态应该是：

```text
候选策略
  -> strategy_card 先验登记
  -> unified_signal_schema
  -> execution / tradability filter
  -> daily portfolio pnl
  -> single strategy review
  -> gate review
  -> correlation / crash / holding overlap
  -> style attribution
  -> combo marginal contribution
  -> Core / Window / Overlay / Watch / Reject
  -> paper / small live / scale / degrade / kill
```

## 2. 为什么要独立出来

当前仓库已经有很多研究脚本和产物：

- `scripts/short_alpha_review.py`
- `output/short_alpha_review/latest/`
- `scripts/d1d3_alpha_poc.py`
- `scripts/industry_heat_research.py`
- `scripts/moneyflow_*`
- `analysis_v2` 里的因子缓存、回测、归因、timing 组件

但这些更像研究流水线。

这个目录要解决的是另一件事：

> 给短周期进攻策略建立统一准入制度。

也就是说，后续不管策略来自哪里，都必须先进入这套制度，而不是各自拿一份漂亮回测说服人。

## 3. 当前第一版接入对象

第一批策略只保留四类。

| strategy_id | 定位 | 当前角色 | 当前证据 | 当前问题 |
|---|---|---|---|---|
| `e5c` | 中短周期底座 | Core | 历史资料最完整，已有推荐配置 | 需要真实执行终审，proxy 成本后偏弱 |
| `industry_heat` | 热板块 beta + 内部 alpha | Window / Core候选 | focused D3 当前最强 | 选股少、回撤深、退潮失效 |
| `moneyflow_repair` | 错杀修复 | Window候选 | 结构化资金流有候选 | 当前统一重建口径成本后不过关 |
| `lhb_overlay` | 事件增强 | Overlay / Watch | inst_buy、net_buy_pos 事件有效 | 样本稀疏，当前仍是事件后收益口径 |

阶段性判断：

- `E5c` 保留为主线，但必须补真实执行口径；
- `industry_heat` 是当前最值得继续打磨的短周期进攻窗口；
- `moneyflow_repair` 不能因为旧 JSON 好看就直接 Promote，必须在统一口径下重做；
- `LHB` 只能做 overlay，不做独立主策略。

## 4. 系统边界

### 做什么

- 统一策略信号格式；
- 统一 daily PnL 口径；
- 统一成本、可成交性、容量、回撤、同亏日、持仓重叠评审；
- 统一策略准入标签；
- 记录策略被试过多少版本，防止框架级过拟合；
- 建立上线后的降级和剔除规则。

### 不做什么

- 不负责自动生成 alpha；
- 不负责把所有长期质量、低波、红利、价值策略纳入主目标；
- 不把漂亮回测自动视为实盘可用；
- 不在第一阶段追求复杂组合优化。

## 5. 核心原则

### 5.1 先验登记，后验评审

每个策略进入终审前，必须有 `strategy_card`。

不能先跑出结果，再解释为什么有效。

`strategy_card` 至少包含：

| 字段 | 说明 |
|---|---|
| `strategy_id` | 唯一 ID |
| `hypothesis` | 经济逻辑 |
| `role` | Core / Window / Overlay |
| `expected_regime` | 预期适用市场状态 |
| `expected_defects` | 预期缺点 |
| `forbidden_use` | 禁用场景 |
| `data_sources` | 数据来源 |
| `known_time` | 数据可知时间 |
| `search_count` | 同方向试验版本数 |
| `owner_notes` | 人工备注 |

### 5.2 缺点不是问题，未知缺点才是问题

短周期进攻策略允许有缺点：

- 容量小；
- 成本敏感；
- 经常选不满；
- 弱期反向；
- 退潮失效；
- 只在少数窗口爆发；
- 样本稀疏；
- 换手高。

但缺点必须写清楚，并体现在仓位和准入标签里。

### 5.3 组合边际贡献优先于单策略好看

单策略 Sharpe 高，不代表能进入组合。

准入时优先问：

- 加入组合后 Sharpe 是否提升；
- 最大回撤是否下降或不明显恶化；
- 大亏日是否没有明显增加；
- 是否补了已有策略的弱期；
- 是否只是复制已有策略的风险暴露。

### 5.4 同亏日比普通相关更重要

普通收益相关低，不代表真正分散。

必须看：

- `pnl_corr`
- `drawdown_corr`
- `same_crash_day_ratio`
- `market_down_10pct_corr`
- `position_jaccard`
- `weight_overlap`

尤其要看压力期是否一起亏。

## 6. 统一信号 Schema

所有策略必须输出统一信号表。

建议表名：

```text
signal_board
```

字段：

| 字段 | 类型 | 说明 |
|---|---|---|
| `trade_date` | date | 信号日 T |
| `stock_code` | string | 统一股票代码 |
| `strategy_id` | string | 策略 ID |
| `strategy_name` | string | 策略名称 |
| `signal_type` | string | core / window / overlay / gate |
| `score_raw` | float | 原始分数 |
| `score` | float | 标准化分数 |
| `rank_pct` | float | 当日排名百分位 |
| `side` | string | long / short |
| `hold_days` | int | 目标持有期 |
| `target_weight` | float | 策略内目标权重 |
| `beta_tag` | string | beta/gate 标签 |
| `alpha_tag` | string | alpha 逻辑标签 |
| `capacity_tag` | string | small / medium / large |
| `defect_tags` | string | 缺点标签 |
| `known_time` | string | T close / after close / next morning |
| `entry_assumption` | string | next_open / next_vwap / next_close |
| `source_quality` | string | proxy / validated / live |

第一版 `scripts/short_alpha_review.py` 已经有基础 schema。

下一轮要补的是：

```text
entry_assumption
open_gap
is_limit_open
can_enter
fill_ratio
raw_ret
tradable_ret
tradable_decay
```

## 7. 统一 Daily PnL

混合 D1 / D3 / D5 / D10 时，所有策略必须统一成 daily portfolio PnL。

不能直接拿单次信号收益算相关性。

需要区分：

| 口径 | 说明 |
|---|---|
| `signal_return` | 单次信号持有期收益 |
| `tranche_return` | 一批仓位收益 |
| `daily_strategy_return` | 策略每日真实收益 |
| `daily_strategy_excess` | 策略每日真实超额 |
| `capital_usage` | 策略资金占用 |
| `active_positions` | 活跃持仓数 |

D10 策略如果每天开仓，应理解为同时活着 10 批仓位。

组合层只能用：

```text
daily_strategy_return
daily_strategy_excess
```

来算 Sharpe、回撤、相关性和组合边际贡献。

## 8. 可成交性过滤

A 股短周期策略最大的风险之一不是 bp 成本，而是买不进去。

统一执行层必须加入：

| 检查 | 说明 |
|---|---|
| `limit_open_filter` | T+1 一字涨停或接近涨停不可买 |
| `open_gap_filter` | T+1 开盘涨幅过高则降权或剔除 |
| `amount_capacity_filter` | 单票买入不超过成交额 x% |
| `suspension_filter` | 停牌不可交易 |
| `st_filter` | ST 剔除或单独标记 |
| `new_stock_filter` | 新股过滤 |

终审表必须输出：

```text
raw_return
tradable_return
tradable_decay = 1 - tradable_return / raw_return
```

如果 `tradable_decay > 50%`，策略原则上降级。

## 9. Holdout / Lockbox 制度

框架本身会过拟合。

每评审一个新策略，其实都是对同一段历史多做一次选择。

所以需要把数据拆成：

```text
research period
validation period
lockbox period
```

建议第一版：

```text
2021-2023: research
2024: validation
2025-2026: lockbox
```

如果 2025-2026 已经被大量看过，则改成：

```text
2021-2024: research
2025: validation
2026: lockbox
```

策略报告必须同时输出：

| 字段 | 说明 |
|---|---|
| `research_result` | 研究期表现 |
| `validation_result` | 验证期表现 |
| `lockbox_result` | 锁箱期表现 |
| `lockbox_pass` | 是否过锁箱 |

锁箱期原则：

- 只能看一次；
- 看过后不能再调参；
- 如果调参，必须重新定义新一轮 lockbox。

## 10. Gate 单独评审

短周期进攻策略经常是：

```text
策略本体 + gate 开关
```

gate 最容易过拟合，所以 gate 也必须单独评审。

每个 gate 输出：

| 指标 | 说明 |
|---|---|
| `gate_on_days` | 打开天数 |
| `gate_off_days` | 关闭天数 |
| `on_return` | 打开时收益 |
| `off_return` | 关闭时收益 |
| `on_minus_off` | gate 区分度 |
| `hit_rate` | 打开后赚钱比例 |
| `false_positive_rate` | 打开但亏钱 |
| `false_negative_rate` | 关闭但赚钱 |
| `yearly_on_minus_off` | 分年 gate 效果 |

准入规则：

- gate 不能只在单一年份有效；
- gate 打开日不能过少到无法判断；
- gate 本身必须有经济逻辑；
- gate 修改次数要计入 `search_count`。

## 11. 风格归因

短周期进攻策略可能赚的是：

- 小市值；
- 高波动；
- 高换手；
- 行业 beta；
- 题材 beta；
- 低价股；
- 流动性风险。

这不一定是坏事，但必须知道。

终审表应加：

| 指标 | 说明 |
|---|---|
| `size_exposure` | 市值暴露 |
| `volatility_exposure` | 波动暴露 |
| `turnover_exposure` | 换手暴露 |
| `industry_concentration` | 行业集中 |
| `style_neutral_return` | 风格中性后收益 |
| `style_neutral_sharpe` | 风格中性后 Sharpe |

如果中性化后收益消失，策略仍可保留，但定位要从 alpha 改成：

```text
beta timing / style timing / event beta
```

## 12. 六张终审表升级版

### 12.1 单策略终审表

```text
single_strategy_board
```

必须包含：

- gross return
- net return
- tradable return
- excess return
- Sharpe
- max drawdown
- win rate
- turnover
- active days
- empty day ratio
- capacity
- style neutral return

### 12.2 分阶段/分年表

```text
period_yearly_board
```

必须包含：

- research
- validation
- lockbox
- yearly 2021-2026

### 12.3 成本与执行敏感表

```text
execution_cost_board
```

维度：

- 0bp
- 10bp
- 15bp
- 30bp
- next open
- next VWAP
- next close
- tradable filtered

### 12.4 相关与同亏表

```text
overlap_risk_board
```

包含：

- pnl correlation
- drawdown correlation
- same crash day ratio
- market down 10% correlation
- holding Jaccard
- weight overlap

### 12.5 Gate 评审表

```text
gate_review_board
```

包含 gate on/off 的收益差和错误率。

### 12.6 组合边际贡献表

```text
combo_marginal_board
```

逐个加入策略，观察：

- delta Sharpe
- delta return
- delta max drawdown
- delta crash overlap
- delta capacity usage

## 13. 策略准入标签

最终只允许这些标签：

| 标签 | 含义 |
|---|---|
| `Core` | 可成为主进攻组件 |
| `Window` | 窗口型策略，状态对时进攻 |
| `Overlay` | 事件增强，不独立大仓位 |
| `Watch` | 逻辑有价值，但证据不足 |
| `Reject` | 不进入策略库 |
| `Retired` | 曾经可用，已失效 |

准入不是永久的。

任何策略上线后都可能从：

```text
Core -> Window -> Watch -> Retired
```

或者直接：

```text
Window -> Reject
```

## 14. 上线生命周期

准入后也不能直接实盘放大。

生命周期：

```text
Research
  -> Paper Trading
  -> Shadow Live
  -> Small Capital
  -> Scale
  -> Degrade
  -> Kill / Retired
```

### Paper Trading

要求：

- 至少 1-3 个月；
- 每日记录信号、可成交性、预期收益；
- 不允许再改历史参数。

### Shadow Live

要求：

- 模拟实盘下单；
- 记录成交率；
- 记录滑点；
- 对比回测预期。

### Small Capital

要求：

- 小仓位；
- 检查真实冲击成本；
- 检查实际 fill ratio。

### Scale

要求：

- 容量验证通过；
- rolling live 表现没有显著低于回测；
- 组合风险没有集中。

### Degrade / Kill

触发条件：

- rolling 3/6 个月表现低于历史 10% 分位；
- 实盘滑点显著高于预期；
- fill ratio 长期不达标；
- 原经济逻辑失效；
- 与其他策略同亏显著上升。

## 15. 第一阶段开发路线

### Phase 1：Schema 与 E5c 全流程

目标：

- 固化 `strategy_card`；
- 固化 `signal_board`；
- 固化 `daily_strategy_return`；
- 用 E5c 一个策略完整跑通。

产物：

```text
strategy_cards/e5c.yaml
schema/signal_schema.md
schema/daily_pnl_schema.md
review/e5c_first_full_review.md
```

### Phase 2：可成交性过滤

目标：

- 加入 T+1 open gap；
- 加入一字板/涨停不可买；
- 加入成交额限量；
- 输出 raw vs tradable。

产物：

```text
execution/tradability_rules.md
execution/tradable_return_board.csv
```

### Phase 3：四策略统一终审

目标：

- E5c；
- industry_heat；
- moneyflow_repair；
- LHB overlay；
- 全部进入同一口径。

产物：

```text
review/single_strategy_board.csv
review/overlap_risk_board.csv
review/combo_marginal_board.csv
review/decision_memo.md
```

### Phase 4：Gate 评审

目标：

- 行业热度 gate；
- 情绪扩散 gate；
- 资金修复 gate；
- 市场风险 gate。

产物：

```text
gates/gate_review_board.csv
gates/gate_decision_memo.md
```

### Phase 5：上线纪律

目标：

- paper trading；
- shadow live；
- degrade / kill 规则；
- live decay monitor。

产物：

```text
live/paper_trading_protocol.md
live/decay_monitor_rules.md
live/strategy_lifecycle.md
```

## 16. 第一版通过标准

### Core

必须满足：

- 成本后仍为正；
- 可成交过滤后不崩；
- daily PnL 有稳定样本；
- 不是单一年份贡献；
- 加入组合后提升 Sharpe 或降低回撤；
- 容量至少 medium；
- lockbox 不反向。

### Window

必须满足：

- 非全天候可以接受；
- gate on 明显优于 gate off；
- 强窗口收益足够厚；
- 与 Core 的同亏日不高；
- 成本后仍保留一部分收益。

### Overlay

必须满足：

- 单独不要求强；
- 叠加已有信号能提高胜率或收益；
- 样本稀疏必须小仓位；
- 不能显著增加 crash overlap。

### Reject

任一触发即可：

- 成本后完全消失；
- 可成交过滤后收益消失；
- lockbox 反向；
- gate 只靠事后调参；
- 与已有策略高度重叠但更差；
- 数据 known_time 不可信。

## 17. 当前最大风险

按重要性排序：

1. 框架级过拟合；
2. 可成交性缺失；
3. gate 规则事后优化；
4. 混合持有期资金会计不清；
5. LHB / 资金流 point-in-time 问题；
6. 风格暴露伪装成 alpha；
7. 上线后没有退出纪律。

## 18. 当前最该做的下一步

不要继续扩很多策略。

下一步只做三件事：

1. 把 `strategy_card` 和 `signal_board` schema 固化；
2. 用 E5c 跑通一条完整准入链路；
3. 把可成交性过滤接进 `scripts/short_alpha_review.py`。

等这三件事完成，再批量接：

- industry_heat；
- moneyflow_repair；
- LHB overlay；
- 新挖出来的情绪/事件/资金窗口策略。

## 19. 一句话结论

这套系统的目标不是证明某个策略完美，而是防止不该进实盘的策略混进去，同时让有明显缺点但互补的进攻策略，以小仓位、窗口化、可降级的方式进入组合。

如果能严格执行：

```text
先验登记
holdout 锁箱
可成交过滤
gate 单独评审
daily PnL 统一
组合边际贡献
上线后衰减监控
```

那么它就能从“研究评审表”升级成真正的短周期进攻策略准入制度。
