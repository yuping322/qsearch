# 并行子调研要求与提示词约束

## 0. 怎么使用这份文档

这是一份子任务交付协议。把某个 Task 的业务提示词、对应 strategy card、统一 schema 和独立输出目录交给执行者；完成后，主框架应能通过 `ExternalSignalAdapter` 直接读取，不需要人工重新整理列名或重写收益。

开工前复制 `sub_research/TASK_TEMPLATE.md` 到 `workstreams/{task_id}/TASK.md`，完成后按 `sub_research/INTEGRATION_CHECKLIST.md` 自检。唯一允许写入的运行目录是：

```text
output/short_alpha_review/sub_research/{task_id}/{run_id}/
```

任务负责人必须收到完整输入包：

| 输入 | 内容 |
|---|---|
| `TASK.md` | 固定问题、允许改动范围、命令、验收项 |
| `strategy_card.yaml` | 逻辑、版本、已知时间、缺点、禁用场景 |
| `admission_config.yaml` | 日期切分、成本、股票池、执行模型 |
| `input_manifest.json` | 输入文件、hash/mtime、producer |
| schema | signal/daily pnl/research delivery 版本 |
| baseline | 当前主框架对该策略的指标和主键摘要 |

缺少任一必需 artifact 的任务视为未交付，不能进入主终审。

## 1. 为什么要并行子调研

短周期进攻策略准入系统有几类问题可以并行推进：

- 可成交性；
- gate 规则；
- 风格归因；
- point-in-time；
- 混合持有期资金会计；
- LHB 事件增强；
- 资金流修复；
- 行业热度扩散；
- E5c 真实执行。

这些问题相互关联，但不需要串行等待。

原则：

> 子调研可以并行，但输出必须统一格式，不能各说各话。

## 2. 子调研统一输出格式

每个子调研必须输出一份 `research_card`。

格式：

```text
# Research Card: {topic}

## Question
要回答的问题。

## Hypothesis
先验假设，不能看完结果再写。

## Data Used
用到的数据、路径、known_time。

## Method
方法和口径。

## Metrics
要看的指标。

## Results
结果，必须分 research / validation / lockbox。

## Failure Modes
可能哪里是假的。

## Decision
Promote / Watch / Reject。

## Integration Contract
如果 Promote，如何接入主系统，需要新增哪些字段。
```

Markdown 不是完整交付。策略型调研必须同时产出：

```text
research_card.yaml
strategy_card.yaml
input_manifest.json
signal_board.parquet
signal_rejections.parquet
daily_pnl.parquet
metrics.json
yearly_board.csv
cost_board.csv
tradability_board.csv
integration_manifest.json
decision_memo.md
```

组件型调研可用对应组件输出替代 `signal_board/daily_pnl`，但必须在 manifest 声明 artifact type 和 schema version。

## 3. 子调研禁止事项

所有子调研都必须遵守：

- 不允许只报最优结果；
- 不允许调参后再定义假设；
- 不允许只看全样本；
- 不允许跳过成本和可成交性；
- 不允许把 proxy 说成实盘口径；
- 不允许改主 runner 来适配一个候选；
- 不允许删除失败版本；
- 不允许忽略 `search_count`。

## 4. 并行调研任务清单

本节每个任务列出的“准入输出”是该任务额外的业务产物，不替代第 2 节的通用 artifact bundle。比如 Task D 除了 `lhb_pit_report.md`，仍必须交付统一名称的 `signal_board.parquet`、`daily_pnl.parquet` 和 `integration_manifest.json`。

### Task A：E5c 真实执行口径

目标：

- 把 E5c 从 proxy 升级为真实 daily PnL；
- 检查 D3/D5/D10；
- 加入 T+1 open / VWAP / close；
- 加入可成交过滤。

提示词：

```text
你负责 E5c 真实执行终审。
不要重新挖因子，不要调参。
只做现有 E5c 配置的执行口径复核：
1. 读取 E5c 当前推荐配置；
2. 生成统一 signal_board；
3. 计算 T+1 open/VWAP/close 进入，D3/D5/D10 持有；
4. 加入 open gap、limit open、amount participation 过滤；
5. 输出 raw vs tradable；
6. 分 research/validation/lockbox；
7. 判断 E5c 是否仍可作为 Core。
必须记录所有假设和不可实现的数据缺口。
```

准入输出：

```text
e5c_execution_review.md
e5c_signal_board.parquet
e5c_daily_pnl.parquet
e5c_tradability_board.csv
```

### Task B：可成交性与容量模型

目标：

- 给所有短周期策略建立统一交易过滤；
- 不是 bp 成本，而是能否买到。

提示词：

```text
你负责 A 股短周期策略可成交性模型。
重点不是优化收益，而是识别回测里买不到的收益。
请定义并验证：
1. T+1 一字涨停/跌停过滤；
2. T+1 open gap 过滤；
3. 单票成交额 participation limit；
4. 停牌/ST/新股过滤；
5. raw return vs tradable return；
6. tradable decay 降级规则。
优先复用 qsearch data/stocks、stk_limit、daily_basic。
如果需要 analysis_v2 的 market_impact/execution，只做桥接建议，不强依赖。
```

准入输出：

```text
tradability_rules.md
tradability_schema.md
tradability_filter_report.csv
```

### Task C：Gate 单独评审

目标：

- 行业热度 gate、情绪 gate、资金修复 gate、市场风险 gate 单独评审。

提示词：

```text
你负责 gate 规则终审。
不要评审策略收益本身，只评审 gate 是否真的能区分有效窗口。
每个 gate 必须输出：
1. gate_on_days / gate_off_days；
2. on_return / off_return；
3. on_minus_off；
4. hit_rate；
5. false_positive_rate；
6. false_negative_rate；
7. 分年表现；
8. lockbox 表现。
必须指出 gate 是否存在事后优化嫌疑。
```

准入输出：

```text
gate_review_board.csv
gate_decision_memo.md
```

### Task D：LHB point-in-time 与事件执行

目标：

- 把 LHB 从 vendor 事件后收益升级为 T+1 可执行事件策略。

提示词：

```text
你负责 LHB 事件增强的 point-in-time 复核。
不要把 vendor 上榜后收益直接当实盘收益。
请完成：
1. 梳理 LHB 数据字段、发布时间、known_time；
2. 区分 inst_buy、net_buy_pos、reason_group；
3. 生成 T 日盘后 signal_board；
4. 用 T+1 open/VWAP/close 计算执行收益；
5. 加入可成交过滤；
6. 输出作为 overlay 叠加 E5c/industry_heat 后的边际贡献；
7. 判断是否 Promote 为 Overlay。
```

准入输出：

```text
lhb_pit_report.md
lhb_event_signal_board.parquet
lhb_overlay_contribution.csv
```

### Task E：资金流修复重建

目标：

- 重新验证 `flow_stable_value_turn`；
- 区分旧 JSON 结果和统一执行口径结果。

提示词：

```text
你负责 moneyflow repair 终审。
不要只引用旧 multi_direction_mining JSON。
请按统一口径重建：
1. flow_stable_value_turn；
2. flow_calm_flow_turn；
3. flow_netmf_tech；
4. pure price repair baseline；
5. T+1 execution；
6. costs and tradability；
7. 与 E5c/industry_heat 的同亏日、持仓重叠；
8. 判断是否 Window / Watch / Reject。
必须说明 moneyflow 数据覆盖和 point-in-time 问题。
```

准入输出：

```text
moneyflow_repair_review.md
moneyflow_signal_board.parquet
moneyflow_overlap_board.csv
```

### Task F：风格归因与中性化

目标：

- 判断短周期收益到底是 alpha，还是小票/高波/高换手 beta。

提示词：

```text
你负责风格归因。
不要否定风格暴露，但必须识别收益来源。
请对每个策略输出：
1. size exposure；
2. volatility exposure；
3. turnover exposure；
4. industry concentration；
5. style neutral return；
6. style neutral Sharpe；
7. neutralization 后准入标签是否变化。
优先参考 analysis_v2/evaluation/neutralization.py 和 backtesting/attribution.py。
```

准入输出：

```text
style_attribution_board.csv
style_neutral_decision_memo.md
```

### Task G：混合持有期资金会计

目标：

- D1/D3/D10 混合策略统一 daily portfolio PnL。

提示词：

```text
你负责混合持有期资金会计。
请不要用单次 signal return 直接算组合相关性。
定义并实现/验证：
1. signal_return；
2. tranche_return；
3. daily_strategy_return；
4. capital_usage；
5. overlapping active tranches；
6. D10 每天开仓时的资金分摊；
7. E5c D10 与行业热度 D3 的组合 PnL。
输出可以直接接入主 review runner 的 schema。
```

准入输出：

```text
portfolio_accounting_schema.md
daily_pnl_builder_review.md
```

### Task H：框架级过拟合与失败库

目标：

- 记录尝试过多少策略；
- 用失败版本修正通过率。

提示词：

```text
你负责框架级过拟合控制。
请设计：
1. strategy search_count；
2. rejected candidate registry；
3. DSR/PBO/FDR 惩罚；
4. failure_kb；
5. lockbox 使用制度；
6. 如果一个方向试了 100 个版本，只通过 1 个，如何调整置信度。
优先参考 analysis_v2/evaluation/overfitting.py 和 fdr.py。
```

准入输出：

```text
overfitting_control_design.md
failure_registry_schema.md
```

### Task I：jk2bt 策略接入盘点

目标：

- 把 `/Users/yuping/Downloads/git/jk2bt-main/strategies` 拆成可登记的候选策略簇；
- 不验证收益，只判断能否进入 `strategy_card`、`signal_board` 或子调研；
- 给第一批候选登记顺序。

提示词：

```text
你负责 jk2bt 策略库接入盘点。
不要跑回测，不要相信标题收益。
只做结构化梳理：
1. 统计文件类型和策略主题；
2. 按 D/R/E/A/T/I/X/F 策略簇分类；
3. 给每个簇定义同亏模式、进攻窗口和亏损窗口；
4. 找出第一批 10-15 个最值得登记的 strategy_card；
5. 标出哪些策略可直接生成日频 signal_board，哪些需要分钟/竞价/tick/外部数据；
6. 标出 schema 需要新增的字段；
7. 输出接入优先级和子调研拆分。
所有策略状态默认 external_unverified。
```

准入输出：

```text
jk2bt_strategy_inventory.md
jk2bt_first_batch_cards.todo.yaml
schema_change_notes.md
```

### Task J：打板/竞价真实成交链

目标：

- 专门处理首板低开、弱转强、连板龙头、龙虎榜首板/二板这类 D 簇策略；
- 先回答能不能真实成交，再看收益。

提示词：

```text
你负责 D 簇打板/竞价真实成交链调研。
不要先优化选股公式。
请从 jk2bt D 簇候选中选 3 个代表：
1. 首板低开；
2. 连板龙头；
3. 龙虎榜首板/二板。
逐个拆出 known_time、decision_time、entry_time、exit_time。
检查哪些需要 T+1 开盘、9:26 竞价、盘中排板、午盘/尾盘卖出。
用现有日频数据能模拟的，只允许标 proxy；需要分钟/竞价/tick 的，标 DataBlocked。
必须输出不可成交原因码：一字板、开盘涨幅过高、封单排队、成交额不足、停牌、ST、新股。
最终只判断“可进入下一轮真实验证吗”，不要给 Promote 实盘结论。
```

准入输出：

```text
auction_limit_execution_review.md
d_cluster_strategy_cards.yaml
d_cluster_data_gap.csv
d_cluster_execution_reason_codes.md
```

### Task K：错杀反弹与资金修复对照

目标：

- 把 jk2bt 的错杀/超跌反弹和现有 `moneyflow_repair` 放到同一研究问题下；
- 判断“恐慌反转窗口”是否比普通截面因子更有希望。

提示词：

```text
你负责 R 簇错杀反弹与资金修复对照。
不要混入打板/连板策略。
请围绕一个问题：市场或小票池恐慌后，哪些股票更容易修复？
需要拆出：
1. jk2bt 错杀反弹的恐慌定义；
2. 超跌右侧确认的替代定义；
3. moneyflow_repair 的资金承接定义；
4. pure price rebound baseline；
5. 是否需要小市值池、行业中性、低流动性过滤；
6. 触发天数占比和空仓比例。
如果没有完整信号，先输出 strategy_card 和数据缺口，不要用事后收益列代替。
```

准入输出：

```text
rebound_repair_family_review.md
rebound_repair_candidate_cards.yaml
rebound_repair_data_gap.csv
```

### Task L：低相关事件/结构策略候选

目标：

- 从 jk2bt 里抽出不靠短线情绪的低相关腿；
- 先判断是否值得放进多策略候选库。

提示词：

```text
你负责低相关事件/结构策略候选梳理。
不要追求短 D1/D3，目标是找到和 D/R 簇亏损方式不同的腿。
至少覆盖：
1. 净利润跳空/PEAD；
2. 基金折溢价/结构套利；
3. 行业/风格 gate；
4. 微盘/ST/空仓月过滤器。
每个候选必须写清楚 asset_type、known_time、外部数据、持仓期、容量约束、结构性失效风险。
能做股票 signal_board 的标 stock-ready；ETF/基金/期货标 multi-asset-needed；只做开关的标 gate-only。
```

准入输出：

```text
event_structure_low_corr_review.md
low_corr_candidate_cards.yaml
multi_asset_schema_gap.md
```

## 5. 并行协作规则

每个子调研都必须声明：

```text
owner:
topic:
input_paths:
output_paths:
can_modify_main_runner: false
requires_new_data: true/false
expected_runtime:
decision_deadline:
```

默认不能改主 runner。

能改的只有：

- 新增子调研脚本；
- 新增 output 子目录；
- 新增 research_card；
- 在 integration manifest 提交 schema change request，不直接改正式 schema。

主 runner 合并必须单独 review。

### 5.1 工作区和代码边界

每个任务使用独立分支或 worktree。允许新增：

```text
research/short_alpha/{task_id}/
scripts/research/{task_id}.py
tests/research/test_{task_id}.py
output/short_alpha_review/sub_research/{task_id}/
```

不得修改：

```text
short_alpha_admission_system/src/short_alpha_admission/domain/
short_alpha_admission_system/src/short_alpha_admission/review/decision.py
short_alpha_admission_system/strategy_cards/other_strategy.yaml
output/short_alpha_review/runs/locked_*/
```

需要统一 schema 新增字段时，在 `integration_manifest.json` 提出 `schema_change_request`。子任务不得自行修改 schema。

### 5.2 固定执行步骤

策略型子任务必须按顺序执行：

```text
1. validate-inputs       检查覆盖、known_at、主键和缺失
2. build-signals         只生成 T 日可知信号
3. validate-signals      错误行单独落表
4. build-execution       加 T+1 entry、limit、gap、fill
5. build-daily-pnl       生成 tranche/holding/daily PnL
6. evaluate              固定 research/validation/lockbox
7. package               写 manifest、fingerprint 和复跑命令
8. self-check            运行 contract tests 和 checklist
```

目标 CLI 约定：

```bash
python scripts/research/{task_id}.py validate-inputs --config workstreams/{task_id}/config.yaml
python scripts/research/{task_id}.py run --config workstreams/{task_id}/config.yaml --out output/short_alpha_review/sub_research/{task_id}/{run_id}
python scripts/run_short_alpha_admission.py validate-external --input output/short_alpha_review/sub_research/{task_id}/{run_id}
```

正式 CLI 尚未迁入前，第三条是目标 contract；当前至少要运行 schema 自检并把结果写入 manifest。

### 5.3 任务实操矩阵

| Task | 固定输入 | 核心 artifact | 不得改变 |
|---|---|---|---|
| A E5c | 因子快照、行情、E5c card | E5c signal、trades、daily PnL | E5c 公式和 Top 参数 |
| B 可成交性 | 交易 fixture、stk_limit、daily_basic、OHLCV | execution rows + reason codes | 上游信号和标签 |
| C Gate | base strategy daily PnL + gate signal | gate day table + on/off board | base strategy 收益 |
| D LHB | top_list/top_inst、行情、发布时点 | PIT 事件 signal + T+1 PnL | 禁止使用供应商未来收益列 |
| E Moneyflow | moneyflow/daily_basic/OHLCV 快照 | 全量试验 registry + 主候选 signal/PnL | 不删除失败候选 |
| F Style | holdings + PIT style exposures | exposure、raw/residual board | 不修改持仓 |
| G 会计 | fixed signal/execution fixtures | tranche/trade/holding/daily PnL | 不用独立持有期收益冒充 daily PnL |
| H 过拟合 | 完整 experiment registry | adjusted evidence + failure registry | 不只输入入围候选 |

### 5.4 Integration Manifest

`integration_manifest.json` 至少包含：

```json
{
  "task_id": "D_lhb_pit",
  "run_id": "20260712_153000_ab12cd",
  "artifact_type": "strategy_candidate",
  "strategy_id": "lhb_inst_buy",
  "strategy_version": "v2_pit",
  "schema_versions": {
    "signal_board": "1.0",
    "daily_pnl": "1.0",
    "research_delivery": "1.0"
  },
  "entrypoint": "scripts/research/lhb_pit.py",
  "reproduce_command": "python ...",
  "artifacts": {},
  "input_fingerprints": [],
  "tests": [],
  "decision": "Watch",
  "source_quality": "validated",
  "schema_change_request": null
}
```

主框架只读取 manifest 列出的文件，不扫描目录猜测最终版本。

## 6. 子调研 Promote 标准

一个子调研结论进入主系统，必须满足：

- 有明确 schema；
- 有可复现输出路径；
- 有 failure modes；
- 有 lockbox 或说明为什么暂时没有；
- 有成本/执行影响；
- 有是否接入主 runner 的建议；
- 有风险标签。

## 7. 子调研最终标签

只允许：

| 标签 | 含义 |
|---|---|
| `Promote` | 接入主 runner |
| `Watch` | 逻辑保留，不接主 runner |
| `DataBlocked` | 数据不足，先补数据 |
| `Reject` | 不继续 |

## 8. 主框架接入动作

1. 校验 manifest 和所有文件 fingerprint；
2. 校验 card 的 `strategy_id/version` 与 signal board 一致；
3. 用 `ExternalSignalAdapter` 读取信号，不复制研究脚本逻辑；
4. 主框架自行重跑 execution/accounting/review，子任务 daily PnL 只作对照；
5. 生成 `research_vs_framework_diff.csv`；
6. 差异可解释后登记 experiment lineage 和 search count；
7. 加入一次 admission run，但不直接改变默认组合；
8. 由组合边际贡献和准入证据给最终标签。

接入成功的判定不是“研究代码被复制进主项目”，而是：同一 bundle 在主框架重算后，信号主键完全一致，收益差异可归因，且 strategy version、source quality、search count 和缺点标签都进入统一终审表。

## 9. 可直接复制的通用任务提示词

```text
你在 qsearch 的短周期策略准入项目中完成一个独立子任务。

开始前必须阅读 SUB_RESEARCH_GUIDE、strategy_card schema、signal_board schema、daily_pnl schema，以及当前 TASK.md 和 strategy_card.yaml。

目标不是写方法报告，而是交付 ExternalSignalAdapter 可读取的完整 artifact bundle。不得修改主框架 schema、decision rule 或其他策略。所有特征必须在 signal_date 的 known_at 可知；收益必须由独立价格数据重建。

严格执行 validate-inputs -> build-signals -> validate-signals -> build-execution -> build-daily-pnl -> evaluate -> package -> self-check。保留所有候选和失败版本，更新 search_count。使用固定 research/validation/lockbox；开始看 validation 后不得再改变策略定义；lockbox 只运行一次。

输出 research_delivery schema 要求的全部文件、复跑命令、输入 fingerprint、测试结果、数据缺口和 source_quality。若数据不足，输出 DataBlocked 和已完成 artifact，不能用代理数据伪装完成。最终结果必须能在不阅读说明文字的情况下被主框架解析。
```

第 4 节的具体 Task A-L 业务提示词必须与这段通用提示词一起使用。
