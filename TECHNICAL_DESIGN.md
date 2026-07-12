# 详细技术设计

## 1. 设计目标

目标不是重写大框架，而是在现有 qsearch 和 analysis_v2 基础上，搭一条短周期进攻策略准入流水线。

第一版技术目标：

```text
1. 固化 strategy_card 和 signal_board schema；
2. 所有策略统一成 daily_strategy_pnl；
3. 加入可成交性过滤；
4. 加入 holdout / lockbox；
5. gate 单独评审；
6. 输出六张终审表和 decision_memo；
7. 能复用 analysis_v2 的成熟组件，但主流程不被它卡死。
```

## 2. 总体实现路径

不要一上来包化。

建议三阶段：

### Stage 1：增强现有脚本

继续使用：

```text
scripts/short_alpha_review.py
```

增加：

- `strategy_card` 读取；
- `entry_assumption`；
- `tradability`；
- `daily_strategy_pnl`；
- `lockbox split`；
- `gate_review_board`；
- `style_attribution` 占位。

### Stage 2：抽核心模块

当脚本超过维护边界后，迁移到：

```text
short_alpha_admission_system/src/short_alpha_admission/
```

拆分：

```text
schema.py
adapters/
execution/
accounting/
review/
decision.py
runner.py
```

### Stage 3：接入准入制度

加入：

- rejected candidate registry；
- failure_kb；
- live decay monitor；
- paper trading protocol。

## 3. 核心数据对象

### 3.1 StrategyCard

用途：

先验登记，防止事后解释。

建议 dataclass：

```python
@dataclass(frozen=True)
class StrategyCard:
    strategy_id: str
    version: str
    role: str
    hypothesis: str
    expected_regime: list[str]
    expected_defects: list[str]
    forbidden_use: list[str]
    data_sources: list[str]
    known_time: str
    search_count: int
    status: str
    owner_notes: str = ""
```

存储：

```text
strategy_cards/{strategy_id}.yaml
```

### 3.2 SignalBoard

用途：

所有策略统一信号表。

必需字段：

```python
SIGNAL_COLUMNS = [
    "trade_date",
    "stock_code",
    "strategy_id",
    "strategy_name",
    "signal_type",
    "score_raw",
    "score",
    "rank_pct",
    "side",
    "hold_days",
    "target_weight",
    "beta_tag",
    "alpha_tag",
    "capacity_tag",
    "defect_tags",
    "known_time",
    "entry_assumption",
    "source_quality",
]
```

执行增强字段：

```python
EXECUTION_COLUMNS = [
    "next_open",
    "next_vwap",
    "next_close",
    "open_gap",
    "is_limit_open",
    "is_suspended",
    "is_st",
    "can_enter",
    "fill_ratio",
    "raw_ret",
    "tradable_ret",
    "tradable_decay",
]
```

### 3.3 TrancheLedger

用途：

把一个信号日的一批持仓记录下来。

字段：

```text
tranche_id
strategy_id
signal_date
entry_date
exit_date
hold_days
target_capital
filled_capital
fill_ratio
gross_return
net_return
tradable_return
benchmark_return
excess_return
```

### 3.4 DailyStrategyPnl

用途：

统一 daily PnL，所有组合和相关性都基于它。

字段：

```text
trade_date
strategy_id
daily_gross_ret
daily_net_ret
daily_tradable_ret
daily_benchmark_ret
daily_excess_ret
active_tranches
active_names
capital_usage
turnover
source_quality
```

### 3.5 ReviewBoards

输出：

```text
single_strategy_board
period_yearly_board
execution_cost_board
tradability_board
overlap_risk_board
gate_review_board
style_attribution_board
combo_marginal_board
decision_table
```

## 4. Adapter 设计

Adapter 统一接口：

```python
class StrategyAdapter(Protocol):
    strategy_id: str

    def load_card(self) -> StrategyCard:
        ...

    def build_signals(self, cfg: AdmissionConfig) -> pd.DataFrame:
        ...
```

要求：

- adapter 只负责生成信号；
- 不在 adapter 内做准入判断；
- 不在 adapter 内选择参数；
- 参数来自 `strategy_card` 或 config。

第一批：

```text
E5cAdapter
IndustryHeatAdapter
MoneyflowRepairAdapter
LHBOverlayAdapter
```

## 5. Execution / Tradability 设计

### 5.1 输入

```text
signal_board
daily_market_panel
stk_limit
daily_basic
```

### 5.2 规则

```python
can_enter = (
    not is_suspended
    and not is_st
    and not is_limit_open
    and open_gap <= max_open_gap
    and amount >= min_amount
)
```

默认参数：

```yaml
tradability:
  max_open_gap: 0.07
  limit_open_buffer: 0.001
  min_amount_cny: 20000000
  participation_rate: 0.02
  drop_untradable: true
```

### 5.3 输出

```text
tradability_board
```

字段：

```text
strategy_id
raw_signal_count
tradable_signal_count
tradable_ratio
raw_return
tradable_return
tradable_decay
main_block_reason
```

## 6. 持有期资金会计

### 6.1 为什么需要

D1、D3、D10 不能直接把持有期收益拼起来算组合。

必须转成 daily PnL。

### 6.2 算法

伪代码：

```python
for signal_date in signal_dates:
    tranche = build_tranche(signal_date)
    active_tranches.add(tranche)

for trade_date in calendar:
    active = tranches where entry_date <= trade_date <= exit_date
    daily_ret = weighted_average(each_tranche_daily_return)
    capital_usage = sum(active_tranche_capital)
```

### 6.3 资金分摊

同一策略内部：

```text
target_strategy_capital / hold_days
```

例如 D10 每天开仓：

```text
每日新 tranche 使用 1/10 资金
```

不同策略之间：

```text
strategy_weight
```

来自 combo config。

## 7. Holdout / Lockbox

配置：

```yaml
periods:
  research:
    start: 2021-01-01
    end: 2023-12-31
  validation:
    start: 2024-01-01
    end: 2024-12-31
  lockbox:
    start: 2025-01-01
    end: 2026-12-31
```

每张表都必须带：

```text
period = research / validation / lockbox / all
```

规则：

- `research` 可用于挖掘；
- `validation` 可用于选择；
- `lockbox` 只验一次；
- 一旦用 lockbox 调参，该策略版本作废，生成新版本。

## 8. Gate Review

Gate 输入：

```text
gate_signal_daily
strategy_daily_pnl
```

输出：

```text
gate_review_board
```

字段：

```text
gate_id
strategy_id
period
gate_on_days
gate_off_days
on_return
off_return
on_minus_off
hit_rate
false_positive_rate
false_negative_rate
yearly_stability
decision
```

Gate 准入：

```python
promote = (
    on_minus_off > min_edge
    and gate_on_days >= min_days
    and lockbox_on_minus_off > 0
    and false_positive_rate <= max_fp
)
```

## 9. Overlap Risk

### 9.1 收益相关

```python
pnl_corr = corr(daily_excess_ret)
```

### 9.2 回撤相关

```python
drawdown_corr = corr(drawdown_series)
```

### 9.3 大亏日重叠

```python
crash_days = daily_ret <= quantile(0.05)
same_crash_day_ratio = intersection / union
```

### 9.4 市场压力期相关

需要市场基准：

```python
market_down_10pct_days = market_ret <= quantile(0.10)
stress_corr = corr(strategy_ret on market_down_10pct_days)
```

### 9.5 持仓重叠

```python
position_jaccard = A_names & B_names / A_names | B_names
weight_overlap = sum(min(weight_a, weight_b))
```

## 10. Style Attribution

第一版可以做轻量暴露。

输入：

```text
holdings
daily_basic
industry
volatility
turnover
```

输出：

```text
style_attribution_board
```

字段：

```text
strategy_id
period
size_exposure
volatility_exposure
turnover_exposure
industry_top1_weight
industry_top3_weight
style_neutral_return
style_neutral_sharpe
```

如果 analysis_v2 可用，优先参考：

```text
analysis_v2/evaluation/neutralization.py
analysis_v2/backtesting/attribution.py
```

## 11. Decision Engine

决策标签：

```text
Core
Window
Overlay
Watch
Reject
Retired
```

### Core 规则

```python
Core if:
    lockbox_net_sharpe > 0.8
    and tradable_decay < 0.5
    and lockbox_return > 0
    and capacity_tag in ["medium", "large"]
    and combo_delta_sharpe > 0
```

### Window 规则

```python
Window if:
    gate_on_edge > threshold
    and same_crash_day_ratio_with_core < threshold
    and tradable_return > 0
```

### Overlay 规则

```python
Overlay if:
    standalone may be weak
    but overlay_contribution > 0
    and capacity small accepted
    and crash_overlap not worse
```

### Reject 规则

```python
Reject if:
    lockbox reverses
    or tradable return disappears
    or known_time invalid
    or high overlap but worse return
```

## 12. Runner 设计

CLI：

```bash
python3 scripts/short_alpha_review.py \
  --mode admission \
  --strategies e5c,industry_heat,moneyflow_repair,lhb_overlay \
  --config configs/short_alpha_admission.yaml \
  --out output/short_alpha_review/latest
```

主流程：

```python
def run_admission(cfg):
    cards = load_strategy_cards(cfg)
    signals = build_all_signals(cards, cfg)
    validate_signal_schema(signals)
    enriched = attach_execution_fields(signals, cfg)
    tradable = apply_tradability(enriched, cfg)
    daily_pnl = build_daily_pnl(tradable, cfg)

    boards = {}
    boards["single"] = single_strategy_review(daily_pnl)
    boards["period"] = period_review(daily_pnl)
    boards["execution"] = execution_cost_review(tradable)
    boards["overlap"] = overlap_risk_review(daily_pnl, tradable)
    boards["gate"] = gate_review(daily_pnl, cfg)
    boards["style"] = style_attribution(tradable, cfg)
    boards["combo"] = combo_marginal_review(daily_pnl, cfg)

    decisions = decision_engine(boards, cards)
    write_outputs(signals, daily_pnl, boards, decisions)
```

## 13. 配置设计

```yaml
run:
  mode: admission
  start: 2021-01-01
  end: 2026-12-31

periods:
  research: ["2021-01-01", "2023-12-31"]
  validation: ["2024-01-01", "2024-12-31"]
  lockbox: ["2025-01-01", "2026-12-31"]

execution:
  entry_prices: ["next_open", "next_vwap", "next_close"]
  default_entry: "next_vwap"
  costs: [0.0, 0.001, 0.0015, 0.003]
  max_open_gap: 0.07
  participation_rate: 0.02
  min_amount_cny: 20000000

portfolio:
  e5c: 0.45
  industry_heat: 0.30
  moneyflow_repair: 0.20
  lhb_overlay: 0.05

decision:
  max_tradable_decay_core: 0.50
  min_lockbox_sharpe_core: 0.80
  min_combo_delta_sharpe: 0.0
  max_same_crash_overlap: 0.35
```

## 14. 输出设计

每次运行必须写：

```text
manifest.json
strategy_cards.jsonl
signal_board.parquet
execution_signal_board.parquet
tranche_ledger.parquet
daily_strategy_pnl.parquet
holdings.parquet

single_strategy_board.csv
period_yearly_board.csv
execution_cost_board.csv
tradability_board.csv
overlap_risk_board.csv
gate_review_board.csv
style_attribution_board.csv
combo_marginal_board.csv
decision_table.csv
decision_memo.md
```

`manifest.json` 必须记录：

```json
{
  "run_id": "...",
  "created_at": "...",
  "git_sha": "...",
  "config_hash": "...",
  "strategies": [],
  "input_paths": [],
  "analysis_v2_bridge": "available/unavailable",
  "warnings": []
}
```

## 15. 测试设计

第一批测试：

```text
tests/test_short_alpha_review.py
tests/test_short_alpha_schema.py
tests/test_short_alpha_tradability.py
tests/test_short_alpha_accounting.py
tests/test_short_alpha_decision.py
```

必须覆盖：

- amount 单位识别；
- signal schema 缺字段报错；
- D3/D10 tranche overlap；
- 自持仓 overlap = 1；
- 一字板不可买；
- lockbox 结果不允许为空；
- proxy 策略不能直接 Promote 到 live。

## 16. 开发顺序

### Step 1

补 `strategy_card` schema 和 YAML 示例。

### Step 2

补 `signal_board` schema validator。

### Step 3

补 tradability fields。

### Step 4

补 daily PnL builder，替代单次持有期收益相关性。

### Step 5

补 period split 和 lockbox board。

### Step 6

补 gate review。

### Step 7

补 analysis_v2 bridge。

### Step 8

补 decision engine 和 memo。

## 17. 当前技术判断

现有 `scripts/short_alpha_review.py` 已经证明：

- 四类策略可以统一进表；
- 相关、同亏、持仓重叠、组合边际贡献可以自动生成；
- 框架可运行。

但它仍是 research-grade。

要升级 admission-grade，最重要的不是新策略，而是补：

```text
strategy_card
tradability
daily pnl accounting
lockbox
gate review
style attribution
failure registry
```

这些补完后，才适合把更多子调研并行接入。

## 18. 当前实现到目标实现的差距

| 领域 | 当前脚本 | admission v1 目标 | 优先级 |
|---|---|---|---:|
| metadata | `STRATEGY_META` 写死 | YAML card + registry + version hash | P0 |
| signal | DataFrame 约定 | schema 1.0 + rejection table | P0 |
| execution | 固定双边 bp | T+1 price、limit、gap、fill、impact | P0 |
| accounting | 持有期观察收益 | tranche/trade/holding/daily PnL | P0 |
| periods | 分年 | 固定 research/validation/lockbox | P0 |
| inputs | 绝对/相邻路径 | data catalog + fingerprint | P0 |
| dependency | 直接读 analysis_v2 目录 | pinned wheel + bridge | P1 |
| gate | 尚无标准表 | gate on/off/误判/lockbox | P1 |
| style | 尚无 | holdings 暴露 + residual return | P1 |
| overfitting | 尚无 registry | trial/failure registry + adjusted evidence | P1 |
| lifecycle | memo 文本 | 状态机 + paper/live monitor | P2 |

当前 `signal_board` 有 240,062 行，但缺 strategy version、精确 known_at 和 entry model；当前 `strategy_daily` 有 3,139 行，但混合了 D10 proxy、非重叠 D3、vendor 事件收益和 D5 proxy。迁移时必须先命名为 legacy observation，不能直接改文件名后当统一 daily PnL。

## 19. 稳定程序接口

### 19.1 Adapter

```python
class StrategyAdapter(Protocol):
    adapter_name: str
    adapter_version: str

    def validate_inputs(
        self, card: StrategyCard, catalog: DataCatalog
    ) -> InputValidationResult: ...

    def build_signals(
        self, card: StrategyCard, context: ResearchContext
    ) -> SignalBuildResult: ...
```

`SignalBuildResult` 包含 valid candidates、adapter rejections、input fingerprints 和 warnings。adapter 不计算未来收益，不返回 decision。

### 19.2 ExternalSignalAdapter

```python
class ExternalSignalAdapter:
    def inspect_bundle(path: Path) -> DeliveryInspection: ...
    def load_manifest(path: Path) -> IntegrationManifest: ...
    def load_signals(manifest: IntegrationManifest) -> pd.DataFrame: ...
```

它是所有并行子调研的默认接入方式。只有需要从原始数据每日重建的正式策略才升级为专属 adapter。

### 19.3 Execution

```python
def apply_execution(
    signals: SignalBoard,
    market: ExecutionMarketData,
    config: ExecutionConfig,
) -> ExecutionResult:
    ...
```

返回 accepted/rejected/partial orders。每个拒绝都有稳定 reason code：

```text
NO_NEXT_TRADE_DAY, SUSPENDED, ST_BLOCKED, LIMIT_UP_LOCKED,
LIMIT_DOWN_LOCKED, GAP_TOO_HIGH, PRICE_MISSING, ADV_MISSING,
PARTICIPATION_ZERO, LOT_SIZE_ZERO, KNOWN_TIME_VIOLATION
```

### 19.4 Accounting

```python
def build_portfolio_ledgers(
    executions: ExecutionBoard,
    prices: ValuationPanel,
    calendar: TradingCalendar,
    config: PortfolioConfig,
) -> PortfolioLedgerResult:
    ...
```

返回 tranche、trade、holdings、daily PnL。会计模块不读取策略公式，只处理执行记录。

### 19.5 Review and Decision

```python
def build_review_bundle(
    cards: list[StrategyCard],
    ledgers: dict[StrategyVersion, PortfolioLedgerResult],
    context: ReviewContext,
) -> ReviewBundle: ...

def decide(bundle: ReviewBundle, rules: DecisionRules) -> list[AdmissionDecision]: ...
```

DecisionRules 有独立 `rule_version`。规则改变后重跑 decision 可以不重建信号，但必须产生新 run ID。

## 20. 配置分层

配置按五层合并，后者只能覆盖允许字段：

```text
system defaults
  -> A-share execution defaults
  -> run mode defaults
  -> strategy card constraints
  -> command-line run overrides
```

card 的信号定义、known_at、持有期硬约束不能被 CLI 偷改。想改必须创建新 strategy version。

配置文件：

| 文件 | 内容 |
|---|---|
| `config/short_alpha_admission/periods.yaml` | 三段日期和 lock policy |
| `execution_a_share.yaml` | 涨跌停、lot、费用、participation |
| `research.yaml` | proxy/fallback 允许项 |
| `admission.yaml` | hard blocks 和正式输出 |
| `live_readiness.yaml` | paper/live 对照和降级阈值 |

## 21. 数据 Catalog

代码只引用逻辑数据名：

```yaml
stock_daily:
  uri: data/stocks
  format: parquet_by_symbol
  producer: qsearch
  known_at_rule: T_close

e5c_factor_cache:
  uri: /configured/path
  format: analysis_v2_factor_cache_v1
  producer: analysis_v2
  producer_commit: a7e555...
```

DataCatalog 负责路径解析、存在性、schema、覆盖日期和 fingerprint。adapter 不拼相邻项目路径。

## 22. 运行目录与原子发布

Runner 先写临时目录：

```text
output/short_alpha_review/.staging/{run_id}/
```

全部 hard validation 和 manifest hash 完成后，原子移动到：

```text
output/short_alpha_review/runs/{run_id}/
```

失败 run 保留 `run_status.json` 和日志，但不更新 latest。`latest` 只指向最后一个成功完整 run。

## 23. 迁移验收命令

目标命令：

```bash
python scripts/run_short_alpha_admission.py validate-config --config config/short_alpha_admission/research.yaml
python scripts/run_short_alpha_admission.py run --mode legacy_compat --strategies industry_heat
python scripts/run_short_alpha_admission.py compare --baseline legacy_baseline_20260712 --candidate <run_id>
python scripts/run_short_alpha_admission.py run --mode admission --strategies industry_heat
python -m pytest tests/short_alpha_admission/unit tests/short_alpha_admission/contract -q
```

第一批完成标准：

- `legacy_compat` 的行业热度信号主键完全一致；
- 核心旧指标在设定容差内一致；
- admission D3 daily PnL 可由 ledger 重建；
- raw/tradable 差异可归因；
- lockbox 非空且不可在 config override 中改写；
- run manifest 可重放；
- 子调研 bundle 通过 ExternalSignalAdapter contract test。

## 24. 分批开发与提交边界

| 批次 | 代码 | 不在本批做 | 验收 |
|---|---|---|---|
| 0 | baseline snapshot/diff | 改策略 | 基线可复跑 |
| 1 | domain/config/registry | execution | cards + schema tests |
| 2 | industry adapter/report legacy | 新因子 | legacy parity |
| 3 | execution/accounting | gate/style | D3 ledger fixture |
| 4 | periods/decision | analysis_v2 算法改造 | admission run |
| 5 | bridge/overfitting/style | 扩候选 | contract + upgrade diff |
| 6 | 其余 adapters | 改公式 | 四策略统一 |

每批次都可以独立回退。迁移和策略优化不放在同一提交，避免无法判断收益变化来自框架还是信号。

## 25. 安全和质量约束

- parquet/csv 只从配置允许根目录读取，manifest 路径需防止越界；
- YAML 使用安全 loader；
- 不执行子调研 manifest 中的任意命令，reproduce command 仅记录；
- 外部 bundle 文件大小、schema 和 hash 先校验再读取；
- 明确限制单次 signals 行数，防止错误笛卡尔积耗尽内存；
- 对日期/股票分区读取，避免四策略全量一次性 concat；
- 决策输出保留数据缺失和降级警告，禁止 warning 被 memo 隐藏。

## 26. 最终技术选择

本项目保持轻量，但关键边界要硬：策略研究可灵活，交付 schema、真实资金会计、lockbox、依赖版本和决策证据不可灵活。已有 `short_alpha_review.py` 先作为可运行基线，按 [MIGRATION_PLAN.md](MIGRATION_PLAN.md) 逐函数迁入；`analysis_v2` 按固定 artifact 使用，具体见 [ANALYSIS_V2_REUSE_MAP.md](ANALYSIS_V2_REUSE_MAP.md)。
