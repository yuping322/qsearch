# strategy_card Schema 1.0

## 1. 作用

Strategy card 是策略定义和研究先验的唯一登记源。公式、入选规则、持有期或 gate 语义改变时必须产生新版本；仅改变成本压测、运行日期或输出目录不产生新策略版本。

主键：`strategy_id + version`。进入 validation 后该版本不可修改，只能派生新版本。

## 2. 完整示例

```yaml
schema_version: strategy_card/1.0
strategy_id: industry_heat_low_turn
version: v1
display_name: 行业热度扩散后低换手强势股
role: Window
status: research

hypothesis:
  economic_logic: 热板块扩散后，板块内低换手且封板质量高的股票存在 D3 延续。
  expected_edge: 事件窗口内 D3 成本后正超额。
  falsification: validation 和 lockbox 的窗口内净超额均不为正，或可成交衰减超过 70%。

signal_definition:
  beta: beta_mom5 + limit_hot
  alpha: limit_low_turn + sealed_strength
  selection: top 3, eligible only
  side: long
  hold_days: 3
  rebalance: daily
  overlay_semantics: none

regime:
  expected: [limit_diffusion, industry_momentum]
  forbidden: [limit_recession, opening_unbuyable]

execution:
  decision_time: T_after_close
  entry_model: next_vwap
  alternatives: [next_open, next_close]
  max_participation: 0.02
  allow_renormalize_after_reject: false

data:
  sources:
    - logical_name: stock_daily
      known_at: T_close
    - logical_name: limit_list_d
      known_at: T_after_close
  point_in_time_risks: [limit_list_publish_time]

research:
  experiment_family: industry_heat_low_turn
  experiment_id: ih_001
  parent_version: null
  search_count_at_registration: 1
  research_period: [2021-01-01, 2023-12-31]
  validation_period: [2024-01-01, 2024-12-31]
  lockbox_period: [2025-01-01, 2026-12-31]

expected_defects:
  - capacity_small
  - sparse_selection
  - recession_failure
  - cost_sensitive

risk_budget:
  max_portfolio_weight: 0.30
  max_single_name_weight: 0.10
  max_industry_weight: 1.00

admission:
  minimum_role: Watch
  requested_role: Window
  hard_blocks: [pit_failed, no_lockbox, vendor_forward_return]

ownership:
  owner: short_alpha_research
  created_at: 2026-07-12T12:00:00+08:00
  code_entrypoint: scripts/industry_heat_research.py
  notes: focused beta_mom5 + limit_hot + low_turn alpha
```

## 3. 必需字段组

| 字段组 | 必需内容 |
|---|---|
| identity | schema_version, strategy_id, version, display_name, role, status |
| hypothesis | economic_logic, expected_edge, falsification |
| signal_definition | beta, alpha, selection, side, hold_days, rebalance |
| regime | expected, forbidden |
| execution | decision_time, entry_model, participation, reject renormalization |
| data | 每个数据源及 known_at、PIT 风险 |
| research | family、experiment_id、search_count、三段日期 |
| defects | 至少一个预期缺点；若声称没有，card 拒绝 |
| admission | requested role 和 hard blocks |
| ownership | owner、created_at、code/artifact entrypoint |

## 3.1 外部策略字段组

来自 `jk2bt-main/strategies/`、研报、社区源码、旧 notebook 的策略，必须额外登记 `external_source` 字段组。这个字段组只说明“来源和先验结构”，不代表已经通过本框架验证。

示例：

```yaml
external_source:
  source_quality: external_unverified
  source_repo: /Users/yuping/Downloads/git/jk2bt-main/strategies
  source_path: /Users/yuping/Downloads/git/jk2bt-main/strategies/78 首板低开策略-终极版 最大回撤15%，年化50%.txt
  source_title: 首板低开策略-终极版
  source_author: 蓝猫量化
  source_url: https://www.joinquant.com/post/49434
  source_claims:
    period: 2021-01-01 to 2024-08-10
    benchmark: 000300.XSHG
  strategy_family: D
  loss_cluster: 退潮亏
  role_tier: S2
  source_requires:
    intraday_data: true
    external_data: false
  source_timing:
    signal_timing: next_open
    entry_time_hint: "09:30"
    exit_time_hint: "11:25/14:30"
  pre_admission_tests:
    - 竞价/开盘撮合验证
    - 真实成本重跑
    - 涨停不可买过滤
  admission_blockers:
    - 当前统一框架尚未支持同日开盘信号和午盘/尾盘退出
```

字段要求：

| 字段 | 必需 | 说明 |
|---|---:|---|
| `external_source.source_quality` | yes | 固定从 `external_unverified` 开始 |
| `external_source.source_repo` | yes | 来源仓库或目录 |
| `external_source.source_path` | yes | 原始策略文件路径 |
| `external_source.source_title` | yes | 原始标题 |
| `external_source.source_author` | no | 原作者或出处 |
| `external_source.source_url` | no | 原文链接 |
| `external_source.source_claims` | no | 原文自称收益、回撤、区间，只做备注 |
| `external_source.strategy_family` | yes | D 打板情绪 / R 恐慌反转 / E 事件日历 / A 结构套利 / T 趋势突破 / I 日内风格 / X 过滤执行 / F 因子素材 |
| `external_source.loss_cluster` | yes | 退潮亏 / 阴跌亏 / 震荡亏 / 切换亏 / 结构亏 / 独立 / 未知 |
| `external_source.role_tier` | yes | S1 常驻主攻 / S2 常驻小仓 / S3 窗口激活 / S4 过滤器开关 / S5 执行增强 / F 因子素材 |
| `external_source.source_requires` | yes | intraday/external data 依赖 |
| `external_source.source_timing` | yes | 原始策略的信号、入场、退出时点 |
| `external_source.pre_admission_tests` | yes | 准入前必须补测项 |
| `external_source.admission_blockers` | no | 当前不能进入统一回测的阻塞项 |

外部候选默认 `status: research`，且 `admission.hard_blocks` 至少包含尚未解决的数据链、PIT、撮合或执行问题。只有通过统一执行、成本、可成交、持仓会计之后，`source_quality` 才能从 `external_unverified` 升到 `research/validated`。

## 4. Enum

- role: `Core/Window/Overlay/Gate/Watch`；
- status: `draft/research/validation/locked/admission/paper/shadow/small_live/scale/degrade/retired/rejected`；
- side: 第一版 `long`；
- overlay semantics: `none/additive/replacement/filter`；
- decision time: `T_intraday/T_close/T_after_close/T_plus_1_preopen/T_plus_1_auction/T_plus_1_open/event_after_close`；
- source quality: `external_unverified/proxy/research/validated/paper/live`；
- strategy family: `D/R/E/A/T/I/X/F`；
- role tier: `S1/S2/S3/S4/S5/F`。

## 5. 版本和锁定规则

- signal formula、排序、阈值、gate、持有期、进入价格、股票池发生实质变化，version 必须增加；
- 修复纯代码 bug 也必须增加 patch version，并重跑受影响时期；
- status 到 `validation` 后，card 内容 hash 锁定；
- 打开 lockbox 前记录 `locked_at` 和 config hash；
- lockbox 打开后改变策略，原版本保留结果并标为 rejected/watch，新版本重新走流程；
- 所有版本都进入 experiment registry，失败版本不删除。

## 6. 缺点词表

第一版标准标签：

```text
capacity_tiny, capacity_small, sparse_selection, no_signal_periods,
cost_sensitive, gap_sensitive, unbuyable_winners, turnover_high,
recession_failure, momentum_crash, reversal_catch_falling,
industry_concentrated, small_cap_exposure, high_vol_exposure,
sample_sparse, data_vendor_risk, publish_time_uncertain,
weak_year_reverse, drawdown_clustered, execution_proxy,
no_true_daily_pnl, no_tradability, no_lockbox
```

允许扩展，但需要同时给中文解释和可监控指标。

## 7. 状态流转

```text
draft -> research -> validation -> locked -> admission
admission -> rejected|paper
paper -> shadow -> small_live -> scale
paper|shadow|small_live|scale -> degrade -> retired
```

`Promote/Watch/Reject/DataBlocked` 是一次评审结果，不等同生命周期 status。DataBlocked 保持当前 status，但写 blocker。

## 8. 校验

硬错误：ID/版本重复、日期重叠或倒序、search_count < 1、known_at 缺失、无 falsification、无 defects、lockbox 与研究期重叠、entry 早于数据可知时间。

警告：requested Core 但容量未知、Overlay 未声明语义、数据源用绝对个人路径、实验 family 未登记、owner/entrypoint 不存在。
