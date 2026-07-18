# 当前程序进展与可信边界

盘点日期：`2026-07-18`。

这是 short-alpha admission 的权威状态文档。运行完成、回测有收益、允许 paper、允许 production 是四个不同的结论；本文只报告有代码或产物证据支持的事实。

## 一句话状态

统一 admission 框架、配置权重、执行会计、review、数据 release 和 forward paper book 已具备。`2026-07-17` 的数据 release 是 `DATA_READY`；旧 `v3` 的四个策略均通过数据预检，但只有 E5c 与 Moneyflow repair 生成计划订单。旧 `v5` 已因源码变化失效且保留审计；`forward_paper_daily_v6` 使用新的不可变 profile，自 `2026-07-20` 起开始真实前向观察。

## 正式运行边界

| 边界 | 当前规则 |
|---|---|
| 基础权重 | 只来自冻结 profile YAML；registry default 只作发现元数据 |
| 生效权重 | `base_weight * activation_multiplier`，暂停资金保留为现金，不再重新分配 |
| Admission 回测 | `regime=observe`；不允许开发态 activation 改写策略准入收益 |
| Activation | 统一检查 admission、`current_production_eligible`、数据健康、market regime、kill switch |
| 运行产物 | 唯一根目录 `qsearch/output/short_alpha_review/` |
| Paper | 默认 `REHEARSAL`；`FORWARD` 必须预先 `paper-init` 并引用 `DATA_READY` release |
| 实盘 | 没有 broker routing；所有订单和成交均为模拟 |

## 当前策略与证据状态

Registry 中存在大量策略和变体，它们是研究候选，不等于正式策略货架。正式 forward roster 固定在 `config/strategy_profiles/forward_paper_v2.yaml`：E5c Top 30、Industry Heat、LHB overlay，以及 Moneyflow repair legacy control；组合基础权重为 `65%`，其余 `35%` 为现金。Moneyflow repair 以 `SHADOW` 运行，不能改变组合 NAV。

| 策略 | 代码接入 | 当前结论 | 启用状态 |
|---|---|---|---|
| E5c Top 30 | 已接入统一 runner / paper | `Watch`，固定 Top 30 解决整手成交粒度；因子生产版本与数据新鲜度仍需验证 | 不可 production |
| Industry Heat | 已接入统一 runner / paper | 曾有窗口型 Promote 证据，但 PIT 行业数据是当前阻塞 | 不可 production |
| LHB overlay | 已接入统一 runner / paper | `Watch`，真实发布时间未证明 | 不可 production |
| Moneyflow repair | 已接入统一 runner / paper | legacy 对照；不属于已获准策略 | Shadow only |

`current_production_eligible` 在 live policy 中仍全部为 `false`；这是预期的 fail-closed 状态，不应人工绕过。

## 数据与 Forward Paper

本地读取验证至 `2026-07-17`：股票日线、涨跌停、资金流、CSI1000 benchmark、PCR 与 PIT 行业归属均可读。profile 预检全部通过；LHB 当日没有事件为预期的 `WARN`，不是数据阻断。`forward_paper_daily_v3` 已保留 `2026-07-17` 的首个 forward session（四个策略均 `READY`、共 1,411 条计划订单；实际信号来自 E5c 1,381 条和 Moneyflow 30 条），但不得在修订后的代码上继续写入。旧 `2025` 日级 session 是历史回放，必须保留 `REHEARSAL` 标签，不能计入 forward 样本。

新的操作入口：

```bash
# 只读检查当前数据
.venv/bin/python ops/daily_refresh.py verify --trade-date YYYY-MM-DD

# 需要 TUSHARE_TOKEN；刷新 core 数据并发布不可变 release
.venv/bin/python ops/daily_refresh.py refresh --trade-date YYYY-MM-DD

# 市场数据出现前冻结一本 forward book
.venv/bin/python run_paper.py --paper-init --book-kind FORWARD \
  --profile config/strategy_profiles/forward_paper_v2.yaml \
  --run-id forward_paper_daily_v6 --first-eligible-trade-date YYYY-MM-DD

# 只有 DATA_READY 后才允许写 forward session
.venv/bin/python run_paper.py --book-kind FORWARD --trade-date YYYY-MM-DD \
  --profile config/strategy_profiles/forward_paper_v2.yaml \
  --run-id forward_paper_daily_v6
```

每日 forward session 只结算前一 session 保存的 `planned_orders.parquet`；不会在 T+1 重算昨日信号。每个 session 保存 profile、Card、代码、release 和前序 session 的关联证据。

## 已完成工程收口

- `allocation.py`：统一基础权重、Card 上限、现金保留与 `allocation_ledger.csv`。
- `regime.py`：point-in-time 与日级 activation 共用 fail-closed 规则。
- `paths.py`：相对输出路径固定相对 workspace，不再依赖 shell cwd。
- `tools/migrate_output_roots.py`：已将 project-local 输出迁入 canonical output；旧 staging 进入 quarantine。
- `.gitignore`：output、nested output、`.staging` 和 paper sessions 不再进入版本管理。
- `ops/daily_refresh.py`：核心 Tushare 数据刷新、profile-aware verify、不可变 release manifest。
- `paper_book.py`：冻结 profile、策略 roster 与运行源码哈希；forward book 只接受同一套运行代码和 data release。
- 明文 Tushare token 已从 forward 入口及已定位的旧脚本删除。已泄露的 token 必须在 Tushare 控制台轮换后再配置环境变量。
- `baseline.py`：基线登记包含 manifest、源码、配置、Card 和本地数据快照 hash；当前统一长历史 run 已登记为 `unified_four_core_long_current_20260718`。
- `longitudinal.py`：可在不重算信号的情况下合并历史 run、paper、冲突、健康检查、LHB 诊断和 gate 审计，并生成只读 HTML。
- `review_health.py`：信号数量、可交易率、成交率和开盘跳空按执行日期切分到年份/period/regime，不再把全周期统计复制到每个分段。
- `review_gate.py`：gate 结果区分 `same_days_neutral_vs_policy`、`observational_on_off` 和 `not_applicable`，旧 run 没有启停计划时不会被误判为 gate 有效。
- `regime_history()`：股票日线和涨跌停数据按历史批量读取，避免逐交易日重复扫描本地文件。
- `data_catalog`：`industry_pit` 与 `industry_pit.sw2021_membership_daily` 统一指向同一 PIT 数据源，修复 E5c 被错误 `DATA_BLOCKED` 的目录别名问题。

## 下一步的唯一顺序

1. 先把 E5c 的长历史输入做成可复用的 factor/price-limit cache；当前四策略全历史运行已证明，逐股读取 `stk_limit` 和重复构建多年 E5c 面板的成本不能作为日常刷新路径。
2. 用修复后的目录和缓存重新生成当前版本 E5c 长历史，并让 LHB 以独立 shadow/overlay run 进入同一套健康检查，而不是与主动组合混为一谈。
3. 对当前版本补齐研究、验证、lockbox 的四策略可比报告；旧版 2021-2026 结果只能标记为 `legacy_reference`。
4. 每个交易日收盘后运行 `daily_paper_pipeline.sh YYYY-MM-DD`。它会先刷新并发布 release，并对 refresh 与 paper 各重试一次；仍失败时写入系统日志和运行日志，且不写 paper session。
5. `v6` 的首日为 `2026-07-20`，只产生 T+1 订单；`2026-07-21` 使用 `ops/forward_paper_check.py` 检查成交率、`LOT_TOO_SMALL`、资金利用率和首笔模拟 PnL。
6. 前 20 个交易日只验证运营、数据和成交偏差；至少 60 个交易日后才评价策略有效性。
