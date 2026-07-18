# 当前程序进展与可信边界

盘点日期：`2026-07-18`。

这是 short-alpha admission 的权威状态文档。运行完成、回测有收益、允许 paper、允许 production 是四个不同的结论；本文只报告有代码或产物证据支持的事实。

## 一句话状态

统一 admission 框架、配置权重、执行会计、review、数据 release 和冻结 paper book 已具备。`2026-07-17` 的数据 release 已是 `DATA_READY`，四个策略均产生了第一日 `FORWARD` 信号与 T+1 计划订单。该旧 book 在源码修补后不再允许追加；新的 `forward_paper_daily_v5` 已冻结，自 `2026-07-20` 起接续真实前向观察。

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

Registry 中存在大量策略和变体，它们是研究候选，不等于正式策略货架。正式 paper roster 固定在 `config/strategy_profiles/forward_paper_v1.yaml`：E5c、Industry Heat、LHB overlay、Moneyflow repair；总基础权重 `85%`，其余为现金。

| 策略 | 代码接入 | 当前结论 | 启用状态 |
|---|---|---|---|
| E5c | 已接入统一 runner / paper | `Watch`，因子生产版本与数据新鲜度仍需验证 | 不可 production |
| Industry Heat | 已接入统一 runner / paper | 曾有窗口型 Promote 证据，但 PIT 行业数据是当前阻塞 | 不可 production |
| LHB overlay | 已接入统一 runner / paper | `Watch`，真实发布时间未证明 | 不可 production |
| Moneyflow repair | 已接入统一 runner / paper | `Watch/Reject` 混合，等待固定 lockbox | 不可 production |

`current_production_eligible` 在 live policy 中仍全部为 `false`；这是预期的 fail-closed 状态，不应人工绕过。

## 数据与 Forward Paper

本地读取验证至 `2026-07-17`：股票日线、涨跌停、资金流、CSI1000 benchmark、PCR 与 PIT 行业归属均可读。profile 预检全部通过；LHB 当日没有事件为预期的 `WARN`，不是数据阻断。`forward_paper_daily_v3` 已保留 `2026-07-17` 的首个 forward session（四个策略均 `READY`、共 1,411 条计划订单），但不得在修订后的代码上继续写入。旧 `2025` 日级 session 是历史回放，必须保留 `REHEARSAL` 标签，不能计入 forward 样本。

新的操作入口：

```bash
# 只读检查当前数据
.venv/bin/python ops/daily_refresh.py verify --trade-date YYYY-MM-DD

# 需要 TUSHARE_TOKEN；刷新 core 数据并发布不可变 release
.venv/bin/python ops/daily_refresh.py refresh --trade-date YYYY-MM-DD

# 市场数据出现前冻结一本 forward book
.venv/bin/python run_paper.py --paper-init --book-kind FORWARD \
  --run-id forward_paper_daily_v5 --first-eligible-trade-date YYYY-MM-DD

# 只有 DATA_READY 后才允许写 forward session
.venv/bin/python run_paper.py --book-kind FORWARD --trade-date YYYY-MM-DD \
  --run-id forward_paper_daily_v5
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

## 下一步的唯一顺序

1. 每个交易日收盘后运行 `daily_paper_pipeline.sh YYYY-MM-DD`，它会先刷新并发布 release，失败即不写 paper session。
2. `v4` 的首日为 `2026-07-20`；它会产生 T+1 订单，下一交易日才会出现首笔模拟成交和 PnL。
3. 前 20 个交易日只验证运营、数据和成交偏差；至少 60 个交易日后才评价策略有效性。
