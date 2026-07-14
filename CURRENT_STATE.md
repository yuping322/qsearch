# 当前程序进展与可信边界

盘点日期：`2026-07-13`。

本文是当前实际完成度的唯一权威文档。代码能生成回测文件，不等于策略收益已经通过终审，更不等于已经允许实盘。

## 1. 一句话状态

四条策略线已经接入同一个 registry、配置、Project-owned Local Provider、数据健康、PIT 检查、执行、滚动持仓、日度账本、组合和终审输出框架。上一轮发现的 allocation 重复、turnover 重复、错误 Promote 和 paper 未来数据问题已经修复；下一阶段重点是长期 paper 和数据质量，不是马上优化参数或自动开仓。

## 2. 四条策略迁移状态

| 注册版本 | 信号实现 | 执行/会计 | 工程状态 | 当前不能忽略的问题 |
|---|---|---|---|---|
| `e5c/d10_v1` | `strategies/e5c.py` | T+1 open、滚动 D10、手数和容量限制 | 已迁移 | 公式仍是 reconstruction proxy；需继续验证因子生产版本 |
| `industry_heat/tradable_diffusion_v1` | `strategies/industry_heat_regime.py` | T+1 VWAP、滚动 D3 | 已迁移 | PCR 发布时间假设、历史 ST、研究期弱、成本和容量敏感 |
| `lhb_overlay/vendor_event_v1` | `strategies/lhb.py` | T+1 VWAP、滚动 D3 | 已迁移 | LHB 真实发布时间未证明；事件样本和分类仍需长期 paper |
| `moneyflow_repair/v2_local_tushare` | `strategies/moneyflow.py` | T+1 VWAP、滚动 D5 | 已迁移 | 单位已收口；历史 ST、CSI1000 快照和资金流本地覆盖仍是 WARN |

“已迁移”只表示能由统一框架重放，不表示 Promote。旧 `focused_d3_v2`、`structure_repair` 仍只作为 legacy reference 或 diff alias。

## 3. 已完成的通用能力

| 能力 | 当前事实 |
|---|---|
| Registry 与 card | 校验策略 ID、版本、持有期、entry model、角色和 allocation |
| Config | `config/admission.yaml` 固定四策略、研究/验证/lockbox 分段和 12 个执行场景 |
| Signal schema | 主键、权重、`known_at <= decision_at`、schema/version/run/source fingerprint |
| Local Tushare Provider | 统一字段、单位、PIT policy、主键、严格缺文件阈值和实际读取文件 SHA256 |
| Data Catalog | card 声明快照保留为辅助诊断；实际读取、覆盖率和数据版本写入 `data_snapshot.json`、`data_read_audit.csv`、`data_coverage_board.csv` |
| 执行 | T+1 open/VWAP/close，停牌、涨跌停、ST、跳空、最低成交额、参与率、100 股取整、部分成交 |
| 账本 | D3/D5/D10 重叠 tranche、延迟退出、进出成本、现金、资金占用、turnover、NAV |
| 统一终审 | 单策略、period/year、成本执行、capacity、PnL/drawdown overlap、持仓 overlap、style、leave-one-out |
| Decision | 工程状态与收益结论分离，生成 `Promote/Watch/Reject/DataBlocked` 建议 |
| Regime/Activation | 生成市场状态、策略开关、profile、倍率、hard block 和 reason code；默认关闭，无自动开仓 |
| Paper 日级 | T 日信号、订单、模拟 fill、PnL、偏差和 manifest；同日同配置幂等，禁止 live routing |
| 可复现性 | run staging/publish、manifest、卡片/依赖/输入指纹和 Git 状态 |
| analysis_v2 | 固定 wheel `2.0.1` 仍可用于 metrics bridge，但 Local Tushare 路径不再强依赖；缺失时 manifest 明确标记 `UNAVAILABLE` |

## 4. 已验证运行

修复后的有效四策略工程 smoke：

```text
output/short_alpha_review/runs/framework_fixed_v4_20260713/
```

该运行覆盖 `2025-01-01` 至 `2025-06-12`，四策略均完成同一 runner 的信号、执行、账本、终审和组合输出。组合资金占用峰值约 `59.9%`，组合超额恒等式误差为 `0`，主组合持仓只来自 `next_vwap_15bp_2pct`。

更早的 smoke（包括 `framework_smoke_core_v6_20260713`、`framework_fixed_v2_20260713`）保留作问题复盘，不再作为最新实现依据。

该运行覆盖 `2025-01-01` 至 `2026-06-12`，四策略均生成信号和账本，组合资金占用不超过 100%。它的用途是验证工程链路，不是收益结论。

单策略全场景 smoke：

```text
output/short_alpha_review/runs/framework_all_scenarios_industry_20260713/
```

Local Tushare 数据层和资金流 v2 全量回放：

```text
output/short_alpha_review/runs/local_tushare_moneyflow_v2_verified_20260713/
```

该运行覆盖 `2025-01-01` 至 `2026-06-12`，共生成 `10,440` 条信号；`daily_basic`、`moneyflow` 和实际执行范围内 `stk_limit` 覆盖率分别为 `100%`、`98.09%`、`99.61%`。运行在 analysis_v2 不可用时仍为 `COMPLETE`。这证明本地数据工程链路，不构成策略收益终审。

历史 paper 日级 smoke：

```text
output/short_alpha_review/paper/current/
```

## 5. 当前必须保留的阻塞和警告

当前数据健康会按策略关联源数据，不再因为一个策略的数据问题全局阻塞其他策略。LHB 和 option PCR 仍为 `WARN`，原因是公告/发布时间仍采用假设；市场 regime 使用稳定 benchmark，但缺少涨跌停生态字段时会标记为 `UNKNOWN`，activation 默认关闭。

因此当前结论是：

- 工程框架：已达到第一版可长期运行的基线，组合、场景隔离、账本、turnover 和决策门槛已加入测试。
- 四策略收益：只完成同口径回放，尚未完成最终策略准入。
- 市场启停：已经能生成可审计计划，但默认关闭并需要人工批准。
- Paper：已经有 T 日待成交、T+1 模拟成交和历史持仓标记的日级可重复入口，但还不是连接行情和真实账户的服务。

## 6. 下一步边界

当前阶段只做通用框架收尾和长期 paper 基础，不新增策略、不新增结果展示、不做实盘路由、不做策略参数寻优。优先顺序是：

1. 按同一 Local Tushare 契约迁移行业热度所需的 PIT 行业和 PCR 数据；
2. 处理 E5c、LHB 的外部数据阻塞或明确降级边界；
3. 补精确历史 ST、指数成分和资金流缺失缓存，再冻结四策略全历史 manifest；
4. 以固定配置进入长期 paper，之后再单独评估策略参数是否适应当前市场。

## 7. Forward Paper 就绪状态

`run_paper.py` 已使用与 admission 相同的 Local Tushare Provider；不再走旧的直接文件读取路径。日级 paper 按 `--run-id` 隔离为独立 book，单日 session 不可变，book 根目录自动汇总信号、订单、成交、持仓、PnL 和数据健康，并可作为 `run_review.py --paper-dir` 的输入。

每次运行前可执行：

```bash
PYTHONPATH=short_alpha_admission_system/src \
  .venv/bin/python short_alpha_admission_system/run_paper.py \
  --trade-date YYYY-MM-DD --run-id forward_paper_v1 --check-only
```

`BLOCK` 会阻止相关策略生成当天新信号；LHB 无事件当天为 `WARN`，不被误判为数据失效。详细日常流程见 [FORWARD_PAPER_TRADING.md](FORWARD_PAPER_TRADING.md)。

截至本文盘点日，本地共同可执行数据仍只到 `2026-06-12`（`stk_limit` 为最早截止项）。因此功能已具备，但正式 forward 样本尚未开始；补齐数据后的历史日期只能标为 rehearsal/backfill，首个真正 forward session 必须在数据实时到达后创建。
