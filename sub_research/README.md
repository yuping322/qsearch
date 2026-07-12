# 子调研索引

并行子调研统一从这里登记。

先复制 [TASK_TEMPLATE.md](TASK_TEMPLATE.md) 建立任务，完成后按 [INTEGRATION_CHECKLIST.md](INTEGRATION_CHECKLIST.md) 验收。完整 artifact contract 见 [SUB_RESEARCH_GUIDE.md](../SUB_RESEARCH_GUIDE.md) 和 [research_delivery.schema.md](../schema/research_delivery.schema.md)。

当前建议任务：

| ID | 主题 | 优先级 | 输出 |
|---|---|---:|---|
| A | E5c 真实执行口径 | P0 | `e5c_execution_review.md` |
| B | 可成交性与容量模型 | P0 | `tradability_rules.md` |
| C | Gate 单独评审 | P0 | `gate_review_board.csv` |
| D | LHB point-in-time | P1 | `lhb_pit_report.md` |
| E | 资金流修复重建 | P1 | `moneyflow_repair_review.md` |
| F | 风格归因与中性化 | P1 | `style_attribution_board.csv` |
| G | 混合持有期资金会计 | P0 | `daily_pnl_builder_review.md` |
| H | 框架级过拟合与失败库 | P1 | `failure_registry_schema.md` |
| I | jk2bt 策略接入盘点 | P0 | [jk2bt_strategy_inventory.md](jk2bt_strategy_inventory.md) |
| J | 打板/竞价真实成交链 | P0 | `auction_limit_execution_review.md` |
| K | 错杀反弹与资金修复对照 | P0 | `rebound_repair_family_review.md` |
| L | 低相关事件/结构策略候选 | P1 | `event_structure_low_corr_review.md` |

每个子调研必须遵守 [SUB_RESEARCH_GUIDE.md](../SUB_RESEARCH_GUIDE.md)。

## 推荐执行波次

```text
Wave 1: B 可成交性 + G 资金会计 + H 失败注册表
Wave 2: A E5c + D LHB + E Moneyflow（依赖 Wave 1 contract）
Wave 3: C Gate + F Style（依赖统一 daily PnL/holdings）
Wave 4: I-L 外部策略簇（使用同一 ExternalSignalAdapter contract）
```

Wave 1 先固定公共输入输出，否则策略任务会各自造一套执行收益，最终无法合并。

## jk2bt 并行拆分

`/Users/yuping/Downloads/git/jk2bt-main/strategies` 不作为一个大策略池直接验证，先按同亏簇拆分：

| 簇 | 主题 | 接入方式 |
|---|---|---|
| D | 打板、竞价、首板、连板、龙虎榜 | 先登记 strategy card；补竞价/涨停可成交后再进 signal_board |
| R | 错杀、超跌、恐慌反转 | 优先和 `moneyflow_repair` 同口径对照 |
| E | 财报、业绩跳空、事件日历 | 做低相关窗口腿，重点查 PIT |
| A | 基金溢价、结构套利 | 独立资产策略池，先补数据链 |
| T | 均线黏合、突破、趋势跟随 | 做趋势簇基准和 D/R 的低相关对照 |
| I | 日内方向、大小盘风格、ETF/指数层 | 多数作为 gate 或独立 ETF 策略 |
| X | ST 过滤、微盘宽度、空仓月、执行增强 | 作为过滤器/开关/执行模块，不直接宣传 alpha |
| F | 分钟价量、CGO、竞价量比等因子素材 | 进入因子子调研，不直接进组合 |
