# daily_strategy_pnl Schema 1.0

## 1. 语义和主键

一行表示一个策略版本在一个交易日、一个执行场景下的真实资金收益。空仓日也必须存在，收益为 0，`is_active=false`。

主键：

```text
run_id + strategy_id + strategy_version + execution_scenario + trade_date
```

## 2. 字段

| 字段 | 类型 | 必需 | 说明 |
|---|---|---:|---|
| `run_id` | string | yes | 运行 ID |
| `schema_version` | string | yes | `daily_pnl/1.0` |
| `strategy_id/version` | string | yes | 策略版本 |
| `execution_scenario` | string | yes | entry/cost/capacity 配置 hash |
| `trade_date` | date | yes | PnL 归属交易日 |
| `period_label` | string | yes | research/validation/lockbox |
| `gross_return` | float64 | yes | 费用前组合日收益 |
| `commission_return` | float64 | yes | 佣金拖累，非正 |
| `tax_return` | float64 | yes | 印花税拖累，非正 |
| `impact_return` | float64 | yes | 冲击成本拖累，非正 |
| `net_return` | float64 | yes | 上述相加 |
| `benchmark_return` | float64 | no | 同日统一基准收益 |
| `gross_excess` | float64 | no | gross - benchmark |
| `net_excess` | float64 | no | net - benchmark |
| `capital_allocated` | float64 | yes | 策略可用资金 |
| `capital_invested` | float64 | yes | 实际持仓市值 |
| `capital_usage` | float64 | yes | invested/allocated |
| `turnover` | float64 | yes | 当日买卖金额/allocated |
| `active_tranches` | int32 | yes | 活跃批次 |
| `active_positions` | int32 | yes | 活跃股票数 |
| `requested_notional` | float64 | yes | 请求成交金额 |
| `filled_notional` | float64 | yes | 实际成交金额 |
| `fill_ratio` | float64 | yes | `[0,1]` |
| `is_active` | bool | yes | 是否有持仓或交易 |
| `nav` | float64 | yes | 从 1 开始复利净值 |

## 3. 会计不变量

- `net_return = gross_return + commission_return + tax_return + impact_return`，容差 `1e-12`；
- 空仓日 `capital_usage=0`、active positions/tranches 为 0、return 为 0；
- 不能用 D3 单笔收益复制/除以 3 生成 daily return；
- 每个 tranche 每天按实际持仓贡献 PnL；
- 成交失败的资金保持现金，不自动获得基准收益；
- 组合比较使用相同交易日历，缺失行不能直接当 0，必须先判断是空仓还是数据缺失；
- benchmark 定义和版本写入 manifest。

## 4. 配套账本

`tranche_ledger`：tranche_id、signal date、planned/actual entry/exit、capital allocation、status。

`trade_ledger`：trade_id、order side、requested/filled shares、price、fees、reject reason。

`holdings`：date、tranche_id、stock、shares、price、market value、weight、unrealized PnL。

daily PnL 必须可以由 trade + holdings 重建；不能只保存最终收益列。

## 5. 现有 `strategy_daily` 的迁移

当前 `gross_ret/net_ret` 先映射为 `legacy_observation_return`，不直接称为 daily PnL。只有通过 tranche accounting 重建后，才写 `daily_strategy_pnl.parquet`。迁移报告需同时保留 legacy 与 new 两列。
