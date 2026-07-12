# 当前程序进展与可信边界

## 1. 本文用途

本文固定“现在已经有什么”这一基线。后续设计、迁移和子调研都必须以这里为起点，不能重复建设，也不能把代理结果误写成正式终审结果。

盘点日期：`2026-07-12`。

当前入口：`scripts/short_alpha_review.py`。

当前输出：`output/short_alpha_review/latest/`。

## 2. 当前程序已经完成

| 能力 | 当前实现 | 完成度 | 备注 |
|---|---|---:|---|
| 四策略读取 | `load_e5c/load_industry_heat/load_structure_repair/load_lhb_overlay` | 已完成 | 输入质量并不一致 |
| 股票代码统一 | `to_stock_code` | 已完成 | 仍需覆盖北交所和异常代码测试 |
| 信号统一表 | `finalize_signal` | 部分完成 | 缺执行、版本和 provenance 字段 |
| 策略日表 | `standard_daily` | 部分完成 | 目前混有事件收益、非重叠收益、持有期收益 |
| 成本敏感 | `cost_sensitivity` | 研究可用 | 固定双边 bp，未按真实换手和成交填充计算 |
| 分年表现 | `yearly_board` | 已完成 | 尚无 research/validation/lockbox 固定切分 |
| 收益相关 | `pivot_returns` | 研究可用 | 输入还不是统一真实 daily PnL |
| 回撤/同亏 | `drawdown_frame/crash_overlap` | 研究可用 | 受 daily PnL 口径影响 |
| 持仓重叠 | `expand_active_holdings/holding_overlap` | 已完成第一版 | 按目标持有期展开，不含真实卖出和成交失败 |
| 容量表 | `capacity_board` | 代理 | 仅成交额比例估计，缺冲击成本和单票成交限制 |
| 组合与边际贡献 | `combo_board/pair_combo_board` | 研究可用 | 固定默认权重，缺资金占用和动态空仓处理 |
| 决策表和 memo | `decision_table/write_memo` | 第一版 | 规则仍写死在脚本中，尚未由 strategy card 驱动 |

## 3. 当前策略数据链

### 3.1 E5c

输入：

```text
analysis_v2/data_cache/factors/**/factors.parquet
analysis_v2/data_cache/market_data/daily/stock_daily/date=*/data.parquet
```

当前计算：

```text
factor_basis_ic_sma20
  + mean(factor_basis_mom_ic, factor_basis_mtrend_lowvol)
  -> 日截面标准化
  -> Top 选股
  -> close 到未来第 hold_days 日 close
```

可信边界：这是 E5c 的重建 proxy，不是已有 E5c 生产策略的逐日成交复现。当前 `hold_days=10`，且每个信号日收益按独立 D10 观察值年化，不能代表每天滚动开仓后的真实资金曲线。

### 3.2 行业热度

输入：

```text
output/d1d3_alpha_poc/focused_daily_signals.csv
output/d1d3_alpha_poc/focused_stock_signals.csv
```

当前计算：直接复用已有非重叠 D3 日收益和股票信号。它是四个策略中最接近可用策略信号的数据源，但仍缺 `T+1 open/VWAP`、成交限制和真实滚动 D3 资金会计。

### 3.3 资金流修复

输入：

```text
data/stocks/*.parquet
data/tushare/moneyflow/*.parquet
data/tushare/daily_basic/*.parquet
```

当前计算由资金流、估值、量价稳定、低波、低换手、小市值共同打分。当前策略 ID 在元数据和 loader 中曾出现 `moneyflow_repair`/`structure_repair` 两种命名，迁移时必须统一为 `moneyflow_repair`，旧名称只保留 alias。

可信边界：当前版本成本后失败，说明这个具体组合和执行代理不能准入；不代表所有资金流修复候选都应停止研究。

### 3.4 LHB overlay

输入：

```text
data/tushare/lhb_detail/lhb_detail_full.parquet
data/lhb_full.parquet
```

当前筛选：`机构买入 OR 龙虎榜净买额 > 0`。

当前收益：供应商字段 `上榜后5日` 或 `上榜后2日`。

可信边界：事件方向可以用于筛选候选，但收益列不能进入 admission/live 决策，必须重建 T+1 成交路径。

## 4. 最近一次结果

| strategy_id | 当前决策 | 0bp Sharpe | 15bp Sharpe | 当前主要判断 |
|---|---|---:|---:|---|
| `e5c` | Core | 0.64 | -0.32 | 保留主线，但结果来自 proxy |
| `industry_heat` | Window | 2.64 | 2.36 | 优先补真实执行与弱期复盘 |
| `lhb_overlay` | Watch | 0.19 | -0.19 | 仅事件证据，不能视为成交收益 |
| `moneyflow_repair` | Reject | 0.14 | -1.34 | 拒绝当前实现，保留方向研究资格 |

这些 Sharpe 不可横向当成完全同口径排名，因为四个输入的持有期和收益会计尚未统一。

## 5. 已知数据和会计问题

| 问题 | 影响 | 修复责任模块 |
|---|---|---|
| 无固定 `known_at` 时间戳 | LHB/盘后数据可能泄漏 | schema + PIT validator |
| 无 T+1 可成交状态 | 高收益票可能实际买不到 | execution/tradability |
| D3/D5/D10 不是统一 daily PnL | 相关、回撤和组合结果失真 | accounting/tranche |
| 成本固定扣两次 | 不反映真实换手、空仓和部分成交 | execution/cost |
| benchmark 不统一 | 超额不可完全比较 | review/benchmark |
| 结果未固定 lockbox | 反复调研会污染测试期 | review/periods |
| `search_count` 未落表 | DSR/PBO/FDR 无真实试验数 | registry/failure log |
| analysis_v2 使用相邻路径 | 环境和版本不可复现 | bridge + immutable lock |

## 6. 迁移前必须冻结的回归基线

迁移不得追求指标完全相同但允许无解释漂移。先冻结以下文件及 hash：

```text
signal_board.parquet
strategy_daily.parquet
single_strategy_board.csv
holding_overlap_matrix.csv
decision_table.csv
manifest.json
```

迁移验收分两层：

1. `legacy_compat` 模式：行数、主键集合、核心指标在数值容差内一致。
2. `admission_v1` 模式：允许因执行/会计修正改变收益，但必须生成差异归因表，解释变化来自信号、成交、成本、资金占用还是基准。

## 7. 下一里程碑

第一里程碑不是增加新策略，而是让 `industry_heat` 完整经过：strategy card -> signal schema -> T+1 tradability -> rolling D3 accounting -> lockbox -> decision。跑通后，再以同一接口迁入 E5c、LHB 和资金流修复。
