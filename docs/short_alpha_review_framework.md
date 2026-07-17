# Short Alpha Review Framework

这个框架用于把短周期进攻型策略放进同一张终审表。

目标不是重新开发因子引擎，而是复用现有研究产物，统一回答：

- 单策略成本后是否还有收益；
- 弱期和回撤是否集中；
- 和现有策略的收益、回撤、持仓是否重叠；
- 加入组合后有没有边际贡献；
- 缺点是容量小、成本敏感、选不满，还是退潮失效。

## 入口

```bash
python3 scripts/short_alpha_review.py
```

默认输出：

```text
output/short_alpha_review/latest/
```

主要参数：

```bash
python3 scripts/short_alpha_review.py \
  --start 2021-01-01 \
  --cost 0.0015 \
  --e5c-top-pct 0.30 \
  --e5c-hold-days 10 \
  --moneyflow-top-n 30 \
  --moneyflow-hold-days 5
```

## 当前接入的策略

| strategy_id | 来源 | 说明 |
|---|---|---|
| `e5c` | `analysis_v2/data_cache/factors` | 用 E5c 因子列现场生成 proxy 信号 |
| `industry_heat` | `output/d1d3_alpha_poc/focused_*` | 复用已验证的行业热度 focused D3 信号 |
| `moneyflow_repair` | `data/stocks` + `data/tushare/moneyflow` + `daily_basic` | 重建 `flow_stable_value_turn` proxy |
| `lhb_overlay` | `data/tushare/lhb_detail` 或 `data/lhb_full.parquet` | 事件 overlay，当前用本地事件后收益 |

## 核心产物

| 文件 | 用途 |
|---|---|
| `signal_board.parquet/csv` | 统一信号表，后续新策略都要转成这个格式 |
| `strategy_daily.parquet/csv` | 统一日度收益表 |
| `single_strategy_board.csv` | 单策略收益、回撤、胜率、持仓数量 |
| `yearly_board.csv` | 分年表现 |
| `cost_sensitivity.csv` | 0/10/15/30bp 成本压测 |
| `capacity_board.csv` | 选股数、空仓率、容量 proxy |
| `pnl_correlation_matrix.csv` | 收益相关 |
| `drawdown_correlation_matrix.csv` | 回撤相关 |
| `crash_day_overlap_matrix.csv` | 大亏日重叠 |
| `holding_overlap_matrix.csv` | 活跃持仓重叠 |
| `combo_board.csv` | 按默认权重逐步加入策略后的组合表现 |
| `decision_table.csv` | Core / Window / Overlay / Watch / Reject |
| `decision_memo.md` | 自动生成的阶段性终审 memo |

## 新策略接入方式

最小接入只需要在 `scripts/short_alpha_review.py` 增加一个 loader，返回两张表：

```python
daily: pd.DataFrame
signals: pd.DataFrame
```

`daily` 至少包含：

```text
trade_date, gross_ret, net_ret, benchmark, gross_excess, net_excess, n_names
```

`signals` 至少包含：

```text
trade_date, stock_code, score, target_weight, beta_tag, alpha_tag
```

然后在 `run()` 的 `loaders` 列表中加入：

```python
("new_strategy_id", load_new_strategy)
```

同时在 `STRATEGY_META` 里补角色、默认权重和缺点标签。

## 当前注意事项

- `E5c` 当前是 analysis_v2 因子缓存生成的 proxy，不等价于生产执行回测。
- `LHB overlay` 当前使用本地事件后收益字段，适合做事件证据，不适合直接当实盘口径。
- `moneyflow_repair` 当前是轻量重建版，用于进入终审表；如果后面有正式信号文件，应优先改为读取正式信号。
- 这个框架故意暴露缺点，不追求把所有策略都打磨成漂亮结果。
