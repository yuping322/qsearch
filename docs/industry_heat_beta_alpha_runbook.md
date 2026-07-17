# 行业热度 Beta + Alpha Runbook

这份 runbook 的目标很简单：

> 把行业热度这条线，从“有方向感”变成“可以按步骤验证的研究流程”。

先看 [industry_heat_execution_grade_checklist.md](./industry_heat_execution_grade_checklist.md)，再回来看这份 runbook。

当前主版本已经明确：

- beta gate: `diffusion`
- alpha: `low_turn_strong`
- backup alpha: `pullback_strong`
- 持有期优先看 D3，其次看 D5

这份 runbook 不再讨论“值不值得做”，只讨论“怎么把它测清楚”。

---

## 1. 当前可直接用的数据

根据仓库现状，下面这些目录已经在：

- `data/tushare/daily`
- `data/tushare/daily_basic`
- `data/tushare/stock_basic`
- `data/tushare/limit_list_d`
- `data/tushare/moneyflow`
- `data/tushare/margin_detail`
- `data/tushare/hsgt`
- `data/tushare/hsgt_top10`
- `data/tushare/ths_index`
- `data/tushare/ths_member`
- `data/tushare/index_daily`
- `data/tushare/index_weight`
- `data/tushare/index_classify`
- `data/tushare/forecast`
- `data/tushare/express`
- `data/tushare/fina_indicator`
- `data/tushare/lhb_detail`

这意味着第一轮不需要等补数，可以先做验证。

### 1.1 现有字段覆盖情况

刚核对过样本字段后，当前关键表大致是这样：

- `daily`
  - 有：`stock_code / trade_date / open / high / low / close / pre_close / vol / amount / pct_chg`
  - 缺：`vwap`、`turnover`、`float_mv`
  - 处理：`vwap` 可由日内资金流或分表补，`turnover / float_mv` 需要并表到 `daily_basic`

- `daily_basic`
  - 有：`ts_code / trade_date / close / turnover_rate / volume_ratio / pe / pb / ps / total_mv / circ_mv`
  - 缺：`stock_code` 别名
  - 处理：统一映射 `ts_code -> stock_code`

- `limit_list_d`
  - 有：`trade_date / stock_code / industry / pct_chg / amount / float_mv / total_mv / open_times / limit_times / limit`
  - 适合直接做：涨停生态、炸板强度、封板质量

- `moneyflow`
  - 有：`buy_lg_amount / sell_lg_amount / buy_elg_amount / sell_elg_amount / net_mf_amount / trade_count`
  - 适合直接做：承接、吸筹、资金背离修复

- `margin_detail`
  - 有：`rzye / rzmre`
  - 适合直接做：融资参与度、拥挤度门控

- `hsgt`
  - 有：`hgt / sgt / north_money / south_money`
  - 适合直接做：市场确认 gate

- `ths_index / ths_member`
  - 目前是静态表
  - 适合先做主题覆盖 / 历史成员框架

### 1.2 第一轮必须派生的字段

即使原始表齐了，第一轮还是要统一派生这几类：

- `fwd_ret_1d / 3d / 5d / 10d`
- `next_open_ret`
- `next_vwap_ret`
- `industry_excess_ret`
- `industry_breadth`
- `industry_amount_expansion`
- `crowding_penalty`
- `diffusion_state`

这些字段是后面所有实验共用的。

---

## 2. 三张核心表

### 2.1 股票日频基础表

至少要有：

- `trade_date`
- `stock_code`
- `open / close / high / low / vwap`
- `amount / volume / turnover`
- `float_mv / total_mv`
- `is_st / suspend / new_stock`
- `limit_up / limit_down`
- `fwd_ret_1d / 3d / 5d / 10d`
- `next_open_ret / next_vwap_ret`

这个表的职责只有三个：

1. 交易标签；
2. 可交易过滤；
3. 行业内 alpha 选股。

### 2.2 行业映射表

建议两层：

- 申万一级；
- 申万二级；
- 概念 / 题材作为后续增强。

字段：

- `trade_date`
- `stock_code`
- `industry_l1`
- `industry_l2`

必须是 PIT。

### 2.3 行业热度日频表

行业粒度建议至少包含：

- `ind_ret_1d / 3d / 5d`
- `ind_excess_ret`
- `up_ratio`
- `ret_gt_3pct_ratio`
- `ret_gt_5pct_ratio`
- `new_high_ratio`
- `limit_up_count`
- `limit_down_count`
- `amount_change`
- `turnover_change`
- `median_ret`
- `dispersion_top_bottom`
- `moneyflow_net_inflow`

---

## 3. 研究顺序

### Step 1: 只验证行业 beta

问题：

- 热行业未来 3 / 5 / 10 天是否跑赢市场？

做法：

1. 每天算行业 heat score。
2. 按热度分 5 组或 10 组。
3. 看未来行业超额收益。
4. 按年份拆分 2021-2026。
5. 特别看 2024 / 2025 / 2026。

推荐观察项：

- `diffusion` 是否稳定优于 `climax` / `retreat`
- 高热组是否持续跑赢低热组
- 是否只是 2025 一年贡献

通过门槛：

- 高热组未来收益显著高于低热组；
- `diffusion` 优于 `climax`；
- 2024/2025/2026 不出现明显反向。

### Step 2: 只验证行业内 alpha

问题：

- 在热行业里，能不能选出更好的股票？

做法：

1. 只在 top 热行业里选股。
2. 股票收益改成个股收益减所属行业收益。
3. 每天算行业内 rank IC。
4. 对比全市场 rank 与行业内 rank。

通过门槛：

- `low_turn_strong` 的 D3 / D5 IC 为正；
- `pullback_strong` 的 D3 / D5 IC 为正；
- 成本后仍有净收益；
- 不是纯 beta 复述。

### Step 3: 组合和互补性

问题：

- 它能不能作为 E5c 的互补策略？

组合参数：

- top 行业数：3 / 5 / 8；
- 每行业选股数：5 / 10 / 20；
- 持有期：3 / 5 / 10；
- 单行业权重上限：20% / 30%；
- 单边成本：0.10% / 0.15% / 0.30%。

重点看：

- 年化收益；
- Sharpe；
- 最大回撤；
- 胜率；
- 换手；
- 日均持仓数；
- 与 E5c 的 PnL 相关性；
- 与 E5c 的回撤重叠。

通过门槛：

- 成本后 Sharpe > 0.5；
- 与 E5c 日度相关性 < 0.5；
- 2026 不明显反向；
- 日均持仓数高于涨停 / LHB 类窗口策略。

---

## 4. 热度 score 的最小实现

第一版别太复杂，直接用四项：

```text
heat_score =
  industry_excess_ret
  + breadth
  + amount_expansion
  + limit_up_count
```

再加一个拥挤惩罚：

```text
heat_score_adj = heat_score - crowding_penalty
```

其中：

- `breadth` = 行业内上涨家数占比或涨超 3% / 5% 占比；
- `amount_expansion` = 行业成交额相对 20 日均值；
- `crowding_penalty` = 换手过高、炸板率上升、分化变大。

状态划分：

- `ignition`
- `diffusion`
- `climax`
- `retreat`

第一轮只要把 `diffusion` 和 `retreat` 区分清楚就行。

---

## 5. alpha 的最小实现

### 5.1 `low_turn_strong`

建议特征：

- 行业内 3 / 5 日相对强度；
- 换手率分位低；
- 成交额放大但不过热；
- 离 20 日高点不远；
- 排除 ST / 停牌 / 新股 / 涨跌停不可买样本。

### 5.2 `pullback_strong`

建议特征：

- 处于 `diffusion` 行业；
- 个股 5 / 10 日相对强；
- 当日或 2 日回撤；
- 资金流不弱；
- 没有明显破位。

### 5.3 不要第一轮硬推的

- 纯均值回归；
- 纯超跌反弹；
- 只在训练集很漂亮的 MA / BIAS 变体；
- 只看财务慢变量的因子。

---

## 6. 增强层

这些数据不抢主信号位，但值得做增益测试。

### 6.1 `HSGT`

看市场确认是否能降低弱年回撤。

### 6.2 `moneyflow`

看板块内承接是否能提高有效持仓。

### 6.3 `margin_detail`

看拥挤度是否能降低尾部回撤。

### 6.4 `THS`

这一轮先做对照，不做主 gate。

---

## 7. 最值得先做的 5 个实验

1. `industry_excess_ret_5d` + `breadth`
2. `diffusion` 对 D3 / D5 超额的分层
3. `low_turn_strong` 在热行业内的 rank IC
4. `pullback_strong` 在热行业内的 rank IC
5. `moneyflow` / `margin_detail` 对上述 alpha 的增益

---

## 8. 最小可行版本

如果只做最小版本，建议按这个顺序：

1. 申万二级行业；
2. `heat score = 行业超额 + 上涨家数占比 + 成交额放大 + 涨停数量`；
3. 每天选 top 5 热行业；
4. 行业内用 `low_turn_strong + pullback_strong` 选股；
5. 持有 5 / 10 天；
6. 与 E5c 比相关性和回撤重叠。

---

## 9. 数据补充顺序

如果第一轮骨架能跑起来，但你还想继续把这条线做厚，建议按下面顺序补数据：

1. `THS` 题材 / 成分历史
2. `HSGT` 北向资金
3. `moneyflow` 全量面板
4. `margin_detail`
5. 行业 ETF / 板块指数载体
6. 公告 / 新闻 / 事件标题流
7. 机构一致预期 / 盈利预测变化
8. 机构持仓 / 主动资金结构

前四个优先级最高，主要负责 gate、confirmation、risk filter。  
后四个放在增强层，等第一轮结构站稳后再接。

## 10. 当前数据缺口判断

现在不是“数据完全不够”，而是“可以先做，但要承认字段不是一口气全齐”。

当前最值得补的，不是再补一堆价格表，而是：

1. `vwap` 的统一落表口径；
2. `industry_map_pit` 的历史映射；
3. `THS` 的成员历史版本；
4. `vwap / next_open` 的交易执行收益；
5. 行业热度的历史分层结果。

如果只做第一轮验证，这些缺口里真正会卡住的是前 3 项；后 2 项可以先派生。

如果这个版本不行，就先不要上概念、新闻和更复杂模型。

如果这个版本有效，再往上加：

- 题材热度；
- 资金流；
- 融资融券；
- 业绩预告 / 快报；
- 基本面确认。
