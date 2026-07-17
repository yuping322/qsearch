# 行业热度 + 板块内 Alpha 执行清单

这是一页版的执行顺序。
目标不是再解释逻辑，而是把下一轮研究直接拆成可跑的动作。

## 1. 先做什么

### Step A: 生成三张核心表

#### A1. 股票日频基础表

必须字段：

- `trade_date`
- `stock_code`
- `open` / `close` / `high` / `low` / `vwap`
- `amount` / `volume` / `turnover`
- `float_mv` / `total_mv`
- `is_st` / `suspend` / `new_stock`
- `limit_up` / `limit_down`
- `fwd_ret_1d` / `fwd_ret_3d` / `fwd_ret_5d` / `fwd_ret_10d`
- `next_open_ret` / `next_vwap_ret`

用途：

- 做收益标签
- 做可交易过滤
- 做板块内 alpha 排序

#### A2. 行业映射表

必须字段：

- `trade_date`
- `stock_code`
- `industry_l1`
- `industry_l2`

约束：

- 必须 PIT
- 不能用未来行业分类回填过去

#### A3. 行业热度日频表

按行业、按日聚合：

- `ind_ret_1d` / `ind_ret_3d` / `ind_ret_5d`
- `ind_excess_ret`
- `up_ratio`
- `strong_up_ratio`
- `new_high_ratio`
- `limit_up_count`
- `limit_down_count`
- `amount_change`
- `turnover_change`
- `median_ret`
- `dispersion`
- `flow_ratio` if available

用途：

- 判断行业是否真的扩散
- 判断行业热度是否可交易

## 2. 先验证什么

### Step B: 只验证行业 beta gate

问题：

- 热行业是否真的更容易继续跑赢

做法：

- 每天给行业算 heat score
- 按热度分 5 组或 10 组
- 看未来 `D3 / D5 / D10` 行业超额
- 分年份看 `2021-2026`

重点判断：

- `diffusion` 是否明显优于 `climax / retreat`
- 是否不是单一年份撑起来的

通过标准：

- 热度分组有单调性
- `diffusion` 稳定最好
- `retreat` 稳定最差

## 3. 再验证什么

### Step C: 只在热行业里做 alpha 排序

问题：

- 同样在热行业里，能不能选出更好的股票

候选 alpha：

- `low_turn_strong`
- `pullback_strong`

做法：

- 只保留 `diffusion` 行业样本
- 对个股做行业内 rank
- 看行业内 `D3 / D5` Rank IC
- 看 Top 组是否跑赢行业均值

通过标准：

- Rank IC 为正
- Top 组收益显著更好
- 成本后仍有优势

## 4. 再往后做什么

### Step D: 加过滤层

候选过滤：

- `HSGT north/south`
- `moneyflow`
- `margin_detail`
- `regime_volatility`
- `regime_trend`
- `adl_divergence`
- `mcclellan`

目标：

- 压弱年回撤
- 降低退潮期误伤

判断：

- 回撤下降
- 收益不明显塌掉
- 好窗口不过度被关掉

## 5. 最后看什么

### Step E: 和 E5c 做互补性检查

检查项：

- 日度收益相关性
- 回撤重叠
- 持仓重叠
- 弱年是否同步失效

通过标准：

- 相关性不要太高
- 回撤不要总在同一时点一起坏
- 组合后 Sharpe 更好

## 6. 最小可行版本

如果只做一个版本：

- 行业：申万二级
- gate：`diffusion`
- alpha：`low_turn_strong + pullback_strong`
- top 行业：5 个
- 每行业选股：5 到 10 只
- 持有：`D3 / D5`
- 成本：`0.15%` 单边

## 7. 一句话收口

先看行业是否扩散，再只在扩散行业里做排序。
如果这一步不成立，后面的资金流、题材、事件都先降级。
