# 行业热度线 Canonical 执行顺序

这是一页版的唯一执行顺序。
后面所有研究、验证、对照，都尽量按这页来，不再反复改主线。

## 1. 当前固定主干

- `beta gate`: `diffusion`
- `alpha`: `low_turn_strong`
- `backup alpha`: `pullback_strong`
- `holding`: `D3` 为主，`D5` 为辅

这条线的定义是：

**先判断行业是否扩散，再只在扩散行业里做板块内 alpha 排序。**

## 2. 必做输入表

### 股票日频基础表

必需字段：

- `trade_date`
- `stock_code`
- `open` / `close` / `high` / `low` / `vwap`
- `amount` / `volume` / `turnover`
- `float_mv` / `total_mv`
- `is_st` / `suspend` / `new_stock`
- `limit_up` / `limit_down`
- `fwd_ret_1d` / `fwd_ret_3d` / `fwd_ret_5d` / `fwd_ret_10d`
- `next_open_ret` / `next_vwap_ret`

### 行业映射表

必需字段：

- `trade_date`
- `stock_code`
- `industry_l1`
- `industry_l2`

约束：

- 必须 PIT
- 不允许未来分类回填过去

### 行业热度日频表

建议包含：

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
- `moneyflow_net_inflow` if available

## 3. 第一步先验证什么

### 实验 A: 行业 beta gate

问题：

- 热行业是否真的更容易继续跑赢市场？

验证方式：

- 按 `ignition / diffusion / climax / retreat` 分组
- 看未来 `D3 / D5 / D10` 行业超额
- 按年份拆分 `2021-2026`

通过门槛：

- `diffusion` 明显优于 `climax / retreat`
- 分组有单调性
- 结果不是单一年份撑起来的

## 4. 第二步再验证什么

### 实验 B: 行业内 alpha 排序

问题：

- 在热行业里，能不能选出更好的股票？

验证方式：

- 只保留 `diffusion` 样本
- 只看行业内 rank
- 重点测 `low_turn_strong` 和 `pullback_strong`
- 看行业内 `D3 / D5` Rank IC

通过门槛：

- `low_turn_strong` 稳定为正
- `pullback_strong` 稳定为正
- 成本后仍有净收益

## 5. 第三步加什么

### 实验 C: 收口层

按这个顺序加：

1. `HSGT`
2. `moneyflow`
3. `margin_detail`
4. `THS`

每个只回答一个问题：

- `HSGT`: 市场 regime 是否支持热板块扩散？
- `moneyflow`: 板块里有没有真实承接？
- `margin_detail`: 拥挤和退潮能不能过滤掉？
- `THS`: 题材扩散是否能补行业盲区？

## 6. 最后才做什么

### 实验 D: 和 E5c 比较

只看四项：

- 日度收益相关性
- 回撤重叠
- 持仓重叠
- 弱年是否同步失效

通过门槛：

- 相关性低到有意义
- 回撤不要总在同一时点一起坏
- 组合后 Sharpe 更好

## 7. 最小可行版本

如果现在只做一个版本：

- 行业：申万二级
- gate：`diffusion`
- alpha：`low_turn_strong + pullback_strong`
- top 行业：5 个
- 每行业选股：5 到 10 只
- 持有：`D3 / D5`
- 成本：`0.15%` 单边

## 8. 不再做的事

- 不再扩主因子池
- 不再把 `moneyflow_hold` 扶成主因子
- 不再把 `beta_mom5` 重新包装成主线
- 不再把 `THS` 升成第一 gate
- 不再在 `retreat` 里硬追主攻

## 9. 一句话总结

**先找 `diffusion` 热行业，再用 `low_turn_strong / pullback_strong` 做行业内 alpha；`HSGT / moneyflow / margin_detail / THS` 只负责确认、过滤和补盲区。**
