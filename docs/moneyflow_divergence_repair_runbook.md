# 资金流背离修复 Runbook

这份 runbook 只做一件事：把 [`moneyflow_divergence_repair_plan.md`](./moneyflow_divergence_repair_plan.md) 变成可执行的研究流程。

---

## 0. 默认研究口径

- 股票池：`CSI1000` 主测，`CSI500` 复核
- 预测周期：`D1` / `D3` 主测，`D5` 只做辅助
- 执行价：`T+1 open` 和 `T+1 VWAP`
- 单边成本：`0.15%`
- 压测成本：`0.10%` / `0.30%`
- 持仓方式：非重叠 D3 为主，单日修复做 D1 参照

---

## 1. 先做数据体检

### 1.1 moneyflow 覆盖审计

检查：

- 起止日期
- 覆盖股票数
- 每日行数
- 缺失字段
- 极值异常
- 与行情对齐情况

重点确认：

- `buy_lg_amount`
- `sell_lg_amount`
- `buy_elg_amount`
- `sell_elg_amount`
- `net_mf_amount`

如果缺字段，先补面板，不进入因子研究。

### 1.2 可交易样本过滤

过滤：

- ST
- 停牌
- 涨跌停不可成交
- 新股
- 极低成交额
- 极低流动性

输出一个 `tradability_filter_report`，记录每个过滤条件丢掉多少样本。

### 1.3 标签检查

至少准备：

- `fwd_ret_1d`
- `fwd_ret_3d`
- `fwd_ret_5d`
- `fwd_ret_10d`
- `T+1 open return`
- `T+1 VWAP return`

要求：

- 日期无泄漏
- 标签严格使用未来收益
- 执行价与信号日分离

---

## 2. 构造基准因子

先做简单字段，不上模型。

### 2.1 主力资金

```text
large_net = buy_lg_amount - sell_lg_amount
extra_net = buy_elg_amount - sell_elg_amount
main_net = large_net + extra_net
```

### 2.2 标准化

```text
main_net_amount_ratio = main_net / amount
main_net_float_ratio = main_net / float_mv
main_net_z20 = zscore(main_net_amount_ratio, 20)
main_net_sum3 = rolling_sum(main_net_amount_ratio, 3)
main_net_sum5 = rolling_sum(main_net_amount_ratio, 5)
main_net_delta3 = main_net_sum3 - lag(main_net_sum3, 3)
```

### 2.3 弱势价格条件

最少保留：

- `ret_1d < 0`
- `ret_3d < 0`
- `close < vwap`
- `close < ma20`

### 2.4 背离分数

```text
mf_div_score =
  z(main_net_amount_ratio)
+ z(main_net_sum3)
+ z(main_net_delta3)
- z(ret_3d)
```

只在价格弱势时启用。

---

## 3. 四个子策略

### A. 单日承接修复

条件：

- `ret_1d < 0`
- `main_net_amount_ratio` 截面 top 20%
- `amount` 不低
- 非跌停

持有：

- `1` 天
- `3` 天

验证点：

- D1 是否快速修复
- 第二天是否低开继续跌

### B. 三日资金持续承接

条件：

- `ret_3d < 0`
- `main_net_sum3 > 0`
- `main_net_sum3` 截面 top 20%
- `main_net_delta3 > 0`

持有：

- `3` 天
- `5` 天

验证点：

- 是否比 A 稳
- 是否更适合作为 E5c 的补充

### C. 行业内错杀修复

条件：

- `relative_ret_industry_3d < 0`
- `main_net_amount_ratio` 高于行业中位数
- 行业本身不是明显退潮

持有：

- `3` 天
- `5` 天

验证点：

- 是否减少系统性下跌误伤
- 是否优于全市场裸信号

### D. 放量下跌但资金承接

条件：

- `ret_1d < 0`
- `amount / amount_ma20 > 1.5`
- `main_net_amount_ratio > 0`
- `close` 不在最低点附近

持有：

- `1` 天
- `3` 天

验证点：

- 是否能抓恐慌后修复
- 是否会在大跌市里失效

---

## 4. 事件研究

按条件分组看四类样本：

- 价格跌 + 资金强
- 价格跌 + 资金弱
- 价格涨 + 资金强
- 价格涨 + 资金弱

每组输出：

- 样本数
- D1 / D3 / D5 平均收益
- 胜率
- 盈亏比
- 分年收益
- 分市场状态收益

这一步的目标不是选仓位，是确认逻辑是否成立。

---

## 5. 因子验证

只在触发样本里算，不做全市场乱算。

看这些：

- Rank IC
- 分年 IC
- 分行业 IC
- 与短反转因子的相关性
- 与 `E5c` 的相关性

如果一个因子只是短反转换皮，直接降级。

---

## 6. 极简组合回测

先做最少变量。

### 配置

- Top `20 / 30 / 50`
- 持有 `1 / 3 / 5` 天
- `T+1 open` 或 `T+1 VWAP`
- 成本 `0.15%`

### 重点看

- 净收益
- Sharpe
- 最大回撤
- 换手
- 选不出股票的天数
- 和 `E5c` 的收益相关性
- 和 `E5c` 的回撤重叠

---

## 7. regime gate

必须设置停做条件，不然这条线会在系统性下跌里接刀。

建议至少看这几类：

- 全市场下跌家数占比
- 跌停数量
- 成交额是否萎缩
- 涨停扩散是否退潮
- 行业是否整体转弱

如果下面情形同时出现，建议关闭修复型信号：

- 指数 3 日显著下跌
- 市场成交额收缩
- 跌停增加
- 热点扩散退潮

---

## 8. 与 E5c 的组合判断

这条线不是为了替代 `E5c`，而是为了补它。

判断顺序：

1. 两者是否同时赚钱
2. 两者是否在同一批股票上高度重叠
3. 两者的回撤是否同步
4. 资金流修复是否能补 `E5c` 的空窗

理想状态是：

- `E5c` 负责追强
- 资金流背离修复负责错杀修复
- 两者组合后减少空档期

---

## 9. 决策门槛

进入下一轮的最低条件建议是：

- D3 或 D5 成本后 mean > 0
- Sharpe > 0.5
- 2024 / 2025 / 2026 不全部反向
- 与 `E5c` 日收益相关性 < 0.5
- 回撤重叠不严重

如果只满足“看起来有故事”，但成本后不为正，就先放弃。

---

## 10. 推荐执行顺序

1. 重建 moneyflow 完整面板
2. 做 coverage / missing / outlier 报告
3. 做四个子策略事件研究
4. 选出最好 1-2 个版本
5. 做 IC 与相关性
6. 做极简组合回测
7. 跟 `E5c` 做回撤和相关性对照

---

## 11. 最终输出物

完成后，至少应该有：

- `moneyflow_data_gap_report`
- `moneyflow_event_study_report`
- `moneyflow_candidate_factor_board`
- `moneyflow_poc_strategy_report`
- `moneyflow_vs_e5c_comparison_memo`

如果这 5 份里有 3 份已经能说明问题，这条线就值得继续。
