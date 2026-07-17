# 行业热度 Beta + Alpha 调研结论

## 1. 这条线可信不可信

当前结论是：**可信，值得保留，但它是窗口型进攻策略，不是全天候主仓。**

证据链已经比较完整：

- 行业热度有梯度，`diffusion` 明显优于 `retreat`
- 板块内 alpha 不是空的，`low_turn_strong` 和 `pullback_strong` 都有正向信号
- 简单组合后能形成可交易的形状，不是纯纸面因子

但它也有清楚的边界：

- 回撤不轻；
- 容量有限，但比涨停 / LHB 好；
- 弱年份会掉队；
- 和 E5c 仍有不小的回撤重叠。

---

## 2. 现在最像样的策略是什么

当前最值得保留的版本是：

```text
beta gate = diffusion
alpha     = low_turn_strong
backup    = pullback_strong
hold      = D3
```

更完整一点可以写成：

```text
beta gate = industry_excess_ret + breadth + amount_expansion + limit_up_count
alpha     = low_turn_strong + pullback_strong
overlay   = HSGT + moneyflow + margin_detail
```

如果只保留一版，优先保留前者。

---

## 3. 哪些地方已经有结果

### 3.1 行业 beta gate

- `diffusion` 状态是正向的
- `retreat` 状态明显更差
- 行业热度分层不是噪声

这意味着“先找热板块，再做板块内选股”是成立的。

### 3.2 板块内 alpha

- `low_turn_strong` 是当前主因子
- `pullback_strong` 是备选因子
- `moneyflow_hold` 当前不该当主攻

### 3.3 组合层

简单组合能跑出正向形状，但还不够证明它是强互补主仓。

---

## 4. 这条线的主要缺点

### 4.1 容量不是无限的

它比涨停 / LHB 好，但不是大容量全市场策略。

### 4.2 对市场状态敏感

在 `diffusion` 时好，在 `retreat` 时差，这很正常，但也意味着它不是无脑常开。

### 4.3 回撤会重叠

当前它和 E5c 不是完全不同的世界，压力期还是会共振。

### 4.4 选股数不总是很多

这类短周期进攻策略天然有“选不满”的情况。

---

## 5. 现在该怎么用它

最合理的用法是：

1. 把它当作热板块进攻入口；
2. 只在 `diffusion` 里做；
3. 主攻 `low_turn_strong`；
4. `pullback_strong` 作为补充；
5. 用 `HSGT / moneyflow / margin_detail` 做确认；
6. 不把它包装成全天候主仓。

---

## 6. 现在不该做什么

- 不要再频繁扩因子池；
- 不要把 `THS` 直接抬成第一主输入；
- 不要把 `moneyflow_hold` 当主因子；
- 不要把这条线包装成稳定、无缺点、全天候策略。

---

## 7. 下一步最值得做的事

### P0

1. 固定 `diffusion` gate 和 `low_turn_strong` 主因子口径；
2. 做严格的分年、分状态、分容量压测；
3. 完整对照 E5c 的相关性和回撤重叠。

### P1

1. 加 `HSGT` 看弱年是否降损；
2. 加 `moneyflow` 看承接是否改善；
3. 加 `margin_detail` 看拥挤是否可控。

### P2

1. 再考虑 `forecast / express / fina_indicator`；
2. 最后才考虑 `THS` 题材层增强。

### 数据补充优先级

如果只从“先补什么数据”看，建议顺序是：

1. `THS` 题材 / 成分历史
2. `HSGT` 北向资金
3. `moneyflow` 全量面板
4. `margin_detail`
5. 行业 ETF / 板块指数载体
6. 公告 / 新闻 / 事件标题流
7. 机构一致预期 / 盈利预测变化
8. 机构持仓 / 主动资金结构

前四个是第一轮最值得补的，后四个是增强层。

---

## 8. 一句话结论

**行业热度这条线是真的有东西，但最好的定位不是“主仓神策略”，而是“热板块进攻窗口 + 板块内低换手强势选股”，当前最强版本就是 `diffusion + low_turn_strong / pullback_strong`。**
