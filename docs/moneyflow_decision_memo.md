# 资金流修复决策备忘

这份备忘只做最终分层，不再扩展概念。

---

## 1. 结论先行

### Promote

- `flow_stable_value_turn`

### Watch

- `flow_calm_flow_turn`
- `flow_netmf_tech`
- `flow_stability`
- `flow_flow_smooth_turn`
- `anti_mom_decay_repair`

### Reject

- `mf_rev`

---

## 2. 为什么是这个分层

### 2.1 `mf_rev` 应该拒绝

证据链已经很一致：

- D1 / D3 / D5 IC 都不强
- `mf_rev_top10pct` 事件收益为负
- 没有结构过滤时，moneyflow 背离落到噪声里

所以它不适合继续做主路线。

### 2.2 `flow_stable_value_turn` 应该 Promote

它同时满足三件事：

- moneyflow 方向强
- 结构解释完整
- 结果在多个版本里都稳定前排

关键证据：

- `rank_ic = 0.088256`
- `sharpe = 1.8404`
- 第二版本仍有 `rank_ic = 0.082485`

这说明它不是偶然冒头，而是结构型修复候选。

### 2.3 `flow_calm_flow_turn` / `flow_netmf_tech` / `flow_stability` / `flow_flow_smooth_turn` 应该 Watch

它们都是真正的 moneyflow 修复分支，但目前各有短板：

- `flow_calm_flow_turn` 更稳，但 Sharpe 没有最高
- `flow_netmf_tech` Sharpe 高，但 IC 相对低一些
- `flow_stability` / `flow_flow_smooth_turn` 也不错，但优先级稍低

### 2.4 `anti_mom_decay_repair` 应该作为基线 Watch

它不是 moneyflow 主线，但非常适合当对照：

- 纯价格修复已经能做出可用结果
- moneyflow 修复必须证明自己能增量

---

## 3. 和 E5c 的关系

`E5c` 现在更像顺势入口，而不是 moneyflow 修复的替代。

- `E5c`：热度、共振、顺势
- `flow_stable_value_turn`：错杀修复、资金接盘

它们应该互补，不该重复。

如果后续对照里发现：

- 相关性不高
- 回撤不重叠
- 弱期互补

那就说明这条线是真的有组合价值。

---

## 4. 当前最小执行集

下一轮只跑这四个对象：

1. `flow_stable_value_turn`
2. `flow_calm_flow_turn`
3. `anti_mom_decay_repair`
4. `E5c`

目的：

- 确认主候选是否应该进策略库
- 判断 moneyflow 修复是否只是价格修复换壳
- 判断它是否能补 `E5c` 的弱区

---

## 5. 如果要一句话总结

> `flow_stable_value_turn` 是当前 moneyflow 修复线里最值得推进的主候选，`mf_rev` 已经可以退出主路线，`E5c` 则继续作为顺势入口。

