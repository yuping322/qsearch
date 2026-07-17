# 资金流修复实验 Playbook

这份 playbook 是给下一轮实际开跑用的，不再做方向讨论。

---

## 1. 实验目标

只验证三件事：

1. `flow_stable_value_turn` 是否真的是 moneyflow 修复主候选
2. 它是否比 `anti_mom_decay_repair` 多出一层增量
3. 它是否和 `E5c` 足够互补

---

## 2. 固定对象

### 主候选

- `flow_stable_value_turn`

### 次候选

- `flow_calm_flow_turn`
- `flow_netmf_tech`

### 价格修复基线

- `anti_mom_decay_repair`

### 顺势入口

- `E5c`

---

## 3. 实验顺序

### Step A

比较 `flow_stable_value_turn` 和 `anti_mom_decay_repair`

看：

- D3 / D5 收益
- Sharpe
- 最大回撤
- 换手
- 弱期是否失效

### Step B

比较 `flow_stable_value_turn` 和 `E5c`

看：

- 日收益相关性
- 回撤重叠
- 谁在强势 / 弱势窗口里更有用

### Step C

再看 `flow_calm_flow_turn` 和 `flow_netmf_tech`

目的：

- 判断 moneyflow 修复是否存在不同风格分支

---

## 4. 判断门槛

主候选通过条件建议如下：

- D3 或 D5 成本后为正
- Sharpe > 0.5
- 2024 / 2025 / 2026 不全部反向
- 与 `E5c` 相关性不高
- 与 `anti_mom_decay_repair` 有增量，而不是复述

---

## 5. 预期结论格式

如果这轮做完，结论应该能收敛成以下三类之一：

### Promote

- `flow_stable_value_turn` 可以进入策略库

### Watch

- 有增量，但样本或窗口还不够稳

### Reject

- moneyflow 修复只是价格修复换壳

---

## 6. 当前经验判断

现在最像样的排序仍然是：

1. `flow_stable_value_turn`
2. `flow_calm_flow_turn`
3. `flow_netmf_tech`
4. `anti_mom_decay_repair`
5. `E5c`

其中：

- `flow_stable_value_turn` 是 moneyflow 主候选
- `anti_mom_decay_repair` 是最重要的基线
- `E5c` 是顺势入口，不是 moneyflow 修复的替代物

