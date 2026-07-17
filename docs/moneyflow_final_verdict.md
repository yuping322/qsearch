# 资金流背离修复 Final Verdict

这份文档是当前研究的终稿式收口。
它回答三件事：

1. 哪些因子值得保留
2. 哪些策略形态更像真的
3. 这条线还剩什么没补完

---

## 1. 结论

当前最可信的方向不是裸 `mf_rev`，而是结构化修复。

### 保留

- `flow_stable_value_turn`，主候选
- `flow_calm_flow_turn`，稳态补充
- `flow_netmf_tech`，进攻补充
- `turnover_reverse`，价格/换手修复基线
- `rev3`，短反转补充
- `ind_rev`，行业内修复补充
- `anti_mom_decay_repair`，纯价格基线
- `E5c`，顺势入口对照

### 放弃主路线

- `mf_rev`

---

## 2. 当前最强证据

### 2.1 `flow_stable_value_turn`

来自 `output/multi_direction_mining/moneyflow_csi1000_h5.json`：

- `rank_ic = 0.088256`
- `sharpe = 1.8404`
- `turnover = 0.0697`

另一个版本：

- `rank_ic = 0.082485`
- `sharpe = 1.6139`

这说明它不是偶然噪声，更像结构型修复候选。

### 2.2 `flow_calm_flow_turn`

- `rank_ic = 0.081171`
- `sharpe = 1.2754`

说明稳态过滤有价值，只是爆发性不如主候选。

### 2.3 `flow_netmf_tech`

- `rank_ic = 0.051297`
- `sharpe = 2.2566`

说明它更像进攻补充，风格和主候选不同。

### 2.4 `mf_rev`

来自事件研究：

- `mf_rev_top10pct` D3 mean_ret = `-0.0020`
- D1 / D3 / D5 IC 都偏弱

说明裸 moneyflow 背离不成立。

---

## 3. 策略角色

### 主策略

`flow_stable_value_turn`

角色：

- 错杀修复
- 资金接盘
- 低拥挤短周期进攻入口

缺点：

- 资金流反转时偏慢
- 2022 / 2023 偏弱
- 容量不会大
- 不会天天有信号

### 补充策略

`flow_netmf_tech`

角色：

- 更进攻的资金流确认

缺点：

- 趋势爆发时会迟钝
- 对窗口更挑

### 稳态补充

`flow_calm_flow_turn`

角色：

- 低波、VWAP 稳态修复

缺点：

- 爆量主升段会钝化

### 基线

`anti_mom_decay_repair`

角色：

- 纯价格修复对照

意义：

- 检验 moneyflow 是否真的有增量

---

## 4. 和 E5c 的关系

E5c 继续保留为顺势入口。

- `E5c`：顺势、共振、热度扩散
- `flow_stable_value_turn`：错杀修复、资金接盘

当前更像互补，而不是替代。

但要注意：

- 现在更多是基于角色判断和 proxy 证据
- 还缺一份严格的同口径重叠/回撤重叠报告

---

## 5. 当前还差什么

这条线已经能进入候选库，但还差最后一层严审：

1. `flow_*` 与 `E5c` 的同口径重叠 / 回撤重叠
2. `flow_stable_value_turn` 与 `anti_mom_decay_repair` 的成本后增量对照
3. `flow_netmf_tech` 是否能在更严格的窗口里保持进攻性

这三项不补完，研究还不算彻底封口。

---

## 6. 最后的话

> 当前这条线已经足够明确：主候选是 `flow_stable_value_turn`，裸 `mf_rev` 应该退出主路线，`E5c` 负责顺势窗口，moneyflow 负责修复窗口。

