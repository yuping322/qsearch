# 资金流修复最终推荐

这份文档是当前研究的收口版，只保留最值得继续推进的候选和策略。

更新说明：后续深挖已经补充了更谨慎的判断，见 [结构化 Moneyflow 修复继续深挖判断](./moneyflow_next_depth_verdict.md)。`flow_stable_value_turn` 仍然保留 Promote，但 Promote 的是“结构化修复候选”，不是“moneyflow 单因子已证明是主贡献”。

---

## 1. 最终分层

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

## 2. 为什么 `flow_stable_value_turn` 最值得推

它同时满足三个条件：

1. moneyflow 方向实测最强
2. 结构解释完整
3. 不是靠单一字段偶然冒头

关键结果：

- `rank_ic = 0.088256`
- `sharpe = 1.8404`
- 第二版本仍有 `rank_ic = 0.082485`

这说明它更像是一个稳定的结构型修复候选，而不是一次性噪声。

---

## 3. 为什么 `mf_rev` 要退出主路线

证据已经比较一致：

- D1 / D3 / D5 IC 都不强
- `mf_rev_top10pct` 事件收益为负
- 裸 moneyflow 容易落到噪声

所以它不适合继续作为主策略候选。

---

## 4. 为什么 `anti_mom_decay_repair` 要保留

它是最重要的纯价格修复基线。

意义不在于它一定最强，而在于：

- 能检验 moneyflow 修复是不是只是换壳
- 能判断 moneyflow 是否真有增量

---

## 5. 和 `E5c` 的定位

`E5c` 继续保留为顺势入口。

- `E5c`：顺势、共振、热度扩散
- `flow_stable_value_turn`：错杀修复、资金接盘

两者应该是互补关系。

如果后续对照里：

- 相关性低
- 回撤不重叠
- 弱期能互补

那这条线就有实在的组合价值。

---

## 6. 当前最小执行集

下一轮只看四个对象：

1. `flow_stable_value_turn`
2. `flow_calm_flow_turn`
3. `anti_mom_decay_repair`
4. `E5c`

这是当前最小、也是最有价值的验证包。

---

## 7. 当前建议

### 进入策略库的优先级

1. `flow_stable_value_turn`

### 继续观察

1. `flow_calm_flow_turn`
2. `flow_netmf_tech`
3. `flow_stability`
4. `flow_flow_smooth_turn`
5. `anti_mom_decay_repair`

### 不再主攻

1. `mf_rev`

---

## 8. 一句话总结

> 当前 moneyflow 修复线的最佳答案是 `flow_stable_value_turn`，它应与 `anti_mom_decay_repair` 和 `E5c` 形成三角对照，而不是继续在裸 `mf_rev` 上消耗时间。
