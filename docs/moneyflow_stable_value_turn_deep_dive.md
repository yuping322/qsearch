# flow_stable_value_turn 深挖结论

这份文档只回答一个问题：

> `flow_stable_value_turn` 是不是只是 moneyflow 候选里偶然冒出来的第一名，还是确实值得作为主候选继续推进？

当前证据更偏向后者。

---

## 1. 关键发现

`flow_stable_value_turn` 在 `output/multi_direction_mining/moneyflow_csi1000_h5.json` 里出现了两个版本，而且两个版本都排在最前面：

### 版本 A

- `rank_ic = 0.088256`
- `ic_ir = 0.2895`
- `sharpe = 1.8404`
- `turnover = 0.0697`

公式：

```text
rank(zscore(net_mf_vol) + zscore(negate(pb)) + zscore(negate(ts_corr(close, volume, 20))) + zscore(negate(ts_std(returns, 20))) + zscore(negate(turnover_rate_f)) + zscore(negate(circ_mv)))
```

### 版本 B

- `rank_ic = 0.082485`
- `ic_ir = 0.2377`
- `sharpe = 1.6139`
- `turnover = 0.0759`

公式：

```text
rank(zscore(net_mf_vol) + zscore(negate(pb)) + zscore(negate(ts_corr(close, volume, 20))) + zscore(negate(ts_std(returns, 20))) + zscore(negate(turnover_rate_f)))
```

这两个版本说明：

- 主逻辑稳定
- 加不加小市值过滤都能维持前排
- 不是因为某一个额外字段偶然抬起来

---

## 2. 为什么它比别的 flow 更像主候选

对比几个相近候选：

- `flow_calm_flow_turn`
  - `rank_ic = 0.081171`
  - `sharpe = 1.2754`
- `flow_netmf_tech`
  - `rank_ic = 0.051297`
  - `sharpe = 2.2566`
- `flow_stability`
  - `rank_ic = 0.070057`
  - `sharpe = 1.6517`
- `flow_flow_smooth_turn`
  - `rank_ic = 0.059334`
  - `sharpe = 1.7843`

`flow_stable_value_turn` 的优势是：

1. Rank IC 最高
2. Sharpe 也很靠前
3. 结构解释最完整
4. 不是单靠净流入，而是结合了：
   - 低估值
   - 价量稳定
   - 低波动
   - 低拥挤
   - 小市值

所以它比“纯 flow”或“纯 price repair”都更像可交易短周期修复策略。

---

## 3. 它的缺点也很明确

### 3.1 会偏慢

失败模式写得很清楚：

- `资金流反转时会偏慢`

这意味着：

- 它不适合追最早的反弹点
- 更适合吃修复中段

### 3.2 不适合极端主升

一旦进入爆量主升或题材疯涨阶段，它可能钝化。

### 3.3 容量可能中等偏低

虽然 turnover 不高，但它很可能仍然是：

- 结构型
- 修复型
- 不会特别宽

这意味着它更像补位策略，而不是大容量底仓。

---

## 4. 和 E5c 的关系

`E5c` 是：

- 顺势
- 热度扩散
- beta + alpha 的进攻入口

`flow_stable_value_turn` 更像：

- 错杀修复
- 资金接盘
- 下跌后修复窗口

所以两者是互补而不是替代。

理想分工：

- `E5c`：强的时候追强
- `flow_stable_value_turn`：强势追完之后、市场开始回吐时接修复

---

## 5. 当前的策略排序

### 主候选

1. `flow_stable_value_turn`

### 次候选

2. `flow_calm_flow_turn`
3. `flow_netmf_tech`
4. `flow_stability`

### 对照

5. `anti_mom_decay_repair`
6. `lowvol_qrepair_turn`
7. `value_qrepair_turn`

---

## 6. 结论

`flow_stable_value_turn` 不是偶然冒出来的一次性结果。

它的证据链目前是完整的：

- moneyflow 方向有数据
- candidate board 里它稳定前排
- 结构解释自洽
- 风险点明确
- 和 E5c 的角色差异清楚

所以它已经可以被定义为：

> **moneyflow 背离修复线的当前主候选**

下一步真正该做的是：

1. 和 `E5c` 做相关性 / 回撤重叠对照
2. 和 `anti_mom_decay_repair` 做修复增量对照
3. 看 2024 / 2025 / 2026 弱期是否稳定
