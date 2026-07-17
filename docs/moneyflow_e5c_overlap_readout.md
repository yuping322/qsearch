# 资金流修复 vs E5c 现成重叠证据读数

这页只基于当前仓库里已经存在的 overlap / non-overlap 输出，
不再假设新的回测已经完成。

---

## 1. 我们已经能确认什么

### 1.1 修复侧候选不是“天天满仓、天天一样”

从 `output/d1d3_alpha_poc/focused_overlap_report.csv` 看，当前信号的重叠度不高：

- `all` 期平均信号日数：`274`
- 平均选股数：`1.85`
- 平均 active tranche positions：`2.73`
- 平均 active unique names：`2.59`
- 平均 duplicate rate：`0.0397`
- 平均相邻信号 Jaccard：`0.0818`

这说明：

- 该类修复信号本身就不是高频重复的
- 它更像窗口型策略，不像全天候底仓

### 1.2 2024 有更强的活跃度，但仍不是“全时段泛化”

按年份看：

- 2024 平均选股数：`3.15`
- 2024 平均 active unique names：`4.5`
- 2024 平均 duplicate rate：`0.0289`

这说明：

- 修复型信号在 2024 更容易展开
- 但它仍然是状态依赖的，不是每年同样强

### 1.3 非重叠 D3 组合是能跑的

从 `output/d1d3_alpha_poc/focused_nonoverlap_d3_report.csv`：

- `focused_beta_mom5_limit_hot_low_turnover`
- `mean_excess` 在 `0.0211 ~ 0.0288` 区间
- `sharpe_excess` 在 `3.56 ~ 4.52`
- `max_drawdown` 在 `-0.35 ~ -0.46`

这说明：

- 当前短周期 spine 是可组合的
- 非重叠 D3 能拿到明确的超额

---

## 2. 这对 moneyflow 修复意味着什么

`flow_stable_value_turn` 这条线更像窗口策略，不像永远开着的主仓。

结合它自己的属性：

- `rank_ic=0.088256`
- `sharpe=1.8404`
- `turnover=0.0697`

再结合 overlap readout：

- 信号并不总是密集重复
- 2024 比 2021-2023 更活跃
- 非重叠持仓结构是合理的

所以它更适合：

- 作为修复窗口策略
- 和 `E5c` 做轮动或补位

而不是：

- 单独要求它全天候覆盖所有机会

---

## 3. 目前仍缺的最后证据

现在最缺的是一份**真正的同口径 E5c vs moneyflow 修复 overlap 报告**，至少要明确：

1. 两边的日度 PnL 相关性
2. 两边的回撤重叠
3. 两边的持仓重叠
4. moneyflow 修复能否在 E5c 弱区补上

当前仓库里已有很多 proxy，但还没有把这四项整理成一张终审表。

---

## 4. 当前可执行判断

现在已经足够支持下面这个判断：

- `flow_stable_value_turn` 不是裸 moneyflow 的噪声
- 它更像一个短周期修复窗口候选
- 它与 `E5c` 的角色分工是合理的

但还不足以宣布：

- 它已经完全证明能和 `E5c` 稳定互补

---

## 5. 一句话结论

> 现成重叠证据支持 moneyflow 修复是窗口型策略，也支持把它放在 `E5c` 旁边；但要完成最终定案，还差一份严格的同口径 E5c 对照表。

