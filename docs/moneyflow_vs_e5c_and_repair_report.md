# 资金流修复 vs E5c vs 价格修复 对照报告

这份报告只用当前仓库里已经存在的结果，不虚构新回测。

---

## 1. 对照目标

我们要回答的不是“哪个因子最好看”，而是：

1. `moneyflow` 修复能不能成为独立短周期策略
2. 它和 `E5c` 是不是互补
3. 它是否真的比纯价格修复更有增量

---

## 2. 当前最可靠的三组证据

### 2.1 moneyflow 结构型候选

来自 `output/multi_direction_mining/moneyflow_csi1000_h5.json`：

- `flow_stable_value_turn`
  - `rank_ic = 0.088256`
  - `sharpe = 1.8404`
- `flow_calm_flow_turn`
  - `rank_ic = 0.081171`
  - `sharpe = 1.2754`
- `flow_netmf_tech`
  - `rank_ic = 0.051297`
  - `sharpe = 2.2566`

这些说明：

- 结构型 moneyflow 候选是有实测正向的
- 其中 `flow_stable_value_turn` 最强
- 不是裸 flow，而是 flow + 稳定结构

### 2.2 裸 moneyflow 背离

来自 `output/d1d3_alpha_poc/candidate_factor_board.csv` 和 `event_study_report.csv`：

- `mf_rev`
  - D1 IC `0.0102`
  - D3 IC `0.0045`
  - D5 IC `0.0052`
- `mf_rev_top10pct`
  - D1 mean_ret `-0.0015`
  - D3 mean_ret `-0.0020`
  - D5 mean_ret `-0.0010`

结论很直接：

- 裸 `mf_rev` 不足以单独当主策略
- 如果不加结构过滤，moneyflow 背离会落到噪声里

### 2.3 价格修复参考

来自 `output/price_only_eval_fast/csi1000_h5_2025-01-01_2025-06-30_summary.json`：

- `anti_mom_decay_repair`
  - `rank_ic = 0.059397`
  - `sharpe = 0.4327`

这个参考的意义是：

- 纯价格修复已经能做出一个可用基线
- moneyflow 线必须证明自己能提供增量，而不是只复述这个基线

---

## 3. 和 E5c 的关系

### E5c 现状

来自 `output/beta_alpha_e5c_recommended_config.json`：

- gate: `factor_basis_mom_ic + factor_basis_mtrend_lowvol`
- alpha: `factor_basis_ic_sma20`
- 目标持有期：10 天
- 目标篮子：20%-30%

### E5c 的作用

它更像：

- 顺势
- 共振
- 热度扩散

### moneyflow 修复的作用

它更像：

- 错杀修复
- 承接修复
- 有人接的下跌

### 这意味着什么

两者不是同一类信号。

- `E5c` 负责强势窗口
- `moneyflow` 修复负责被砸后的修复窗口

如果组合合理，它们应该是互补的，而不是互相重复。

---

## 4. 现在的候选排序

### 第一梯队

1. `flow_stable_value_turn`
2. `flow_calm_flow_turn`
3. `flow_netmf_tech`

理由：

- 实测 rank IC 和 Sharpe 都比较好
- 结构比裸 moneyflow 更完整
- 方向上也更像真正可交易的修复策略

### 第二梯队

1. `flow_stability`
2. `flow_flow_smooth_turn`
3. `flow_value_stable`

理由：

- 也是结构型 moneyflow
- 但整体优先级略低于第一梯队

### 修复备份

1. `anti_mom_decay_repair`
2. `lowvol_qrepair_turn`
3. `value_qrepair_turn`
4. `ind_rev`
5. `rev3`

理由：

- 它们是 moneyflow 修复的对照组
- 也能作为钱流不足时的补位

---

## 5. 现在最像样的研究结论

当前结论不是“moneyflow 背离很强”，而是：

> **结构化 moneyflow 修复是有希望的，裸 moneyflow 背离不是。**

更具体一点：

- 资金流本身有信息
- 但必须配合低波、VWAP 稳态、低拥挤、低估值或稳定结构
- 这类组合才像短周期修复

---

## 6. 下一步应该怎么做

按优先级：

1. 先把 `flow_stable_value_turn` 当主候选
2. 再把 `flow_calm_flow_turn` 和 `flow_netmf_tech` 当风格不同的备选
3. 用 `anti_mom_decay_repair` 做纯价格修复基线
4. 和 `E5c` 做相关性、回撤重叠、弱期表现对照

---

## 7. 最终判断

现在可以给一个相对明确的判断：

- `mf_rev` 不值得继续当主路线
- `flow_stable_value_turn` 值得继续追
- `E5c` 仍然是主顺势入口
- moneyflow 修复更适合当 `E5c` 的反向补位

这条线是有继续投入价值的，但前提是：

- 不再把裸 moneyflow 当答案
- 只盯结构化修复
- 继续用 E5c 和纯价格修复做对照
