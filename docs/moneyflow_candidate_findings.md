# 资金流背离修复候选实测结论

这份文档把当前仓库里已经跑出来的 `moneyflow` 方向结果收拢成可执行判断。

---

## 1. 先说结论

当前最值得继续推进的，不是裸 `mf_rev`，而是下面这组结构型 moneyflow 候选：

1. `flow_stable_value_turn`
2. `flow_calm_flow_turn`
3. `flow_netmf_tech`
4. `flow_stability`
5. `flow_flow_smooth_turn`

其中最强的当前样本是：

- `flow_stable_value_turn`

裸修复里表现好的：

- `anti_mom_decay_repair`

说明这条线真正成立的形态，是“**资金流 + 结构修复**”，不是单纯“钱流一强就买”。

---

## 2. 现有实测证据

### 2.1 moneyflow 结构型候选

在 `output/multi_direction_mining/moneyflow_csi1000_h5.json` 里，当前排名靠前的候选包括：

- `flow_stable_value_turn`，`rank_ic=0.088256`，`sharpe=1.8404`
- `flow_netmf_tech`，`rank_ic=0.051297`，`sharpe=2.2566`
- `flow_stable_value_turn` 的另一版本，`rank_ic=0.082485`，`sharpe=1.6139`
- `flow_pressure`，`rank_ic=0.072048`，`sharpe=1.8794`
- `flow_stability`，`rank_ic=0.070057`，`sharpe=1.6517`
- `flow_flow_smooth_turn`，`rank_ic=0.059334`，`sharpe=1.7843`
- `flow_value_stable`，`rank_ic=0.071499`，`sharpe=1.5345`
- `flow_netmf`，`rank_ic=0.073167`，`sharpe=1.5799`
- `flow_calm_flow_turn`，`rank_ic=0.081171`，`sharpe=1.2754`

这说明：

- moneyflow 不是没用
- 但有效的不是“裸流入”
- 而是“流入 + 低拥挤 / 低波 / VWAP 稳态 / 价值或稳定结构”

### 2.2 反向证据

在同一批结果里，明显弱的有：

- `flow_repair`，`rank_ic=-0.007851`
- `flow_break_flow`，`rank_ic=-0.004801`

这说明：

- 单纯把 moneyflow 和短修复拼起来，不一定有效
- 还要加结构过滤

---

## 3. 目前最强的候选组合

### 第一梯队

- `flow_stable_value_turn`
- `flow_calm_flow_turn`
- `flow_netmf_tech`

这组最像：

- 有资金
- 有结构
- 有交易性

### 第二梯队

- `flow_stability`
- `flow_value_stable`
- `flow_flow_smooth_turn`
- `flow_crowd_mix`

这组更像：

- 资金确认
- 低波过滤
- 适合修复窗口

### 备份修复侧

- `anti_mom_decay_repair`
- `lowvol_qrepair_turn`
- `value_qrepair_turn`
- `ind_rev`

这组不是 moneyflow 主线，但能很好地作为对照和补位。

---

## 4. 现在不该再押注的东西

以下东西已经不适合继续当主攻方向：

- 裸 `mf_rev`
- 只看大单净流入
- 不带结构过滤的单日承接
- 不带 regime gate 的纯修复

因为现有证据已经说明：

- 这些更容易落到噪声里
- 不能稳定给出正向结果

---

## 5. 最值得继续验证的问题

下一轮只需要回答这几个问题：

1. `flow_stable_value_turn` 是否在 2024 / 2025 / 2026 都不明显失效。
2. 它和 `E5c` 的相关性、回撤重叠是否足够低。
3. `flow_stable_value_turn` 是否比 `anti_mom_decay_repair` 更稳或更强。
4. `flow_calm_flow_turn` 和 `flow_netmf_tech` 是否能构成一个风格不同的修复组合。

---

## 6. 研究建议

如果只保留 2 个重点跑法，我会选：

### 方案 A

- `flow_stable_value_turn`
- `flow_calm_flow_turn`

理由：

- 一个偏价值稳定
- 一个偏 VWAP / 低拥挤稳态
- 结构差异够大

### 方案 B

- `flow_stable_value_turn`
- `anti_mom_decay_repair`

理由：

- 一个是 moneyflow 修复增强
- 一个是纯价格修复参考
- 最适合检验 moneyflow 是否真的提供增量

---

## 7. 一句话结论

> moneyflow 背离修复现在最像样的形式，是“结构化 moneyflow 修复”，而不是“裸 moneyflow 反转”。

如果后续要进策略库，优先级应该是：

1. `flow_stable_value_turn`
2. `flow_calm_flow_turn`
3. `flow_netmf_tech`
4. `anti_mom_decay_repair` 作为对照基线

