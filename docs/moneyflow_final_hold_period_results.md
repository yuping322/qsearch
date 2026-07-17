# 资金流修复最终持有期结果

这份文档收录当前已经实际跑出来的 hold-period 结果。

---

## 1. 实验对象

- 主候选：`flow_stable_value_turn`
- 对照：`anti_mom_decay_repair`

---

## 2. `flow_stable_value_turn` 的持有期表现

### Hold 3D

- 全样本 mean: `0.000858`
- 全样本 sharpe: `1.109`
- 胜率: `0.530`
- 年分层：
  - 2021: `mean=0.001696`, `sharpe=1.768`
  - 2022: `mean=-0.000658`, `sharpe=-0.962`
  - 2023: `mean=-0.000158`, `sharpe=-0.307`
  - 2024: `mean=0.001331`, `sharpe=1.680`
  - 2025: `mean=0.001906`, `sharpe=2.490`
  - 2026: `mean=0.002092`, `sharpe=1.938`

### Hold 5D

- 全样本 mean: `0.000725`
- 全样本 sharpe: `1.021`
- 胜率: `0.531`
- 年分层：
  - 2021: `mean=0.001567`, `sharpe=1.798`
  - 2022: `mean=-0.000689`, `sharpe=-1.049`
  - 2023: `mean=-0.000099`, `sharpe=-0.212`
  - 2024: `mean=0.001127`, `sharpe=1.628`
  - 2025: `mean=0.001650`, `sharpe=2.359`
  - 2026: `mean=0.001736`, `sharpe=1.698`

### 解读

- 3D 比 5D 更强一点，说明它更像短周期修复，不需要拖太久。
- 2024 / 2025 / 2026 都保持正向，2022 / 2023 偏弱但没有把结构打穿。
- 这和我们之前的判断一致：它是可控容量的修复型候选，不是每天都强的顺势底仓。

---

## 3. `anti_mom_decay_repair` 的基线意义

当前已知的价格修复参考是：

- `rank_ic = 0.059397`
- `sharpe = 0.4327`
- `turnover = 0.0435`

这说明：

- 纯价格修复能成立，但强度弱于 `flow_stable_value_turn`
- moneyflow 修复有机会带来增量

---

## 4. 和 E5c 的关系

已知 E5c 的现成结果：

- 全样本 sharpe: `-0.480`
- D3 mean_excess: `0.00204`
- D3 sharpe: `1.611`
- D5 sharpe: `1.707`

另外，gate 分层显示：

- bottom gate 窗口更好
- top gate 并不占优

这说明：

- E5c 不是全天候 alpha
- 它是有窗口的顺势入口
- 和 `flow_stable_value_turn` 的角色应该是互补

---

## 5. 当前结论

### Promote

- `flow_stable_value_turn`

### Watch

- `flow_calm_flow_turn`
- `flow_netmf_tech`
- `anti_mom_decay_repair`
- `E5c`

### Reject

- `mf_rev`

---

## 6. 最后的判断

当前数据已经支持下面这个判断：

> `flow_stable_value_turn` 是 moneyflow 修复线里最值得推进的主候选，它在 3D / 5D 上都保持了正向，且明显强于纯价格修复基线；E5c 则更适合作为顺势门控入口。

