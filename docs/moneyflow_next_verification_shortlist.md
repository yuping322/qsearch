# 资金流背离修复下一轮验证短名单

这份短名单只保留当前最值得往下跑的东西，不再扩散。

---

## 1. 当前判断

`mf_rev` 裸因子已经被证伪得比较明显：

- D1 / D3 / D5 IC 都不强
- 事件研究里，`mf_rev_top10pct` 也是负收益

所以下一轮不再围绕“单个 moneyflow 因子能不能独立赚钱”打转。

真正该看的是三类东西：

1. **资金流修复组合**
2. **价格修复 + 资金流确认**
3. **修复型信号与 E5c 的互补性**

---

## 2. 最值得继续验证的候选

### A. moneyflow 结构型候选

优先级最高：

- `flow_stable_value_turn`
- `flow_qflow_turn`
- `flow_qrepair_turn`
- `flow_calm_flow_turn`

这些候选共同特征：

- 资金流不是单独拿出来看
- 都配了 VWAP / 低波 / 低拥挤 / 小市值 / 低估值之类的结构过滤
- 更符合“有人接的下跌”而不是纯抄底

### B. 非 moneyflow 修复补充

优先级次高：

- `lowvol_qrepair_turn`
- `value_qrepair_turn`
- `ind_rev`
- `rev3`
- `turnover_reverse`

这些候选的意义是：

- 如果 moneyflow 线不够强，它们仍然能作为修复侧的备份
- 也能帮助判断“修复到底是资金流驱动，还是价格结构驱动”

### C. 现成的修复参考

仓库里已经有一个值得认真看的参考：

- `anti_mom_decay_repair`

它在现有 price-only 评估里表现不错，说明“超跌 + 短修复 + VWAP 稳态 + 低波”这类结构已经有可行性。

这对 moneyflow 线的意义是：

- moneyflow 不需要从零证明修复逻辑
- 它只需要证明自己能比纯价格修复更强，或者更稳

---

## 3. 现在不该继续押注的东西

暂时不要把精力放在：

- 裸 `mf_rev`
- 只看大单净流入
- 不加 regime gate 的 moneyflow 追踪
- 不加结构过滤的单日承接

因为这些都已经有明显的弱点：

- 容易被噪声带偏
- 容易落入接飞刀
- 不是当前最好的研究入口

---

## 4. 下一轮最小验证问题

下一轮只回答 4 个问题：

1. `flow_stable_value_turn` 这类结构型 moneyflow 候选，是否比 `mf_rev` 明显更稳。
2. moneyflow 结构型候选是否优于纯价格修复参考 `anti_mom_decay_repair`。
3. moneyflow 候选和 `E5c` 的收益相关性、回撤重叠是否足够低。
4. 哪个候选在 2024 / 2025 / 2026 弱期不明显失效。

---

## 5. 预期的研究输出

如果下一轮做完，应该能落成这些东西：

- `moneyflow_candidate_board`
- `moneyflow_vs_price_repair_report`
- `moneyflow_vs_e5c_overlap_report`
- `moneyflow_poc_strategy_report`

---

## 6. 目前最像样的结论

一句话：

> moneyflow 线不是主 alpha 的起点，更像修复型策略库里的一个增强器。

如果它最终成立，最理想的角色不是“每天都给收益”，而是：

- 在修复窗口里补上明显超额
- 在 `E5c` 不适合追强时接力
- 把短周期策略库从“只有顺势”变成“顺势 + 修复”
