# Moneyflow Snapshot Limitations

这页只记录当前快照能证明什么、不能证明什么。
目的很简单：避免把导出问题误读成因子失效。

---

## 1. 当前快照能证明的事

从 `output/moneyflow_divergence_research/moneyflow_research_snapshot.json` 可以确认：

- `moneyflow` 数据可用，覆盖 `2023-10-09 ~ 2026-06-23`
- `mf_rev` 单独表现弱
- `turnover_reverse`、`rev3`、`ind_rev` 这类修复/反转候选有正向 IC
- `mf_rev_top10pct` 的事件收益为负
- `lhb_inst_buy`、`lhb_net_buy_pos` 这类 LHB 事件覆盖有正向信号

这些结论是当前研究里最硬的部分。

---

## 2. 当前快照不能直接证明的事

以下内容目前**不能**直接拿来当结论：

- `flow_stable_value_turn` 是否真的在快照层面完整评估过
- `flow_calm_flow_turn` 是否已经和其他候选在同口径下完整对比
- `flow_qflow_turn`、`flow_qrepair_turn`、`lowvol_qrepair_turn`、`value_qrepair_turn` 的数值是否可信

原因是：

- `moneyflow_candidate_shortlist.csv` 里这些条目出现了 `0.0`
- 这更像导出/聚合链路还没对齐，而不是它们真的全都没有信息

---

## 3. 这意味着什么

现在可以放心说：

- 裸 `mf_rev` 不值得主攻
- 资金流修复要和结构过滤一起看
- `turnover_reverse`、`rev3`、`ind_rev` 这类修复/反转方向先验更稳

但还不能严谨地说：

- `flow_stable_value_turn` 已经完成了和其它候选的同口径终审
- 当前 shortlist 已经是最终版本

---

## 4. 下一步最该补的

1. 把 `flow_*` 候选的导出链路修平，确认不是空值或默认值。
2. 让所有候选在同一张面板、同一组标签、同一成本假设下重算。
3. 再做一次和 `E5c` 的重叠/互补对照。

---

## 5. 一句话结论

> 当前快照已经足够证明“moneyflow 修复不是裸 `mf_rev`”，但还不足以证明所有 `flow_*` 候选都已经完成同口径的终审。

