# Beta + Alpha 最终总览

这条线已经收敛成一个可以直接决策和执行的版本。

## 结论

- 不是全时段稳定 alpha
- 但是真 alpha
- 容量可以通过更柔性的 gate 和连续打分去放大
- 弱期不是彻底没法做，而是要更讲究门控

## 最强候选

- `beta`: `v9_ca_if_basis_mom20` + `v9_ca_qvix_300_lowvol20`
- `alpha`: `v9_pure_strev1` + `v9_pure_turnover`

## 关键表现

- 日均约 31 只股票
- D1 均值约 0.0401，Sharpe 约 0.52
- D5 均值约 0.2471，Sharpe 约 1.38
- D10 均值约 0.3550，Sharpe 约 1.45

## 推荐做法

- 优先连续打分，不要死卡硬阈值
- 优先 `score_top10` 到 `score_top20`
- beta 先筛环境，alpha 再做选股

## 什么时候做

- 情绪扩散时
- 风险偏好抬升时
- 连续打分进入前 10% 到 20% 时

## 什么时候不做

- beta 明显走弱
- 情绪退潮
- 门控太窄导致样本过少
- D10 明显失速且没有更宽 gate 补偿

## 主要妥协

- 不追求全时段稳定
- 不追求无限容量
- 接受 regime 敏感
- 接受弱期要更谨慎

## 参考文档

- [决策 memo](./beta_alpha_decision_memo.md)
- [执行要点](./beta_alpha_execution_note.md)
- [优先试验结果](./beta_alpha_priority_trial_results.md)
- [入口索引](./beta_alpha_index.md)

