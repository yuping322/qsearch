# E5c 状态总结

当前主版本 `E5c` 已经收口并自检通过。

## 一句话

真实 alpha 可用，容量可控，主窗口 `10` 天，当前最优版本是双门 + 连续打分。

## 已通过的检查

- 资产自检：通过
- 配置摘要：通过
- 文档链接校验：通过

## 当前主版本

- `beta`: `factor_basis_mom_ic + factor_basis_mtrend_lowvol`
- `alpha`: `factor_basis_ic_sma20`
- `score_mode`: `continuous_zscore_mean`
- `preferred_holding_days`: `10`
- `preferred_top_pct`: `0.20 / 0.25 / 0.30`

## 下一步

如果继续迭代：

1. 优先扩展连续打分篮子
2. 再观察更稳定的 beta 替代项
3. 保持 `10` 天主窗口不变，先不要回到硬阈值

