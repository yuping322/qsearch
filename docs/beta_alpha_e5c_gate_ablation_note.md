# E5c 门控消融结果

这轮把 `E5c` 拆开看，判断两个 beta 入口是否都必要。

## 对比场景

- `mom_only`: `factor_basis_mom_ic + factor_basis_ic_sma20`
- `mtrend_only`: `factor_basis_mtrend_lowvol + factor_basis_ic_sma20`
- `both`: `factor_basis_mom_ic + factor_basis_mtrend_lowvol + factor_basis_ic_sma20`

## 结果摘要

- `mom_only`: mean `0.001403`, Sharpe `1.722`
- `mtrend_only`: mean `0.001614`, Sharpe `1.258`
- `both`: mean `0.001999`, Sharpe `1.888`

## 结论

- 单独 `mom_ic` 已经有一定效果
- 单独 `mtrend_lowvol` 更像稳定器
- 两者一起上时，整体最好

## 当前判断

- 这条线不是完全依赖双门才成立
- 但双门组合确实是当前最强版本
- 如果要兼顾收益和稳定性，保留双门仍然更合适

