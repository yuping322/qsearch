# E5c 阈值扫描结果

这轮专门扫描了 `E5c` 的连续打分阈值，目标是找到容量和收益的甜区。

## 扫描范围

- `top_pct = 0.05 / 0.10 / 0.15 / 0.20 / 0.25 / 0.30`
- 评分方式：`factor_basis_mom_ic + factor_basis_mtrend_lowvol + factor_basis_ic_sma20`
- 评估口径：D3 long-short spread

## 结果摘要

- `top_pct=0.05`: mean `0.003425`, Sharpe `1.746`
- `top_pct=0.10`: mean `0.002650`, Sharpe `1.630`
- `top_pct=0.15`: mean `0.002359`, Sharpe `1.674`
- `top_pct=0.20`: mean `0.002148`, Sharpe `1.696`
- `top_pct=0.25`: mean `0.002093`, Sharpe `1.820`
- `top_pct=0.30`: mean `0.001999`, Sharpe `1.888`

## 结论

- 收益均值最高的是最窄的 `5%`
- 但 Sharpe 在更宽的篮子里继续抬升
- 这说明 `E5c` 不是只能靠极窄选择才活
- 容量可以继续向更宽的阈值靠一点

## 当前判断

- 如果只追均值，优先 `5%`
- 如果更看重稳定性和容量，优先 `25% - 30%`
- 这条线仍然适合继续往“更宽的连续打分”方向试

