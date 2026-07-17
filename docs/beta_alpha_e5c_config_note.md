# E5c 推荐配置说明

当前主版本配置已输出到：

- [`output/beta_alpha_e5c_recommended_config.json`](../output/beta_alpha_e5c_recommended_config.json)

## 配置摘要

- 双门结构：`factor_basis_mom_ic + factor_basis_mtrend_lowvol`
- alpha：`factor_basis_ic_sma20`
- 推荐持有期：`10` 天
- 推荐篮子：`20% - 30%`
- 运行方式：连续打分

## 这份配置代表什么

- 它不是全时段稳定 alpha
- 但是真实 alpha
- 容量可控
- 适合作为当前主版本继续迭代

## 下一步

- 用这份配置作为后续实验默认参数
- 如果再找替代项，优先比较 beta 侧是否能更稳
- 如果要更大容量，优先放宽篮子，而不是回到硬阈值

