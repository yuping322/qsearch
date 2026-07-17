# Beta + Alpha 候选矩阵

这个版本只保留两层：

- `beta`：先判断当前该不该做某个板块 / 风格
- `alpha`：在 beta 过滤后的股票池里做选股

核心原则：

- 不追求每个窗口都有效
- 允许容量不大
- 允许选不满
- 允许只在少数 regime 里很强
- 但必须是真正可解释、可重复的 alpha

## 1. 当前 qsearch 面板里可直接用的 beta 层

优先级从高到低：

1. `v9_ca_if_basis_mom20`
2. `v9_ca_if_basis_lowvol20`
3. `v9_ca_qvix_300_lowvol20`
4. `v9_ca_pcr_50etf_lowvol20`
5. `v9_rr_mom_lowvol20`
6. `v9_rr_amount_lowvol20`
7. `v9_comp_mom20`
8. `v9_comp_lowvol20`
9. `industry`

这些更像 beta 的原因：

- 它们是在判断当前市场是否适合动量、低波、情绪扩散或风险回避
- 它们更适合做 regime gate，而不是直接拿来做最末端选股

### beta 层可接受的缺点

- 不是每天都准
- 有时只能告诉你“不该做什么”
- 会受 2026 这种特殊阶段影响
- 板块判断对统计窗口敏感

## 2. 当前 qsearch 面板里可直接用的 alpha 层

优先级从高到低：

1. `v9_pure_strev1`
2. `v9_pure_strev5`
3. `v9_pure_mom20`
4. `v9_pure_lowvol20`
5. `v9_pure_turnover`
6. `v9_pure_vpretcorr20`
7. `v9_pure_closema20`
8. `v9_rr_mom_mom20`
9. `v9_rr_amount_mom20`

这些更像 alpha 的原因：

- 更接近个股层面的短周期选择
- 可以在 beta 过滤后做截面排名
- 适合 D1 / D3 组合验证

### alpha 层可接受的缺点

- 容量可能偏小
- 选不满股票
- 对情绪生态依赖较大
- 成本敏感
- 只在某些窗口非常强

## 3. analysis_v2 里值得补到下一轮的因子

### 3.1 最值得补的 beta 候选

- `raw_beta`
- `beta`
- `residual_volatility`
- `downside_risk_20`
- `downside_risk_60`
- `parkinson_vol_20`
- `turnover_volatility`
- `north_money_net_5/20/60`
- `money_flow_5/20/60/120`

### 3.2 最值得补的 alpha 候选

- `feat_mom_1m`
- `feat_mom_3m`
- `feat_reversal_1w`
- `feat_vol_20d`
- `feat_turnover_rate`
- `feat_roe`
- `feat_roa`
- `feat_profit_growth`
- `feat_earnings_yield`
- `feat_accrual`

这批因子不是因为“多”，而是因为它们分别对应不同的交易问题：

- 动量是否延续
- 反转是否修复
- 波动是否过热
- 换手是否太拥挤
- 基本面是否能给短线提供过滤器

## 4. 更有价值的妥协方式

下面这些不是缺点，而是策略设计的一部分：

- 容量不足，但胜率高
- 只在情绪上行期可做
- 选股经常很少，但一旦选出来超额明显
- 需要 beta 先过关，alpha 才有用
- 不追求全市场通吃，只追求局部窗口很强
- 允许 2024 / 2025 / 2026 不是同一种环境

## 5. 下一步怎么验证

建议按这个顺序：

1. 先测 beta 层的 regime gate
2. 再测 alpha 层在 gate 后的 D1 / D3 截面收益
3. 再做持有期重叠、成本和容量压测
4. 最后只留下少数窗口里很强的因子对

