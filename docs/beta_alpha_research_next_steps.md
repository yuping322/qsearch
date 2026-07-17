# Beta + Alpha 后续调研清单

当前判断：与其继续找“稳定全胜”的单一 alpha，不如采用 `beta 先筛板块/风格，alpha 只在局部窗口出手` 的两层框架。

## 1. 现有可直接用的信号层

来自 `qsearch/data/panel_with_correct_returns_extended.parquet` 的可用信息：

- `industry`
- `v9_*` 风格/情绪/量价因子
- `correct_fwd_ret_1/5/10/20`
- `qvix` / `pcr` 相关截面因子

来自 `analysis_v2` 的可直接复用因子家族：

- `price_volume`: `feat_mom_1m`, `feat_mom_3m`, `feat_mom_6m`, `feat_mom_12m`, `feat_reversal_1w`, `feat_vol_20d`, `feat_vol_60d`, `feat_turnover_rate`
- `fundamental`: `feat_roe`, `feat_roa`, `feat_gross_margin`, `feat_profit_margin`, `feat_revenue_growth`, `feat_profit_growth`, `feat_eps_growth`, `feat_earnings_yield`, `feat_book_to_price`, `feat_sales_to_price`, `feat_cf_to_price`, `feat_current_ratio`, `feat_debt_to_asset`, `feat_accrual`

## 2. 更像 beta 的层

优先验证这些，不要把它们当纯选股因子：

- 行业热度
- 市场情绪扩散 / 退潮
- 低波 / 高波切换
- `pcr`、`qvix` 风险偏好切换
- 北向资金整体净流入

## 3. 更像 alpha 的层

更适合作为板块内选股：

- 涨停低换手
- 资金流背离修复
- 短期动量延续 / 反转
- 行业内相对强弱
- 低换手、低波动、被忽略标的

## 4. 允许接受的妥协点

- 容量不足
- 只在少数窗口有效
- 选不满股票
- 对情绪和涨停生态敏感
- 成本敏感
- 2024 / 2025 / 2026 表现不均匀
- 需要先做 beta 过滤，否则 alpha 容易失效

## 5. 最该补的数据

第一优先级：

- 涨跌停生态：封板、炸板、连板高度、封单强度、换手
- 全量 money flow 面板
- 北向资金持仓和净流入
- 行业热度 / 行业内扩散

第二优先级：

- `daily_basic` 类字段：流通市值、换手、成交额
- `open` / `vwap` 执行字段
- 新闻 / 情绪

第三优先级：

- 分钟数据
- 更复杂的宏观联动

## 6. 下一轮验证顺序

1. 先做 `beta` 分层，看当前属于什么市场状态
2. 再做板块内 `alpha` 选股
3. 再单独统计缺点，而不是强行修成稳定型
4. 只保留在对的窗口里显著变强的因子

