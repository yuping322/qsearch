# 行业热度策略字段可用性说明

这页只做一件事：把现有资产按“主信号 / 辅助确认 / 参考层”分清楚，方便后面直接开验证。

## 1. 主信号层

### 股票日频基础表

当前可用字段：

- `trade_date`
- `stock_code` 或 `ts_code`
- `open`
- `close`
- `high`
- `low`
- `vwap`
- `amount`
- `volume`
- `total_mv`
- `circ_mv`
- `turnover_rate` / `turnover_rate_f`
- `volume_ratio`

适合承担的角色：

- 股票收益标签
- 可交易过滤
- 板块内选股 alpha
- 容量和换手排名

说明：

- 这层已经足够作为主面板
- `stock_code / ts_code`、`turnover_rate / turnover_rate_f` 目前是别名问题，不是资产缺失

### 行业映射表

当前可用字段：

- `stock_code`
- `industry`
- `industry_l1`
- `industry_l2`

适合承担的角色：

- 行业内聚合
- 行业 beta gate
- 行业内 alpha rank

说明：

- 当前是静态月度快照
- PIT 历史行业映射仍然更理想，但现在已经可以先做验证

## 2. 辅助确认层

### `moneyflow`

当前样本字段较完整，适合直接做承接 / 吸筹确认。

可见字段包括：

- `buy_lg_vol`
- `sell_lg_vol`
- `buy_lg_amount`
- `sell_lg_amount`
- `buy_elg_vol`
- `sell_elg_vol`
- `buy_sm_vol`
- `sell_sm_vol`
- `buy_md_vol`
- `sell_md_vol`
- `net_mf_vol`
- `net_mf_amount`
- `trade_count`

适合承担的角色：

- 板块内资金承接
- 吸筹 / 盘口确认
- 结构修复的辅助因子

### `margin_detail`

当前样本字段较少，但足够做基础杠杆参与度和拥挤度 gate。

可见字段包括：

- `stock_code`
- `trade_date`
- `rzye`
- `rzmre`

适合承担的角色：

- 融资参与度确认
- 拥挤度过滤
- 退潮风险提示

### `HSGT top10`

当前样本字段最少，适合作市场确认的辅助层，不适合抢主信号位。

可见字段包括：

- `trade_date`
- `stock_code`
- `name`
- `net_amount`

适合承担的角色：

- 资金偏好确认
- 北向强弱对照
- 参考层 gate

## 3. 只做参考的层

### `lhb_detail`

字段丰富，适合事件 overlay 和短窗催化剂确认。

当前定位：

- 不是主攻层
- 不抢行业热度主线
- 适合做热板块内的事件加分项

## 4. 当前执行顺序

后面真正要做的顺序很清楚：

1. 用 `股票日频基础表 + 行业映射表` 重做行业热度 gate
2. 用 `moneyflow` 验证板块内承接
3. 用 `margin_detail` 验证拥挤度和尾部回撤
4. 用 `HSGT top10` 做市场确认的辅助对照
5. 最后再看和 `E5c` 的回撤重叠

## 5. 一句话结论

**主信号已经够用，接下来补的是确认层，不是再找更多主因子。**

