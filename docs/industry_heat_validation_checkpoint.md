# 行业热度收口验证检查点

这份表只记录当前已经核实到的状态，方便下一步直接开做，不再回到口头讨论。

## 1. 当前已确认可用的资产

刚跑过的资产校验结果说明：

- `industry_map` 可用
- `stocks_sample` 可用
- `moneyflow_sample` 可用
- `stk_limit_sample` 可用
- `lhb_detail` 可用
- `hsgt_top10_sample` 可用

这意味着下一步的收口验证里，`moneyflow` 和 `margin_detail` 都不是“等数据”的状态，而是已经能进入验证链。

### 1.1 字段结构核对

进一步看样本字段后，当前可以这样分层：

- `moneyflow`：字段完整，适合直接做板块内承接 / 吸筹确认
  - 例如 `buy_lg_amount / sell_lg_amount / net_mf_amount / trade_count`
- `margin_detail`：字段较少，但足够做融资参与度和拥挤度的基础 gate
  - 例如 `rzye / rzmre`
- `hsgt_top10`：字段最少，适合作辅助确认，不适合作主信号
  - 当前主要是 `net_amount`

## 2. 当前还需要注意的资产问题

目前没有阻塞级缺口。

之前 `daily_basic_sample` 的校验失败，主要是字段别名问题：

- 数据里是 `ts_code`，不是 `stock_code`
- 数据里是 `turnover_rate`，不是 `turnover_rate_f`

校验器已经改成能识别这些别名，复跑后 `daily_basic_sample` 已经通过。

## 3. 仍然保留的主结论

行业热度这条线的当前结论仍然是：

- 可信
- 但只适合作热板块里的进攻窗口
- 不适合作全天候主仓

最稳的口径要分两层：

- **legacy baseline**
  - beta gate: `beta_mom5 + limit_hot`
  - alpha: `low_turn_strong`
  - backup alpha: `pullback_strong`
  - holding: D3

- **current research skeleton**
  - beta gate: `diffusion`
  - alpha: `low_turn_strong`
  - backup alpha: `pullback_strong`
  - holding: D3 / D5

## 4. 收口验证的实际顺序

后面只做三件事：

1. 用 `HSGT` 验证市场确认是否能降低弱年回撤
2. 用 `moneyflow` 验证板块内承接是否能提高有效持仓
3. 用 `margin_detail` 验证拥挤度是否能降低尾部回撤

## 5. 当前不再继续的方向

- 不再扩因子池
- 不再把 `THS` 提到第一主输入
- 不再把 `moneyflow_hold` 当主因子
- 不再把行业热度包装成全天候主仓

## 6. 一句话执行口径

**先把收口验证跑完，再判断这条线是否值得升级；在证据没变前，主版本仍是 `beta_mom5 + limit_hot` 配 `low_turn_strong`。**
