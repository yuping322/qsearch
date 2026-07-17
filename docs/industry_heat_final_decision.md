# 行业热度 beta+alpha 最终决策

这份文档只做一件事：把行业热度这条线的最终位置说清楚。

## 1. 最终判断

这条线**可信**，但只适合定位为：

- 热板块里的进攻窗口
- 行业 beta gate + 行业内 alpha rank
- 窗口型策略，不是全天候主仓

它**不适合**被定义为：

- 全市场稳定主仓
- E5c 的直接替代品
- 低回撤、低共振的长期核心策略

## 2. 当前保留版本

最值得保留的当前版本是：

- legacy beta gate: `beta_mom5 + limit_hot`
- legacy alpha: `low_turn_strong`
- current research skeleton: `diffusion + low_turn_strong + pullback_strong`
- backup alpha: `pullback_strong`
- holding: D3

这版之所以保留，是因为它已经同时满足了三件事：

1. `diffusion` 状态的行业热度明显优于 `retreat`
2. 行业内 alpha 不是空的，`low_turn_strong` / `pullback_strong` 都有正向信号
3. 主组合已经跑出正向超额和不错的 Sharpe

其中第 1、2 条对应的是当前研究骨架；旧的 `beta_mom5 + limit_hot` 口径只是现有可复现实现的 legacy 基线。

## 3. 必须接受的缺点

这条线的缺点不是轻微瑕疵，而是结构性的：

- 2023 弱
- 回撤集中
- 信号偏窄，选股数经常不满
- 容量不是无限
- 和 E5c 的回撤重叠还没有压到足够低

所以它适合作为“进攻型备选”，不适合作“无脑放大的主仓”。

## 4. 明确放弃的方向

下面这些方向当前不适合作主攻：

- `moneyflow_hold` 做主因子
- 把行业热度做成全天候主仓
- 继续无限扩展因子池
- 在没有更强证据前，把 `THS` 题材层升到第一主输入

## 5. 仍然值得补的东西

如果后面继续推进，只补最有价值的数据层：

1. `HSGT`
2. `moneyflow`
3. `margin_detail`

它们的目标很明确，不是重写主逻辑，而是看能不能：

- 降低弱年回撤
- 提高容量
- 降低和 E5c 的回撤重叠

## 6. 后续验证只看三件事

后面的工作不要再散，直接盯这三条：

1. 弱年能不能通过 gate 降损
2. 容量能不能继续抬一点
3. 和 E5c 的回撤重叠能不能再压低

如果这三件事没有明显改善，这条线就保持“进攻型备选”的定位，不再升级。

## 7. 一句话结论

**它值得保留，但只作为热板块里的进攻窗口；legacy 稳版本是 `beta_mom5 + limit_hot` 配 `low_turn_strong`，current research skeleton 则是 `diffusion + low_turn_strong + pullback_strong`。**
