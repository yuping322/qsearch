# 行业热度 beta+alpha 评分卡

这页是把当前调研结果压成一句话可执行结论，避免后面继续靠感觉讨论。

## 1. 当前判断

这条线 **值得保留**，但它更适合被定义为：

- 进攻型备选策略
- 行业 beta gate + 行业内 alpha rank
- 窗口型，不是全天候型

它不适合被定义为：

- 全市场稳定主仓
- 单独替代 E5c 的主线

## 2. 已经证实的部分

### 行业 beta gate 有效

`heat_state = diffusion` 的行业表现最好：

- `mean_ind_excess` 约 `0.0131`
- `mean_up_ratio` 约 `0.7814`
- `mean_limit_up` 约 `1.71`

而 `retreat` 明显为负：

- `mean_ind_excess` 约 `-0.0098`

这说明“先找热板块，再板块内选股”不是空想。

### 板块内 alpha 也有东西

当前最强的是 `low_turn_strong`：

- D3 mean rank IC 约 `0.0548`
- D5 mean rank IC 约 `0.0392`

`pullback_strong` 也正向，但弱一些：

- D3 mean rank IC 约 `0.0256`

`moneyflow_hold` 目前为负，不适合主推。

## 3. 当前最好的一版

分层看更准确：

- **legacy baseline**
  - `beta_mom5 + limit_hot`
  - `low_turn_strong`
  - D3 持有为主

- **current research skeleton**
  - `diffusion`
  - `low_turn_strong`
  - `pullback_strong`
  - D3 / D5 持有为主

组合结果摘要：

- 年均 `mean_excess` 约 `0.0219`
- 年均 `mean_sharpe` 约 `3.80`
- 年均 `avg_capacity` 约 `2.55`
- `min_drawdown` 约 `-0.3818`

这说明它不是纸面因子。

## 4. 不能忽略的缺点

- 2023 明显弱
- 回撤不轻
- 容量虽比事件票好，但还远不是“完全放大无压力”
- 日均持仓数不算高，信号还是偏窄
- 和 E5c 的回撤重叠仍然偏高

## 5. 和 E5c 的关系

当前更像：

- 不同入口
- 不是同一套东西
- 但压力期没有完全分散

所以它现在的身份更像：

> 可以补位，但还没证明足够互补。

## 6. 结论分级

### Promote

- `diffusion`
- `low_turn_strong`
- `pullback_strong`

### Watch

- `pullback_strong`
- 更细的行业题材化扩展

### Reject

- `moneyflow_hold`
- 任何不能显著改善容量和回撤的复杂扩展

## 7. 下一步最值得做的事

1. 固定这条线的口径，不再扩新因子
2. 做更严格的分年、分状态、分容量压测
3. 专门看它在弱年份是不是只会掉队，还是还能通过 gate 降损
4. 如果后续拿不到比现在更低的回撤重叠，就把它定位成进攻型备选，而不是主仓
