# 行业热度 beta+alpha 实验矩阵

这份矩阵的目标不是把所有可能都测一遍，而是把下一轮研究压到最少的高信息量实验。

当前已验证的底座分两层：

- **legacy baseline**
  - beta gate: `beta_mom5 + limit_hot`
  - alpha: `low_turn_strong`
  - backup alpha: `pullback_strong`
  - 当前最强身份: 进攻型备选，不是主仓核心

- **current research skeleton**
  - beta gate: `diffusion`
  - alpha: `low_turn_strong`
  - backup alpha: `pullback_strong`
  - 当前最强身份: 进攻型备选，不是主仓核心

## 1. 实验优先级

### P0: 申万二级行业热度

目的:

- 验证“热板块先于个股”的 beta gate
- 继续确认 diffusion 是否稳定优于 climax / retreat

输入:

- 股票日频基础表
- PIT 行业映射
- 涨跌停历史
- 每日成交额、换手、收益标签

输出:

- 行业 heat score
- heat state: ignition / diffusion / climax / retreat
- 分年 heat-state 收益表

通过标准:

- diffusion 的未来 3/5/10 日超额稳定为正
- retreat 显著差
- 2024/2025/2026 不反向

### P0: 行业内 alpha

目的:

- 验证行业 gate 之后，板块内选股是否真的优于全市场裸 rank

输入:

- diffusion 行业池
- `low_turn_strong`
- `pullback_strong`

输出:

- 行业内 rank IC
- top/bottom 分组收益
- 成本后净收益

通过标准:

- D3/D5 IC 为正
- 成本后仍有净收益
- 选股数不是太少到不可用

### P1: `HSGT` 北向确认

目的:

- 看外部资金是否能提升 diffusion 的命中率
- 降低退潮期误入

输出:

- 北向净流入分层收益
- 北向与行业热度的联动表

通过标准:

- 北向强时，热行业后续收益更好
- 北向弱时，gate 能降损

### P1: `moneyflow`

目的:

- 确认板块内部是否真有吸筹和承接

输出:

- 资金流修复因子
- 热行业内的资金承接排名

通过标准:

- 作为辅助确认时能提升组合稳定性
- 不能单独替代价格/热度 gate

### P1: `margin_detail`

目的:

- 判断热度是否由杠杆放大
- 识别拥挤和退潮风险

输出:

- 融资参与度分层
- 拥挤过滤器

通过标准:

- 只用于风险控制，不抢主信号位

### P2: `forecast` / `express` / `fina_indicator`

目的:

- 把“纯情绪热”与“业绩确认热”分开

输出:

- 热行业里的业绩加速确认层
- 质量过滤层

通过标准:

- 能筛掉明显弱质票
- 不影响短周期信号的主结构

### P2: `THS` 题材层

目的:

- 做题材扩散的对照层
- 补申万行业太粗的问题

现实状态:

- 题材层有价值
- 但当前成员层覆盖偏薄
- 更适合作为增强和对照，不适合作第一轮主输入

## 4. 一句话收口

先用 `diffusion` 把行业热度 gate 重新跑实，再只在 `diffusion` 里测 `low_turn_strong / pullback_strong`，其余层都只做确认和风控。

## 2. 实验顺序

### 第一步

- 用申万二级行业 + 涨跌停 + 成交额/换手构建 heat score
- 先把 diffusion / retreat 的分层做稳

### 第二步

- 只在 diffusion 热行业里做 `low_turn_strong` / `pullback_strong`
- 对比全市场裸 rank

### 第三步

- 加 `HSGT` 做市场确认
- 看弱年是否能少亏

### 第四步

- 加 `moneyflow` / `margin_detail`
- 只做确认和过滤，不重写主逻辑

### 第五步

- 再接 `forecast` / `express` / `fina_indicator`
- 只看是否提升“可留存性”和“退潮损失”

### 第六步

- 最后才把 `THS` 作为题材层增强接入

## 3. 当前最值得保留的策略原型

### 原型 A

- beta gate: `diffusion`
- alpha: `low_turn_strong`
- 持有: D3

优点:

- 逻辑最干净
- 容量比事件票更好

缺点:

- 窗口型
- 容易在退潮时一起掉

### 原型 B

- beta gate: `diffusion + HSGT`
- alpha: `low_turn_strong + pullback_strong`
- 持有: D3 / D5

优点:

- 更像真实可交易的板块扩散

缺点:

- 对数据完整度要求更高

### 原型 C

- beta gate: `diffusion + moneyflow`
- alpha: `low_turn_strong`
- 风险过滤: `margin_detail`

优点:

- 更容易把“真吸筹”与“假热度”分开

缺点:

- 更容易变复杂
- 容易把 beta gate 变厚，错过早期窗口

## 4. 一句话判断

这条线当前最应该做的，不是把所有数据都接上，而是先把：

**行业扩散是否成立**

和

**行业内 alpha 是否真的优于全市场**

这两个问题答实。
