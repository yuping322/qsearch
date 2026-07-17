# 行业热度 + 板块内 Alpha 实验卡

这份文档只做一件事：把下一轮验证拆成能直接执行的实验卡。

目标不是把所有可能都试完，而是快速回答：

1. `diffusion` 是否真的是可靠的 beta gate。
2. `low_turn_strong` / `pullback_strong` 是否真的是热行业内可用的 alpha。
3. 这条线是否能和 `E5c` 形成互补。

## 实验 A: 行业 beta gate

### 问题

热行业是否真的能在未来 `D3 / D5 / D10` 跑赢市场。

### 输入

- 申万二级行业热度日频表
- 行业映射表
- 个股日频基础表

### 核心分组

- `ignition`
- `diffusion`
- `climax`
- `retreat`

### 主要观察

- 分年行业超额收益
- 分组单调性
- `mean_breadth`
- `mean_limit_breadth`
- `mean_dispersion`

### 通过标准

- `diffusion` 明显优于 `climax` / `retreat`
- 不是只靠单一年份撑住
- `retreat` 明显弱于 `diffusion`

### 失败信号

- 分组无单调性
- `diffusion` 只在一两个年份有效
- 热度主要只是行业价格动量

## 实验 B: 板块内 alpha 排序

### 问题

在 `diffusion` 行业里，是否能用相对排序选出更好的股票。

### 输入

- 热行业样本
- 板块内候选 alpha

### 主候选

- `low_turn_strong`
- `pullback_strong`

### 观察指标

- 行业内 `D3` / `D5` Rank IC
- 分年 Rank IC
- Top 组相对行业均值收益
- 成本后净收益
- 选股数量是否过少

### 通过标准

- `low_turn_strong` 稳定为正
- `pullback_strong` 稳定为正
- 成本后仍有优势
- 不只是全市场 beta 的伪装

### 失败信号

- Rank IC 很弱或不稳定
- Top 组收益不显著
- 成本一加就没了

## 实验 C: 风控和退潮过滤

### 问题

能否用市场级信号降低弱年回撤。

### 候选开关

- `HSGT north/south`
- `moneyflow`
- `margin_detail`
- `regime_volatility`
- `regime_trend`
- `adl_divergence`
- `mcclellan`

### 观察指标

- 弱年回撤是否下降
- 进攻窗口是否被误杀
- 策略日度波动是否收敛

### 通过标准

- 回撤变小，但收益不明显塌掉
- 弱年表现改善
- 不把好窗口过度关掉

## 实验 D: E5c 互补性

### 问题

这条线是不是和 `E5c` 真正不同源。

### 观察指标

- 日度收益相关性
- 回撤重叠
- 持仓重合度
- 弱年同步失效程度

### 通过标准

- 日度相关性不过高
- 回撤没有总在同一段一起重伤
- 组合后 Sharpe 更好

### 失败信号

- PnL 形状高度相似
- 回撤时点高度重合
- 只是把同一类信号换了皮

## 最小可行组合

如果只做一个版本，建议：

- 行业：申万二级
- gate：`diffusion`
- alpha：`low_turn_strong + pullback_strong`
- 持有：`D3 / D5`
- top 行业：5 个
- 每行业选股：5 到 10 只
- 成本：`0.15%` 单边

## 判定顺序

1. 先看 `diffusion` 是否稳定成立
2. 再看行业内 alpha 是否真有正向 IC
3. 再看确认层能否降回撤
4. 最后看是否和 `E5c` 互补

## 结论

这条线的价值不在于“它是不是最强”，而在于它是不是一个真正不同的窗口型进攻策略。

如果它成立，应该长得像：

- 热板块先开门
- 板块内少数票先走出来
- 退潮时能明显识别
- 和 `E5c` 不是同一条腿
