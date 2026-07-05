# 可转债主线因子挖掘提示词 v1

## 目标

围绕 **可转债 Convertible Bond** 主线，挖掘可直接回测、可解释、尽量接近 A+ 标准的因子表达式。

## 研究目标

可转债不是简单“转债跟正股”，而是识别：

1. 转股价值与纯债价值的错配
2. 溢价率与波动率的错配
3. 正股趋势与条款风险的错配
4. 下修/赎回/到期结构带来的非线性机会
5. 正股弹性与转债价格保护的平衡

## 需要的数据字段

请优先接入以下字段后再回测：

- `cb_price`
- `cb_premium`
- `conversion_value`
- `pure_bond_value`
- `conversion_price`
- `delta`
- `gamma`
- `implied_volatility`
- `remaining_days`
- `call_risk`
- `reset_risk`
- `underlying_close`
- `underlying_returns`
- `underlying_momentum`
- `underlying_volatility`
- `underlying_volume`
- `turnover`
- `market_cap`
- `industry`

如果以上字段未全部可用，则优先用“可转债价格 + 正股价格 + 到期/溢价/波动/条款”最小集合开始。

## 提示词

```text
你现在只研究【可转债 Convertible Bond】主线。

目标：
挖掘 A 股可转债里的结构性 alpha，不是简单跟随正股，而是利用“转股价值、纯债价值、溢价率、条款风险、波动率、正股趋势”的错配来做可交易信号。

硬性要求：
1. 输出因子必须可直接回测。
2. 因子必须尽量满足 A+ 门槛：
   - Sharpe >= 2.0
   - |rank_ic| >= 0.04
   - turnover 0.01~0.70
   - full 路径可验证
3. 至少生成 10 个候选，最后只保留最有机会的 5 个。
4. 每个候选必须回答：
   - 因子公式
   - 多/空方向
   - 逻辑解释
   - 预期换手
   - 适用市场环境
   - 失效条件
   - 它是“纯转债特有”还是“正股增强型”

生成原则：
- 先做纯转债定价错配，再做正股联动确认
- 再做条款风险过滤
- 再做波动率/趋势/流动性增强
- 允许使用 `rank`、`zscore`、`ts_mean`、`ts_std`、`ts_delta`、`ts_rank`、`ts_max`、`ts_min`、`where`、`indneutralize`
- 禁止未来函数

可转债挖掘重点：
1. 转股价值 vs 纯债价值
2. 溢价率变化
3. 正股趋势
4. 波动率错配
5. 赎回/下修/到期风险
6. 低价高弹性机会
7. 流动性和拥挤度过滤

输出格式：
- name
- formula
- direction
- rationale
- regime
- failure_mode
- turnover_guess
- hold_period
- Aplus_potential
```

## 首轮候选表达式

### 1. 基础转股价值

```text
rank(conversion_value)
```

- 方向：多
- 逻辑：转股价值越高，通常越接近正股上行收益
- 风险：忽略条款和估值溢价

### 2. 低溢价率

```text
rank(-cb_premium)
```

- 方向：多
- 逻辑：溢价率低意味着更便宜的正股替代
- 风险：低溢价不一定代表好，可能是弱势标的

### 3. 转股价值 + 低溢价率

```text
rank(zscore(conversion_value) + zscore(-cb_premium))
```

- 方向：多
- 逻辑：转股价值高且溢价低，典型高弹性转债
- 风险：高弹性也可能高波动

### 4. 转债价格相对纯债价值

```text
rank(cb_price / pure_bond_value - 1)
```

- 方向：空或做低价偏好取决于解释
- 逻辑：识别显著偏离纯债底的转债
- 风险：太低可能是信用或条款风险

### 5. 纯债保护 + 转股价值

```text
rank(zscore(pure_bond_value) + zscore(conversion_value))
```

- 方向：多
- 逻辑：兼顾下行保护和上行弹性
- 风险：需要排除高风险条款

### 6. 正股趋势确认

```text
rank(zscore(conversion_value) + zscore(underlying_momentum))
```

- 方向：多
- 逻辑：正股趋势向上时，转债弹性更容易兑现
- 风险：若正股快速回撤，转债也会受拖累

### 7. 波动率错配

```text
rank(zscore(-cb_premium) + zscore(underlying_volatility))
```

- 方向：多
- 逻辑：正股波动上升时，低溢价转债往往更有弹性
- 风险：过高波动也可能意味着风险事件

### 8. 条款风险过滤

```text
rank(zscore(conversion_value) + zscore(-cb_premium) + zscore(-call_risk) + zscore(-reset_risk))
```

- 方向：多
- 逻辑：便宜、弹性足、条款风险低
- 风险：条款变量若不稳定会影响可迁移性

### 9. 到期结构优化

```text
rank(zscore(conversion_value) + zscore(-cb_premium) + zscore(-remaining_days))
```

- 方向：多
- 逻辑：临近关键期限时的价格重估更明显
- 风险：太接近到期可能变成信用/兑付逻辑

### 10. 低价高弹性

```text
rank(zscore(-cb_price) + zscore(conversion_value) + zscore(underlying_momentum))
```

- 方向：多
- 逻辑：低价格段常对应高杠杆弹性
- 风险：低价可能是高风险券

### 11. 流动性过滤后的转债

```text
rank(zscore(conversion_value) + zscore(-cb_premium) + zscore(-turnover))
```

- 方向：多
- 逻辑：避免过度拥挤或过度换手的低质量机会
- 风险：过度压低流动性会错失弹性

### 12. 转债特有复合

```text
rank(
    zscore(conversion_value)
    + zscore(-cb_premium)
    + zscore(-call_risk)
    + zscore(-reset_risk)
    + zscore(underlying_momentum)
)
```

- 方向：多
- 逻辑：兼顾定价、条款、趋势三条线
- 风险：复杂度更高，参数稳定性要验证

## 最值得优先回测的 5 个

1. `rank(zscore(conversion_value) + zscore(-cb_premium))`
2. `rank(zscore(conversion_value) + zscore(-cb_premium) + zscore(-call_risk) + zscore(-reset_risk))`
3. `rank(zscore(conversion_value) + zscore(underlying_momentum))`
4. `rank(cb_price / pure_bond_value - 1)`
5. `rank(zscore(-cb_price) + zscore(conversion_value) + zscore(underlying_momentum))`

## 可转债线的主要失效条件

- 正股系统性下跌，转债弹性无法兑现
- 条款风险突然升高，价格重估失真
- 信用风险和流动性风险主导行情
- 单纯溢价率过低但没有正股趋势支撑

## 下一步

最后一条主线建议做 **龙头 / 情绪**，因为这条更偏行为金融和短中期强化信号，适合单独挖掘并与前面五条形成互补。

