# 小市值主线因子挖掘提示词 v1

## 目标

围绕 **小市值 / Size Premium** 主线，挖掘可直接回测、可解释、尽量接近 A+ 标准的因子表达式。

## 约束

- 只做一条主线：小市值
- 优先使用真实可计算字段
- 尽量保持低换手、低噪声、可行业中性
- 结果必须能映射到 `rank_ic / sharpe / turnover` 的评估框架

## 研究假设

小市值 alpha 不是单纯“买小盘”，而是以下几类错配的叠加：

1. 小市值的信息覆盖不足带来的定价偏差
2. 小市值在盈利改善、资金流入、量价修复时的补涨
3. 小市值在风险偏好回升时的弹性溢价
4. 小市值与质量/低波/动量的交互增强

## 允许使用的核心字段

- `market_cap`
- `cap`
- `close`
- `open`
- `high`
- `low`
- `vwap`
- `returns`
- `volume`
- `adv20`
- `industry`
- `gdhs_change_pct`
- `trade_count`
- `turnover`

## 提示词

```text
你现在只研究【小市值 Size Premium】主线。

目标：
在 A 股里挖掘“市值越小越有超额”的可交易因子，但不能只是简单做低市值暴露。
你必须优先寻找“低市值 + 修复 + 质量确认 + 资金/量价共振”的结构性 alpha。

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
   - 为什么它比“单纯低市值”更强

生成原则：
- 先做纯 size 暴露，再做中性化，再做交互项
- 优先考虑行业中性、市值分位、流动性修正、质量修正
- 允许使用 `indneutralize`、`rank`、`zscore`、`ts_mean`、`ts_std`、`ts_delta`、`ts_rank`
- 禁止未来函数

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

### 1. 基础小市值暴露

```text
rank(-market_cap)
```

- 方向：多
- 逻辑：最直接的小市值溢价暴露
- 风险：容易受行业偏置和极端小盘噪声影响

### 2. 行业中性小市值

```text
indneutralize(rank(-market_cap), industry)
```

- 方向：多
- 逻辑：剥离行业结构后保留纯小市值信号
- 风险：若行业内部市值差异不稳定，信号会衰减

### 3. 自由流通压力修正的小市值

```text
rank(-market_cap / adv20)
```

- 方向：多
- 逻辑：把市值和流动性一起看，偏向“更小但还能交易”的标的
- 风险：adv20 太低会把流动性风险放大

### 4. 小市值 + 低波确认

```text
rank(zscore(-market_cap) + zscore(-ts_std(returns, 20)))
```

- 方向：多
- 逻辑：小盘与低波组合，强调风险补偿而不是纯垃圾小盘
- 风险：牛市里可能落后于高弹性成长股

### 5. 小市值 + 质量确认

```text
rank(zscore(-market_cap) + zscore(yjbb_roe))
```

- 方向：多
- 逻辑：小盘里筛出高质量公司，避免低质量陷阱
- 风险：若 `yjbb_roe` 数据覆盖不足，稳定性会变差

### 6. 小市值 + 盈利改善

```text
rank(zscore(-market_cap) + zscore(ts_delta(yjbb_profit_yoy, 5)))
```

- 方向：多
- 逻辑：小盘中寻找盈利趋势刚转强的公司
- 风险：盈利字段滞后，适合中低频

### 7. 小市值 + 量价修复

```text
rank(zscore(-market_cap) + zscore(vwap / close - 1))
```

- 方向：多
- 逻辑：小盘叠加价格修复，偏向被错杀后的反弹
- 风险：短期追涨时容易噪声化

### 8. 小市值 + 资金流入

```text
rank(zscore(-market_cap) + zscore(ts_mean(turnover, 5)))
```

- 方向：多
- 逻辑：小盘若伴随换手放大，往往说明定价重估开始
- 风险：高换手不一定是有效资金，也可能是博弈拥挤

### 9. 小市值 + 筹码收敛

```text
rank(zscore(-market_cap) + zscore(-gdhs_change_pct))
```

- 方向：多
- 逻辑：股东户数下降 + 小市值，常对应筹码集中
- 风险：如果户数变化只是统计噪声，效果会不稳

### 10. 小市值 + 龙头式修复

```text
rank(zscore(-market_cap) + zscore(ts_rank(close / vwap, 20)))
```

- 方向：多
- 逻辑：在小盘里找“价格重新站上均线”的早期修复信号
- 风险：容易变成短线动量，换手偏高

### 11. 小市值 + 低相关度质量组合

```text
rank(zscore(-market_cap) + zscore(yjbb_gross_margin) + zscore(-ts_std(returns, 20)))
```

- 方向：多
- 逻辑：小盘 + 毛利率 + 低波，偏向“便宜且稳”
- 风险：过度防御，在强趋势市场里会钝化

### 12. 行业内相对最小市值

```text
rank(indneutralize(-market_cap, industry))
```

- 方向：多
- 逻辑：每个行业里挑相对更小的，减少行业轮动干扰
- 风险：如果行业内小票质量普遍差，可能只是弱者筛选

## 最值得优先回测的 5 个

1. `indneutralize(rank(-market_cap), industry)`
2. `rank(zscore(-market_cap) + zscore(yjbb_roe))`
3. `rank(zscore(-market_cap) + zscore(ts_delta(yjbb_profit_yoy, 5)))`
4. `rank(zscore(-market_cap) + zscore(-gdhs_change_pct))`
5. `rank(zscore(-market_cap) + zscore(-ts_std(returns, 20)))`

## 下一步

下一条主线建议做 **价值/低估值**，因为它和小市值天然存在组合增强效应，适合检查：

- 小盘价值
- 价值陷阱过滤
- 价值 + 质量
- 价值 + 低波

