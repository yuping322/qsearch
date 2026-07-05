# 红利 / 股息主线因子挖掘提示词 v1

## 目标

围绕 **红利 / 股息 Dividend Yield** 主线，挖掘可直接回测、可解释、尽量接近 A+ 标准的因子表达式。

## 研究目标

红利不是“高股息就买”，而是识别：

1. 可持续分红
2. 分红背后的现金流支撑
3. 高股息 + 低估值
4. 高股息 + 低波/质量
5. 分红增长而非一次性分红

## 可用字段

- `dividend_yield`
- `continuous_dividend`
- `cfo_to_np`
- `roe`
- `np_margin`
- `gp_margin`
- `debt_ratio`
- `current_ratio`
- `pb`
- `pe`
- `market_cap`
- `industry`
- `returns`
- `turnover`

## 提示词

```text
你现在只研究【红利 / 股息 Dividend Yield】主线。

目标：
挖掘 A 股里真正可交易的红利因子，不是单纯高股息，而是“可持续分红 + 现金流支撑 + 风险可控 + 低股息陷阱”的结构性 alpha。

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
   - 它如何规避高股息陷阱

生成原则：
- 先做纯股息率，再做持续性和现金流过滤
- 再做估值和质量确认
- 再做低波与行业中性
- 允许使用 `indneutralize`、`rank`、`zscore`、`ts_mean`、`ts_std`、`ts_delta`、`ts_rank`、`where`
- 禁止未来函数

红利挖掘重点：
1. 股息率
2. 连续分红
3. 分红增长
4. 现金流覆盖
5. 低估值配合
6. 低波配合
7. 杠杆排除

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

### 1. 基础股息率

```text
rank(dividend_yield)
```

- 方向：多
- 逻辑：最直接的股息暴露
- 风险：可能混入高股息陷阱

### 2. 行业中性股息率

```text
indneutralize(rank(dividend_yield), industry)
```

- 方向：多
- 逻辑：剥离行业高股息结构差异
- 风险：行业内部分化不足时信号减弱

### 3. 股息率 + 连续分红

```text
rank(zscore(dividend_yield) + zscore(continuous_dividend))
```

- 方向：多
- 逻辑：高股息且持续分红，更接近真正的红利溢价
- 风险：连续分红字段口径若不稳会影响效果

### 4. 股息率 + 现金流支撑

```text
rank(zscore(dividend_yield) + zscore(cfo_to_np))
```

- 方向：多
- 逻辑：分红由现金流支撑，降低伪分红风险
- 风险：现金流波动会导致信号不稳定

### 5. 股息率 + 质量

```text
rank(zscore(dividend_yield) + zscore(roe))
```

- 方向：多
- 逻辑：高股息和高质量结合，通常更稳
- 风险：高 ROE 可能来自高杠杆

### 6. 股息率 + 低杠杆

```text
rank(zscore(dividend_yield) + zscore(-debt_ratio))
```

- 方向：多
- 逻辑：高股息但杠杆不过高，减少财务风险
- 风险：部分成长型分红公司会被压制

### 7. 股息率 + 低估值

```text
rank(zscore(dividend_yield) + zscore(-pb))
```

- 方向：多
- 逻辑：红利 + 价值是经典组合
- 风险：过度集中在传统行业

### 8. 股息率 + 现金流 + 低估值

```text
rank(zscore(dividend_yield) + zscore(cfo_to_np) + zscore(-pb))
```

- 方向：多
- 逻辑：高股息、现金流真实、估值不贵
- 风险：信号可能过于防御

### 9. 红利 + 低波

```text
rank(zscore(dividend_yield) + zscore(-ts_std(returns, 20)))
```

- 方向：多
- 逻辑：红利通常与低波相辅相成
- 风险：牛市中可能显著落后

### 10. 红利 + 趋势确认

```text
rank(zscore(dividend_yield) + zscore(ts_delta(close, 20) / close))
```

- 方向：多
- 逻辑：高股息叠加价格修复，适合红利估值切换
- 风险：容易变成反弹追涨

### 11. 红利 + 分红增长

```text
rank(zscore(dividend_yield) + zscore(ts_delta(dividend_yield, 20)))
```

- 方向：多
- 逻辑：不仅股息高，而且股息还在改善
- 风险：股息率短期变化有时只是价格驱动

### 12. 红利 + 质量 + 现金流

```text
rank(zscore(dividend_yield) + zscore(roe) + zscore(cfo_to_np))
```

- 方向：多
- 逻辑：高股息、高质量、现金流真实
- 风险：可能过度筛向成熟防御型公司

## 最值得优先回测的 5 个

1. `rank(zscore(dividend_yield) + zscore(continuous_dividend))`
2. `rank(zscore(dividend_yield) + zscore(cfo_to_np))`
3. `rank(zscore(dividend_yield) + zscore(roe))`
4. `rank(zscore(dividend_yield) + zscore(cfo_to_np) + zscore(-pb))`
5. `rank(zscore(dividend_yield) + zscore(-ts_std(returns, 20)))`

## 红利线的主要失效条件

- 高股息来自股价下跌而非分红真实提升
- 价格风格切换到高成长高弹性
- 分红数据被一次性派息污染
- 纯红利因子过于防御，缺乏趋势确认

## 下一步

下一条主线建议做 **可转债**，因为它是相对独立的一条线，信号结构和股债联动更强，适合单独挖掘。

