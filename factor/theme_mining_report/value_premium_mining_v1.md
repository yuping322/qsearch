# 价值/低估值主线因子挖掘提示词 v1

## 目标

围绕 **价值 / 低估值 Value Premium** 主线，挖掘可直接回测、可解释、尽量接近 A+ 标准的因子表达式。

## 研究目标

价值因子不是“越便宜越好”，而是要识别：

1. 真低估，而不是价值陷阱
2. 低估值 + 质量确认
3. 低估值 + 盈利改善
4. 低估值 + 股息可持续
5. 低估值 + 低波/修复

## 可用字段

- `pe`
- `pb`
- `ps`
- `dividend_yield`
- `roe`
- `np_margin`
- `gp_margin`
- `cfo_to_np`
- `current_ratio`
- `debt_ratio`
- `yoy_ni`
- `yoy_pni`
- `yoy_asset`
- `market_cap`
- `industry`
- `returns`
- `vwap`
- `close`
- `adv20`

## 提示词

```text
你现在只研究【价值/低估值 Value Premium】主线。

目标：
挖掘 A 股里真正可交易的价值因子，不是简单的低 PE / 低 PB，而是“便宜 + 不差 + 有修复”的结构性 alpha。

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
   - 经济学解释
   - 预期换手
   - 适用市场环境
   - 失效条件
   - 它如何规避价值陷阱

生成原则：
- 先做纯估值，再做质量过滤，再做成长确认
- 优先行业中性、市值中性、分位数截断、非线性组合
- 允许使用 `indneutralize`、`rank`、`zscore`、`ts_mean`、`ts_std`、`ts_delta`、`ts_rank`、`where`
- 禁止未来函数

价值挖掘重点：
1. 低 PE / 低 PB / 低 PS 的纯估值暴露
2. 估值与 ROE / 毛利率 / 现金流的组合
3. 估值与盈利增速改善的组合
4. 估值与股息率/分红质量的组合
5. 估值与低波/修复动量的组合
6. 排除高杠杆伪便宜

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

### 1. 基础低估值

```text
rank(-pb)
```

- 方向：多
- 逻辑：最直接的低 PB 价值暴露
- 风险：容易买到价值陷阱

### 2. 行业中性低估值

```text
indneutralize(rank(-pb), industry)
```

- 方向：多
- 逻辑：剥离行业估值结构差异，保留相对低估
- 风险：行业内估值分化不大时信号减弱

### 3. PE + PB 双低估值

```text
rank(zscore(-pe) + zscore(-pb))
```

- 方向：多
- 逻辑：双重估值确认，减少单一指标偏差
- 风险：极端亏损公司 PE 失真

### 4. 低估值 + 质量确认

```text
rank(zscore(-pb) + zscore(roe) + zscore(cfo_to_np))
```

- 方向：多
- 逻辑：便宜且高质量，过滤掉低质便宜股
- 风险：质量指标披露滞后

### 5. 低估值 + 毛利率确认

```text
rank(zscore(-pb) + zscore(gp_margin))
```

- 方向：多
- 逻辑：低估值叠加盈利结构较好的公司
- 风险：周期行业毛利率波动大

### 6. 低估值 + 盈利改善

```text
rank(zscore(-pb) + zscore(ts_delta(yoy_pni, 5)))
```

- 方向：多
- 逻辑：便宜且盈利趋势向上，典型价值修复
- 风险：财报滞后，适合中低频

### 7. 低估值 + 股息率

```text
rank(zscore(-pb) + zscore(dividend_yield))
```

- 方向：多
- 逻辑：价值 + 红利的经典组合
- 风险：高股息可能来自价格下跌而非真分红

### 8. 低估值 + 分红质量

```text
rank(zscore(-pb) + zscore(dividend_yield) + zscore(cfo_to_np))
```

- 方向：多
- 逻辑：防止“高股息陷阱”，只保留现金流支撑的红利
- 风险：现金流数据若异常会干扰结果

### 9. 低估值 + 低波修复

```text
rank(zscore(-pb) + zscore(-ts_std(returns, 20)))
```

- 方向：多
- 逻辑：便宜且波动可控，通常更容易产生稳健超额
- 风险：强牛市里可能显得保守

### 10. 低估值 + 流动性修复

```text
rank(zscore(-pb) + zscore(ts_mean(turnover, 5)))
```

- 方向：多
- 逻辑：低估值开始被市场重新定价时，常伴随换手抬升
- 风险：高换手不一定代表有效修复

### 11. 低估值 + 杠杆排除

```text
rank(zscore(-pb) + zscore(-debt_ratio) + zscore(cfo_to_np))
```

- 方向：多
- 逻辑：便宜但不危险，剔除高杠杆伪价值
- 风险：部分高杠杆优质公司会被误杀

### 12. 估值修复型

```text
rank(zscore(-pb) + zscore(vwap / close - 1))
```

- 方向：多
- 逻辑：低估值 + 价格向均值回归，适合估值修复
- 风险：容易与短线反弹混杂

## 最值得优先回测的 5 个

1. `indneutralize(rank(-pb), industry)`
2. `rank(zscore(-pb) + zscore(roe) + zscore(cfo_to_np))`
3. `rank(zscore(-pb) + zscore(ts_delta(yoy_pni, 5)))`
4. `rank(zscore(-pb) + zscore(dividend_yield) + zscore(cfo_to_np))`
5. `rank(zscore(-pb) + zscore(-debt_ratio) + zscore(cfo_to_np))`

## 价值线的主要失效条件

- 成长风格极强，市场愿意为高成长高估值持续买单
- 财报质量不稳定，估值指标失真
- 高杠杆周期股在景气上行阶段表现压制价值
- 股息率被一次性分红污染

## 下一步

下一条主线建议做 **动量/趋势**，因为它和价值形成天然对照，适合后面做风格切换和组合互补。

