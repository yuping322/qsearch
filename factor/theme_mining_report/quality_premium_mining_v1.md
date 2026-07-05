# 质量主线因子挖掘提示词 v1

## 目标

围绕 **质量 Quality Premium** 主线，挖掘可直接回测、可解释、尽量接近 A+ 标准的因子表达式。

## 研究目标

质量不是只看高 ROE，而是识别：

1. 高盈利能力
2. 高现金流质量
3. 盈利稳定性
4. 低杠杆污染
5. 质量改善而非静态高质量

## 可用字段

- `roe`
- `np_margin`
- `gp_margin`
- `cfo_to_np`
- `current_ratio`
- `debt_ratio`
- `yoy_ni`
- `yoy_pni`
- `yoy_asset`
- `revenue`
- `net_profit`
- `eps_ttm`
- `market_cap`
- `industry`
- `returns`
- `dividend_yield`

## 提示词

```text
你现在只研究【质量 Quality Premium】主线。

目标：
挖掘 A 股里真正可交易的质量因子，不是单纯高 ROE，而是“高质量盈利 + 现金流真实 + 杠杆可控 + 稳定持续”的结构性 alpha。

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
   - 它如何排除高杠杆伪高质量

生成原则：
- 先做纯盈利质量，再做现金流和稳定性确认
- 再做杠杆修正和行业中性
- 再做质量改善和非线性增强
- 允许使用 `indneutralize`、`rank`、`zscore`、`ts_mean`、`ts_std`、`ts_delta`、`ts_rank`、`where`
- 禁止未来函数

质量挖掘重点：
1. ROE / ROA / 净利率 / 毛利率
2. 经营现金流 / 净利润
3. 盈利稳定性
4. 低负债 / 低杠杆
5. 质量改善
6. 质量 + 价值 / 红利 / 低波 的复合增强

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

### 1. 基础 ROE 质量

```text
rank(roe)
```

- 方向：多
- 逻辑：最直接的盈利质量暴露
- 风险：容易混入高杠杆伪 ROE

### 2. 行业中性质量

```text
indneutralize(rank(roe), industry)
```

- 方向：多
- 逻辑：剥离行业 ROE 水平差异
- 风险：若行业内部质量分化小，信号会减弱

### 3. ROE + 现金流质量

```text
rank(zscore(roe) + zscore(cfo_to_np))
```

- 方向：多
- 逻辑：盈利真实且有现金流支撑
- 风险：现金流口径波动会影响稳定性

### 4. ROE + 毛利率

```text
rank(zscore(roe) + zscore(gp_margin))
```

- 方向：多
- 逻辑：盈利能力和产品竞争力双确认
- 风险：周期行业毛利率不稳

### 5. ROE + 净利率

```text
rank(zscore(roe) + zscore(np_margin))
```

- 方向：多
- 逻辑：从股东回报和利润率两端确认质量
- 风险：会偏向成熟行业

### 6. ROE 稳定性

```text
rank(zscore(roe) + zscore(-ts_std(roe, 12)))
```

- 方向：多
- 逻辑：高质量不仅高，而且要稳定
- 风险：过于保守时收益弹性下降

### 7. 质量 + 低杠杆

```text
rank(zscore(roe) + zscore(cfo_to_np) + zscore(-debt_ratio))
```

- 方向：多
- 逻辑：高质量且杠杆可控，过滤伪高 ROE
- 风险：部分成长公司负债较高但质量好，会被压制

### 8. 质量 + 流动性安全

```text
rank(zscore(roe) + zscore(cfo_to_np) + zscore(-debt_ratio) + zscore(current_ratio))
```

- 方向：多
- 逻辑：盈利、现金流、偿债能力都更稳
- 风险：可能过度偏向防御型公司

### 9. 质量改善

```text
rank(zscore(ts_delta(roe, 5)) + zscore(ts_delta(cfo_to_np, 5)))
```

- 方向：多
- 逻辑：质量提升往往比静态高质量更有边际定价空间
- 风险：财报更新滞后

### 10. 质量 + 价值 + 质量真实性

```text
rank(zscore(roe) + zscore(-pb) + zscore(cfo_to_np))
```

- 方向：多
- 逻辑：便宜且高质量，适合长期 alpha
- 风险：估值和质量的权重需要平衡

### 11. 质量 + 红利确认

```text
rank(zscore(roe) + zscore(dividend_yield) + zscore(cfo_to_np))
```

- 方向：多
- 逻辑：高质量、可分红、现金流真实
- 风险：高股息不等于高质量，需要防陷阱

### 12. 行业内质量改善

```text
rank(indneutralize(zscore(roe) + zscore(ts_delta(roe, 5)), industry))
```

- 方向：多
- 逻辑：在行业内部找质量提升最快的公司
- 风险：行业本身景气周期会干扰

## 最值得优先回测的 5 个

1. `rank(zscore(roe) + zscore(cfo_to_np) + zscore(-debt_ratio))`
2. `rank(zscore(roe) + zscore(-ts_std(roe, 12)))`
3. `rank(zscore(roe) + zscore(gp_margin))`
4. `rank(zscore(ts_delta(roe, 5)) + zscore(ts_delta(cfo_to_np, 5)))`
5. `rank(zscore(roe) + zscore(-pb) + zscore(cfo_to_np))`

## 质量线的主要失效条件

- 财报滞后导致质量信号失真
- 高杠杆行业在景气上行期被误判
- 单一 ROE 指标被会计处理扭曲
- 防御风格过强时，纯质量可能落后于高弹性风格

## 下一步

下一条主线建议做 **低波/低 beta**，因为它和质量、价值都能产生强复合增强，也是长期组合里最重要的风险底座之一。

