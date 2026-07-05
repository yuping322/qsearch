# 低波 / 低 beta 主线因子挖掘提示词 v1

## 目标

围绕 **低波 / 低 beta Low Vol** 主线，挖掘可直接回测、可解释、尽量接近 A+ 标准的因子表达式。

## 研究目标

低波不是简单防御，而是识别：

1. 风险补偿
2. 低波下的稳态超额
3. 低波 + 质量/价值 的复合 alpha
4. 低波 + 趋势确认后的低回撤跟随
5. 低波 + 压缩后的突破

## 可用字段

- `returns`
- `close`
- `high`
- `low`
- `vwap`
- `volume`
- `adv20`
- `market_cap`
- `industry`
- `roe`
- `pb`
- `pe`
- `cfo_to_np`
- `dividend_yield`

## 提示词

```text
你现在只研究【低波 / 低 beta Low Vol】主线。

目标：
挖掘 A 股里真正可交易的低波因子，不是单纯“更稳”，而是“低风险 + 有 alpha + 能和质量/价值/趋势形成复合增强”的结构性信号。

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
   - 它是“防御”还是“防御+alpha”

生成原则：
- 先做纯低波 / 低 beta，再做质量和价值过滤
- 再做趋势确认和压缩突破
- 再做行业中性和市值中性
- 允许使用 `indneutralize`、`rank`、`zscore`、`ts_mean`、`ts_std`、`ts_delta`、`ts_rank`、`ts_max`、`ts_min`、`where`
- 禁止未来函数

低波挖掘重点：
1. 历史波动率 / 下行波动率
2. 低 beta / anti_beta
3. 波动压缩
4. 低波 + 质量
5. 低波 + 价值
6. 低波 + 趋势确认
7. 低波 + 量能稳定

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

### 1. 基础低波

```text
rank(-ts_std(returns, 20))
```

- 方向：多
- 逻辑：最直接的低波暴露
- 风险：可能过于防御

### 2. 中期低波

```text
rank(-ts_std(returns, 60))
```

- 方向：多
- 逻辑：更稳定的中期波动筛选
- 风险：反应偏慢

### 3. 行业中性低波

```text
indneutralize(rank(-ts_std(returns, 20)), industry)
```

- 方向：多
- 逻辑：剥离行业天然波动差异
- 风险：若行业本身波动结构极端，会削弱信号

### 4. 低波 + 低 beta

```text
rank(-ts_std(returns, 20) - abs(ts_corr(returns, ts_mean(returns, 20), 20)))
```

- 方向：多
- 逻辑：同时压低波动和趋势偏离
- 风险：表达式较粗糙，可能混合多个机制

### 5. 低波 + 质量

```text
rank(zscore(-ts_std(returns, 20)) + zscore(roe))
```

- 方向：多
- 逻辑：低波叠加高质量，减少防御的纯粹性
- 风险：质量披露滞后

### 6. 低波 + 现金流

```text
rank(zscore(-ts_std(returns, 20)) + zscore(cfo_to_np))
```

- 方向：多
- 逻辑：低波且现金流真实，适合长期配置
- 风险：现金流波动会影响稳定性

### 7. 低波 + 价值

```text
rank(zscore(-ts_std(returns, 20)) + zscore(-pb))
```

- 方向：多
- 逻辑：低波和低估值天然互补
- 风险：会偏向成熟行业

### 8. 低波 + 红利

```text
rank(zscore(-ts_std(returns, 20)) + zscore(dividend_yield))
```

- 方向：多
- 逻辑：低风险现金回报组合
- 风险：高股息陷阱

### 9. 低波 + 趋势确认

```text
rank(zscore(-ts_std(returns, 20)) + zscore(ts_delta(close, 20) / close))
```

- 方向：多
- 逻辑：低波里挑已经开始走强的标的
- 风险：若趋势太强，会转成动量因子

### 10. 低波 + 波动压缩突破

```text
rank(zscore(-ts_std(returns, 20)) + zscore(-ts_std(returns, 5)) + zscore(ts_delta(close, 20) / close))
```

- 方向：多
- 逻辑：先压缩后扩张的低波启动
- 风险：假突破时容易失真

### 11. 低波 + 量能稳定

```text
rank(zscore(-ts_std(returns, 20)) + zscore(-ts_std(volume, 20)))
```

- 方向：多
- 逻辑：价格和成交量都稳定的公司更容易形成稳态超额
- 风险：过度静态，弹性不足

### 12. 低波 + 市值修正

```text
rank(zscore(-ts_std(returns, 20)) + zscore(-market_cap))
```

- 方向：多
- 逻辑：低波和小市值的交互，寻找低风险小盘
- 风险：可能把低质小盘也纳入

## 最值得优先回测的 5 个

1. `indneutralize(rank(-ts_std(returns, 20)), industry)`
2. `rank(zscore(-ts_std(returns, 20)) + zscore(roe))`
3. `rank(zscore(-ts_std(returns, 20)) + zscore(-pb))`
4. `rank(zscore(-ts_std(returns, 20)) + zscore(cfo_to_np))`
5. `rank(zscore(-ts_std(returns, 20)) + zscore(ts_delta(close, 20) / close))`

## 低波线的主要失效条件

- 牛市风险偏好极强，低波明显跑输高弹性风格
- 纯低波变成“防御壳”，alpha 不足
- 成交量过低导致可交易性差
- 低波与行业集中度绑定过强

## 下一步

下一条主线建议做 **红利/股息**，因为它和低波、价值、质量都能很自然地组合，属于长期最稳的现金回报方向之一。

