# 动量/趋势主线因子挖掘提示词 v1

## 目标

围绕 **动量 / 趋势 Momentum Premium** 主线，挖掘可直接回测、可解释、尽量接近 A+ 标准的因子表达式。

## 研究目标

动量不是单纯追涨，而是识别：

1. 趋势延续
2. 趋势加速
3. 突破确认
4. 回撤后的二次启动
5. 低波趋势的高胜率跟随

## 可用字段

- `close`
- `open`
- `high`
- `low`
- `vwap`
- `returns`
- `volume`
- `adv20`
- `market_cap`
- `industry`
- `turnover`

## 提示词

```text
你现在只研究【动量/趋势 Momentum Premium】主线。

目标：
挖掘 A 股里真正可交易的动量因子，不是高位追涨，而是“趋势延续 + 风险可控 + 低假突破”的结构性 alpha。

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
   - 它是趋势延续还是反转

生成原则：
- 先做纯趋势暴露，再做确认，再做风控过滤
- 优先 20d / 60d / 120d 的多尺度趋势
- 优先“突破 + 量能确认 + 低波压缩”组合
- 允许使用 `rank`、`zscore`、`ts_mean`、`ts_std`、`ts_delta`、`ts_rank`、`ts_max`、`ts_min`、`macd`、`rsi`、`boll_upper`、`boll_lower`、`boll_mid`、`indneutralize`
- 禁止未来函数

动量挖掘重点：
1. 52 周新高 / 接近新高
2. 均线多头排列
3. MACD / RSI 作为趋势确认
4. 价格位于布林带中上轨的延续信号
5. 动量 × 低波 / 量能确认
6. 趋势失败的过滤器（避免假突破）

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

### 1. 基础 20 日动量

```text
rank(ts_delta(close, 20) / close)
```

- 方向：多
- 逻辑：最直接的中期价格惯性
- 风险：震荡市容易失效

### 2. 52 周新高

```text
rank(close / ts_max(close, 252) - 1)
```

- 方向：多
- 逻辑：接近历史高点的强势股更容易延续
- 风险：高位回撤会较快

### 3. 均线突破

```text
rank(close / ts_mean(close, 20) - 1)
```

- 方向：多
- 逻辑：价格站上中短期均线，趋势开始确认
- 风险：假突破较多

### 4. 多周期趋势共振

```text
rank(zscore(ts_delta(close, 20) / close) + zscore(ts_delta(close, 60) / close))
```

- 方向：多
- 逻辑：短中期趋势同步更稳
- 风险：在风格切换期会滞后

### 5. MACD 趋势

```text
rank(macd(close, 20))
```

- 方向：多
- 逻辑：MACD 直方图为正代表趋势增强
- 风险：横盘环境噪声大

### 6. RSI 趋势确认

```text
rank(rsi(close, 14) - 50)
```

- 方向：多
- 逻辑：RSI 高于中轴说明动能偏强
- 风险：过热后易回撤

### 7. 趋势 + 低波

```text
rank(zscore(ts_delta(close, 20) / close) + zscore(-ts_std(returns, 20)))
```

- 方向：多
- 逻辑：强趋势且波动不高，胜率通常更好
- 风险：极端行情下低波会拖累弹性

### 8. 趋势 + 量能确认

```text
rank(zscore(ts_delta(close, 20) / close) + zscore(ts_mean(volume, 5) / ts_mean(volume, 20)))
```

- 方向：多
- 逻辑：价格上涨同时放量，趋势更可信
- 风险：放量可能是分歧，不一定是有效趋势

### 9. 布林带上轨突破

```text
rank(close / boll_upper(close, 20) - 1)
```

- 方向：多
- 逻辑：突破上轨常对应强势启动
- 风险：容易出现冲高回落

### 10. 布林带位置 + 量能

```text
rank(
    zscore((close - boll_mid(close, 20)) / (boll_upper(close, 20) - boll_lower(close, 20) + 0.01))
    + zscore(ts_mean(volume, 5) / ts_mean(volume, 20))
)
```

- 方向：多
- 逻辑：价格处在布林中上轨且量能确认
- 风险：过热时追高风险增加

### 11. 趋势压缩启动

```text
rank(zscore(ts_delta(close, 20) / close) + zscore(-ts_std(returns, 10)) + zscore(ts_mean(volume, 5) / ts_mean(volume, 20)))
```

- 方向：多
- 逻辑：低波压缩后向上突破，更像趋势启动而不是末端噪声
- 风险：若压缩后迟迟不突破，信号会衰减

### 12. 行业内相对强势动量

```text
rank(indneutralize(ts_delta(close, 20) / close, industry))
```

- 方向：多
- 逻辑：找行业内相对强势股，减少行业轮动干扰
- 风险：行业整体共振时，行业内相对强势未必最好

## 最值得优先回测的 5 个

1. `rank(ts_delta(close, 20) / close)`
2. `rank(close / ts_max(close, 252) - 1)`
3. `rank(zscore(ts_delta(close, 20) / close) + zscore(-ts_std(returns, 20)))`
4. `rank(zscore(ts_delta(close, 20) / close) + zscore(ts_mean(volume, 5) / ts_mean(volume, 20)))`
5. `rank(indneutralize(ts_delta(close, 20) / close, industry))`

## 动量线的主要失效条件

- 横盘震荡市，假突破密集
- 高波动杀估值环境，趋势容易快速反转
- 纯追涨没有量能或波动确认
- 行业轮动极快，单纯价格动量失真

## 下一步

下一条主线建议做 **质量**，因为质量经常与价值、低波形成复合增强，同时能显著降低动量和小盘的尾部风险。

