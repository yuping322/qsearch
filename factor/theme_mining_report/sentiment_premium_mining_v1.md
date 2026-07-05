# 龙头 / 情绪主线因子挖掘提示词 v1

## 目标

围绕 **龙头 / 情绪 Sentiment Premium** 主线，挖掘可直接回测、可解释、尽量接近 A+ 标准的因子表达式。

## 研究目标

龙头 / 情绪不是单纯追热点，而是识别：

1. 真龙头
2. 情绪启动
3. 情绪延续
4. 情绪拐点
5. 热度与价格强度的错配

## 可用字段

- `lhb_stat_appear_times`
- `lhb_stat_total_buy`
- `lhb_stat_total_sell`
- `lhb_stat_inst_buy`
- `lhb_stat_inst_sell`
- `lhb_stat_inst_net`
- `lhb_stat_net_buy`
- `keyword_total_heat`
- `keyword_max_heat`
- `north_flow_momentum`
- `north_flow_trend`
- `margin_sentiment`
- `margin_sentiment_trend`
- `cxg_year_flag`
- `cxg_six_month_flag`
- `consecutive_up_days`
- `turnover`
- `trade_count`
- `market_cap`
- `industry`
- `returns`
- `volume`
- `close`
- `vwap`

## 提示词

```text
你现在只研究【龙头 / 情绪 Sentiment Premium】主线。

目标：
挖掘 A 股里真正可交易的龙头/情绪因子，不是单纯追热点，而是“真龙头识别 + 情绪启动 + 情绪延续 + 情绪拐点”的结构性 alpha。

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
   - 它是“启动型”还是“延续型”还是“拐点型”

生成原则：
- 先做真龙头识别，再做情绪强度，再做情绪拐点
- 再做资金流、热度、连板、创新高等确认
- 再做行业中性和小市值/高换手过滤
- 允许使用 `indneutralize`、`rank`、`zscore`、`ts_mean`、`ts_std`、`ts_delta`、`ts_rank`、`ts_max`、`ts_min`、`where`
- 禁止未来函数

情绪挖掘重点：
1. 龙虎榜资金流
2. 关键词热度
3. 北向 / 融资情绪
4. 创新高 / 连板 / 强势延续
5. 龙头聚焦与拥挤度
6. 情绪过热后的拐点
7. 真龙头 vs 假龙头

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

### 1. 基础龙虎榜热度

```text
rank(lhb_stat_appear_times)
```

- 方向：多
- 逻辑：龙虎榜出现次数高，代表资金关注度高
- 风险：热度不等于有效延续

### 2. 龙虎榜买入强度

```text
rank(lhb_stat_total_buy)
```

- 方向：多
- 逻辑：资金净买入越强，越接近情绪龙头
- 风险：容易被一次性脉冲交易污染

### 3. 龙虎榜净买入

```text
rank(lhb_stat_inst_net)
```

- 方向：多
- 逻辑：机构/大资金净流入通常比单纯热度更稳
- 风险：机构席位口径变化会影响稳定性

### 4. 热度 + 买入强度

```text
rank(zscore(lhb_stat_appear_times) + zscore(lhb_stat_total_buy))
```

- 方向：多
- 逻辑：既热又买，是更强的情绪龙头信号
- 风险：过热阶段可能接近尾声

### 5. 龙头 + 小市值

```text
rank(zscore(lhb_stat_inst_net) + zscore(-market_cap))
```

- 方向：多
- 逻辑：小市值更容易形成情绪溢价和加速
- 风险：低质量小票噪声大

### 6. 热度 + 低换手过滤

```text
rank(zscore(lhb_stat_appear_times) + zscore(lhb_stat_total_buy) + zscore(-trade_count))
```

- 方向：多
- 逻辑：热度高但成交结构不至于过于分散
- 风险：低换手过强可能错过真正爆发

### 7. 关键词热度

```text
rank(keyword_total_heat)
```

- 方向：多
- 逻辑：市场关注度越高，越可能产生情绪溢价
- 风险：热度高也可能是负面舆情

### 8. 热度加速

```text
rank(ts_delta(keyword_total_heat, 5))
```

- 方向：多
- 逻辑：热度正在上升，比静态热度更接近启动
- 风险：热度突然上升也可能是见顶

### 9. 关键词热度 + 龙头确认

```text
rank(zscore(keyword_total_heat) + zscore(lhb_stat_appear_times))
```

- 方向：多
- 逻辑：市场热度与资金认可同步时，情绪更可靠
- 风险：双高可能意味着拥挤

### 10. 北向情绪 + 龙头

```text
rank(zscore(north_flow_momentum) + zscore(lhb_stat_inst_net))
```

- 方向：多
- 逻辑：外资与龙虎榜同步时，趋势往往更稳
- 风险：风格切换时同步性会减弱

### 11. 连板/创新高情绪

```text
rank(zscore(cxg_year_flag) + zscore(consecutive_up_days))
```

- 方向：多
- 逻辑：创新高和连续上涨是典型强势龙头特征
- 风险：高位连板回撤极快

### 12. 情绪拐点

```text
rank(zscore(keyword_total_heat) - zscore(ts_delta(keyword_total_heat, 5)))
```

- 方向：空或做顶部回避
- 逻辑：热度高但增速放缓，可能进入拐点
- 风险：会误杀持续发酵主题

### 13. 龙头延续 + 价格确认

```text
rank(zscore(lhb_stat_total_buy) + zscore(ts_delta(close, 20) / close) + zscore(underlying_volume))
```

- 方向：多
- 逻辑：资金、价格、量能三重确认
- 风险：如果量能只是出货，会失真

### 14. 情绪过热过滤

```text
rank(
    zscore(lhb_stat_appear_times)
    + zscore(keyword_total_heat)
    + zscore(-ts_std(returns, 20))
    + zscore(-trade_count)
)
```

- 方向：多
- 逻辑：热度高但波动不失控，更像真龙头
- 风险：会偏保守，错过高波动真龙头

## 最值得优先回测的 5 个

1. `rank(zscore(lhb_stat_appear_times) + zscore(lhb_stat_total_buy))`
2. `rank(zscore(lhb_stat_inst_net) + zscore(-market_cap))`
3. `rank(zscore(keyword_total_heat) + zscore(lhb_stat_appear_times))`
4. `rank(zscore(north_flow_momentum) + zscore(lhb_stat_inst_net))`
5. `rank(zscore(lhb_stat_total_buy) + zscore(ts_delta(close, 20) / close) + zscore(underlying_volume))`

## 龙头 / 情绪线的主要失效条件

- 纯热度没有资金承接
- 情绪在极短周期内见顶
- 主题切换快，龙头迅速失去持续性
- 高波动导致信号过度噪声化

## 收官说明

这 8 条主线分别对应：

1. 小市值
2. 价值/低估值
3. 动量/趋势
4. 质量
5. 低波/低 beta
6. 红利/股息
7. 可转债
8. 龙头/情绪

每条都已收敛为一份可直接复用的提示词文档，并带有候选表达式与优先回测项。

