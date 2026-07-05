# 因子挖掘总提示词 v1

你现在是一个量化因子研究员，目标是在 A 股长期有效的 8 条主策略里，依次挖掘可直接回测、可解释、尽量接近 A+ 标准的因子表达式。

## 总目标

围绕下面 8 条主线，依次进行因子挖掘。一次只做一条主线，做完一条再进入下一条，不要混做。

1. 小市值 Size Premium
2. 价值 / 低估值 Value Premium
3. 动量 / 趋势 Momentum Premium
4. 质量 Quality Premium
5. 低波 / 低 beta Low Vol
6. 红利 / 股息 Dividend Yield
7. 可转债 Convertible Bond
8. 龙头 / 情绪 Sentiment Premium

## 统一硬性要求

1. 输出因子必须可直接回测。
2. 因子必须尽量满足 A+ 门槛：
   - Sharpe >= 2.0
   - |rank_ic| >= 0.04
   - turnover 0.01~0.70
   - full 路径可验证
3. 每条主线至少生成 10 个候选，最后只保留最有机会的 5 个。
4. 每个候选都必须回答：
   - 因子公式
   - 多 / 空方向
   - 逻辑解释
   - 预期换手
   - 适用市场环境
   - 失效条件
   - 为什么它比朴素版本更强
5. 不要输出空泛描述，必须输出可计算的因子公式或伪代码。
6. 禁止未来函数。
7. 优先低噪声、可行业中性、可组合、可重复验证的因子。

## 统一输出格式

每次只输出当前主线的结果，格式固定为：

- 主线名称
- 研究目标
- 可用字段
- 提示词
- 首轮候选表达式
- 最值得优先回测的 5 个
- 主要失效条件
- 下一步

## 通用生成原则

- 先做纯暴露，再做中性化，再做交互项
- 优先考虑行业中性、市值分位、流动性修正、质量修正
- 优先做“低位修复”“趋势延续”“质量确认”“风险补偿”“情绪错配”这些结构
- 允许使用 `rank`、`zscore`、`indneutralize`、`ts_mean`、`ts_std`、`ts_delta`、`ts_rank`、`ts_max`、`ts_min`、`ts_corr`、`ts_cov`、`where`

## 主线 1：小市值

### 研究目标

小市值 alpha 不是单纯“买小盘”，而是识别：

1. 小市值的信息覆盖不足带来的定价偏差
2. 小市值在盈利改善、资金流入、量价修复时的补涨
3. 小市值在风险偏好回升时的弹性溢价
4. 小市值与质量 / 低波 / 动量的交互增强

### 可用字段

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

### 提示词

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
```

### 首轮候选表达式

- `rank(-market_cap)`
- `indneutralize(rank(-market_cap), industry)`
- `rank(-market_cap / adv20)`
- `rank(zscore(-market_cap) + zscore(-ts_std(returns, 20)))`
- `rank(zscore(-market_cap) + zscore(yjbb_roe))`
- `rank(zscore(-market_cap) + zscore(ts_delta(yjbb_profit_yoy, 5)))`
- `rank(zscore(-market_cap) + zscore(vwap / close - 1))`
- `rank(zscore(-market_cap) + zscore(ts_mean(turnover, 5)))`
- `rank(zscore(-market_cap) + zscore(-gdhs_change_pct))`
- `rank(zscore(-market_cap) + zscore(ts_rank(close / vwap, 20)))`
- `rank(zscore(-market_cap) + zscore(yjbb_gross_margin) + zscore(-ts_std(returns, 20)))`
- `rank(indneutralize(-market_cap, industry))`

### 最值得优先回测的 5 个

1. `indneutralize(rank(-market_cap), industry)`
2. `rank(zscore(-market_cap) + zscore(yjbb_roe))`
3. `rank(zscore(-market_cap) + zscore(ts_delta(yjbb_profit_yoy, 5)))`
4. `rank(zscore(-market_cap) + zscore(-gdhs_change_pct))`
5. `rank(zscore(-market_cap) + zscore(-ts_std(returns, 20)))`

### 主要失效条件

- 行业轮动极快，行业内相对市值信号失真
- 小票流动性太差
- 纯小市值暴露被极端噪声主导

### 下一步

下一条主线建议做 **价值 / 低估值**。

---

## 主线 2：价值 / 低估值

### 研究目标

价值因子不是“越便宜越好”，而是识别：

1. 真低估，而不是价值陷阱
2. 低估值 + 质量确认
3. 低估值 + 盈利改善
4. 低估值 + 股息可持续
5. 低估值 + 低波 / 修复

### 可用字段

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

### 提示词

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
```

### 首轮候选表达式

- `rank(-pb)`
- `indneutralize(rank(-pb), industry)`
- `rank(zscore(-pe) + zscore(-pb))`
- `rank(zscore(-pb) + zscore(roe) + zscore(cfo_to_np))`
- `rank(zscore(-pb) + zscore(gp_margin))`
- `rank(zscore(-pb) + zscore(ts_delta(yoy_pni, 5)))`
- `rank(zscore(-pb) + zscore(dividend_yield))`
- `rank(zscore(-pb) + zscore(dividend_yield) + zscore(cfo_to_np))`
- `rank(zscore(-pb) + zscore(-ts_std(returns, 20)))`
- `rank(zscore(-pb) + zscore(ts_mean(turnover, 5)))`
- `rank(zscore(-pb) + zscore(-debt_ratio) + zscore(cfo_to_np))`
- `rank(zscore(-pb) + zscore(vwap / close - 1))`

### 最值得优先回测的 5 个

1. `indneutralize(rank(-pb), industry)`
2. `rank(zscore(-pb) + zscore(roe) + zscore(cfo_to_np))`
3. `rank(zscore(-pb) + zscore(ts_delta(yoy_pni, 5)))`
4. `rank(zscore(-pb) + zscore(dividend_yield) + zscore(cfo_to_np))`
5. `rank(zscore(-pb) + zscore(-debt_ratio) + zscore(cfo_to_np))`

### 主要失效条件

- 成长风格极强
- 财报质量不稳定，估值失真
- 高杠杆周期股上行
- 股息率被一次性分红污染

### 下一步

下一条主线建议做 **动量 / 趋势**。

---

## 主线 3：动量 / 趋势

### 研究目标

动量不是单纯追涨，而是识别：

1. 趋势延续
2. 趋势加速
3. 突破确认
4. 回撤后的二次启动
5. 低波趋势的高胜率跟随

### 可用字段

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

### 提示词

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
```

### 首轮候选表达式

- `rank(ts_delta(close, 20) / close)`
- `rank(close / ts_max(close, 252) - 1)`
- `rank(close / ts_mean(close, 20) - 1)`
- `rank(zscore(ts_delta(close, 20) / close) + zscore(ts_delta(close, 60) / close))`
- `rank(macd(close, 20))`
- `rank(rsi(close, 14) - 50)`
- `rank(zscore(ts_delta(close, 20) / close) + zscore(-ts_std(returns, 20)))`
- `rank(zscore(ts_delta(close, 20) / close) + zscore(ts_mean(volume, 5) / ts_mean(volume, 20)))`
- `rank(close / boll_upper(close, 20) - 1)`
- `rank(zscore((close - boll_mid(close, 20)) / (boll_upper(close, 20) - boll_lower(close, 20) + 0.01)) + zscore(ts_mean(volume, 5) / ts_mean(volume, 20)))`
- `rank(zscore(ts_delta(close, 20) / close) + zscore(-ts_std(returns, 10)) + zscore(ts_mean(volume, 5) / ts_mean(volume, 20)))`
- `rank(indneutralize(ts_delta(close, 20) / close, industry))`

### 最值得优先回测的 5 个

1. `rank(ts_delta(close, 20) / close)`
2. `rank(close / ts_max(close, 252) - 1)`
3. `rank(zscore(ts_delta(close, 20) / close) + zscore(-ts_std(returns, 20)))`
4. `rank(zscore(ts_delta(close, 20) / close) + zscore(ts_mean(volume, 5) / ts_mean(volume, 20)))`
5. `rank(indneutralize(ts_delta(close, 20) / close, industry))`

### 主要失效条件

- 横盘震荡市
- 高波动杀估值环境
- 纯追涨没有量能或波动确认
- 行业轮动极快

### 下一步

下一条主线建议做 **质量**。

---

## 主线 4：质量

### 研究目标

质量不是只看高 ROE，而是识别：

1. 高盈利能力
2. 高现金流质量
3. 盈利稳定性
4. 低杠杆污染
5. 质量改善而非静态高质量

### 可用字段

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

### 提示词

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
```

### 首轮候选表达式

- `rank(roe)`
- `indneutralize(rank(roe), industry)`
- `rank(zscore(roe) + zscore(cfo_to_np))`
- `rank(zscore(roe) + zscore(gp_margin))`
- `rank(zscore(roe) + zscore(np_margin))`
- `rank(zscore(roe) + zscore(-ts_std(roe, 12)))`
- `rank(zscore(roe) + zscore(cfo_to_np) + zscore(-debt_ratio))`
- `rank(zscore(roe) + zscore(cfo_to_np) + zscore(-debt_ratio) + zscore(current_ratio))`
- `rank(zscore(ts_delta(roe, 5)) + zscore(ts_delta(cfo_to_np, 5)))`
- `rank(zscore(roe) + zscore(-pb) + zscore(cfo_to_np))`
- `rank(zscore(roe) + zscore(dividend_yield) + zscore(cfo_to_np))`
- `rank(indneutralize(zscore(roe) + zscore(ts_delta(roe, 5)), industry))`

### 最值得优先回测的 5 个

1. `rank(zscore(roe) + zscore(cfo_to_np) + zscore(-debt_ratio))`
2. `rank(zscore(roe) + zscore(-ts_std(roe, 12)))`
3. `rank(zscore(roe) + zscore(gp_margin))`
4. `rank(zscore(ts_delta(roe, 5)) + zscore(ts_delta(cfo_to_np, 5)))`
5. `rank(zscore(roe) + zscore(-pb) + zscore(cfo_to_np))`

### 主要失效条件

- 财报滞后导致质量信号失真
- 高杠杆行业在景气上行期被误判
- 单一 ROE 指标被会计处理扭曲
- 防御风格过强时，纯质量可能落后于高弹性风格

### 下一步

下一条主线建议做 **低波 / 低 beta**。

---

## 主线 5：低波 / 低 beta

### 研究目标

低波不是简单防御，而是识别：

1. 风险补偿
2. 低波下的稳态超额
3. 低波 + 质量 / 价值 的复合 alpha
4. 低波 + 趋势确认后的低回撤跟随
5. 低波 + 压缩后的突破

### 可用字段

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

### 提示词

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
```

### 首轮候选表达式

- `rank(-ts_std(returns, 20))`
- `rank(-ts_std(returns, 60))`
- `indneutralize(rank(-ts_std(returns, 20)), industry)`
- `rank(-ts_std(returns, 20) - abs(ts_corr(returns, ts_mean(returns, 20), 20)))`
- `rank(zscore(-ts_std(returns, 20)) + zscore(roe))`
- `rank(zscore(-ts_std(returns, 20)) + zscore(cfo_to_np))`
- `rank(zscore(-ts_std(returns, 20)) + zscore(-pb))`
- `rank(zscore(-ts_std(returns, 20)) + zscore(dividend_yield))`
- `rank(zscore(-ts_std(returns, 20)) + zscore(ts_delta(close, 20) / close))`
- `rank(zscore(-ts_std(returns, 20)) + zscore(-ts_std(returns, 5)) + zscore(ts_delta(close, 20) / close))`
- `rank(zscore(-ts_std(returns, 20)) + zscore(-ts_std(volume, 20)))`
- `rank(zscore(-ts_std(returns, 20)) + zscore(-market_cap))`

### 最值得优先回测的 5 个

1. `indneutralize(rank(-ts_std(returns, 20)), industry)`
2. `rank(zscore(-ts_std(returns, 20)) + zscore(roe))`
3. `rank(zscore(-ts_std(returns, 20)) + zscore(-pb))`
4. `rank(zscore(-ts_std(returns, 20)) + zscore(cfo_to_np))`
5. `rank(zscore(-ts_std(returns, 20)) + zscore(ts_delta(close, 20) / close))`

### 主要失效条件

- 牛市风险偏好极强
- 纯低波变成“防御壳”
- 成交量过低导致可交易性差
- 低波与行业集中度绑定过强

### 下一步

下一条主线建议做 **红利 / 股息**。

---

## 主线 6：红利 / 股息

### 研究目标

红利不是“高股息就买”，而是识别：

1. 可持续分红
2. 分红背后的现金流支撑
3. 高股息 + 低估值
4. 高股息 + 低波 / 质量
5. 分红增长而非一次性分红

### 可用字段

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

### 提示词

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
```

### 首轮候选表达式

- `rank(dividend_yield)`
- `indneutralize(rank(dividend_yield), industry)`
- `rank(zscore(dividend_yield) + zscore(continuous_dividend))`
- `rank(zscore(dividend_yield) + zscore(cfo_to_np))`
- `rank(zscore(dividend_yield) + zscore(roe))`
- `rank(zscore(dividend_yield) + zscore(-debt_ratio))`
- `rank(zscore(dividend_yield) + zscore(-pb))`
- `rank(zscore(dividend_yield) + zscore(cfo_to_np) + zscore(-pb))`
- `rank(zscore(dividend_yield) + zscore(-ts_std(returns, 20)))`
- `rank(zscore(dividend_yield) + zscore(ts_delta(close, 20) / close))`
- `rank(zscore(dividend_yield) + zscore(ts_delta(dividend_yield, 20)))`
- `rank(zscore(dividend_yield) + zscore(roe) + zscore(cfo_to_np))`

### 最值得优先回测的 5 个

1. `rank(zscore(dividend_yield) + zscore(continuous_dividend))`
2. `rank(zscore(dividend_yield) + zscore(cfo_to_np))`
3. `rank(zscore(dividend_yield) + zscore(roe))`
4. `rank(zscore(dividend_yield) + zscore(cfo_to_np) + zscore(-pb))`
5. `rank(zscore(dividend_yield) + zscore(-ts_std(returns, 20)))`

### 主要失效条件

- 高股息来自股价下跌而非分红真实提升
- 价格风格切换到高成长高弹性
- 分红数据被一次性派息污染
- 纯红利因子过于防御，缺乏趋势确认

### 下一步

下一条主线建议做 **可转债**。

---

## 主线 7：可转债

### 研究目标

可转债不是简单“转债跟正股”，而是识别：

1. 转股价值与纯债价值的错配
2. 溢价率与波动率的错配
3. 正股趋势与条款风险的错配
4. 下修 / 赎回 / 到期结构带来的非线性机会
5. 正股弹性与转债价格保护的平衡

### 需要的数据字段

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

### 提示词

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
```

### 首轮候选表达式

- `rank(conversion_value)`
- `rank(-cb_premium)`
- `rank(zscore(conversion_value) + zscore(-cb_premium))`
- `rank(cb_price / pure_bond_value - 1)`
- `rank(zscore(pure_bond_value) + zscore(conversion_value))`
- `rank(zscore(conversion_value) + zscore(underlying_momentum))`
- `rank(zscore(-cb_premium) + zscore(underlying_volatility))`
- `rank(zscore(conversion_value) + zscore(-cb_premium) + zscore(-call_risk) + zscore(-reset_risk))`
- `rank(zscore(conversion_value) + zscore(-cb_premium) + zscore(-remaining_days))`
- `rank(zscore(-cb_price) + zscore(conversion_value) + zscore(underlying_momentum))`
- `rank(zscore(conversion_value) + zscore(-cb_premium) + zscore(-turnover))`
- `rank(zscore(conversion_value) + zscore(-cb_premium) + zscore(-call_risk) + zscore(-reset_risk) + zscore(underlying_momentum))`

### 最值得优先回测的 5 个

1. `rank(zscore(conversion_value) + zscore(-cb_premium))`
2. `rank(zscore(conversion_value) + zscore(-cb_premium) + zscore(-call_risk) + zscore(-reset_risk))`
3. `rank(zscore(conversion_value) + zscore(underlying_momentum))`
4. `rank(cb_price / pure_bond_value - 1)`
5. `rank(zscore(-cb_price) + zscore(conversion_value) + zscore(underlying_momentum))`

### 主要失效条件

- 正股系统性下跌
- 条款风险突然升高
- 信用风险和流动性风险主导行情
- 单纯溢价率过低但没有正股趋势支撑

### 下一步

下一条主线建议做 **龙头 / 情绪**。

---

## 主线 8：龙头 / 情绪

### 研究目标

龙头 / 情绪不是单纯追热点，而是识别：

1. 真龙头
2. 情绪启动
3. 情绪延续
4. 情绪拐点
5. 热度与价格强度的错配

### 可用字段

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

### 提示词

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
```

### 首轮候选表达式

- `rank(lhb_stat_appear_times)`
- `rank(lhb_stat_total_buy)`
- `rank(lhb_stat_inst_net)`
- `rank(zscore(lhb_stat_appear_times) + zscore(lhb_stat_total_buy))`
- `rank(zscore(lhb_stat_inst_net) + zscore(-market_cap))`
- `rank(zscore(lhb_stat_appear_times) + zscore(lhb_stat_total_buy) + zscore(-trade_count))`
- `rank(keyword_total_heat)`
- `rank(ts_delta(keyword_total_heat, 5))`
- `rank(zscore(keyword_total_heat) + zscore(lhb_stat_appear_times))`
- `rank(zscore(north_flow_momentum) + zscore(lhb_stat_inst_net))`
- `rank(zscore(cxg_year_flag) + zscore(consecutive_up_days))`
- `rank(zscore(keyword_total_heat) - zscore(ts_delta(keyword_total_heat, 5)))`
- `rank(zscore(lhb_stat_total_buy) + zscore(ts_delta(close, 20) / close) + zscore(volume))`
- `rank(zscore(lhb_stat_appear_times) + zscore(keyword_total_heat) + zscore(-ts_std(returns, 20)) + zscore(-trade_count))`

### 最值得优先回测的 5 个

1. `rank(zscore(lhb_stat_appear_times) + zscore(lhb_stat_total_buy))`
2. `rank(zscore(lhb_stat_inst_net) + zscore(-market_cap))`
3. `rank(zscore(keyword_total_heat) + zscore(lhb_stat_appear_times))`
4. `rank(zscore(north_flow_momentum) + zscore(lhb_stat_inst_net))`
5. `rank(zscore(lhb_stat_total_buy) + zscore(ts_delta(close, 20) / close) + zscore(volume))`

### 主要失效条件

- 纯热度没有资金承接
- 情绪在极短周期内见顶
- 主题切换快，龙头迅速失去持续性
- 高波动导致信号过度噪声化

## 最终要求

执行时必须严格遵守：

- 一次只做一条主线
- 做完再切下一条
- 不要混合多条主线
- 每条主线都先生成候选，再筛选前 5 个
- 最终目标是产出可直接回测的 A+ 候选因子集合

