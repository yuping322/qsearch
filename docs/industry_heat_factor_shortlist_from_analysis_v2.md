# 行业热度策略因子短名单

这份短名单只服务一件事：

> 在“行业 beta gate + 行业内 alpha rank”框架里，先测最可能有效、且最不容易把 beta 当 alpha 的那几类因子。

它不是因子全家桶，也不是让所有现成因子都塞进去。  
优先目标是尽快拿到一组能解释、能复现、能分层的结果。

---

## 1. 先验结论

结合现有研究记录和 `analysis_v2` 因子目录，最适合这条线的，不是单一神因子，而是三组东西：

1. **beta gate**：行业热度、扩散度、拥挤度；
2. **alpha rank**：低换手强势、强势回踩、低位补涨；
3. **辅助确认**：资金流、北向、融资、基本面确认。

真正值得先测的，不是“谁绝对最强”，而是：

- 谁最像板块 beta；
- 谁最像板块内 alpha；
- 谁和 E5c 低相关；
- 谁在 2024 / 2025 / 2026 的弱期不会完全反向。

---

## 2. Beta 因子短名单

### 2.1 行业热度类

优先测：

- `industry_excess_ret_3d`
- `industry_excess_ret_5d`
- `industry_breadth`
- `industry_amount_expansion`
- `industry_limit_up_count`
- `industry_dispersion`

这些因子最像真正的“板块是否在扩散”。

### 2.2 盘面 regime 类

优先测：

- `v9_ca_if_basis_mom20`
- `v9_ca_if_basis_lowvol20`
- `v9_ca_qvix_300_lowvol20`
- `v9_ca_pcr_50etf_lowvol20`
- `v9_rr_mom_lowvol20`
- `v9_rr_amount_lowvol20`

这些更像外层环境开关，用来判断今天是否允许进攻。

### 2.3 不建议第一轮当主 beta 的

- `raw_beta`
- `beta`
- 单纯 `industry` 静态分类

原因很简单：

- 太宽；
- 容易只是在重复市场方向；
- 容易把风格 beta 当成板块 beta。

---

## 3. Alpha 因子短名单

### 3.1 最像板块内选股的

优先测：

- `v9_pure_strev1`
- `v9_pure_strev5`
- `v9_pure_turnover`
- `v9_pure_mom20`
- `v9_pure_lowvol20`

这几个最容易和你要的：

- 低换手强势；
- 强势回踩；
- 行业内相对强弱；

形成对接。

### 3.2 analysis_v2 里值得补测的原型

优先测：

- `feat_mom_1m`
- `feat_mom_3m`
- `feat_reversal_1w`
- `feat_vol_20d`
- `feat_turnover_rate`
- `feat_roe`
- `feat_roa`
- `feat_profit_growth`
- `feat_earnings_yield`
- `feat_accrual`

但要注意：

- 基本面类更适合作过滤器，不要一开始就当主 alpha；
- `momentum / reversal / turnover` 类更容易贴近短周期交易；
- `earnings_yield / accrual` 这类如果不做 PIT 严格处理，很容易污染短周期结论。

### 3.3 不建议第一轮强推的

- 过度依赖财务慢变量的因子；
- 纯均值回归、纯超跌反弹类因子；
- 只在训练集特别亮眼的 MA / BIAS 变体。

原因：

- 和短周期行业热度的关系不够直接；
- 容易在 2024/2025 之后衰减；
- 也容易和 beta gate 混在一起。

---

## 4. 这条线最该保留的三种 alpha 形态

### 4.1 `low_turn_strong`

逻辑：

- 热行业里找强势但没被过度换手的票。

关键看：

- 相对强度；
- 换手分位；
- 成交额放大但不过热；
- 离高点不远。

### 4.2 `pullback_strong`

逻辑：

- 热行业里找短线回踩但趋势未坏的票。

关键看：

- 行业仍处 `diffusion`；
- 个股 5 / 10 日相对强；
- 当日或 2 日回撤；
- 资金流不弱。

### 4.3 `low_base_followthrough`

逻辑：

- 热行业里找原本没涨透、但开始补涨的票。

关键看：

- 行业热度高；
- 个股前几日弱于行业；
- 成交额开始放大；
- 没有明显破位。

这个方向比纯追强更可能扩容量，但也更容易买到弱票，所以必须放在热行业 gate 之后。

---

## 5. 辅助确认层

这些数据先别抢主位，但很值得做增益测试。

### 5.1 资金流

- `moneyflow`
- `north_money_net`

用途：

- 确认板块是否真有承接；
- 过滤假热度；
- 提高热板块里 alpha 的成功率。

### 5.2 拥挤 / 退潮

- `margin_detail`
- `limit_up_count`
- `limit_down_count`
- `breakout_failure_rate`

用途：

- 避免高潮接盘；
- 避免退潮期硬做；
- 降低尾部回撤。

### 5.3 基本面确认

- `forecast`
- `express`
- `fina_indicator`
- `holder_concentration`

用途：

- 把“只会涨”的票和“有业绩、有筹码”的票分开；
- 主要用于留存筛选，不适合抢最前面的交易信号位。

---

## 6. 组合层建议

短周期行业热度策略的第一版，不建议超过三层逻辑：

1. 行业热度 gate；
2. 行业内 alpha rank；
3. 辅助确认过滤。

组合上更建议从以下结构开始：

- `gate = diffusion`
- `alpha = low_turn_strong + pullback_strong`
- `overlay = moneyflow / margin_detail / HSGT`

不要第一轮就把太多模型堆进去。  
如果某个 alpha 只有在极少数窗口里有效，也没关系，只要窗口足够锋利。

---

## 7. 最值得先做的 5 个实验

1. `industry_excess_ret_5d` + `industry_breadth`
2. `diffusion` 状态对 D3 / D5 超额的分层
3. `low_turn_strong` 在热行业内的 rank IC
4. `pullback_strong` 在热行业内的 rank IC
5. `moneyflow` / `margin_detail` 对上述 alpha 的增益

这 5 个实验做完，基本就能知道：

- 这条线是不是可信；
- 它是纯 beta，还是有独立 alpha；
- 容量到底有没有机会比涨停 / LHB 更大。

---

## 8. 当前建议结论

目前最像“能拿到一组有用策略”的版本是：

- **beta gate**：`industry_excess_ret + breadth + amount_expansion + limit_up_count`
- **alpha**：`low_turn_strong + pullback_strong`
- **增强层**：`moneyflow + margin_detail + HSGT`

如果这组跑不出来，再往上加 `THS` / 新闻 / 概念热度。  
如果这组跑出来了，下一步才值得做更复杂的题材层和风格层。

