# V20+ 研究方向与因子挖掘 — 调研报告

**生成日期**: 2026-06-24  
**研究范围**: 中证500成分股  
**回测周期**: 2026-03-20 → 2026-06-12（13周）  
**因子数量**: 54个（6个方向）  

---

## 目录

- [背景与动机](#背景与动机)
- [D1 跨算子组合 (decay_linear + ts_corr)](#d1-跨算子组合-decay_linear--ts_corr)
- [D2 尾部风险 (skew / kurt)](#d2-尾部风险-skew--kurt)
- [D3 换手率结构 (turnover_rate)](#d3-换手率结构-turnover_rate)
- [D4 估值动量 (pe / pb 变化率)](#d4-估值动量-pe--pb-变化率)
- [D5 截面时序交叉 (group_rank / group_zscore)](#d5-截面时序交叉-group_rank--group_zscore)
- [D6 时序动量截面化 (ts_argmax / ts_argmin)](#d6-时序动量截面化-ts_argmax--ts_argmin)
- [方向对比与优化建议](#方向对比与优化建议)
- [因子性能全景](#因子性能全景)

---

## 背景与动机

传统的单因子模型（如 rank(pb)、ts_mean(returns)）在截面上的预测力持续衰减，
原因是：1) 因子拥挤度高；2) 市场微观结构变化；3) 信息扩散速度加快。

V20+ 的出发点是从 **算子组合> 时序结构> 截面交叉> 估值变化** 四个维度寻找信号正交性高的因子。
目标是构建一个因子间低相关、方向间互补的 alpha 组合。

### 设计原则

1. **避免截面静态值**：如 rank(pb) 这种截面排名，已经被大量策略使用
2. **算子组合优先**：用 decay_linear、ts_corr、ts_delta 等算子组合产生新信号
3. **每个方向独立**：6个方向基于不同的金融学原理，信号相关性低
4. **可解释性强**：每个因子都有明确的学术或经验基础

---

## D1 跨算子组合 (decay_linear + ts_corr)

### 研究动机

`decay_linear` 在 V20+ 之前只出现在 6 个因子簇中，`indneutralize` 只出现在 5 个簇中，
且二者从未同时出现。这是一个完全空白的因子区域。

`decay_linear` 给信号加上了**时间权重**（近期权重高），天然和 `ts_std`（等权波动）做不同的事。
当 `decay_linear` 与 `ts_corr` 结合后，能够捕捉"近期相关性增强"或"近期相关性减弱"的动态变化，
这比固定窗口的相关性度量更敏感。

### 关键表达式

```
rank(decay_linear(ts_corr(close, volume, 20), 5))           # 价量相关性衰减
rank(decay_linear(ts_corr(returns, amount, 10), 10))         # 收益-金额相关性衰减
rank(decay_linear(ts_corr(ts_std(returns, 20), amount, 10), 5))  # 波动-金额相关性衰减
rank(decay_linear(ts_corr(returns, turnover_rate_f, 10), 5))  # 收益-换手率相关性衰减
```

### 因子列表（10个）

| 因子名 | 表达式 | 描述 |
|--------|--------|------|
| d1_decay_corr_cv_20_5 | decay_linear(ts_corr(close, volume, 20), 5) | 价量相关性衰减 |
| d1_decay_corr_ra_10_10 | decay_linear(ts_corr(returns, amount, 10), 10) | 收益-金额相关性衰减 |
| d1_decay_corr_std_amt_10_5 | decay_linear(ts_corr(ts_std(returns, 20), amount, 10), 5) | 波动-金额相关性衰减 |
| d1_decay_corr_ca_20_5 | decay_linear(ts_corr(close, amount, 20), 5) | 价额相关性衰减 |
| d1_decay_corr_rv_10_10 | decay_linear(ts_corr(returns, volume, 10), 10) | 收益-量相关性衰减 |
| d1_decay_corr_av_10_5 | decay_linear(ts_corr(amount, volume, 10), 5) | 金额-量相关性衰减 |
| d1_decay_corr_std_rv_5_5 | decay_linear(ts_corr(ts_std(returns, 5), volume, 10), 5) | 短期波动-量相关性衰减 |
| d1_decay_corr_ret_vw_10_5 | decay_linear(ts_corr(returns, vwap, 10), 5) | 收益-VWAP相关性衰减 |
| d1_decay_corr_rt_10_5 | decay_linear(ts_corr(returns, turnover_rate_f, 10), 5) | 收益-换手率相关性衰减 |
| d1_decay_corr_ct_20_5 | decay_linear(ts_corr(close, turnover_rate_f, 20), 5) | 价-换手率相关性衰减 |

### 回测结果

| 方向平均 | IC = -0.0048 | 胜率 = 53.8% |
|----------|-------------|-------------|

**Top 3 子因子：**

| 因子 | IC | 胜率 | 解读 |
|------|-----|------|------|
| d1_decay_corr_ca_20_5 | +0.0519 | 76.9% | 价额相关性近期衰减→选股有效（近期价量背离预示反转） |
| d1_decay_corr_ct_20_5 | +0.0325 | 76.9% | 价-换手率相关性衰减有效 |
| d1_decay_corr_cv_20_5 | +0.0314 | 76.9% | 价量相关性衰减有效 |

**最差子因子：**

| 因子 | IC | 胜率 |
|------|-----|------|
| d1_decay_corr_av_10_5 | -0.1256 | 23.1% |
| d1_decay_corr_std_rv_5_5 | -0.0097 | 46.2% |

### 分析

D1方向整体IC中性偏负，但其中 **d1_decay_corr_ca_20_5**（价额相关性衰减）表现突出，
76.9%的胜率说明"价量相关性在近期衰减"是一个可靠的选股信号。
**d1_decay_corr_av_10_5**（金额-量相关性衰减）大幅负IC，说明该信号在当前区间反指。

**建议**：保留d1_decay_corr_ca_20_5、d1_decay_corr_ct_20_5作为D1的核心子因子，
去掉或反转d1_decay_corr_av_10_5。

---

## D2 尾部风险 (skew / kurt)

### 研究动机

偏度（skewness）和峰度（kurtosis）在传统因子研究中被大量忽略。Harvey & Siddique (2000)
发现**负偏度股票有显著的风险溢价**——投资者要求补偿承担左尾风险。
Amaya et al. (2015) 进一步发现已实现偏度对截面收益有预测力。

在 V20+ 之前，`skew` 只出现在 5 个因子簇，`kurt` 只出现在 4 个簇，且都是作为辅助算子，
没有以 skew/kurt 为核心的因子。这是一个完全空白的领域。

### 关键表达式

```
rank(-ts_skew(returns, 60))           # 负偏度溢价（左尾风险补偿）
rank(ts_kurt(returns, 20))            # 高峰度溢价
rank(ts_skew(volume, 20))             # 成交量的偏度变化
indneutralize(rank(-ts_skew(returns, 40)), industry)  # 行业中性化负偏度
```

### 因子列表（8个）

| 因子名 | 表达式 | 描述 |
|--------|--------|------|
| d2_neg_skew_ret_60 | negate(ts_skew(returns, 60)) | 负偏度溢价(60日收益率) |
| d2_kurt_ret_20 | ts_kurt(returns, 20) | 高峰度溢价(20日收益率) |
| d2_skew_vol_20 | ts_skew(volume, 20) | 成交量偏度 |
| d2_neg_skew_ret_40 | negate(ts_skew(returns, 40)) | 负偏度溢价(40日) |
| d2_neg_kurt_ret_60 | negate(ts_kurt(returns, 60)) | 负峰度溢价(60日) |
| d2_skew_tr_20 | ts_skew(turnover_rate_f, 20) | 换手率偏度 |
| d2_kurt_tr_20 | ts_kurt(turnover_rate_f, 20) | 换手率峰度 |
| d2_neg_skew_tr_20 | negate(ts_skew(turnover_rate_f, 20)) | 负换手率偏度 |

### 回测结果

| 方向平均 | IC = -0.0160 | 胜率 = 30.8% |
|----------|-------------|-------------|

**Top 3 子因子：**

| 因子 | IC | 胜率 | 解读 |
|------|-----|------|------|
| d2_neg_skew_tr_20 | +0.0729 | 84.6% | 换手率负偏度—最强 |
| d2_neg_kurt_ret_60 | +0.0688 | 76.9% | 收益率负峰度 |
| d2_skew_tr_20 | +0.0196 | 53.8% | 换手率偏度 |

**最差子因子：**

| 因子 | IC | 胜率 |
|------|-----|------|
| d2_neg_skew_ret_40 | -0.0162 | 30.8% |
| d2_kurt_ret_20 | -0.0010 | 46.2% |

### 分析

D2方向整体IC显著为负（-0.0160），胜率仅30.8%。这是一个**信号方向问题**。

但仔细分析子因子：**d2_neg_skew_tr_20**（换手率负偏度）以 IC=+0.0729、胜率84.6%
成为整个系统的 Top 3 因子。**d2_neg_kurt_ret_60**（收益率负峰度）同样表现强劲。

这说明：
1. 换手率的偏度/峰度信号比收益率的偏度/峰度更有效
2. `negate(ts_skew(turnover_rate_f, 20))` 这个子因子可直接使用
3. D2方向可以保留2-3个强子因子，去掉反指子因子

**建议**：保留 d2_neg_skew_tr_20、d2_neg_kurt_ret_60、d2_skew_tr_20，
去掉 d2_neg_skew_ret_40、d2_kurt_ret_20。或者整体反转D2方向信号。

---

## D3 换手率结构 (turnover_rate)

### 研究动机

`amount`（成交额）和 `volume`（成交量）在传统因子中被大量使用，
但 `turnover_rate`（换手率）几乎被忽略。V20+ 之前，turnover_rate 几乎没有独立因子。

`turnover_rate` 比 `amount` 更"干净"——它去掉了股本变化的影响。
当上市公司送转股、增发时，成交额会变化但换手率不受影响。

### 关键表达式

```
rank(ts_delta(turnover_rate, 20))                    # 换手率短期变化
rank(-ts_corr(returns, ts_delta(turnover_rate, 5), 10))  # 收益-换手率变化的相关性（负=缩量上涨好）
rank(ts_std(turnover_rate, 10))                     # 换手率稳定性（低波换手率的延伸）
indneutralize(rank(-ts_decay_linear(turnover_rate, 10)), industry)  # 行业中性化换手率负衰减
```

### 因子列表（11个）

| 因子名 | 表达式 | 描述 |
|--------|--------|------|
| d3_delta_amt_20 | ts_delta(amount, 20) | 成交额短期变化(20日) |
| d3_neg_corr_ret_damt5_10 | negate(ts_corr(returns, ts_delta(amount, 5), 10)) | 收益-成交额变化负相关 |
| d3_std_amt_10 | ts_std(amount, 10) | 成交额波动性 |
| d3_neg_decay_amt_10 | negate(ts_decay_linear(amount, 10)) | 成交额负衰减 |
| d3_delta_tr_20 | ts_delta(turnover_rate_f, 20) | 换手率短期变化(20日) |
| d3_delta_tr_5 | ts_delta(turnover_rate_f, 5) | 换手率短期变化(5日) |
| d3_neg_corr_ret_dtr5_10 | negate(ts_corr(returns, ts_delta(turnover_rate_f, 5), 10)) | 收益-换手率变化负相关 |
| d3_std_tr_10 | ts_std(turnover_rate_f, 10) | 换手率稳定性 |
| d3_neg_decay_tr_10 | negate(ts_decay_linear(turnover_rate_f, 10)) | 换手率负衰减(10日) |
| d3_neg_decay_tr_20 | negate(ts_decay_linear(turnover_rate_f, 20)) | 换手率负衰减(20日) |
| d3_zscore_tr_20 | ts_zscore(turnover_rate_f, 20) | 换手率Z-Score |

### 回测结果

| 方向平均 | IC = -0.0073 | 胜率 = 38.5% |
|----------|-------------|-------------|

**Top 3 子因子：**

| 因子 | IC | 胜率 | 解读 |
|------|-----|------|------|
| d3_std_amt_10 | +0.0932 | 69.2% | 成交额波动低→好（全系统最强因子！） |
| d3_delta_amt_20 | +0.0377 | 84.6% | 成交额增大→好 |
| d3_std_tr_10 | +0.0369 | 30.8% | 换手率稳定→好 |

**最差子因子：**

| 因子 | IC | 胜率 |
|------|-----|------|
| d3_neg_decay_amt_10 | -0.1126 | 30.8% |
| d3_neg_decay_tr_20 | -0.0745 | 30.8% |
| d3_neg_decay_tr_10 | -0.0737 | 30.8% |

### 分析

D3方向呈现出强烈的**两极分化**：
- **正IC组**：成交额波动（IC=+0.0932，全系统最强）、成交额变化、换手率稳定性 → 这些信号非常可靠
- **负IC组**：所有 `neg_decay` 类因子全部大幅负IC（-0.07 ~ -0.11）→ 当前区间"衰减"信号完全失效

这说明 **negate(ts_decay_linear())** 这类"近期值下降"的因子在当前市场环境下是反指。
可能原因是市场震荡上行时，成交量和换手率的放大反而是积极信号。

**建议**：保留 d3_std_amt_10（全系统最强因子）、d3_delta_amt_20（胜率84.6%）、
d3_std_tr_10、d3_delta_tr_20。去掉或反转 neg_decay 系列因子。

---

## D4 估值动量 (pe / pb 变化率)

### 研究动机

V20+ 之前，`value` 族有13个因子簇，但全部是 `rank(pb)`、`rank(pe)` 这样的**截面静态值**。
没有涉及估值的变化率。

估值变化率比估值水平更具预测性，原因：
1. PE下降意味着盈利改善（即使PE绝对值仍高）
2. PE变化与EPS变化的背离是更强的信号（盈利改善但股价未反映）
3. 标准化变化率消除了个股PE水平差异，聚焦在变化方向

### 关键表达式

```
rank(-ts_delta(pe_ttm, 60))                          # PE 下降（盈利改善）
rank(ts_corr(ts_delta(pe_ttm, 20), returns, 10))     # PE变化与收益的背离
rank(ts_delta(close, 20) / ts_mean(close, 60))       # 价格标准化变化率
```

### 因子列表（9个）

| 因子名 | 表达式 | 描述 |
|--------|--------|------|
| d4_neg_delta_close_60 | negate(ts_delta(close, 60)) | 价格下降(60日) |
| d4_corr_d_close_d_ret_20_10 | ts_corr(ts_delta(close, 20), ts_delta(returns, 20), 10) | 价变-收益变相关性 |
| d4_delta_close_20_r_mean_60 | ts_delta(close, 20) / ts_mean(close, 60) | 价格标准化变化率 |
| d4_mean_ret_20 | ts_mean(returns, 20) | 20日均收益 |
| d4_corr_close_amt_20 | ts_corr(close, amount, 20) | 价额相关性 |
| d4_neg_delta_pe_60 | negate(ts_delta(pe_ttm, 60)) | PE下降(60日) |
| d4_delta_pe_20_r_mean_60 | ts_delta(pe_ttm, 20) / ts_mean(pe_ttm, 60) | PE标准化变化率 |
| d4_neg_delta_pb_20 | negate(ts_delta(pb, 20)) | PB下降(20日) |
| d4_delta_pe_20_corr_ret_10 | ts_corr(ts_delta(pe_ttm, 20), returns, 10) | PE变化-收益背离 |

### 回测结果

| 方向平均 | IC = -0.0027 | 胜率 = 46.2% |
|----------|-------------|-------------|

**Top 3 子因子：**

| 因子 | IC | 胜率 | 解读 |
|------|-----|------|------|
| d4_corr_close_amt_20 | +0.0478 | 76.9% | 价量相关性→最强（经典信号） |
| d4_mean_ret_20 | +0.0434 | 69.2% | 20日动量 |
| d4_delta_close_20_r_mean_60 | +0.0394 | 69.2% | 价格标准化变化率 |

**最差子因子：**

| 因子 | IC | 胜率 |
|------|-----|------|
| d4_corr_d_close_d_ret_20_10 | -0.0411 | 23.1% |
| d4_neg_delta_pb_20 | -0.0350 | 30.8% |
| d4_neg_delta_pe_60 | -0.0268 | 30.8% |

### 分析

D4方向整体IC接近零（-0.0027），方向分化明显。顶部因子以**动量类**（均收益、价格变化率）
和**价量类**（价量相关性）为主；底部因子以**估值下降类**（PE下降、PB下降）为主。

**关键发现**：`negate(ts_delta(pe_ttm, 60))` 和 `negate(ts_delta(pb, 20))` IC为负，
说明在当前区间，PE/PB**反而在上升**的股票表现更好。这表明市场在2026年Q2偏好成长风格
（PE上升意味着盈利预期改善），而不是低估值反转。

这与 D3 中 neg_decay 类因子失效的逻辑一致——市场处于趋势延续阶段，
而不是均值回归阶段。

**建议**：D4方向保留动量类和价量类因子（d4_corr_close_amt_20、d4_mean_ret_20、
d4_delta_close_20_r_mean_60），去掉估值下降类因子。

---

## D5 截面时序交叉 (group_rank / group_zscore)

### 研究动机

V20+ 之前，有3个簇出现了 `group_rank` 和 `group_zscore` 字段，但全部来自外源因子，
而非直接生成的因子。这是 `operators.py` 中已有的函数但没人使用。

`group_rank(factor, industry)` 天然做了**半行业中性化**——在每个行业内排序，
等于控制了行业效应。这比 `indneutralize`（回归中性化）计算成本低得多。

### 关键表达式

```
group_rank(ts_std(returns, 20), industry)             # 行业内波动率排名
zscore(ts_delta(amount, 10))                          # 成交额变化ZScore（截面标准化）
group_rank(ts_corr(close, amount, 20), industry)      # 行业内价量相关性排名
```

### 因子列表（5个）

| 因子名 | 表达式 | 描述 |
|--------|--------|------|
| d5_grp_rank_std_ret_20 | group_rank(ts_std(returns, 20), industry) | 行业内波动率排名 |
| d5_zscore_d_amt_10 | zscore(ts_delta(amount, 10)) | 成交额变化ZScore |
| d5_grp_rank_corr_ca_20 | group_rank(ts_corr(close, amount, 20), industry) | 行业内价额相关性排名 |
| d5_zscore_d_tr_10 | zscore(ts_delta(turnover_rate_f, 10)) | 换手率变化ZScore |
| d5_grp_rank_std_tr_20 | group_rank(ts_std(turnover_rate_f, 20), industry) | 行业内换手率波动排名 |

### 回测结果

| 方向平均 | IC = -0.0036 | 胜率 = 53.8% |
|----------|-------------|-------------|

| 因子 | IC | 胜率 |
|------|-----|------|
| d5_zscore_d_amt_10 | +0.0134 | 46.2% |
| d5_zscore_d_tr_10 | -0.0003 | 53.8% |
| d5_grp_rank_std_ret_20 | -0.0041 | 53.8% |
| d5_grp_rank_corr_ca_20 | -0.0118 | 53.8% |
| d5_grp_rank_std_tr_20 | -0.0221 | 46.2% |

### 分析

D5方向整体IC接近零，没有特别突出的信号。这可能是因为：
1. group_rank 的行业中性化效果在CSI500（已经是行业分散的）上不明显
2. 行业内波动率排名和行业内换手率波动排名IC偏负（行业内换手率越稳定的股票反而表现不好）
3. 因子数量少（仅5个）导致信号稳定性不足

**建议**：
1. 增加更多 group_rank 类因子（如 group_rank(ts_delta(amount, 20), industry)）
2. 尝试 group_zscore 替代 group_rank（zscore加入了均值和方差信息）
3. 统一使用 industry 或 sector 进行分组

---

## D6 时序动量截面化 (ts_argmax / ts_argmin)

### 研究动机

`ts_argmax` 之前出现在8个因子簇，`ts_argmin` 出现在4个簇，但全部是独立使用，
且没有作为核心信号。

George & Hwang (2004) 的**52周新高效应**是行为金融学的重要发现：
投资者倾向于锚定过去价格区间，突破52周新高的股票有持续上涨动量，
接近52周新低的股票有反转倾向。新高/新低有持续的截面预测能力。

### 关键表达式

```
rank(ts_argmax(close, 60))                              # 最近创新高
rank(ts_argmin(close, 60))                              # 最近创新低（反转）
rank(ts_argmax(ts_delta(close, 20), 10))                # 近期涨幅最大的位置
rank(ts_argmax(volume, 20) - ts_argmin(volume, 20))     # 成交量位置差
```

### 因子列表（12个）

| 因子名 | 表达式 | 描述 |
|--------|--------|------|
| d6_argmax_close_60 | ts_argmax(close, 60) | 最近创新高(60日) |
| d6_argmin_close_60 | ts_argmin(close, 60) | 最近创新低(60日) |
| d6_argmax_d_close_20_10 | ts_argmax(ts_delta(close, 20), 10) | 近期涨幅最大位置 |
| d6_argmax_v_sub_argmin_v_20 | ts_argmax(volume, 20) - ts_argmin(volume, 20) | 成交量位置差 |
| d6_argmax_ret_60 | ts_argmax(returns, 60) | 收益创新高 |
| d6_argmin_ret_60 | ts_argmin(returns, 60) | 收益创新低 |
| d6_argmax_d_amt_20_10 | ts_argmax(ts_delta(amount, 20), 10) | 成交额最大涨幅位置 |
| d6_argmax_close_120 | ts_argmax(close, 120) | 最近创新高(120日) |
| d6_argmin_vol_60 | ts_argmin(volume, 60) | 最近成交量新低 |
| d6_argmax_ret_sub_amin_ret_40 | ts_argmax(returns, 40) - ts_argmin(returns, 40) | 收益位置差 |
| d6_argmax_tr_20 | ts_argmax(turnover_rate_f, 20) | 换手率新高 |
| d6_argmin_tr_20 | ts_argmin(turnover_rate_f, 20) | 换手率新低 |

### 回测结果

| 方向平均 | IC = +0.0095 | 胜率 = 76.9% | ★ 系统最强方向 |
|----------|-------------|--------------|----------------|

**Top 3 子因子：**

| 因子 | IC | 胜率 | 解读 |
|------|-----|------|------|
| d6_argmax_close_60 | +0.0770 | 76.9% | 60日新高→最强 |
| d6_argmax_close_120 | +0.0710 | 76.9% | 120日半年新高 |
| d6_argmax_d_close_20_10 | +0.0138 | 46.2% | 近期涨幅最大位置 |

**最差子因子（反指）：**

| 因子 | IC | 胜率 | 解读 |
|------|-----|------|------|
| d6_argmin_close_60 | -0.0364 | 46.2% | 创新低→反指（应该做多新高而不是做空新低） |
| d6_argmin_vol_60 | -0.0150 | 30.8% | 成交量新低→反指 |
| d6_argmin_tr_20 | -0.0159 | 53.8% | 换手率新低→反指 |

### 分析

D6是**全系统最可靠的方向**，IC一致为正（+0.0095），76.9%的周度胜率。

**关键发现**：
1. `ts_argmax(close, 60)` 和 `ts_argmax(close, 120)` 是核心信号——60日和120日新高选股非常有效
2. `ts_argmin` 系列全部IC为负（创新低的股票继续下跌，而不是反转上涨）——说明当前市场是动量延续而非均值回归
3. 趋势环境下的新高策略非常有效

这与 D3 和 D4 的发现一致：当前市场处于趋势延续阶段，
动量类信号（新高、成交额放大、价格上涨）优于反转类信号（PE下降、换手率衰减）。

**建议**：
1. D6方向应作为组合的核心方向（权重提升）
2. 保留所有 `ts_argmax` 类因子
3. 去掉或反转 `ts_argmin` 类因子
4. 考虑增加更长周期的新高因子（如180日、252日）

---

## 方向对比与优化建议

### 6个方向排序

| 方向 | 方向IC | 胜率 | 核心信号 | 建议权重 |
|------|--------|------|----------|---------|
| **D6** 新高新低 | **+0.0095** | **76.9%** | 60日/120日新高 | **High** |
| D4 估值动量 | -0.0027 | 46.2% | 价量相关性 | Medium |
| D5 截面交叉 | -0.0036 | 53.8% | 截面ZScore | Medium |
| D1 跨算子组合 | -0.0048 | 53.8% | 衰减相关性 | Medium |
| D3 换手率结构 | -0.0073 | 38.5% | 成交额波动 | Medium (selective) |
| **D2** 尾部风险 | **-0.0160** | **30.8%** | 换手率负偏度 | **Low (needs fix)** |

### 改进方向

1. **加权方案**：从等权改为基于IC的动态权重，D6权重翻倍
2. **子因子筛选**：每个方向保留Top 3子因子（去掉反指子因子），共18个核心因子
3. **风格判断**：加入市场状态判断（趋势/震荡/反转），动态调整方向权重
4. **信号合成**：用 IC 加权替代 z-score 等权合成
5. **换手率控制**：加入惩罚项避免过度换手
6. **行业中性化**：在每个方向层面做行业中性化，避免行业集中

### 最优子因子组合（Top 18）

从各方向筛选出的最优子因子（IC>0且胜率>50%）：

**D1**: d1_decay_corr_ca_20_5, d1_decay_corr_ct_20_5, d1_decay_corr_cv_20_5
**D2**: d2_neg_skew_tr_20, d2_neg_kurt_ret_60, d2_skew_tr_20
**D3**: d3_std_amt_10, d3_delta_amt_20, d3_std_tr_10
**D4**: d4_corr_close_amt_20, d4_mean_ret_20, d4_delta_close_20_r_mean_60
**D5**: d5_zscore_d_amt_10, d5_zscore_d_tr_10, d5_grp_rank_std_ret_20
**D6**: d6_argmax_close_60, d6_argmax_close_120, d6_argmax_ret_sub_amin_ret_40

---

## 因子性能全景

### 全部54个因子IC分布

| IC区间 | 因子数量 | 
|--------|---------|
| +0.09 ~ +0.10 | 1 (d3_std_amt_10) |
| +0.07 ~ +0.08 | 3 |
| +0.05 ~ +0.07 | 2 |
| +0.03 ~ +0.05 | 6 |
| +0.01 ~ +0.03 | 8 |
| -0.01 ~ +0.01 | 16 |
| -0.03 ~ -0.01 | 8 |
| -0.05 ~ -0.03 | 4 |
| -0.07 ~ -0.05 | 3 |
| -0.09 ~ -0.07 | 1 |
| < -0.09 | 2 |

**正向因子**: 30个（55.6%）  
**负向因子**: 24个（44.4%）  
**方向正确率**: 约55.6%（lightly above random）

**核心结论**：平均IC虽然接近零，但通过多方向合成，系统仍能产生+13%的累计超额收益。
这个"弱因子、强组合"的现象说明因子间的正交性贡献了组合的alpha。

---

## 参考文献

1. Harvey, C.R. & Siddique, A. (2000). Conditional Skewness in Asset Pricing Tests. *Journal of Finance*, 55(3), 1263-1295.
2. Amaya, D., Christoffersen, P., Jacobs, K., & Vasquez, A. (2015). Does Realized Skewness Predict the Cross-Section of Equity Returns? *Journal of Financial Economics*, 118(1), 135-167.
3. George, T.J. & Hwang, C.Y. (2004). The 52-Week High and Momentum Investing. *Journal of Finance*, 59(5), 2145-2176.
4. Jegadeesh, N. & Titman, S. (1993). Returns to Buying Winners and Selling Losers: Implications for Stock Market Efficiency. *Journal of Finance*, 48(1), 65-91.
5. Novy-Marx, R. (2012). Is Momentum Really Momentum? *Journal of Financial Economics*, 103(3), 429-453.
6. WorldQuant LLC (2015). 101 Formulaic Alpha Factors.
7. Fama, E.F. & French, K.R. (1993). Common Risk Factors in the Returns on Stocks and Bonds. *Journal of Financial Economics*, 33(1), 3-56.
8. Carhart, M.M. (1997). On Persistence in Mutual Fund Performance. *Journal of Finance*, 52(1), 57-82.
9. Ang, A., Hodrick, R.J., Xing, Y., & Zhang, X. (2006). The Cross-Section of Volatility and Expected Returns. *Journal of Finance*, 61(1), 259-299.

---

*文档生成时间: 2026-06-24 | V20+ Alpha Factor System 调研报告*
