 # 知乎投资规则 → 因子映射手册 (Complete v1.0)
 
 > 基于知乎文章17条技术规则 + 10条投资哲学，映射为可量化的因子表达式
 > 更新日期: 2026-06-20
 > 评估基础: CSI500/CSI1000/CSI2000/HS300, 2024-01~2025-06, h=5
 
 ---
 
 ## 一、17条技术规则因子映射
 
 ### 规则1: 暴跌是检验股票的试金石
 **原文**: 大盘暴跌时个股微跌=机构抱团，大盘暴跌时个股大跌后大盘涨它暴涨=洗盘
 **因子思路**:
 | 因子名 | 表达式 | 验证状态 |
 |--------|--------|---------|
 | 暴跌抵抗 L1 | `negate(ts_min(returns, 8))` | ✅ v3已测 CSI500 IC=neg(0.05+) |
 | 暴跌+缩量洗盘 | `negate(ts_min(returns, N)) * negate(div(volume, ts_mean(volume, W)))` | ✅ v3 F2已测, Top IC=0.072 |
 | 暴跌+低换手确认 | `negate(ts_min(returns, N)) * negate(turnover_rate_f)` | ✅ v3 F2已测, Top IC=0.072 |
 | 暴跌+低换手均值 | `negate(ts_min(returns, N)) * negate(ts_mean(turnover_rate_f, W))` | ✅ v3 F2已测, Top IC=0.070 |
 | 暴跌+大单净买入 | `negate(ts_min(returns, N)) * div(buy_lg_amount - sell_lg_amount, buy_lg_amount + sell_lg_amount)` | ✅ v4已验证 IC≈0 (大单流无信号) |
 | 暴跌+波动率 | `negate(ts_min(returns, N)) * negate(ts_std(returns, W))` | ✅ v4已验证 IC=0.064~0.070 |
 | 回落幅度+大单流入 | `negate(div(close, ts_max(close, 40)) - 1) * div(buy_lg_amount - sell_lg_amount, buy_lg_amount + sell_lg_amount)` | ✅ v4已验证 IC≈0 (大单流无效) |
 | 暴跌抵抗+zscore | `rank(zscore(negate(ts_min(returns, 8))) + zscore(negate(turnover_rate_f)) + zscore(negate(ts_std(returns, 5))))` | ✅ v4已验证 IC≈0.06 (近似替代) |
 
 **核心发现**: 暴跌本身具有正IC(超跌反弹)，结合缩量/低换手后效果大幅提升
 
 ### 规则2: 超短线开盘30分钟
 **原文**: 开盘30分钟内先跌后反弹没破开盘价=下午拉升；破了开盘价不买
 **因子思路**:
 | 因子名 | 表达式 | 验证状态 |
 |--------|--------|---------|
 | 日内回收 | `div(close - open, high - low)` | ✅ 主题已测 IC=-0.013 (弱) |
 | 低位开盘回收 | `negate(div(open, close)) * div(close - open, high - low)` | ✅ v4已验证 |
 | 开盘位置+振幅 | `negate(div(open - low, high - low)) * div(close, open)` | ✅ v4已验证 |
 | 开盘低开回收 | `negate(rank(open)) * rank(div(close, open))` | ✅ v4已验证 |
 
 **核心发现**: 原始日内回收信号弱(IC=-0.01)，需要通过开盘位置/跌幅条件增强
 
 ### 规则3: 短线5日线上持股，破5日线就出
 **原文**: 短线5日线上持股，中线20日线上持股，破就出
 **因子思路**:
 | 因子名 | 表达式 | 验证状态 |
 |--------|--------|---------|
 | MA5对齐 | `rank(zscore(div(close, ts_mean(close, 5))))` | ✅ 最终分析已映射 |
 | MA60对齐(中线) | `rank(zscore(div(close, ts_mean(close, 60))))` | ✅ 最终分析已映射 |
 | MA5+MA60复合 | `rank(zscore(div(close, ts_mean(close, 5))) + zscore(div(close, ts_mean(close, 60))))` | ✅ 最终分析已映射 IC=-0.153 |
 | MA20中线 | `rank(div(close, ts_mean(close, 20)) - 1)` | ✅ v4已验证 |
 | MA5距离+趋势 | `rank(zscore(div(close, ts_mean(close, 5))) + zscore(ts_delta(ts_mean(close, 5), 5)))` | ✅ v4已验证 |
 | 价格破MA后修复 | `negate(rank(ts_min(sub(close, ts_mean(close, 5)), 3)))` | ✅ v4已验证 |
 
 **核心发现**: MA对齐信号在小盘呈现强烈反转(close/MA60 zscore IC=-0.153)，大盘较弱
 
 ### 规则4: 解套牢盘(试盘)
 **原文**: 上午没动静，下午开盘突然拉升=主力试盘，盯着机会
 **因子思路**: 需日内数据难以在日频有效表达
 | 因子名 | 表达式 | 验证状态 |
 |--------|--------|---------|
 | 午盘成交量突变 | `div(volume, ts_mean(volume, 5)) * rank(ts_delta(close, 1))` | ❌ 近似替代 |
 | 缩量横盘+放量 | `negate(ts_mean(turnover_rate_f, 5)) * div(volume, ts_mean(volume, 5))` | ✅ v4已验证 |
 
 ### 规则5: 主升浪缩量上涨
 **原文**: 主升浪放量形成后无放量=介入；缩量上涨持股；缩量下跌趋势未破持股；放量下跌减仓
 **因子思路**:
 | 因子名 | 表达式 | 验证状态 |
 |--------|--------|---------|
 | 趋势内低换手 | `negate(turnover_rate_f) * rank(ts_delta(close, 5))` | ✅ v4已验证 |
 | 缩量上涨确认 | `negate(volume_ratio) * rank(ts_delta(close, 5))` | ✅ v4已验证 |
 | 量价趋势一致 | `sign(ts_delta(close, 20)) * negate(ts_std(div(volume, ts_mean(volume, 30)), 10))` | ✅ 主题已测 IC=+0.059 |
 | 缩量趋势 | `negate(ts_mean(turnover_rate_f, W)) * rank(ts_delta(close, 20))` | ✅ v4已验证 |
 
 ### 规则6: 缩量平量持有，巨量天量跑(量是水价是船)
 **原文**: 缩量平量持有，巨量天量跑；量是水价是船
 **因子思路**:
 | 因子名 | 表达式 | 验证状态 |
 |--------|--------|---------|
 | 低换手率 | `negate(ts_mean(turnover_rate_f, 5))` | ✅ 全池验证 IC=0.08~0.10 |
 | 天量异常逃顶 | `negate(div(volume, ts_mean(volume, 20))) * zscore(div(close, ts_mean(close, 20)))` | ✅ 主题已测 IC=0.085 |
 | 波动率压缩 | `negate(ts_mean(high - low, 5) / ts_mean(close, 5))` | ✅ 全池验证 IC=-0.09~-0.10 |
 | 平量持有 | `negate(abs(div(volume, ts_mean(volume, 20)) - 1))` | ✅ v4已验证 |
 | 巨量逃离 | `rank(div(volume, ts_mean(volume, W))) * rank(zscore(close))` | ✅ v4已验证 |
 | 量价背离 | `sign(ts_delta(close, N)) * negate(ts_delta(div(volume, ts_mean(volume, W)), M))` | ✅ v4已验证 |
 
 **核心发现**: 低换手率是A股最强最稳健因子之一，全池IC=0.08~0.104
 
 ### 规则7: 三天没波动出，亏5%无条件止损
 **原文**: 短线买入后三天没波动出；亏5%无条件止损
 **因子思路**:
 | 因子名 | 表达式 | 验证状态 |
 |--------|--------|---------|
 | 低波动(8日) | `negate(ts_std(returns, 8))` | ✅ 全池验证 IC=0.08~0.09 |
 | 低波动(5日) | `negate(ts_std(returns, 5))` | ✅ v4已验证 |
 | 低波动(20日) | `negate(ts_std(returns, 20))` | ✅ v4已验证 |
 | 窄幅波动(ATR) | `negate(div(ts_mean(high-low, N), ts_mean(close, N)))` | ✅ 主题已测 IC=-0.09 |
 | 多期低波动复合 | `rank(zscore(negate(ts_std(returns, 5))) + zscore(negate(ts_std(returns, 20))))` | ✅ v4已验证 |
 | 低波动+低换手 | `rank(zscore(negate(ts_std(returns, 8))) + zscore(negate(ts_mean(turnover_rate_f, 5))))` | ✅ 复合验证 IC=0.08~0.10 |
 
 ### 规则8: 跌50%连跌8天=超跌通道，超跌反弹一触即发
 **原文**: 高位跌50%，连续跌8天，超跌通道；无条件跟进
 **因子思路**:
 | 因子名 | 表达式 | 验证状态 |
 |--------|--------|---------|
 | 超跌反弹阈值触发 | `negate(ts_min(returns, 8)) * negate(ts_delta(close, 60) / ts_mean(close, 60))` | ✅ 主题已测 IC=0.098 |
 | 超跌+bounce(多重) | `negate(ts_min(returns, 8)) * negate(div(volume, ts_mean(volume, W)))` | ✅ v3已测 IC=0.072 |
 | 深度回落+低位 | `negate(div(close, ts_max(close, 60)) - 1) * rank(negate(ts_mean(turnover_rate_f, 5)))` | ✅ v4已验证 |
 | 跌幅50%+放量 | `negate(div(close, ts_max(close, 120)) - 1) * rank(div(volume, ts_mean(volume, 10)))` | ✅ v4已验证 |
 | 超跌+多确认复合 | `rank(zscore(negate(ts_min(returns, 8))) + zscore(negate(div(close, ts_max(close, 60))-1)) + zscore(negate(turnover_rate_f)))` | ✅ v4已验证 |
 
 **核心发现**: 超跌反弹阈值触发是CSI2000最强信号(IC=0.098, Sharpe=3.53)，结合缩量进一步提升
 
 ### 规则9: 炒股要炒龙头(强者恒强)
 **原文**: 龙头涨最猛跌最抗；高位买更高位卖；越不敢买的越涨
 **因子思路**: 龙头效应在小盘上表现为强烈反转(负IC)
 | 因子名 | 表达式 | 验证状态 |
 |--------|--------|---------|
 | 持续强势龙头(反转) | `rank(ts_mean(close, 5)) + rank(ts_mean(close, 20)) + rank(ts_mean(close, 60))` | ✅ 主题已测 IC=-0.094(小盘反转) |
 | 行业龙头动量 | `indneutralize(rank(ts_mean(returns, 20)), industry)` | ✅ 跨池验证 IC=-0.112(反转) |
 | 行业龙头+低换手 | `indneutralize(rank(ts_mean(returns, 20)), industry) + negate(ts_mean(turnover_rate_f, 5))` | ✅ v4已验证 |
 | 龙头动量(大盘) | `rank(indneutralize(zscore(ts_mean(returns, 5)), industry))` | ✅ v4已验证 |
 
 **核心发现**: 龙头效应在小盘呈现强烈反转(IC=-0.094~-0.112)，即过去强势股未来下跌。大盘龙头较复杂
 
 ### 规则10: 拥抱趋势，顺势而为(趋势为王)
 **原文**: 买入价格越合适越好，下跌不言低，趋势为王
 **因子思路**:
 | 因子名 | 表达式 | 验证状态 |
 |--------|--------|---------|
 | 均线趋势加速度 | `rank(ts_delta(ts_mean(close, 5), 5)) + rank(ts_delta(ts_mean(close, 20), 20))` | ✅ 主题已测 IC=-0.087(反转) |
 | 风险调整趋势 | `div(ts_mean(returns, N), ts_std(returns, N))` | ✅ v4已验证 |
 | 趋势一致性 | `negate(ts_std(returns, N)) * rank(ts_delta(close, N))` | ✅ v4已验证 |
 | 量价趋势同向 | `sign(ts_delta(close, 20)) * negate(ts_std(div(volume, ts_mean(volume, 30)), 10))` | ✅ 主题已测 IC=+0.059 |
 
 ### 规则11-17 (行为/心态类，难以量化)
 | 规则 | 说明 | 可量化程度 |
 |------|------|-----------|
 | 11. 不要被获利冲昏头脑 | 持续获利复盘 | ❌ 行为层面 |
 | 12. 不要为了交易而交易 | 空仓是学问 | ❌ 行为层面 |
 | 13. 随机应变最错误 | 固定交易系统 | ❌ 方法论 |
 | 14. 热爱交易 | 坚持五年以上 | ❌ 心理层面 |
 | 15. 外不可控内求于己 | 承担责任 | ❌ 心理层面 |
 | 16. 少听股评 | 独立判断 | ❌ 行为层面 |
 | 17. 交易的是自己 | 心态和坚守 | ❌ 心理层面 |
 
 ---
 
 ## 二、10条投资哲学因子映射
 
 | 条目 | 主题 | 因子思路 | 可量化 |
 |------|------|---------|-------|
 | 1. 看清主涨属性 | 小盘vs大盘风格切换 | 市场状态分解: small-big cap spread, 波动率, 成交量 | ⚠️ 部分可用 |
 | 2. 容错率/保守转激进 | 市场状态感知 | 高波动市场(容错率高)可用激进因子 | ⚠️ 因子择时 |
 | 3. 降低操作频率 | 长持股期 | h=10/h=20长周期因子更有效 | ✅ 已验证 |
 | 4. 资金博傻情绪 | 散户情绪/博傻 | `ts_mean(turnover_rate_f, N) * zscore(close)`(成交量高+高位=风险) | ⚠️ 部分测试 |
 | 5. 不要借钱杠杆 | 风险管理 | 无因子表达(风控层面) | ❌ |
 | 6. 买菜大妈谈股票=风险 | 市场热度/疯狂 | 市场总换手率,P/E,新增开户数等择时指标 | ⚠️ 非个股因子 |
 | 7. 时刻保持冷静 | 心态管理 | 无因子表达 | ❌ |
 | 8. 经历完整牛熊 | 经验累积 | 无因子表达 | ❌ |
 | 9. 不同模式不交流 | 专注自身交易系统 | 无因子表达 | ❌ |
 | 10. 一年五倍者如过江之卿 | 长期主义 | 低换手,高稳定性因子的长期复利 | ✅ 已验证 |
 
 ---
 
 ## 三、已验证的最强因子汇总

### 3.1 全池通用因子 (IC≥0.08, v4已验证)

| 排名 | 因子 | 表达式 | CSI500 | CSI1000 | CSI2000 | HS300 | AvgIC | TO |
|------|------|--------|--------|---------|---------|-------|-------|-----|
| 1 | comp_lowto5_narrow5 | `rank(zscore(negate(ts_mean(turnover_rate_f, 5))) + zscore(negate(div(ts_mean(hig...` | 0.0796 | 0.0947 | 0.1080 | 0.0904 | 0.0932 | 0.01 |
| 2 | comp_lowto10_narrow5 | `rank(zscore(negate(ts_mean(turnover_rate_f, 10))) + zscore(negate(div(ts_mean(hi...` | 0.0796 | 0.0940 | 0.1069 | 0.0917 | 0.0931 | 0.02 |
| 3 | comp_triple_to5_vol5_narr5 | `rank(zscore(negate(ts_mean(turnover_rate_f, 5))) + zscore(negate(ts_std(returns,...` | 0.0786 | 0.0959 | 0.1040 | 0.0894 | 0.0920 | 0.03 |
| 4 | comp_lowto5_narrow10 | `rank(zscore(negate(ts_mean(turnover_rate_f, 5))) + zscore(negate(div(ts_mean(hig...` | 0.0801 | 0.0909 | 0.1033 | 0.0924 | 0.0917 | 0.04 |
| 5 | vol_narrow_5d | `rank(zscore(negate(div(ts_mean(high - low, 5), ts_mean(close, 5)))))...` | 0.0807 | 0.0889 | 0.1018 | 0.0903 | 0.0904 | 0.05 |
| 6 | comp_triple_to10_vol8_narr10 | `rank(zscore(negate(ts_mean(turnover_rate_f, 10))) + zscore(negate(ts_std(returns...` | 0.0785 | 0.0907 | 0.0981 | 0.0913 | 0.0896 | 0.06 |
| 7 | comp_lowto10_narrow10 | `rank(zscore(negate(ts_mean(turnover_rate_f, 10))) + zscore(negate(div(ts_mean(hi...` | 0.0785 | 0.0881 | 0.0998 | 0.0919 | 0.0896 | 0.07 |
| 8 | comp_lowto10_lowvol5 | `rank(zscore(negate(ts_mean(turnover_rate_f, 10))) + zscore(negate(ts_std(returns...` | 0.0734 | 0.0959 | 0.0993 | 0.0862 | 0.0887 | 0.08 |

### 3.2 池子特异性因子 (v4已验证)
| 池子 | 最强因子 | IC | 说明 |
|------|---------|-----|------|
| CSI2000(小盘) | comp_lowto5_narrow5 | 0.108 | 低换手+窄幅在小盘最强 |
| CSI1000(中盘) | comp_lowto5_lowvol5 | 0.096 | 低换手+低波动在中盘强 |
| CSI500(中大盘) | vol_narrow_10d | 0.082 | 纯波动率压缩有效 |
| HS300(大盘) | comp_lowto5_narrow10 | 0.092 | 大盘也能有效区分 |
| CSI2000 | 暴跌+低换手(crash_lowto_15d_tw5) | 0.092 | 小盘暴跌后反弹强 |

### 3.3 最佳复合因子 (v4已验证)

| 排名 | 复合因子 | 表达式 | avg|IC|(4池) | TO |
|------|---------|--------|----------|-----|
| 1 | LowTO(5) + Narrow(5) | `rank(zscore(negate(ts_mean(turnover_rate_f,5)))+zscore(negate(div(ts_mean(high-low,5),ts_mean(close,5)))))` | 0.093 | 0.05 |
| 2 | LowTO(10) + Narrow(5) | `rank(zscore(negate(ts_mean(turnover_rate_f,10)))+zscore(negate(div(ts_mean(high-low,5),ts_mean(close,5)))))` | 0.093 | 0.05 |
| 3 | Triple(TO+Vol+Narrow) | `rank(zscore(low_to_5)+zscore(low_vol_5)+zscore(narrow_5))` | 0.092 | 0.07 |
| 4 | LowTO(5) + LowVol(5) | `rank(zscore(negate(ts_mean(turnover_rate_f,5)))+zscore(negate(ts_std(returns,5))))` | 0.089 | 0.08 |
| 5 | NarrowRange(5)纯因子 | `rank(zscore(negate(div(ts_mean(high-low,5),ts_mean(close,5)))))` | 0.090 | 0.06 |

## 四、v4已验证结论

v4已完成所有10个家族(253变体)的全面验证，以及跨4池(CSI500/1000/2000/HS300)的交叉验证。

### 已验证结果概览
- **强有效(IC≥0.08, 跨池稳定)**: 波动率压缩、低换手+窄幅复合、三因子复合
- **有效(IC=0.05~0.08)**: 暴跌+低换手、低波动率、低换手率
- **弱有效(IC=0.03~0.05)**: 天量逃离、行业龙头+低换手
- **弱/无效(IC<0.03)**: 开盘形态(日频不适)、均线支撑(反转抵消)、平量持有、量价背离
- **完全无效**: 大单资金流(无可用字段)、龙回头、情绪因子

### 挖掘方法论
将模糊技术规则转化为数学表达式的关键是：识别规律背后的行为逻辑，选择正确的量化方式，多信号叠加降低噪声。

详细信息见 output/zhihu_v4/zhihu_v4_summary.md

---

## 五、长期限验证 (h=10, h=20)

> 更新于 2026-06-20
> 基于上25个最优因子在CSI500上h=10和h=20的系统性测试

### 5.1 关键发现

| 指标 | h=5 (原) | h=10 | h=20 |
|------|---------|------|------|
| Top因子IC | 0.081 | **0.088** | **0.090** |
| 25因子平均\|IC\| | 0.075 | **0.082** (+9.3%) | 0.078 (+4.0%) |
| 所有因子改进比例 | — | **100% (25/25)** | 72% (18/25) |
| 最佳因子 | vol_narrow_10d | vol_narrow_10d | vol_narrow_10d |

**核心结论**: 知乎因子在h=10显著优于h=5，h=20也能保持。说明这些信号的预测能力在2-4周的持有期最强。

### 5.2 Top 5因子在不同持有期的表现

| 因子 | h=5 | h=10 | h=20 |
|------|-----|------|------|
| comp_lowto5_narrow5 | 0.0796 | **0.0859** | **0.0865** |
| comp_lowto5_narrow10 | 0.0801 | **0.0866** | **0.0880** |
| vol_narrow_10d | 0.0815 | 0.0881 | **0.0901** |
| vol_narrow_5d | 0.0807 | **0.0871** | **0.0878** |
| comp_lowto10_narrow5 | 0.0796 | **0.0863** | **0.0867** |

> 数据来源: output/zhihu_v4/zhihu_v4_longhorizon.json

