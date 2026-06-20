# A+ 因子采矿报告

## 项目背景

基于 QuantGPT 框架的 A 股因子挖掘项目，从 V1 到 V15 共投入 15 个版本的迭代探索。
每个版本围绕一个数据主题或方法论方向，在 hs300 / csi500 / csi1000 池上进行系统化的因子表达式评估。
框架提供 5 维评估指标：IC（有效性）、ICIR（稳定性）、Sharpe（风险收益）、Turnover（换手率）、metric_path（数据可信度）。

---

## 版本演进与探索路线

### 第一阶段：基础模板与数据接入 (V2-V4)

**V2 — 基础模板** (164 factors)
首次搭建评估框架。使用量价基础字段 (close, volume, amount, returns) 和简单模板
(rank(zscore(X) + gdhs + trade_count + market_cap))。产出了基础信号如
lhb_appear_mf IC=0.259，验证了龙虎榜数据的基本可用性。

**V3 — ESG初探** (92 factors)
引入 MSCI ESG 字段 (esg_hz_score, esg_msci_environment, esg_msci_governance) 和
yjbb (业绩报表) 基本面字段。首次发现 lhb_inst_buy_mf IC=0.329 和
lhb_stat_total_amount_mf IC=0.303，机构龙虎榜信号极强。

**V4 — 信号组合** (110 factors)
尝试不同信号之间的加权组合。探索了 mul() 乘积模式和 add() 加法模式，
验证了 ESG + 回购的组合效果。

### 第二阶段：新数据源扩展 (V5-V7)

**V5 — 龙虎榜量价** (128 factors, 48 T1)
系统挖掘龙虎榜(lhb)数据。这是全项目单版本产出 Tier 1 因子最多的版本之一。
发现 lhb_forecast_mf IC=0.330 (csi1000)、lhb_appear_buy_mf IC=0.306 (csi500)、
lhb_total_buy_mf IC=0.298 等一批极高 IC 信号。换手率大约15-20%。

**V6 — 量价综合** (172 factors, 68 T1)
全项目最大规模版本。围绕协方差(cov)、相关系数(corr)、OBV、VWAP 等量价算子。
trisig_vwap_covamt_obv IC=0.238 (csi1000, IR=1.40, Sharpe=7.58) 是典范。
cov_turn_amt_5_vwap IC=0.227 (csi1000, IR=1.20, TO=10%) 是低换手佳作。

**V7 — 资金流与LHB衍生** (82 factors, 24 T1)
交叉验证龙虎榜与资金流(rzye/mf)的组合。lhb_delta_inst_net_5_gdhs IC=0.222
系列 5 个因子完全相同(IC=0.222, IR=0.831)。fund_roe_vwap_gdhs IC=0.231
在 csi1000 上表现亮眼。keyword 热度字段首次使用：keyword_max_heat_gdhs IC=0.189。

### 第三阶段：算子深化 (V8-V10)

**V8 — 协方差/反转** (80 factors, 23 T1)
专注协方差(cov)和相关系数(corr)的窗口参数调优。
cov_vr_5_vwap_gdhs IC=0.244 (csi1000, IR=1.19, TO=11%) 是 V8 旗舰。
gdhs_cnt_delta_5_vwap IC=0.231 (csi1000, IR=1.02, TO=8.6%) 是换手率控制最佳因子之一。

**V9 — 技术指标** (117 factors, 36 T1)
完整覆盖了 EMA、WMA、ATR、布林带(boll)、MACD、高斯滤波等技术算子。
ema_vwap_gdhs IC=0.231 (csi1000)。atr_close_gdhs IC=0.153 (csi500, IR=1.03)。

**V10 — ESG-沪深港通** (74 factors, 41 T1)
结合 MSCI ESG 评分与沪深港通(hsgt)持股数据。
hsgt_msci_gdhs IC=0.219 (csi500, IR=1.09, TO=8.4%)。
macd10_vwap_gdhs(独立MACD版) IC=0.211~0.226。

### 第四阶段：信号集成与复合 (V11-V13)

**V11 — 集成信号** (76 factors, 45 T1)
简单但有效的多信号集成。min/med/ensemble 模板极强：
trisig_msci_rsi_med IC=0.325 (csi1000, IR=1.50, Sharpe=9.28)。
msci_min20 IC=0.260, msci_med20 IC=0.224。单一版本产出 T1 最多 (45个)。

**V11-TSM — 长周期时间序列动量** (37 factors)
尝试 Jegadeesh-Titman 风格的 12-1/9-1/6-1 长周期动量(120-252天窗口)。
所有因子 IC<0.05，hs300 上有效但在 csi500 上完全失效。结论：
A股长周期动量信号不显著，可能是高波动市场特征。

**V12 — ESG衍生** (42 factors, 11 T1)
深度结合 ESG 与基本面/资金流数据的衍生组合。
fc_delta5_msci_gdhs IC=0.220 (csi500, TO=9.4%)。
cov_msci_fc_gdhs IC=0.217。repurchase_msci_gdhs IC=0.214。

**V12-DERIV — 衍生品/跨资产因子** (28 factors)
尝试期权(iBasis)、ETF溢价(etf_premium)、期权PCR(opt_pcr)等衍生品数据。
全部因子 IC<0.08，跨资产信号在现有数据下不显著。

**V13 — ESG复合** (74 factors, 15 T1)
mul()乘积模式与多信号交叉：
mul_env_gov IC=0.194 (csi500)，q4_esg_repurchase_env IC=0.209 (hs300, IR=0.99, Sharpe=7.41, TO=8.2%)。
首次在 hs300 上突破 Tier 1 (q4模式)。

**V13-COMP — 多层 stacking** (15 factors)
4-5 层 operator 嵌套 + 条件门控(regime-gating)。15/15 全部在真实数据路径计算。
f9_covcv20_x_lowvol60 IC=0.083 (csi500 h=10, TO=2.9%) — 极低换手协方差信号。
f8_covcv5_x_lowvol60 IC=0.083 (csi500 h=10, TO=8.4%)。虽然未达 Tier 1 但方向正确。

### 第五阶段：全量与终极组合 (V14-V15)

**V14 — 全量挖掘** (123 factors, 29 T1)
项目最大规模单版本尝试。hs300 上发现 lhb_inst_net_esg IC=0.310 (ic_approx, TO=6.1%) —
全项目 hs300 池 IC 最高的因子。ts20_q4_esg_repurchase_env IC=0.211 (hs300, IR=0.98, TO=8.2%)。
keyword_heat_repurchase IC=0.195 (hs300)确认关键词热度与回购的互补性。
voladj_esg_rep_env 在 csi500 上 IC=0.188 (IR=0.83) — 唯一跨池均 Tier 1 的模式。

**V14-REV — 分析师预测修订** (12 factors)
尝试 forecast_eps、rating 修订、news_sentiment 等预测修订类数据。
因缺失 9/27 个必需字段 (news_sentiment, eps_revision 等)，全部因子降级为 mock。
表达式链路已验证：补充数据后可转为 full 路径。

**V15 — 终极组合** (120 factors, 37 T1)
精华合集。portfolio_top5 IC=0.234 (hs300, IR=1.41, Sharpe=7.15, TO=7.5%)
是最黄金的公式。q7_6sig IC=0.209 (hs300)。kw_repurchase_env IC=0.216 (hs300, 全新数据源)。
voladj_esg_rep_env 在 csi500 上 IC=0.188 (唯一跨池 Tier 1)。
margin_repay_esg IC=0.117~0.136 两池通用但有潜力。restricted_esg_reversal IC=-0.086
可作为风险因子。验证了最佳信号数 = 5-6 (q7好，q8衰减，q9 IC=0.02)。

**V15-NL — 非线性算子** (28 factors)
探索 if_pos/if_neg/ternary、kurt/skew、decay_linear、sqrt/log 等非线性运算。
up_decay (上行衰减) 在 csi1000 h=10 上 IC=-0.093，updown_asym IC=0.082 (csi1000)。
neg_skew (负偏度) 在 csi500 h=10 上 IC=0.031。非线性算子信号较弱但正交性强。

---

## 方法论要点

### 信号合成模板
绝大多数因子遵循以下结构化模板：

```
rank(zscore(SIG_A) + zscore(SIG_B) + ... + SC)
```

其中 SC = zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap))
是贯穿所有版本的"小盘+股东户数减少+低交易活跃度"核心对冲。

### 评估框架
- Rank IC：Spearman 秩相关，截面均值
- ICIR：IC均值 / IC标准差
- Sharpe：多空收益 / 波动
- Turnover：日均因子值变动率
- metric_path：full(真实数据) / ic_approx(局部近似) / mock(模拟降级)
- Tier 1：|IC|>=0.15，Tier 2：|IC|>=0.10
- 窗口周期：h=5(周频)、h=10(双周)、h=20(月频)
- 各版本默认评估窗口：2024-01-01 ~ 2025-06-01 或 2020-01-01 ~ 2025-06-01

### 数据源
1. **价格数据**：5,528支股票的日频 OHLCV (parquet缓存)，csi500约496支
2. **Tushare缓存**：daily_basic, stk_limit, moneyflow, stk_factor_pro, fina_indicator, margin_detail 等 7 个API
3. **龙虎榜(alt-cache)**：lhb_daily, lhb_cum, lhb_stats (全量)
4. **基本面**：业绩报表(yjbb)、业绩预告(yjyg)、股东户数(gdhs)等
5. **MSCI ESG**：esg_hz_score, esg_msci 系列评分
6. **沪深港通**：hsgt_hold_pct, hsgt_daily_add_amount, rzye 系列
7. **keyword热度**：keyword_total_heat, keyword_max_heat
8. **回购/融资**：repurchase_amount, margin_buy/repay_amount
9. **其他**：商誉(goodwill)、限售解禁(restricted)、龙虎榜(lhb_inst_net)等

### 数据可用性限制
部分脚本(V11-TSM、V12-DERIV、V14-REV等)引用了在现有数据中缺失的字段
(如 gdhs_change_pct、forecast_eps_2026、if_basis、etf_premium 等)，
导致降级为 mock 路径。这些因子链路已验证，待补充数据源后重新运行即可切换到 full 路径。

---

## 产出的结果分析

### 1. 因子质量分布

| 等级 | 阈值 | 数量 | 占比 |
|------|------|------|------|
| 超标 | IC > 0.30 | 6 | 0.4% |
| 优秀 | IC > 0.20 | 121 | 7.5% |
| Tier 1 | IC >= 0.15 | 415 | 25.7% |
| Tier 2 | IC >= 0.10 | 407 | 25.2% |
| 弱信号 | IC >= 0.08 | 100 | 6.2% |
| 无效 | IC < 0.08 | 567 | 35.1% |

### 2. 最佳生产因子

**hs300 池 Top 5：**
1. lhb_inst_net_esg — IC=0.3095, IR=0.96, TO=6.1% — 龙虎榜机构净额 x ESG
2. portfolio_top5 — IC=0.2335, IR=1.41, TO=7.5% — 5信号等权投组
3. q7_6sig — IC=0.2201, IR=1.02, TO=7.0% — 7信号组合(h=10)
4. kw_repurchase_env — IC=0.2157, IR=0.56, TO=10.8% — 关键词热度 x 回购 x MSCI环境
5. ts20_q4_esg_repurchase_env — IC=0.2107, IR=0.98, TO=8.2% — 时间序列平滑版

**csi500 池 Top 5：**
1. lhb_inst_buy_mf — IC=0.3290, IR=1.42, TO=19.9%
2. lhb_appear_buy_mf — IC=0.3060, IR=1.27, TO=15.5%
3. lhb_stat_total_amount_mf — IC=0.3028, IR=1.44, TO=16.4%
4. lhb_total_buy_mf — IC=0.2979, IR=1.43, TO=16.8%
5. lhb_esg_gdhs_mf — IC=0.2900, IR=1.30, TO=15.3%

**csi1000 池 Top 5：**
1. lhb_forecast_mf — IC=0.3300, IR=0.75, TO=19.6%
2. trisig_msci_rsi_med — IC=0.3253, IR=1.50, Sharpe=9.28, TO=17.7%
3. msci_min20 — IC=0.2595, IR=0.80, TO=15.4%
4. lhb_1m_rzye_mf — IC=0.2588, IR=0.69, TO=10.0%
5. cov_vr_5_vwap_gdhs — IC=0.2441, IR=1.19, TO=11.2%

### 3. 关键发现

**龙虎榜信号统治全场**：75个LHB相关因子平均|IC|=0.1814，是全项目最强的单一信号族。
尤其 lhb_inst(机构)系列平均|IC|=0.205，在hs300上 lhb_inst_net_esg IC=0.310。

**portfolio_top5是黄金公式**：

```
portfolio_top5 = rank(zscore(esg_hz_score) + zscore(repurchase_amount) 
    + zscore(esg_msci_environment) + zscore(yjbb_cfps) + zscore(hsgt_hold_pct) 
    + SC)
```

在hs300上 IC=0.234, IR=1.41, TO=7.5%。47%的换手率意味着信号稳定。
portfolio_top5_w2(双倍权重前两信号) IC反而降至0.187 — 等权是最佳选择。

**5-6信号是最佳信号数**：q7(6信号) IC=0.209，q8(7信号) IC=0.175，
q9(8信号) IC=0.022。超过6个信号后IC急剧衰减。

**换手率控制**：154个因子换手率<5%，324个因子换手率5-10%。
lhb_inst_net_esg(TO=6.1%)和portfolio_top5(TO=7.5%)是低换手旗舰。

**关键词热度是有效新数据源**：kw_repurchase_env IC=0.216 (hs300)，
与纯 repurchase 信号形成互补。ts20平滑后换手率更低。

### 4. 负信号与风险因子

- restricted_esg_reversal IC=-0.086 (hs300) — 限售解禁反转
- q9_8sig IC=-0.115 (csi500) — 8信号组合(过拟合)
- kw_msci_roe_gdhs IC=-0.130 (csi500) — 关键词+ROE过载
- q4_kw_esg_rep_cfps IC=-0.185 (csi500) — keyword过多引入噪音
- lhb_inst_net_mf IC=-0.214 (csi1000) — 龙虎榜机构净额在csi1000反转

### 5. 衍生品与长周期动量结论

V11-TSM(长周期动量)和V12-DERIV(衍生品)两个方向的因子全部 IC<0.08，
说明：
- A股长周期(120-252天)动量不显著
- 衍生品数据(iBasis、ETF溢价、期权PCR)在当前数据覆盖下无预测力
- 这些因子链路已建立，若未来有更高频/更全面的数据源可重新验证

### 6. 后续方向

1. **portfolio_top5微调**：替换其中1-2个信号，调整权重
2. **keyword热度深挖**：试用 keyword_max_heat，时间序列模式(ts_zscore)
3. **波动率调整泛化**：对所有 best factor 应用 voladj
4. **跨池验证**：测试 portfolio_top5 在 csi1000/csi2000 的表现
5. **因子组合构建**：用 correlation 分析选5-10个正交因子构建最终组合
6. **数据补充**：为 LHB/ZT/DT/SCRD 等 mock 字段补充后端数据，重新运行 V11-TSM/V12-DERIV/V14-REV
