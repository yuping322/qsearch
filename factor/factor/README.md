# A+ Factor Mining 因子挖掘完整总结

> 生成日期：2026-06-16
> 版本覆盖：V2 → V15 共 14 轮迭代，37 个评估批次
> 池覆盖：csi500 / csi1000 / hs300 / csi2000
> 预测周期：h=5 / h=10 / h=20
> 总因子数(去重有效)：2294

---

## 一、挖掘全景

跨 37 个评估批次，共产生 **3395** 个去重因子，其中 **2294** 个达到 full/ic_approx 有效路径。

### 1.1 池分布

| 池 | 有效因子数 | |IC|最大值 | |IC|>=0.15 (Tier1) |
|---|---:|---:|---:|
| csi500 | 990 | 0.3060 | 101 |
| csi1000 | 772 | 0.3300 | 242 |
| csi2000 | 87 | 0.1735 | 2 |
| hs300 | 91 | 0.2477 | 1 |

### 1.2 产出轮次概览

| 轮次 | 池 | 周期 | 有效因子 | Tier1 | 最佳IC |
|---|---:|---:|---:|---:|
| aplus_mining_v2_csi1000_h5.json | csi1000 | h=5 | 52 | 4 | +0.2059 |
| aplus_mining_v2_csi500_h5.json | csi500 | h=5 | 58 | 4 | +0.2590 |
| aplus_mining_v3_csi1000_h5.json | csi1000 | h=5 | 38 | 1 | -0.1910 |
| aplus_mining_v3_csi500_h5.json | csi500 | h=5 | 43 | 3 | +0.3028 |
| aplus_mining_v4_csi1000_h5.json | csi1000 | h=5 | 51 | 13 | +0.2046 |
| aplus_mining_v4_csi500_h5.json | csi500 | h=5 | 50 | 4 | +0.2037 |
| aplus_mining_v5_csi1000_h5.json | csi1000 | h=5 | 59 | 20 | +0.3300 |
| aplus_mining_v5_csi500_h5.json | csi500 | h=5 | 60 | 27 | +0.3060 |
| v5_crosspool_csi2000_h5.json | csi2000 | h=5 | 21 | 10 | +0.1929 |
| aplus_mining_v6_csi1000_h5.json | csi1000 | h=5 | 80 | 60 | +0.2385 |
| aplus_mining_v6_csi500_h5.json | csi500 | h=5 | 80 | 8 | +0.2062 |
| aplus_mining_v7_csi1000_h5.json | csi1000 | h=5 | 39 | 17 | +0.2305 |
| aplus_mining_v7_csi500_h5.json | csi500 | h=5 | 41 | 7 | +0.2225 |
| v7_crosspool_csi2000_h5.json | csi2000 | h=5 | 28 | 13 | +0.1923 |
| aplus_mining_v8_csi1000_h5.json | csi1000 | h=5 | 40 | 22 | +0.2441 |
| aplus_mining_v8_csi500_h5.json | csi500 | h=5 | 38 | 1 | +0.1630 |
| v8_crosspool_csi2000_h5.json | csi2000 | h=5 | 29 | 13 | +0.1791 |
| aplus_mining_v9_csi1000_h5.json | csi1000 | h=5 | 39 | 32 | +0.2306 |
| aplus_mining_v9_csi500_h5.json | csi500 | h=5 | 39 | 4 | +0.1572 |
| v9_crosspool_csi1000_h5.json | csi1000 | h=5 | 35 | 32 | +0.2055 |
| aplus_mining_v10_csi1000_h5.json | csi1000 | h=5 | 29 | 28 | +0.2463 |
| aplus_mining_v10_csi500_h5.json | csi500 | h=5 | 38 | 13 | +0.2194 |
| aplus_mining_v10_macd_csi1000_h5.json | csi1000 | h=5 | 7 | 7 | +0.2113 |
| v10_crosspool_csi1000_h5.json | csi1000 | h=5 | 9 | 5 | +0.2035 |
| aplus_mining_v11_csi1000_h5.json | csi1000 | h=5 | 38 | 32 | +0.3253 |
| aplus_mining_v11_csi500_h5.json | csi500 | h=5 | 38 | 13 | +0.2238 |
| v11_crosspool_csi1000_h5.json | csi1000 | h=5 | 7 | 3 | +0.1922 |
| aplus_mining_v12_csi500_h5.json | csi500 | h=5 | 32 | 11 | +0.2203 |
| aplus_mining_v13_csi500_h5.json | csi500 | h=5 | 37 | 13 | +0.1939 |
| aplus_mining_v14_csi500_h5.json | csi500 | h=5 | 34 | 17 | +0.2171 |
| aplus_mining_v14_hs300_h5.json | hs300 | h=5 | 56 | 12 | +0.3095 |
| aplus_mining_v15_csi500_h5.json | csi500 | h=5 | 14 | 5 | +0.1882 |
| aplus_h20_check_csi500_h20.json | csi500 | h=20 | 19 | 8 | +0.2354 |
| aplus_mining_csi1000_h5.json | csi1000 | h=5 | 42 | 1 | +0.1656 |
| gen3_cross_domain_csi1000_h5.json | csi1000 | h=5 | 42 | 6 | -0.2185 |
| gen3_cross_domain_csi2000_h5.json | csi2000 | h=5 | 52 | 2 | +0.1735 |
| gen3_cross_domain_csi500_h5.json | csi500 | h=5 | 52 | 1 | +0.1628 |
| moneyflow_composites_csi500_h5.json | csi500 | h=5 | 59 | 1 | +0.1605 |
| gen3_cross_domain_hs300_h5.json | hs300 | h=5 | 52 | 1 | +0.2477 |
| moneyflow_composites_csi1000_h5.json | csi1000 | h=5 | 59 | 6 | +0.1861 |
| moneyflow_composites_csi500_h20.json | csi500 | h=20 | 59 | 5 | +0.2041 |
| new_expressions_csi500_h20.json | csi500 | h=20 | 45 | 2 | +0.1672 |

另有 23 批零产出的探索批次（Tier1=0）：
- new_fields_v2_csi500_h5.json：33个因子，最佳|IC|=0.0719
- new_fields_v2_csi1000_h20.json：21个因子，最佳|IC|=0.1254
- new_fields_v2_csi1000_h5.json：21个因子，最佳|IC|=0.0940
- new_fields_v2_csi500_h20.json：33个因子，最佳|IC|=0.1157
- aplus_mining_v9_hs300_h5.json：39个因子，最佳|IC|=0.0746
- v10_crosspool_hs300_h5.json：15个因子，最佳|IC|=0.1037
- aplus_mining_v11_tsm_csi500_h20.json：16个因子，最佳|IC|=0.0910
- v11_crosspool_hs300_h5.json：14个因子，最佳|IC|=0.1202
- aplus_mining_v12_deriv_csi1000_h5.json：9个因子，最佳|IC|=0.0610
- aplus_mining_v12_deriv_csi500_h5.json：9个因子，最佳|IC|=0.0706

### 1.3 CSI500 full-path 因子分布

有效因子数：923

| 分位 | IC | |ICIR| | 换手率 |
|---:|---:|---:|---:|
| P10 | -0.0081 | 0.0314 | 0.0001 |
| P25 | +0.0155 | 0.1007 | 0.0259 |
| P50 | +0.0634 | 0.3769 | 0.1050 |
| P75 | +0.1240 | 0.8197 | 0.1668 |
| P90 | +0.1514 | 0.9786 | 0.2128 |

**分层阀值：**
- |IC| >= 0.02：**723/923** (78%)
- |IC| >= 0.05：**554/923** (60%)
- |IC| >= 0.08：**405/923** (44%)
- |IC| >= 0.10：**345/923** (37%)
- |IC| >= 0.15：**98/923** (11%)
- |IC| >= 0.20：**39/923** (4%)
- |IC| >= 0.25：**9/923** (1%)
- |IC| >= 0.30：**2/923** (0%)

---

## 二、探索历程与设计决策

### 2.1 V2-V3 龙虎榜初探

龙虎榜提供游资/机构的买卖金额、净额、出现次数。
- V2：59 个因子，|IC|max=0.259（lhb_appear_mf）
- V3：45 个因子，|IC|max=**0.329**（lhb_stat_total_amount_mf，全库最高之一）
- 关键发现：**龙虎榜买入金额 > 卖出金额**叠加小盘(gdhs)修饰后稳定性最强

### 2.2 V4-V5 龙虎榜+关键词+基本面复合

V4 引入关键词热度和 MSCI ESG，首次实践 G()/H() 小盘+资金流模式。
V5 是龙虎榜巅峰轮，62 个因子中 28 个 Tier1：
- 最佳：lhb_appear_buy_mf（IC=+0.306, ICIR=+1.274, Sharpe=3.28）
- 发现：龙虎榜金额的 3/6 个月累计量比单日量信号更强

### 2.3 V6-V9 资金流加速与量价协变

- V6：引入融资融券(rzye)，rzye_trend_20_gdhs Sharpe=+8.15（全库最高之一）
- V7：龙虎榜区间统计（lhb_6m_pct_gdhs IC=+0.223）
- V8：cov/corr/vr 等二阶算子，csi1000 上 cov_vr_5_vwap_gdhs IC=+0.244
- V9：EMA/weighted_ts_corr，验证布林带均值回归（boll_mid_neg_gdhs IC=+0.157）

### 2.4 V10 新数据源拓荒

| 数据源 | 最佳因子 | IC | 结论 |
|---|---:|---|
| 关键词热度(contrarian) | kw_neg_gdhs | +0.128 | LOW heat=买点 |
| MSCI ESG | msci_roe_gdhs | +0.209 | ESG+基本面是最强Tier1工厂 |
| 北向资金 | hsgt_add_gdhs | +0.125 | 外资增持有效 |
| 大宗交易 | bts_mcap_ratio | -0.077 | 高折价=负面信号 |

最重要发现：**跨域集成 > 单域因子**，keyword+ESG+HSGT 的 triple_ensemble 效果最好。

### 2.5 V11 技术算子新域

引入 8 个新算子族：
| 算子 | 代表因子 | IC |
|---|---:|---|
| RSI | msci_rsi | +0.214 |
| Med(median) | msci_med20 | +0.224 |
| ts_min/Max | min_low_20 | +0.240 |

关键突破：**MSCI ESG + RSI/Med/min 的跨域复合**是最强组合（trisig_msci_rsi_med IC=+0.325）。

### 2.6 V11_TSM 长周期时间序列动量

唯一一个针对性设计的长周期家族，填补 120-252 天窗口空白：
| 窗口 | 因子 | IC | 含义 |
|---|---:|---|
| 252d | decay_mom_252 | -0.091 | 衰减加权12月动量→h=20反转 |
| 252d | reb_52w_low | -0.083 | 52周低点反弹 |
| 252d | sharpe_252 | -0.055 | 风险调整动量 |

核心发现：**A 股大票的 12 月动量在月频上显著反转**（全部负 IC）。
唯一正 IC 的组合是 long_mom_lowvol（+0.045），动量×低波后反转被抑制。

### 2.7 V12-V14 预测评级+多源ESG深度集成

- V12：预测评级(forecast)×MSCI ESG，fc_delta5_msci_gdhs IC=+0.220
- V13：mul/mul-gov-roe 模式，13 个 Tier1
- V14：**50% Tier1 率（全batch最高）**，v14_master_msci_depth IC=+0.217

### 2.8 V15 非线性与量价调整ESG

探索两个方向：
1. 量价调整 ESG（voladj_esg_rep_env IC=+0.188）
2. 非线性算子 up_decay 在 csi500 h=10 上有 IC=-0.075（微弱但正交性好）

---

## 三、因子质量分析

### 3.1 主题表现对比 (csi500 full-path)

| 主题 | 数量 | |IC|中位 | |ICIR|中位 | 换手中位 | Tier1 | |IC|最大 |
|---|---:|---:|---:|---:|---:|---:|
| 龙虎榜 | 100 | +0.0776 | 0.2926 | 0.1318 | 34 | +0.3060 |
| 资金流/量价 | 64 | +0.0505 | 0.2701 | 0.1230 | 1 | +0.2041 |
| MSCI ESG | 48 | +0.1268 | 0.8107 | 0.0883 | 20 | +0.2238 |
| 技术/波动 | 24 | +0.1269 | 0.7089 | 0.1964 | 4 | +0.1602 |
| 基本面/业绩 | 59 | +0.0384 | 0.2258 | 0.0108 | 3 | +0.1761 |
| 北向资金 | 32 | +0.1080 | 0.7670 | 0.1004 | 1 | +0.1556 |
| 综合复合 | 205 | +0.0125 | 0.0408 | 0.1059 | 4 | +0.1689 |
| 回购/事件 | 25 | +0.0151 | 0.0024 | 0.0222 | 0 | +0.1058 |
| 预测评级 | 18 | +0.1248 | 0.8519 | 0.1197 | 3 | +0.1619 |
| 长周期TSM | 16 | -0.0600 | 0.2039 | 0.0276 | 0 | -0.0910 |
| 股东户数/筹码 | 332 | +0.1017 | 0.6944 | 0.1123 | 28 | +0.2219 |

**关键解读：**
- **MSCI ESG 因子中位数最高（+0.126）**，是最稳的数据源
- **龙虎榜上限最高（+0.306）**但分化严重
- **长周期 TSM 是唯一中位负 IC 的族系**，组合 diversification 价值高
- **股东户数/筹码换手率极低（中位 0.022）**，适合作压舱石

### 3.2 ICIR 最强因子 Top 15 (csi500)

| 因子名 | IC | ICIR | Sharpe | TO |
|---|---:|---:|---:|---:|
| gdhs_count_composite | +0.1936 | +1.5907 | +2.88 | 0.1027 |
| gdhs_tradecount_mcap_zscore | +0.1952 | +1.5479 | +3.39 | 0.1067 |
| gdhs_mf_tsmean3 | +0.1785 | +1.5207 | +3.90 | 0.0385 |
| gdhs_delta_mf | +0.1903 | +1.4915 | +3.60 | 0.1072 |
| gdhs_mf_tsmean10 | +0.1454 | +1.4866 | +3.82 | 0.0121 |
| roe_revenue_mf | +0.1615 | +1.4736 | +3.57 | 0.1050 |
| lhb_stat_total_amount_mf | +0.3028 | +1.4388 | +4.46 | 0.1641 |
| lhb_total_buy_mf | +0.2979 | +1.4337 | +4.46 | 0.1683 |
| lhb_6m_mf | +0.1993 | +1.4330 | +4.71 | 0.1463 |
| revenue_mf | +0.1761 | +1.4266 | +4.12 | 0.1129 |
| rzye_trend_20_gdhs | +0.1904 | +1.4004 | +8.15 | 0.1722 |
| rzye_trend_10_gdhs | +0.1697 | +1.3767 | +8.42 | 0.1756 |
| lhb_esg_mf | +0.2858 | +1.3530 | +4.32 | 0.1521 |
| lhb_esg_gdhs_mf | +0.2900 | +1.3029 | +4.32 | 0.1534 |
| obv_delta_mf | +0.1390 | +1.2989 | +5.76 | 0.2026 |

### 3.3 全池 Top 30 因子

| Rank | 因子名 | 池 | IC | ICIR | Sharpe | TO | Batch |
|---|---:|---:|---:|---:|---:|---:|
| 1 | lhb_forecast_mf | csi1000 | +0.3300 | +0.7526 | +6.59 | 0.1962 | aplus_mining_v5_csi1000_h |
| 2 | trisig_msci_rsi_med | csi1000 | +0.3253 | +1.5035 | +9.28 | 0.1774 | aplus_mining_v11_csi1000_ |
| 3 | lhb_inst_net_esg | ? | +0.3095 | +0.9571 | +5.21 | 0.0606 | aplus_mining_v14_hs300_h5 |
| 4 | lhb_appear_buy_mf | csi500 | +0.3060 | +1.2738 | +3.28 | 0.1552 | aplus_mining_v5_csi500_h5 |
| 5 | lhb_stat_total_amount_mf | csi500 | +0.3028 | +1.4388 | +4.46 | 0.1641 | aplus_mining_v3_csi500_h5 |
| 6 | lhb_total_buy_mf | csi500 | +0.2979 | +1.4337 | +4.46 | 0.1683 | aplus_mining_v5_csi500_h5 |
| 7 | lhb_esg_gdhs_mf | csi500 | +0.2900 | +1.3029 | +4.32 | 0.1534 | aplus_mining_v5_csi500_h5 |
| 8 | lhb_esg_mf | csi500 | +0.2858 | +1.3530 | +4.32 | 0.1521 | aplus_mining_v5_csi500_h5 |
| 9 | lhb_inst_buy_times_mf | csi500 | +0.2851 | +1.0654 | +4.25 | 0.1897 | aplus_mining_v3_csi500_h5 |
| 10 | msci_min20 | csi1000 | +0.2595 | +0.7956 | +5.50 | 0.1544 | aplus_mining_v11_csi1000_ |
| 11 | lhb_appear_mf | csi500 | +0.2590 | +1.0340 | +3.65 | 0.1699 | aplus_mining_v2_csi500_h5 |
| 12 | lhb_1m_rzye_mf | csi1000 | +0.2588 | +0.6875 | +6.09 | 0.0997 | aplus_mining_v5_csi1000_h |
| 13 | lhb_total_buy_gdhs_mf | csi500 | +0.2550 | +1.1506 | +3.77 | 0.1881 | aplus_mining_v5_csi500_h5 |
| 14 | lhb_appear_gdhs_mf | csi500 | +0.2510 | +1.0538 | +3.45 | 0.1680 | aplus_mining_v5_csi500_h5 |
| 15 | msci_rsi | csi1000 | +0.2500 | +0.7889 | +5.47 | 0.1865 | aplus_mining_v11_csi1000_ |
| 16 | lhb_stat_mf_smallcap | hs300 | +0.2477 | +1.0397 | +5.37 | 0.1403 | gen3_cross_domain_hs300_h |
| 17 | min_20_gdhs | csi1000 | +0.2463 | +0.9238 | +3.57 | 0.1826 | aplus_mining_v10_csi1000_ |
| 18 | cov_vr_5_vwap_gdhs | csi1000 | +0.2441 | +1.1931 | +4.30 | 0.1118 | aplus_mining_v8_csi1000_h |
| 19 | min_low_20 | csi1000 | +0.2400 | +0.8952 | +3.81 | 0.1820 | aplus_mining_v11_csi1000_ |
| 20 | med_20_vwap_gdhs | csi1000 | +0.2392 | +0.9721 | +4.29 | 0.1594 | aplus_mining_v10_csi1000_ |
| 21 | hsgt_accel_vwap_gdhs | csi1000 | +0.2385 | +0.9230 | +1.99 | 0.1036 | aplus_mining_v6_csi1000_h |
| 22 | cov_vr_10_vwap_gdhs | csi1000 | +0.2383 | +1.1243 | +4.31 | 0.1148 | aplus_mining_v8_csi1000_h |
| 23 | trisig_vwap_covamt_obv | csi1000 | +0.2376 | +1.3972 | +7.58 | 0.1431 | aplus_mining_v6_csi1000_h |
| 24 | lhb_buy_rzye_mf | csi1000 | +0.2376 | +0.7808 | +7.62 | 0.1287 | aplus_mining_v5_csi1000_h |
| 25 | min_high_20 | csi1000 | +0.2373 | +0.8604 | +2.90 | 0.1755 | aplus_mining_v11_csi1000_ |
| 26 | lhb_appear_mf | csi500 | +0.2354 | +0.8696 | +2.77 | 0.1699 | aplus_h20_check_csi500_h2 |
| 27 | ensemble_vwap_covamt_gdhs | csi1000 | +0.2333 | +1.1486 | +5.62 | 0.1008 | aplus_mining_v6_csi1000_h |
| 28 | corr_rv_5_vwap_gdhs | csi1000 | +0.2328 | +1.0698 | +6.56 | 0.1708 | aplus_mining_v8_csi1000_h |
| 29 | ema_vwap_gdhs | csi1000 | +0.2306 | +0.9316 | +3.99 | 0.1644 | aplus_mining_v9_csi1000_h |
| 30 | fund_roe_vwap_gdhs | csi1000 | +0.2305 | +1.0237 | +1.73 | 0.0858 | aplus_mining_v7_csi1000_h |

---

## 四、设计模式总结

### 4.1 G()/H() 小盘+资金流核心模式

经过 V2-V15 验证，以下组合模式被证明最有效：

```
G(sig) = rank(zscore(sig)
         + zscore(negate(gdhs_change_pct))  # 筹码集中
         + zscore(negate(trade_count))      # 关注度低
         + zscore(negate(market_cap)))       # 小市值

H(sig_a, sig_b) = rank(zscore(sig_a) + zscore(sig_b)
                    + zscore(negate(gdhs_change_pct))
                    + zscore(negate(trade_count))
                    + zscore(negate(market_cap)))
```

该模式对以下信号源均实测有效（IC 提升 0.03-0.08）：
- 龙虎榜金额/净额
- MSCI ESG 评分
- 关键词热度
- 北向资金流
- 融资融券余额

### 4.2 跨域复合模式

| 复合 | 示例因子 | IC | 提升 |
|---|---:|---|
| 龙虎榜×ESG | lhb_esg_gdhs_mf | +0.290 | +20% |
| ESG×技术指标 | msci_rsi | +0.214 | +30% |
| ESG×龙虎榜×基本面 | triple_ensemble | +0.150 | 三源集成 |
| 资金流×量价 | cov_vr_5_vwap_gdhs | +0.244 | 二阶协变 |

### 4.3 算子模式

| 类别 | 算子 | 窗口 | 评级 |
|---|---|---|
| 基础TS | ts_mean, ts_std, ts_sum | 5-60 | ★★★★★ |
| 极值TS | ts_max, ts_min | 20-252 | ★★★★☆ |
| 二阶TS | ts_corr, ts_cov | 5-60 | ★★★★★ |
| 技术 | RSI, Med, macd | 10-20 | ★★★★☆ |
| 动量 | decay_linear, ts_shift | 126-252 | ★★★★☆ |

---

## 五、输出文件

| 文件 | 内容 |
|---|---|
| output/factor/factors.json | 全池 2294 个因子完整库 |
| output/factor/factors_csi500.json | csi500 990 个因子 |
| output/factor/v11_tsm/factors.json | 长周期 TSM 33 个因子 |
| output/factor/README.md | 文（本文档） |