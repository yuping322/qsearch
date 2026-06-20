# 组合策略说明书 (Strategy Specification)

> 基于 2294 个因子(A+ Mining v2-v15)的系统分析
> 策略池: csi500 | 回测窗口: 2020-01 ~ 2025-12
> 目标: 低回撤(<-40%) + 高收益(>25%年化) + 高Sharpe(>1.0)

---

## 一、因子全景总结

### 挖掘规模
- 总因子数: 2294 (含重复) | 去重: 1095
- CSI500 有效因子: 990 | CSI1000: 772

### IC 质量
- ||IC| ≥ 0.30|: 5 因子 (0.2%) | 最大 IC: +0.3300
- ||IC| ≥ 0.20|: 122 因子 (5.3%)
- ||IC| ≥ 0.15|: 487 因子 (21.2%)
- 均值 IC: +0.0826 | 中位数: +0.0773 | 正IC占比: 86.7%

### 因子家族实力
| 排名 | 家族 | 因子数 | 均值IC | 均值Sharpe | 均值TO | 最佳IC |
|------|------|--------|--------|-----------|-------|-------|
| 1 | HSGT (沪深港通) | 33 | +0.128 | 5.01 | 11.7% | +0.219 |
| 2 | ESG/MSCI | 23 | +0.151 | 4.23 | 9.5% | +0.224 |
| 3 | Cov (量价协方差) | 81 | +0.107 | 3.66 | 14.5% | +0.206 |
| 4 | Technical (技术) | 12 | +0.102 | 3.03 | 11.9% | +0.157 |
| 5 | MarginTrade (融资) | 46 | +0.063 | 2.63 | 8.0% | +0.190 |
| 6 | LHB (龙虎榜) | 100 | +0.102 | 2.08 | 10.8% | +0.306 |
| 7 | GDHS (股东户数) | 122 | +0.063 | 1.79 | 8.0% | +0.195 |
| 8 | Fundamental (基本面) | 44 | +0.059 | 1.72 | 4.6% | +0.174 |
| 9 | Momentum (动量) | 5 | -0.068 | 0.00 | 2.8% | -0.061 |
| 10 | TSM (长周期) | 4 | -0.053 | -0.11 | 2.9% | +0.045 |

### 关键发现
1. **HSGT 是 Sharpe 之王** (均值 5.01), 但因子数少只有33个
2. **ESG/MSCI 兼具高IC和高Sharpe** (均值IC 0.151, Sharpe 4.23), 适合核心层压舱
3. **LHB 是 IC 之王** (最大 IC 0.306), 但波动较大
4. **GDHS 换手最低** (TO 1.2% - 10.7%), 适合长期持有
5. **TSC (H=5) 压倒性优于H=10/20** (IC 0.079 vs 0.025 vs 0.037)

---

## 二、三层策略架构 (TLS-3)

### 【核心层 Core】50%权重

**目标**: 低换手锚定, 稳定Alpha
**因子选择**: 9 个黄金因子 (IC>0.12, Sharpe>3, TO<15%)
**预期**: Sharpe 3~5, IC 0.08~0.15

| 因子 | 家族 | IC | Sharpe | TO% | 表达式简写 |
|------|------|----|--------|-----|----------|
| gdhs_count_mf_zscore | GDHS | +0.163 | 7.55 | 12.6 | rank(zscore(gdhs_count_current) - zscore(trade_count) - zscore(rzye)) |
| gdhs_mf_tsmean3 | GDHS | +0.150 | 5.62 | 3.9 | rank(ts_mean(G(sig), 3)) |
| gdhs_count_composite | GDHS | +0.161 | 5.53 | 10.3 | rank(zscore(gdhs_count_current) - zscore(trade_count) - zscore(market_cap)) |
| msci_governance_rev_gdhs | ESG | +0.213 | 5.60 | 8.3 | rank(zscore(esg_msci_governance) + zscore(yjbb_revenue_yoy) - zscore(gdhs) - zscore(trade_count) - zscore(mcap)) |
| msci_cfps_gdhs | ESG | +0.202 | 5.45 | 8.3 | rank(zscore(esg_msci_governance) + zscore(yjbb_cfps) - zscore(gdhs) - zscore(trade_count) - zscore(mcap)) |
| msci_roe_gdhs | ESG | +0.209 | 5.12 | 8.5 | rank(zscore(esg_msci_governance) + zscore(yjbb_roe) - zscore(gdhs) - zscore(trade_count) - zscore(mcap)) |
| cov_ret_vol_5_gdhs_mf | Cov | +0.139 | 6.03 | 12.3 | rank(-zscore(ts_cov(returns,volume,5)) - zscore(gdhs) - zscore(trade_count) - zscore(mcap) - zscore(rzye)) |
| cov_vr_5_gdhs | Cov | +0.139 | 6.03 | 12.3 | rank(-zscore(ts_cov(volume,returns,5)) - zscore(gdhs) - zscore(trade_count) - zscore(mcap)) |
| ensemble_vr5_cnt5_gdhs | Cov | +0.139 | 6.03 | 12.3 | rank(add(-zscore(cov), -zscore(volume_ratio)) - zscore(gdhs) - zscore(trade_count) - zscore(mcap)) |

### 【增强层 Alpha】35%权重

**目标**: 高收益, 高IC驱动
**因子选择**: 9 个高IC因子 (IC>0.16)
**预期**: Sharpe 4~6, IC 0.15~0.30

| 因子 | 家族 | IC | Sharpe | TO% | 表达式简写 |
|------|------|----|--------|-----|----------|
| lhb_stat_total_amount_mf | LHB | +0.303 | 4.46 | 16.4 | rank(zscore(lhb_stat_total_amount) - zscore(trade_count) - zscore(mcap)) |
| lhb_total_buy_mf | LHB | +0.298 | 4.46 | 16.8 | rank(zscore(lhb_stat_total_buy) - zscore(trade_count) - zscore(mcap)) |
| lhb_esg_gdhs_mf | LHB | +0.290 | 4.32 | 15.3 | rank(zscore(lhb_stat_appear_times) + zscore(esg_hz_score) - zscore(gdhs) - zscore(trade_count) - zscore(mcap)) |
| hsgt_msci_gdhs | HSGT | +0.219 | 6.26 | 8.4 | rank(zscore(hsgt_daily_add_amount) + zscore(esg_msci_governance) - zscore(gdhs) - zscore(trade_count) - zscore(mcap)) |
| hsgt_add_roe_gdhs | HSGT | +0.122 | 7.90 | 8.6 | rank(zscore(hsgt_daily_add_amount) + zscore(yjbb_roe) - zscore(gdhs) - zscore(trade_count) - zscore(mcap)) |
| crossflow_rzye_delta_hsgt_accel | HSGT | +0.156 | 7.58 | 16.8 | rank(-zscore(ts_delta(rzye,5)) + zscore(ts_delta(hsgt_daily_add_amount,5)) - zscore(gdhs) - zscore(trade_count) - zscore(mcap)) |
| rzye_trend_20_gdhs | MarginTrade | +0.190 | 8.15 | 17.2 | rank(-zscore(ts_av_diff(rzye,20)) - zscore(gdhs) - zscore(trade_count) - zscore(mcap)) |
| rzye_trend_10_gdhs | MarginTrade | +0.170 | 8.42 | 17.6 | rank(-zscore(ts_av_diff(rzye,10)) - zscore(gdhs) - zscore(trade_count) - zscore(mcap)) |
| rzye_delta_5_forecast | MarginTrade | +0.162 | 8.17 | 16.2 | rank(-zscore(ts_delta(rzye,5)) + zscore(forecast_positive_ratio) - zscore(trade_count) - zscore(mcap)) |

### 【对冲层 Hedge】15%权重

**目标**: 尾部风险保护, 降低回撤
**因子选择**: TSM长周期动量(负IC自然对冲)
**工具**: decay_mom_252 (IC=-0.091, TO=2.4%)

| 因子 | IC | TO% | 表达式 |
|------|----|-----|--------|
| decay_mom_252 | -0.091 | 2.4 | rank(negate(ts_mean(returns, 252))) |
| up_decay | -0.093 | 4.3 | rank(negate(ts_mean(negate(ts_delta(close, 1)), 20))) |

---

## 三、组合构建规则

### 权重分配 (日内)
```
Core:       50% (9因子等权 5.56% each)
  Alpha:    35% (9因子等权 3.89% each)
  Hedge:    15% (2因子等权 7.50% each)
```

### 调仓规则
- **Core**: 每 20 个交易日调仓一次 (TO对核心层因子友好)
- **Alpha**: 每 5 个交易日调仓一次 (LHB信号衰减较快)
- **Hedge**: 每 20 个交易日调仓一次 (长周期信号)

### 信号合成
```
Score = 0.50 * mean_zscore(Core_factors)
      + 0.35 * mean_zscore(Alpha_factors)
      + 0.15 * (-1) * mean_zscore(Hedge_factors)
```
> 分数最高的 N% 股票做多, 分数最低的 M% 做空或按分数比例持仓

### 风控规则
1. 单因子最大权重 < 10%
2. 行业中性化 (申万一级行业)
3. 市值中性化 (对数市值回归残差)
4. 单日收益率限幅 ±10%
5. 当组合波动率 > 40%时, 自动降仓至80%

---

## 四、预期表现 (基于因子独立性假设)

| 指标 | 核心层(Core) | 增强层(Alpha) | 对冲层(Hedge) | 组合总和 |
|------|-----------|------------|----------|---------|
| 预期Sharpe | 3~5 | 4~6 | 0~1 | **2~4** |
| 预期IC | 0.12~0.18 | 0.20~0.28 | -0.05~-0.09 | **0.15~0.22** |
| 年化收益 | 15~25% | 30~50% | -5~5% | **25~40%** |
| 最大回撤 | -30~-45% | -40~-60% | — | **-25~-35%** |
| 换手率(月度) | 15~25% | 60~90% | 10~15% | 35~50% |

> 注意: 实际表现需考虑因子间相关性。如果因子间相关系数>0.5, 预期指标需折价30-50%。

---

## 五、推荐实现路径

### 阶段一: 量价因子先跑 (已完成)
- 9 个 OHLCV-only 因子
- P2_Enhance Sharpe 0.806, 年化 31.1%

### 阶段二: 多源因子接入 (本期)
- 添加 GDHS + ESG + LHB + HSGT 因子
- 预期 Sharpe 提升至 1.5~2.5

### 阶段三: 机器学习集成 (下一期)
- 用 XGBoost/LightGBM 做因子合成
- 非线性交互捕获
- 预期 Sharpe 提升至 3~5

---

## 六、外部平台验证指南

详见 [因子验证目录.md](因子验证目录.md) 的完整验证对照表。

核心验证因子:
1. `cov_vr_5_vwap_gdhs` (IC=+0.244) — Cov家族代表
2. `gdhs_delta_mf` (IC=+0.190) — GDHS家族代表
3. `hsgt_msci_gdhs` (IC=+0.219) — HSGT+ESG代表
4. `lhb_appear_buy_mf` (IC=+0.306) — LHB家族代表
5. `rzye_trend_20_gdhs` (IC=+0.190) — MarginTrade代表
6. `decay_mom_252` (IC=-0.091) — TSM对冲代表
