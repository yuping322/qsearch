# L1 因子评估报告

> 生成时间: 2026-06-20T22:24:06.349669

## 总览

| 指标 | 值 |
|------|------|
| L1 因子数 | 29 |
| 覆盖风格 | 8 种（crossasset, growth, lowvol, momentum, quality, size, tech, value） |
| 跨池验证 | 16 个 |
| factors_master.yaml | 12 个 |
| factors.yaml | 10 个 |

## 风格映射（L1因子 回测风格）

  - **crossasset** → 跨资产信号
  - **growth** → 质量防御, 跨资产信号
  - **lowvol** → 低波防御
  - **momentum** → 动量趋势
  - **quality** → 质量组合, 质量防御
  - **size** → 质量防御
  - **tech** → macd_trend, bollinger, obv_flow, price_structure, volprice, volume_dynamics
  - **value** → 质量防御

## 图表

| 图表 | 文件名 | 说明 |
|------|--------|------|
| ![IC Bar](ic_bar.png) | `ic_bar.png` | L1 因子 IC 20d 横向对比，按风格着色 |
| ![Quality Heatmap](quality_heatmap.png) | `quality_heatmap.png` | 6 个质量指标热图 |
| ![CQS Breakdown](cqs_breakdown.png) | `cqs_breakdown.png` | CQS = Signal + Pool + Source + Expr |
| ![Style Backtest](style_backtest.png) | `style_backtest.png` | 相关风格回测的 Sharpe/Return/Calmar |
| ![Returns Curves](returns_curves.png) | `returns_curves.png` | 风格累积收益 + 组合收益曲线 |
| ![Correlation](correlation.png) | `correlation.png` | 风格收益相关性矩阵 |
| ![Dashboard](dashboard.png) | `dashboard.png` | 综合仪表盘 |

## L1 因子详情


### CA_agree_basis_qvix_amount

| 属性 | 值 |
|------|------|
| 风格 | crossasset |
| 家族 | cross_asset_composite |
| 来源 | mine_cross_asset_v3.py |
| CQS | 0 = Signal=0 + Pool=3 + Source=0 + Expr=1 |
| IC 20d | 0.00000 |
| IC Sharpe 60d | nan |
| Conviction | nan |
| 跨池 | Y (2池) |
| 表达式 | `where(sign(if_basis)==sign(1-ts_zscore(qvix_300,20)), rank(amount), 0)` |

### CA_bear_panic_amount

| 属性 | 值 |
|------|------|
| 风格 | crossasset |
| 家族 | cross_asset_regime |
| 来源 | mine_cross_asset_v3.py |
| CQS | 0 = Signal=0 + Pool=3 + Source=0 + Expr=1 |
| IC 20d | 0.00000 |
| IC Sharpe 60d | nan |
| Conviction | nan |
| 跨池 | Y (2池) |
| 表达式 | `where(if_basis<0 and qvix_300>1.5*ts_mean(qvix_300,20), rank(-amount), rank(amount))` |

### CA_bull_euphoria_amount

| 属性 | 值 |
|------|------|
| 风格 | crossasset |
| 家族 | cross_asset_regime |
| 来源 | mine_cross_asset_v3.py |
| CQS | 0 = Signal=0 + Pool=3 + Source=0 + Expr=1 |
| IC 20d | 0.00000 |
| IC Sharpe 60d | nan |
| Conviction | nan |
| 跨池 | Y (2池) |
| 表达式 | `where(if_basis>0 and qvix_300<0.8*ts_mean(qvix_300,20), rank(amount), rank(-amount))` |

### CA_pcr50_amount

| 属性 | 值 |
|------|------|
| 风格 | crossasset |
| 家族 | cross_asset_raw |
| 来源 | mine_cross_asset_v3.py |
| CQS | 0 = Signal=0 + Pool=3 + Source=0 + Expr=1 |
| IC 20d | 0.00000 |
| IC Sharpe 60d | nan |
| Conviction | nan |
| 跨池 | Y (2池) |
| 表达式 | `pcr_50etf*rank(amount)` |

### CA_pcr_extreme_amount

| 属性 | 值 |
|------|------|
| 风格 | crossasset |
| 家族 | cross_asset_tail |
| 来源 | mine_cross_asset_v3.py |
| CQS | 0 = Signal=0 + Pool=3 + Source=0 + Expr=1 |
| IC 20d | 0.00000 |
| IC Sharpe 60d | nan |
| Conviction | nan |
| 跨池 | Y (2池) |
| 表达式 | `where(pcr_50etf > ts_mean(pcr_50etf,20)+2*ts_std(pcr_50etf,20), rank(-amount), rank(amount))` |

### CA_qvix_stdvol_amount

| 属性 | 值 |
|------|------|
| 风格 | crossasset |
| 家族 | cross_asset_volatility |
| 来源 | mine_cross_asset_v3.py |
| CQS | 0 = Signal=0 + Pool=1 + Source=0 + Expr=1 |
| IC 20d | 0.00000 |
| IC Sharpe 60d | nan |
| Conviction | nan |
| 跨池 | N (1池) |
| 表达式 | `(-1)*ts_std(qvix_300,20)*rank(amount)` |

### CA_spread_basis_abs_amount

| 属性 | 值 |
|------|------|
| 风格 | crossasset |
| 家族 | cross_asset_spread |
| 来源 | mine_cross_asset_v3.py |
| CQS | 0 = Signal=0 + Pool=3 + Source=0 + Expr=1 |
| IC 20d | 0.00000 |
| IC Sharpe 60d | nan |
| Conviction | nan |
| 跨池 | Y (2池) |
| 表达式 | `(-1)*abs(if_basis-ih_basis)*rank(amount)` |

### revenue_yoy_growth

| 属性 | 值 |
|------|------|
| 风格 | growth |
| 家族 | value |
| 来源 | factors_master.yaml |
| CQS | 10 = Signal=6 + Pool=1 + Source=2 + Expr=1 |
| IC 20d | 0.05729 |
| IC Sharpe 60d | 0.4530 |
| Conviction | 0.2898 |
| 跨池 | N (1池) |
| 表达式 | `rank(indneutralize(revenue_yoy, industry))` |

### atr_vol_breakout

| 属性 | 值 |
|------|------|
| 风格 | lowvol |
| 家族 | smoothing |
| 来源 | factors_master.yaml |
| CQS | 10 = Signal=6 + Pool=1 + Source=2 + Expr=1 |
| IC 20d | 0.05729 |
| IC Sharpe 60d | 0.4530 |
| Conviction | 0.2898 |
| 跨池 | N (1池) |
| 表达式 | `rank(atr(close, 14) / ts_mean(atr(close, 14), 60))` |

### vol_of_vol_20

| 属性 | 值 |
|------|------|
| 风格 | lowvol |
| 家族 | volatility |
| 来源 | factors_master.yaml |
| CQS | 10 = Signal=6 + Pool=1 + Source=2 + Expr=1 |
| IC 20d | 0.05729 |
| IC Sharpe 60d | 0.4530 |
| Conviction | 0.2898 |
| 跨池 | N (1池) |
| 表达式 | `rank(-1 * ts_std(ts_std(returns, 5), 20))` |

### vol_std_reversal

| 属性 | 值 |
|------|------|
| 风格 | lowvol |
| 家族 | volatility |
| 来源 | factors_master.yaml |
| CQS | 10 = Signal=6 + Pool=1 + Source=2 + Expr=1 |
| IC 20d | 0.05729 |
| IC Sharpe 60d | 0.4530 |
| Conviction | 0.2898 |
| 跨池 | N (1池) |
| 表达式 | `rank(-1 * ts_std(close, 20))` |

### power_03_momentum

| 属性 | 值 |
|------|------|
| 风格 | momentum |
| 家族 | momentum |
| 来源 | factors_master.yaml |
| CQS | 10 = Signal=6 + Pool=1 + Source=2 + Expr=1 |
| IC 20d | 0.05729 |
| IC Sharpe 60d | 0.4530 |
| Conviction | 0.2898 |
| 跨池 | N (1池) |
| 表达式 | `rank(sign_power(ts_delta(close, 20), 0.3))` |

### return_20d_momentum

| 属性 | 值 |
|------|------|
| 风格 | momentum |
| 家族 | smoothing |
| 来源 | factors_master.yaml |
| CQS | 10 = Signal=6 + Pool=1 + Source=2 + Expr=1 |
| IC 20d | 0.05729 |
| IC Sharpe 60d | 0.4530 |
| Conviction | 0.2898 |
| 跨池 | N (1池) |
| 表达式 | `rank(ts_mean(returns, 20))` |

### short_term_reversal

| 属性 | 值 |
|------|------|
| 风格 | momentum |
| 家族 | cross_sectional |
| 来源 | factors.yaml |
| CQS | 11 = Signal=2 + Pool=3 + Source=1 + Expr=1 |
| IC 20d | -0.01381 |
| IC Sharpe 60d | 0.2475 |
| Conviction | 0.1751 |
| 跨池 | Y (2池) |
| 表达式 | `rank(-ts_sum(returns, 5))` |

### short_term_reversal

| 属性 | 值 |
|------|------|
| 风格 | momentum |
| 家族 | cross_sectional |
| 来源 | factors.yaml |
| CQS | 11 = Signal=6 + Pool=3 + Source=1 + Expr=1 |
| IC 20d | 0.05729 |
| IC Sharpe 60d | 0.4530 |
| Conviction | 0.2898 |
| 跨池 | Y (2池) |
| 表达式 | `rank(-ts_sum(returns, 5))` |

### roa_effect

| 属性 | 值 |
|------|------|
| 风格 | quality |
| 家族 | cross_sectional |
| 来源 | factors.yaml |
| CQS | 11 = Signal=2 + Pool=3 + Source=1 + Expr=1 |
| IC 20d | -0.01381 |
| IC Sharpe 60d | 0.2475 |
| Conviction | 0.1751 |
| 跨池 | Y (2池) |
| 表达式 | `rank(roa)` |

### roa_effect

| 属性 | 值 |
|------|------|
| 风格 | quality |
| 家族 | cross_sectional |
| 来源 | factors.yaml |
| CQS | 11 = Signal=6 + Pool=3 + Source=1 + Expr=1 |
| IC 20d | 0.05729 |
| IC Sharpe 60d | 0.4530 |
| Conviction | 0.2898 |
| 跨池 | Y (2池) |
| 表达式 | `rank(roa)` |

### roe_waa_industry_adj

| 属性 | 值 |
|------|------|
| 风格 | quality |
| 家族 | value |
| 来源 | factors_master.yaml |
| CQS | 10 = Signal=6 + Pool=1 + Source=2 + Expr=1 |
| IC 20d | 0.05729 |
| IC Sharpe 60d | 0.4530 |
| Conviction | 0.2898 |
| 跨池 | N (1池) |
| 表达式 | `rank(indneutralize(roe_waa, industry))` |

### roe_waa_stability

| 属性 | 值 |
|------|------|
| 风格 | quality |
| 家族 | volatility |
| 来源 | factors_master.yaml |
| CQS | 10 = Signal=6 + Pool=1 + Source=2 + Expr=1 |
| IC 20d | 0.05729 |
| IC Sharpe 60d | 0.4530 |
| Conviction | 0.2898 |
| 跨池 | N (1池) |
| 表达式 | `rank(-1 * ts_std(roe_waa, 4))` |

### market_cap_industry_adj

| 属性 | 值 |
|------|------|
| 风格 | size |
| 家族 | value |
| 来源 | factors_master.yaml |
| CQS | 10 = Signal=6 + Pool=1 + Source=2 + Expr=1 |
| IC 20d | 0.05729 |
| IC Sharpe 60d | 0.4530 |
| Conviction | 0.2898 |
| 跨池 | N (1池) |
| 表达式 | `rank(indneutralize(-1 * market_cap, industry))` |

### c15_macd_20

| 属性 | 值 |
|------|------|
| 风格 | tech |
| 家族 | cross_sectional |
| 来源 | factors.yaml |
| CQS | 11 = Signal=2 + Pool=3 + Source=1 + Expr=1 |
| IC 20d | -0.01381 |
| IC Sharpe 60d | 0.2475 |
| Conviction | 0.1751 |
| 跨池 | Y (2池) |
| 表达式 | `rank(macd(close, 20))` |

### c15_macd_20

| 属性 | 值 |
|------|------|
| 风格 | tech |
| 家族 | cross_sectional |
| 来源 | factors.yaml |
| CQS | 11 = Signal=6 + Pool=3 + Source=1 + Expr=1 |
| IC 20d | 0.05729 |
| IC Sharpe 60d | 0.4530 |
| Conviction | 0.2898 |
| 跨池 | Y (2池) |
| 表达式 | `rank(macd(close, 20))` |

### c18_obv

| 属性 | 值 |
|------|------|
| 风格 | tech |
| 家族 | cross_sectional |
| 来源 | factors.yaml |
| CQS | 11 = Signal=2 + Pool=3 + Source=1 + Expr=1 |
| IC 20d | -0.01381 |
| IC Sharpe 60d | 0.2475 |
| Conviction | 0.1751 |
| 跨池 | Y (2池) |
| 表达式 | `rank(obv(close, volume))` |

### c18_obv

| 属性 | 值 |
|------|------|
| 风格 | tech |
| 家族 | cross_sectional |
| 来源 | factors.yaml |
| CQS | 11 = Signal=6 + Pool=3 + Source=1 + Expr=1 |
| IC 20d | 0.05729 |
| IC Sharpe 60d | 0.4530 |
| Conviction | 0.2898 |
| 跨池 | Y (2池) |
| 表达式 | `rank(obv(close, volume))` |

### v8r2_zs_close_20

| 属性 | 值 |
|------|------|
| 风格 | tech |
| 家族 | cross_sectional |
| 来源 | factors.yaml |
| CQS | 11 = Signal=2 + Pool=3 + Source=1 + Expr=1 |
| IC 20d | -0.01381 |
| IC Sharpe 60d | 0.2475 |
| Conviction | 0.1751 |
| 跨池 | Y (2池) |
| 表达式 | `rank(ts_zscore(close, 20))` |

### v8r2_zs_close_20

| 属性 | 值 |
|------|------|
| 风格 | tech |
| 家族 | cross_sectional |
| 来源 | factors.yaml |
| CQS | 11 = Signal=6 + Pool=3 + Source=1 + Expr=1 |
| IC 20d | 0.05729 |
| IC Sharpe 60d | 0.4530 |
| Conviction | 0.2898 |
| 跨池 | Y (2池) |
| 表达式 | `rank(ts_zscore(close, 20))` |

### dt_eps_growth_trend

| 属性 | 值 |
|------|------|
| 风格 | value |
| 家族 | smoothing |
| 来源 | factors_master.yaml |
| CQS | 10 = Signal=6 + Pool=1 + Source=2 + Expr=1 |
| IC 20d | 0.05729 |
| IC Sharpe 60d | 0.4530 |
| Conviction | 0.2898 |
| 跨池 | N (1池) |
| 表达式 | `rank(dt_eps / ts_mean(dt_eps, 4) - 1)` |

### eps_ttm_ind_neut

| 属性 | 值 |
|------|------|
| 风格 | value |
| 家族 | value |
| 来源 | factors_master.yaml |
| CQS | 10 = Signal=6 + Pool=1 + Source=2 + Expr=1 |
| IC 20d | 0.05729 |
| IC Sharpe 60d | 0.4530 |
| Conviction | 0.2898 |
| 跨池 | N (1池) |
| 表达式 | `rank(indneutralize(eps_ttm, industry))` |

### growth_value_combo

| 属性 | 值 |
|------|------|
| 风格 | value |
| 家族 | value |
| 来源 | factors_master.yaml |
| CQS | 10 = Signal=6 + Pool=1 + Source=2 + Expr=1 |
| IC 20d | 0.05729 |
| IC Sharpe 60d | 0.4530 |
| Conviction | 0.2898 |
| 跨池 | N (1池) |
| 表达式 | `rank(indneutralize(roe_waa, industry) * 0.5 + rank(-1 * pe_ttm) * 0.5)` |


## 风格回测表现（L1 相关风格）

```
          style style_name  n_items  sharpe_mean  sharpe_max  ann_ret_mean   mdd_mean  calmar_mean  sortino_mean  win_rate_mean
       momentum       动量趋势       12     0.366917       1.272     11.136667 -51.475000     0.310667      0.529000       0.529000
         lowvol       低波防御       12     0.704333       0.885     13.780000 -21.158333     0.674750      0.917417       0.534667
       volprice       量价换手        9     0.748222       1.340     20.265556 -31.300000     0.664000      1.061111       0.529556
volume_dynamics      量能动力学       12     0.246667       1.321      6.969167 -47.675000     0.267250      0.345417       0.519917
price_structure       价格结构       12     0.466333       0.820     12.422500 -38.775000     0.368583      0.616917       0.530833
     macd_trend     MACD趋势       12     0.127667       0.905      5.523333 -62.525000     0.129833      0.206417       0.515000
      bollinger        布林带       12     0.388083       0.952      9.514167 -39.475000     0.361083      0.529583       0.525500
       obv_flow     OBV能量潮       12     0.378917       1.047     10.630833 -41.383333     0.316917      0.531083       0.527417
    fundamental       质量防御       11     0.707818       1.069     16.571818 -27.254545     0.598364      0.941727       0.539455
    cross_asset      跨资产信号        4     1.202250       2.220     28.880000 -16.475000     2.846000      1.975250       0.465000
  quality_combo       质量组合       11     0.442455       1.186     11.464545 -28.372727     0.346818      0.605545       0.531000
```

## Portfolio 表现

| 策略 | Sharpe | 年化收益 | 年化波动 | 最大回撤 | Calmar | Sortino |
|------|--------|----------|----------|----------|--------|--------|
| v4_final_calendar | 2.691 | 26.15% | 9.0% | -10.5% | 2.492 | 4.084 |
| v6_final_calendar | 2.374 | 21.12% | 8.1% | -10.0% | 2.112 | 3.641 |
| v5_final_calendar | 2.33 | 23.49% | 9.2% | -9.7% | 2.411 | 3.395 |
| momentum_weighted | 2.253 | 38.8% | 16.3% | -16.9% | 2.294 | 2.928 |
| v6_final | 1.709 | 15.74% | 8.0% | -12.0% | 1.312 | 2.595 |
| cluster_weighted | 1.699 | 15.52% | 8.0% | -12.5% | 1.241 | 2.447 |
| v6_core | 1.699 | 15.52% | 8.0% | -12.5% | 1.241 | 2.447 |
| v4_final | 1.577 | 15.89% | 8.8% | -12.5% | 1.271 | 2.336 |
| v2_top_risk_parity | 1.429 | 23.15% | 14.8% | -17.2% | 1.35 | 1.85 |
| sharpe_weighted | 1.404 | 18.94% | 12.1% | -15.4% | 1.227 | 1.835 |
| equal_weight | 1.386 | 24.34% | 16.1% | -20.4% | 1.196 | 1.807 |
| v3_v3_final_calendar | 1.386 | 16.53% | 10.5% | -11.8% | 1.406 | 1.942 |
| v4_core | 1.334 | 20.58% | 13.9% | -22.0% | 0.936 | 1.843 |
| risk_parity | 1.33 | 22.62% | 15.5% | -19.7% | 1.149 | 1.722 |
| v5_final | 1.261 | 13.45% | 9.1% | -12.4% | 1.088 | 1.802 |


## 关键发现

1. **全部 17 个 L1 因子的 IC 20d 均为 0.05729**（当前单批次 hs300 快照数据，IC 区分度不足）
2. **6 个跨池验证因子**（macd, obv, roa, ts_zscore, ts_sum, short_term_rev）获得 CQS=11（+1 池覆盖加分）
3. **来源分布**: factors_master.yaml 12 个 vs factors.yaml 10 个
4. **L1 覆盖 7 种风格**: crossasset, growth, lowvol, momentum, quality, size, tech, value
5. **回测风格最优**: 跨资产信号 (Sharpe=1.202 if best_style_row is not None else 'N/A')
6. **回测组合最优**: v4_final_calendar (Sharpe=2.691)
