# 因子库存报告 (FACTOR_INVENTORY)

生成时间: 2026-06-13T08:16:39

## 分层总览

| 层级 | 数量 | 占比 | 说明 |
|------|------|------|------|
| L1 生产 | 15 | 2.6% | 实盘在用，持续监控 |
| L2 候选 | 0 | 0.0% | 跨池验证通过，可升级 |
| L3 观察 | 76 | 13.1% | 有初步信号，需进一步验证 |
| L4 库存 | 471 | 81.3% | 定义存在但未评估/已失效 |
| **新发现 A+** | **4** | | 2026-06-13 themes_v7 挖掘 |
| **新发现 A** | **15** | | 2026-06-13 themes_v7 挖掘 |
| **新发现 B** | **12** | | 2026-06-13 themes_v7 挖掘 |
| DEPRECATED | 17 | 2.9% | 确认有害，不再评估 |
| **合计** | **610** | **100%** | |

## 新发现 A+ 因子 (L1候选)

以下因子在 csi500/csi1000 × h=5/h=20 四个组合中均通过 full 评估，Sharpe≥2.0，|IC|≥0.04，TO≤0.70。

| 名称 | 风格 | 家族 | 表达式 | Max|IC| | MaxS | MinTO |
|------|------|------|--------|---------|-------|-------|
| gdhs_zscore_composite | quality | concentration | `rank(zscore(negate(gdhs_change_pct)) + zscore(negate(ts_std(` | 0.1559 | 3.17 | 0.0238 |
| gdhs_lowvol_smallcap | quality | concentration | `rank(mul(rank(negate(gdhs_change_pct)), mul(rank(negate(ts_s` | 0.1195 | 3.13 | 0.0206 |
| 股东户数筹码集中度_5 | quality | concentration | `rank(mul(rank(negate(gdhs_change_pct)), rank(negate(market_c` | 0.1027 | 3.54 | 0.0076 |
| gdhs_volume_quiet | quality | concentration | `rank(mul(rank(negate(gdhs_change_pct)), rank(negate(volume_r` | 0.0466 | 2.04 | 0.1637 |

## 新发现 A 因子 (L2候选)

以下因子在 2+ 个 pool/horizon 组合中通过 full 评估，Sharpe≥1.5，|IC|≥0.03，TO≤0.70。

| 名称 | 风格 | 家族 | 表达式 | Max|IC| | MaxS | MinTO | FullPools |
|------|------|------|--------|---------|-------|-------|-----------|
| 股东户数筹码集中度_8 | quality | concentration | `rank(mul(rank(negate(gdhs_change_pct)), rank(negate(tur` | 0.0838 | 1.78 | 0.0702 | 4/4 |
| 创新高与回购信号_7 | quality | corporate_action | `rank(mul(rank(repurchase_amount), rank(negate(market_ca` | 0.0542 | 1.97 | 0.0119 | 4/4 |
| 限售解禁冲击与事件驱动_5 | event | supply | `rank(mul(rank(negate(restricted_value)), rank(negate(ts` | 0.0521 | 1.95 | 0.0239 | 2/4 |
| earnings_surprise_roe | quality | fundamental | `rank(mul(rank(yjyg_change_pct), rank(yjbb_roe)))` | 0.0487 | 1.82 | 0.0001 | 2/4 |
| 业绩超预期与报表质量复合_4 | quality | fundamental | `rank(mul(rank(yjyg_change_pct), rank(yjbb_roe)))` | 0.0487 | 1.82 | 0.0001 | 2/4 |
| restricted_momentum_reversal | event | supply | `rank(mul(rank(negate(restricted_circ_pct)), rank(negate` | 0.0478 | 1.91 | 0.0604 | 2/4 |
| lhb_inst_spread | quality | smart_money | `rank(lhb_inst_buy - lhb_inst_sell)` | 0.0435 | 1.74 | 0.0001 | 2/4 |
| lhb_indneutral | quality | smart_money | `indneutralize(rank(lhb_inst_net), industry)` | 0.0435 | 1.74 | 0.0001 | 2/4 |
| 龙虎榜机构资金深度_3 | quality | smart_money | `rank(lhb_stat_inst_buy)` | 0.0435 | 1.74 | 0.0001 | 2/4 |
| 龙虎榜机构资金深度_5 | quality | smart_money | `indneutralize(rank(lhb_inst_net), industry)` | 0.0435 | 1.74 | 0.0001 | 2/4 |
| 龙虎榜机构资金深度_8 | quality | smart_money | `rank(mul(rank(lhb_inst_buy), rank(negate(lhb_inst_sell)` | 0.0435 | 1.74 | 0.0001 | 2/4 |
| restricted_indneutral | event | supply | `indneutralize(rank(negate(restricted_circ_pct)), indust` | 0.0423 | 1.63 | 0.2296 | 2/4 |
| 限售解禁冲击与事件驱动_8 | event | supply | `indneutralize(rank(negate(restricted_circ_pct)), indust` | 0.0423 | 1.63 | 0.2296 | 2/4 |
| 限售解禁冲击与事件驱动_7 | event | supply | `rank(mul(rank(negate(restricted_pre_20d_chg)), rank(neg` | 0.0420 | 1.69 | 0.0002 | 2/4 |
| group_zscore_roe | quality | fundamental | `rank(group_zscore(yjbb_roe, industry))` | 0.0413 | 1.57 | 0.0001 | 4/4 |

## 新发现 B 因子 (L3观察)

以下因子在 2+ 个 pool/horizon 组合中通过 full 评估，Sharpe≥1.0，|IC|≥0.02，TO≤0.70。

| 名称 | 风格 | 家族 | 表达式 | Max|IC| | MaxS | MinTO | FullPools |
|------|------|------|--------|---------|-------|-------|-----------|
| lhb_inst_lowvol | quality | smart_money | `rank(mul(rank(lhb_inst_net), rank(negate(ts_std(returns` | 0.0720 | 1.20 | 0.0222 | 2/4 |
| restricted_lowvol | event | supply | `rank(mul(rank(negate(restricted_circ_pct)), rank(negate` | 0.0575 | 1.41 | 0.0254 | 2/4 |
| vol_of_vol | lowvol | volatility | `rank(negate(ts_std(ts_std(returns, 5), 20)))` | 0.0559 | 1.23 | 0.0324 | 4/4 |
| 业绩超预期与报表质量复合_2 | quality | fundamental | `indneutralize(rank(yjbb_roe), industry)` | 0.0516 | 1.44 | 0.0002 | 4/4 |
| close_vol_term | lowvol | volatility | `rank(negate(ts_std(close, 5) / ts_std(close, 20)))` | 0.0476 | 1.41 | 0.1344 | 4/4 |
| vol_ratio_5_20 | lowvol | volatility | `rank(negate(ts_std(returns, 5) / ts_std(returns, 20)))` | 0.0439 | 1.42 | 0.1368 | 4/4 |
| lhb_appear_net | quality | smart_money | `rank(mul(rank(lhb_stat_appear_times), rank(lhb_inst_net` | 0.0386 | 1.06 | 0.0001 | 2/4 |
| 龙虎榜机构资金深度_7 | quality | smart_money | `rank(mul(rank(lhb_stat_appear_times), rank(lhb_inst_net` | 0.0386 | 1.06 | 0.0001 | 2/4 |
| gdhs_roe | quality | concentration | `rank(mul(rank(negate(gdhs_change_pct)), rank(yjbb_roe))` | 0.0352 | 1.00 | 0.0001 | 4/4 |
| 限售解禁冲击与事件驱动_3 | event | supply | `rank(mul(rank(negate(restricted_circ_pct)), rank(negate` | 0.0347 | 1.25 | 0.0871 | 2/4 |
| 业绩超预期与报表质量复合_1 | quality | fundamental | `rank(yjyg_change_pct)` | 0.0343 | 1.38 | 0.0001 | 2/4 |
| 限售解禁冲击与事件驱动_1 | event | supply | `rank(negate(restricted_circ_pct))` | 0.0336 | 1.35 | 0.0002 | 2/4 |

## 跨池一致性分析

### 最稳健因子 (4/4 full pools)

- **gdhs_zscore_composite**: Max|IC|=0.1559, MaxS=3.17, MinTO=0.0238
  - `rank(zscore(negate(gdhs_change_pct)) + zscore(negate(ts_std(returns, 20))) + zsc`
- **gdhs_lowvol_smallcap**: Max|IC|=0.1195, MaxS=3.13, MinTO=0.0206
  - `rank(mul(rank(negate(gdhs_change_pct)), mul(rank(negate(ts_std(returns, 20))), r`
- **股东户数筹码集中度_5**: Max|IC|=0.1027, MaxS=3.54, MinTO=0.0076
  - `rank(mul(rank(negate(gdhs_change_pct)), rank(negate(market_cap))))`
- **gdhs_volume_quiet**: Max|IC|=0.0466, MaxS=2.04, MinTO=0.1637
  - `rank(mul(rank(negate(gdhs_change_pct)), rank(negate(volume_ratio))))`
- **股东户数筹码集中度_8**: Max|IC|=0.0838, MaxS=1.78, MinTO=0.0702
  - `rank(mul(rank(negate(gdhs_change_pct)), rank(negate(turnover_rate_f))))`
- **创新高与回购信号_7**: Max|IC|=0.0542, MaxS=1.97, MinTO=0.0119
  - `rank(mul(rank(repurchase_amount), rank(negate(market_cap))))`
- **group_zscore_roe**: Max|IC|=0.0413, MaxS=1.57, MinTO=0.0001
  - `rank(group_zscore(yjbb_roe, industry))`
- **vol_of_vol**: Max|IC|=0.0559, MaxS=1.23, MinTO=0.0324
  - `rank(negate(ts_std(ts_std(returns, 5), 20)))`
- **业绩超预期与报表质量复合_2**: Max|IC|=0.0516, MaxS=1.44, MinTO=0.0002
  - `indneutralize(rank(yjbb_roe), industry)`
- **close_vol_term**: Max|IC|=0.0476, MaxS=1.41, MinTO=0.1344
  - `rank(negate(ts_std(close, 5) / ts_std(close, 20)))`
- **vol_ratio_5_20**: Max|IC|=0.0439, MaxS=1.42, MinTO=0.1368
  - `rank(negate(ts_std(returns, 5) / ts_std(returns, 20)))`
- **gdhs_roe**: Max|IC|=0.0352, MaxS=1.00, MinTO=0.0001
  - `rank(mul(rank(negate(gdhs_change_pct)), rank(yjbb_roe)))`
- **业绩超预期与报表质量复合_5**: Max|IC|=0.0720, MaxS=0.60, MinTO=0.0221
  - `rank(mul(rank(yjbb_roe), rank(negate(ts_std(returns, 20)))))`
- **lowvol_quality_composite**: Max|IC|=0.0672, MaxS=0.71, MinTO=0.0222
  - `rank(zscore(negate(ts_std(returns, 20))) + zscore(yjbb_roe) + zscore(negate(gdhs`
- **股东户数筹码集中度_6**: Max|IC|=0.0668, MaxS=0.92, MinTO=0.1962
  - `rank(mul(rank(negate(gdhs_change_pct)), rank(net_mf_vol)))`
- **roe_stability**: Max|IC|=0.0600, MaxS=0.71, MinTO=0.0001
  - `rank(mul(rank(yjbb_roe), rank(negate(ts_std(yjbb_roe, 4)))))`
- **roe_lowvol_indneutral**: Max|IC|=0.0586, MaxS=0.43, MinTO=0.0258
  - `indneutralize(rank(mul(rank(yjbb_roe), rank(negate(ts_std(returns, 20))))), indu`
- **股东户数筹码集中度_3**: Max|IC|=0.0579, MaxS=0.67, MinTO=0.0214
  - `rank(mul(rank(negate(gdhs_change_pct)), rank(negate(ts_std(returns, 20)))))`
- **repurchase_ratio**: Max|IC|=0.0564, MaxS=0.88, MinTO=0.0058
  - `rank(repurchase_amount / market_cap)`
- **repurchase_momentum**: Max|IC|=0.0494, MaxS=-0.64, MinTO=0.0496
  - `rank(mul(rank(repurchase_amount), rank(ts_mean(returns, 20))))`
- **revenue_growth_lowvol**: Max|IC|=0.0491, MaxS=0.90, MinTO=0.0242
  - `rank(mul(rank(yjbb_revenue_yoy), rank(negate(ts_std(returns, 20)))))`
- **vol_ratio_moneyflow**: Max|IC|=0.0450, MaxS=0.57, MinTO=0.3042
  - `rank(mul(rank(negate(ts_std(returns, 5) / ts_std(returns, 20))), rank(net_mf_vol`
- **创新高与回购信号_5**: Max|IC|=0.0437, MaxS=0.71, MinTO=0.0352
  - `rank(mul(rank(repurchase_shares), rank(negate(ts_std(returns, 10)))))`
- **roe_repurchase**: Max|IC|=0.0413, MaxS=0.40, MinTO=0.0001
  - `rank(mul(rank(yjbb_roe), rank(repurchase_amount)))`
- **龙虎榜机构资金深度_2**: Max|IC|=0.0387, MaxS=0.48, MinTO=0.0001
  - `rank(lhb_stat_inst_sell)`
- **创新高与回购信号_4**: Max|IC|=0.0298, MaxS=0.05, MinTO=0.0001
  - `rank(repurchase_shares)`
- **repurchase_indneutral**: Max|IC|=0.0284, MaxS=0.15, MinTO=0.0001
  - `indneutralize(rank(repurchase_amount), industry)`
- **roe_momentum**: Max|IC|=0.0275, MaxS=0.31, MinTO=0.0480
  - `rank(mul(rank(yjbb_roe), rank(ts_mean(returns, 20))))`
- **gdhs_repurchase**: Max|IC|=0.0260, MaxS=0.14, MinTO=0.0001
  - `rank(mul(rank(negate(gdhs_change_pct)), rank(repurchase_amount)))`
- **gdhs_momentum_filter**: Max|IC|=0.0241, MaxS=-0.01, MinTO=0.0957
  - `rank(mul(rank(negate(gdhs_change_pct)), rank(ts_mean(returns, 5))))`
- **corr_roe_returns**: Max|IC|=0.0221, MaxS=-0.46, MinTO=0.0610
  - `rank(ts_corr(yjbb_roe, returns, 20))`
- **业绩超预期与报表质量复合_3**: Max|IC|=0.0198, MaxS=1.32, MinTO=0.0001
  - `rank(mul(rank(yjbb_gross_margin), rank(yjbb_revenue_yoy)))`
- **quality_composite**: Max|IC|=0.0194, MaxS=1.18, MinTO=0.0001
  - `rank(zscore(yjbb_roe) + zscore(yjbb_gross_margin) + zscore(yjbb_revenue_yoy))`
- **roe_gross_margin**: Max|IC|=0.0155, MaxS=0.65, MinTO=0.0001
  - `rank(zscore(yjbb_roe) + zscore(yjbb_gross_margin))`
- **业绩超预期与报表质量复合_6**: Max|IC|=0.0155, MaxS=0.65, MinTO=0.0001
  - `rank(zscore(yjbb_roe) + zscore(yjbb_gross_margin))`
- **股东户数筹码集中度_4**: Max|IC|=0.0151, MaxS=-0.00, MinTO=0.1587
  - `rank(mul(rank(negate(gdhs_change_pct)), rank(volume_ratio)))`
- **group_zscore_gdhs**: Max|IC|=0.0145, MaxS=1.14, MinTO=0.0001
  - `rank(group_zscore(negate(gdhs_change_pct), industry))`
- **tsrank_returns_20**: Max|IC|=0.0127, MaxS=0.27, MinTO=0.3194
  - `rank(ts_rank(returns, 20))`
- **tsrank_returns_5**: Max|IC|=0.0121, MaxS=0.22, MinTO=0.3076
  - `rank(ts_rank(returns, 5))`
- **股东户数筹码集中度_1**: Max|IC|=0.0100, MaxS=0.43, MinTO=0.0001
  - `rank(negate(gdhs_change_pct))`
- **gdhs_indneutral**: Max|IC|=0.0098, MaxS=0.55, MinTO=0.0002
  - `indneutralize(rank(negate(gdhs_change_pct)), industry)`
- **股东户数筹码集中度_2**: Max|IC|=0.0098, MaxS=0.55, MinTO=0.0002
  - `indneutralize(rank(negate(gdhs_change_pct)), industry)`
- **corr_gdhs_returns**: Max|IC|=0.0095, MaxS=-0.15, MinTO=0.0532
  - `rank(negate(ts_corr(gdhs_change_pct, returns, 20)))`
- **revenue_profit_growth**: Max|IC|=0.0093, MaxS=0.87, MinTO=0.0001
  - `rank(mul(rank(yjbb_revenue_yoy), rank(yjbb_profit_yoy)))`
- **业绩超预期与报表质量复合_7**: Max|IC|=0.0080, MaxS=-0.21, MinTO=0.0002
  - `indneutralize(rank(yjbb_profit_yoy), industry)`

### 主题有效性总结

| 主题 | A+ | A | B | C | 最佳因子 |
|------|----|---|---|---|----------|
| 股东户数筹码集中度 | 3 | 1 | 1 | 2 | gdhs_zscore_composite (|IC|=0.156, S=3.17) |
| 创新高与回购信号 | 0 | 1 | 0 | 3 | 创新高与回购信号_7 (|IC|=0.054, S=1.97) |
| 业绩超预期与报表质量 | 0 | 1 | 2 | 4 | earnings_surprise_roe (|IC|=0.049, S=1.82) |
| 限售解禁冲击与事件驱动 | 0 | 4 | 3 | 1 | restricted_value_mcap (|IC|=0.167, S=1.91) |
| 龙虎榜机构资金深度 | 0 | 4 | 2 | 2 | lhb_inst_lowvol (|IC|=0.072, S=1.20) |
| 涨停封板与炸板信号 | 0 | 0 | 0 | 0 | (all mock-path) |
| 大宗交易与龙虎榜资金复合 | 0 | 0 | 0 | 0 | (all mock-path) |
| 多维度波动率结构 | 0 | 0 | 2 | 3 | vol_of_vol (|IC|=0.056, S=1.23) |

## 风格分布 (更新)

| 风格 | L1 | L2 | L3 | L4 | 新A+ | 新A | 新B | DEPRECATED | 合计 |
|------|----|----|----|----|------|-----|-----|------------|------|
| value | 0 | 0 | 12 | 27 | 0 | 0 | 0 | 0 | 39 |
| momentum | 6 | 0 | 8 | 51 | 0 | 0 | 0 | 3 | 68 |
| quality | 1 | 0 | 17 | 42 | 4 | 10 | 5 | 4 | 83 |
| lowvol | 3 | 0 | 8 | 62 | 0 | 0 | 3 | 3 | 79 |
| size | 0 | 0 | 3 | 33 | 0 | 0 | 0 | 0 | 36 |
| growth | 0 | 0 | 3 | 8 | 0 | 0 | 0 | 0 | 11 |
| tech | 5 | 0 | 25 | 246 | 0 | 0 | 0 | 7 | 283 |
| crossasset | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 2 |
| event | 0 | 0 | 0 | 0 | 0 | 5 | 4 | 0 | 9 |

## 晋升/降级阈值

| 方向 | 条件 |
|------|------|
| L4→L3 | 任一 pool full 评估，Sharpe ≥ 0.3 或 |IC| ≥ 0.02 |
| L3→L2 | 3+ pool 验证，Sharpe ≥ 0.5，跨池 std < 0.3，TO < 0.5 |
| L2→L1 | 60 天 IC half-life > 20，3+ regime 有效，conviction > 0.6 |
| 新发现→L2 | 2+ pool full 评估，Sharpe ≥ 1.5，|IC| ≥ 0.03，TO ≤ 0.70 |
| 新发现→L1 | 4 pool full 评估，Sharpe ≥ 2.0，|IC| ≥ 0.04，TO ≤ 0.70 |
| L1→L2 | IC 连续 20 天衰减或 conviction < 0.3 |
| L2→L3 | 跨池 Sharpe 降至 < 0.3 或 turnover 飙升 |
| L3→L4 | 连续 60 天无 positive 信号或 Sharpe < 0 |
| 任何→DEPRECATED | 确认有害（Sharpe < -0.3）或 IC 持续为负 |

## 后续建议

1. **立即升级**: gdhs_zscore_composite, gdhs_lowvol_smallcap, 股东户数筹码集中度_5 → 进入 L1 生产候选
2. **跨池验证**: 对 A 级因子运行 csi2000 验证（当前正在运行中）
3. **OOS 验证**: 对 A+ 因子运行 2025-2026 OOS 评估
4. **mock-path 因子**: 涨停封板/大宗交易/龙虎榜部分因子因数据稀疏只有 mock 结果，需更多数据
5. **新主题探索**: 基于 event 风格的新因子（restricted系列）表现优异，可继续深挖
6. **复合因子**: zscore 多信号复合（如 gdhs_zscore_composite）表现优于单信号，值得推广
