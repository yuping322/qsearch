# 因子分层管理 — 评估报告

生成时间: 2026-06-14

## 当前分层分布

| 层级 | 数量 | Sharpe均值 | IC均值 | 半衰期均值 | 跨池Sharpe均值 | 跨池覆盖率 |
|------|------|-----------|--------|-----------|---------------|-----------|
| L1 (生产) | 15 | 2.165 | 0.1175 | 85.2d | 1.957 | 100% 3池+ |
| L2 (候选) | 40 | 1.812 | 0.0937 | 11.0d | 1.651 | 100% 3池+ |
| L3 (观察) | 196 | 4.462 | 0.1827 | 0.0d | 4.462 | 98.5% 3池+ |
| L4 (库存) | 314 | 0.076 | 0.0009 | 2.6d | 0.016 | 28% 3池+ |
| DEPRECATED | 82 | -7.007 | -0.2080 | 4.6d | -8.194 | 93.9% 3池+ |
| **总计** | **647** | | | | | |

## 日常计算量

- 当前：L1(15) + L2(40) = **55 个核心因子**（原方案目标 L1+L2 ~ 200）
- 对比改造前：~1500+ 全部计算 → 节省 **96%** 计算量

## L1 生产因子（15个）

| 因子 | 风格 | Sharpe | 半衰期 | 跨池Sharpe | 信号 |
|------|------|--------|--------|-----------|------|
| tanh_normalized_vol | tech | 4.17 | 42d | 3.865 | hl=42d conv=0.97 |
| downside_vol_ratio | lowvol | 3.69 | 42d | 3.376 | hl=42d conv=0.94 |
| log_return_20 | momentum | 3.27 | 42d | 2.994 | hl=42d conv=0.92 |
| return_20d_momentum | momentum | 3.21 | 42d | 2.946 | hl=42d conv=0.90 |
| basic_momentum_raw_20d | momentum | 2.83 | 365d | 2.708 | hl=365d conv=0.90 |
| power_03_momentum | momentum | 2.83 | 42d | 2.706 | hl=42d conv=0.88 |
| fund_momentum_proxy | composite | 2.81 | 42d | 2.626 | hl=42d conv=0.90 |
| basic_momentum_60d | momentum | 2.60 | 365d | 2.447 | hl=365d conv=0.83 |
| low_52w_effect | tech | 1.78 | 42d | 1.572 | hl=42d conv=0.72 |
| dispersion_trade_proxy | tech | 1.00 | 42d | 0.827 | hl=42d conv=0.66 |
| limit_pressure_refined | tech | 1.07 | 42d | 0.803 | hl=42d conv=0.69 |
| macd_ema_hybrid | tech | 0.78 | 42d | 0.666 | hl=42d conv=0.67 |
| turnover_volume_ratio | tech | 0.87 | 42d | 0.654 | hl=42d conv=0.72 |
| efficiency_ratio_20 | tech | 0.88 | 42d | 0.637 | hl=42d conv=0.72 |
| vol_of_vol_20 | lowvol | 0.71 | 42d | 0.534 | hl=42d conv=0.61 |

## 风格 × 层级分布

| 风格 | L1 | L2 | L3 | L4 | DEPRECATED |
|------|----|----|----|----|-----------|
| momentum | 4 | 8 | 12 | 21 | 6 |
| tech | 8 | 5 | 63 | 41 | 12 |
| lowvol | 3 | 0 | 20 | 7 | 2 |
| composite | 0 | 26 | 92 | 169 | 60 |
| crossasset | 0 | 0 | 2 | 5 | 1 |
| growth | 0 | 0 | 0 | 17 | 0 |
| moneyflow | 0 | 0 | 0 | 8 | 0 |
| quality | 0 | 0 | 6 | 33 | 1 |
| size | 0 | 0 | 0 | 3 | 0 |
| value | 0 | 1 | 1 | 10 | 0 |

## 已修复的关键 Bug

1. **修复 rebuild_tiers.py**: 改用 `max(hl_data.conviction, fallback_conviction)` 而非阈值判断，避免 DailyRanker 的低质量 conviction_score (max ~0.3) 阻挡因子晋升
2. **修复 _tier_pipeline.py validate_candidate()**: 同样改用 `max()`, 并在 L1 demotion 检查中增加 fallback conviction, 防止 L1 因子因 DailyRanker 低质量数据被误降级
3. **L1 demotion 保护**: 当 DailyRanker conviction 数据均匀偏低(< 0.5)时，自动使用 IC 序列的 fallback conviction，避免 false positive 降级

## 运营建议

- **每日**: 检查 L1/L2 因子 IC 衰减趋势（已有 daily routine）
- **每周**: 批量评估 L4 库存因子（每次 50-100 个），已有 weekly routine
- **每月**: 全面重新评估 L2 因子跨池验证，清理连续 60 天无信号因子
- **下次优化**: 调整 `_compute_fallback_half_life()` 使用更稳健的 half-life 估计（当前基于 IC 序列 lag-1 自相关，对所有因子输出 ~0.9-1.2，不够区分度）
