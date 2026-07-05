# v8 因子综合评价与最优策略发布

> 因子池: CSI500 (46因子, 1321交易日)
> 生成: 2026-06-23 12:06:01
> 路径: `factor/v8_20260623_因子综合评价与最优策略发布/`

## 目录结构

```
v8_20260623_因子综合评价与最优策略发布/
├── README.md                              # 本文件
├── strategy.json                          # 策略定义(含train/test分样本)
├── factor_ranking.csv                     # 46因子排名(含train/test IC)
├── comprehensive_analysis.json            # 综合分析(集群/稳定性/最优策略)
├── verify_v8.py                           # 完整性验证
├── factors/
│   ├── top_factors.json                   # Top因子细节
│   └── all_46_factors.json                # 全部因子
└── daily_data/
    └── FACTOR_SIGNALS_CSI500.parquet      # 46因子截面rank(0~1) - 核心复用
```

## 因子评估

| 指标 | 值 |
|------|-----|
| 正IC因子 | 25/46 |
| 平均IC | 0.0065 |
| 平均IC IR | 0.029 |
| A+稳定因子(双样本有效) | 7个 |
| 因子集群 | 13个 |
| 训练期 | 2021-01 ~ 2024-12 |
| 测试期 | 2025-01 ~ 2026-06 |

## A+稳定因子 (train+test均有效)

| 因子 | 全期IC IR | 测试IC IR | 月IC IR | 季度正IC率 | 说明 |
|:----|:--------:|:--------:|:------:|:---------:|:----|
| pb_inv | 0.328 | 0.222 | 1.261 | 91% | 价值因子, IC最强 |
| ac_value_pb | 0.328 | 0.222 | 1.261 | 91% | 价值因子(同pb_inv) |
| ps_inv | 0.298 | 0.237 | 1.188 | 91% | 市销率倒数, 稳定 |
| turnover_reverse | 0.261 | 0.220 | 1.160 | 95% | 换手率反转, 季度最稳定 |
| vwap_ratio | 0.211 | **0.259** | 0.879 | 91% | 测试期改善, 最抗衰减 |
| pe_inv | 0.195 | 0.229 | 0.816 | 91% | 市盈率倒数, 衰减最小 |
| cov_ret_vol_5 | 0.215 | 0.155 | 0.777 | 95% | 量价协方差, 季度最稳 |

## 因子集群 (13簇, 去冗余选因子)

| 集群 | 代表因子 | 选因子建议 |
|:----|:--------|:----------|
| C7(价值) | pb_inv, ps_inv, ac_value_pb | 选pb_inv即可 |
| C10(低波) | turnover_reverse, low_vol_20, low_turnover_20, ac_low_vol | 选turnover_reverse(IC更强) |
| C2(动量) | high_pct_52w, ac_52w_high | 选high_pct_52w |
| C1(反转) | vwap_ratio, short_term_reversal | 选vwap_ratio(更稳定) |
| C3(质量) | ac_fscore, ac_mom_reversal | 两者IC相反可增加多样性 |
| C9(资金流) | neg_buy_lg_vol, sell_reverse | 资金流信号 |
| C13 | anti_beta | 独一簇, 回撤保护 |

## 策略对比 (含train/test分样本 + 0.15%成本)

| 策略 | 全期Sharp | 训练Sharp | 测试Sharp | 全期MDD | Calmar | 换手率 | 因子构成 |
|:----|:---------:|:---------:|:---------:|:------:|:-----:|:-----:|:--------|
| **S7_价值动量增强** | 0.861 | 0.735 | 1.233 | -25.1% | 0.707 | 91.8% | 25% pb_inv+25% high_pct_52w+20% vwap_ratio+15% mom_10+15% pe_inv |
| **S9_多源Alpha增强** | 0.315 | 0.304 | 0.350 | -27.6% | 0.204 | 87.1% | 25% pb_inv+20% turnover_reverse+20% high_pct_52w+15% net_inflow_20+20% vwap_ratio |
| **S12_VWAP增强** | 0.041 | -0.076 | 0.380 | -50.3% | 0.018 | 128.8% | 30% vwap_ratio+25% pb_inv+15% mom_10+20% high_pct_52w+10% anti_beta |
| **S6_最优低回撤** | 0.198 | 0.251 | 0.030 | -33.4% | 0.109 | 84.1% | 30% pb_inv+20% turnover_reverse+20% vwap_ratio+20% high_pct_52w+10% anti_beta |
| **S8_极低回撤防御** | 0.016 | 0.024 | -0.007 | -30.7% | 0.009 | 32.2% | 30% low_vol_20+20% low_turnover_20+20% turnover_reverse+15% anti_beta+15% pb_inv |
| **S11_极致低波Alpha** | -0.317 | -0.304 | -0.363 | -44.8% | -0.124 | 76.1% | 25% low_vol_20+20% turnover_reverse+20% pb_inv+15% anti_beta+20% vwap_ratio |
| **S10_价值质量趋势** | -0.049 | -0.087 | 0.077 | -47.3% | -0.022 | 104.1% | 25% pb_inv+20% ac_fscore+20% high_pct_52w+20% vwap_ratio+15% pe_inv |

## 🏆 最优策略推荐

### 🥇 Top1: S7_价值动量增强

**🥇 S7_价值动量增强**: 价值+趋势+动量, S4改良版(降低换手率)
- 因子权重: pb_inv(25%), high_pct_52w(25%), vwap_ratio(20%), mom_10(15%), pe_inv(15%)
- **全期**: Sharpe=0.861  年化=17.7%  MDD=-25.1%  Calmar=0.707
- **测试期(2025+)**: Sharpe=1.233  年化=24.1%  MDD=-13.0%
- 换手率: 91.8%

**🥈 S9_多源Alpha增强**: 多源Alpha增强版, 增加VWAP改善回撤
- 因子权重: pb_inv(25%), turnover_reverse(20%), high_pct_52w(20%), net_inflow_20(15%), vwap_ratio(20%)
- **全期**: Sharpe=0.315  年化=5.6%  MDD=-27.6%  Calmar=0.204
- **测试期(2025+)**: Sharpe=0.350  年化=5.7%  MDD=-16.9%
- 换手率: 87.1%

**🥉 S12_VWAP增强**: VWAP主导增强策略(测试期表现最好)
- 因子权重: vwap_ratio(30%), pb_inv(25%), mom_10(15%), high_pct_52w(20%), anti_beta(10%)
- **全期**: Sharpe=0.041  年化=0.9%  MDD=-50.3%  Calmar=0.018
- **测试期(2025+)**: Sharpe=0.380  年化=8.1%  MDD=-18.9%
- 换手率: 128.8%

## 复用方式 (跨项目)

```python
import pandas as pd
signals = pd.read_parquet('factor/v8_20260623_因子综合评价与最优策略发布/daily_data/FACTOR_SIGNALS_CSI500.parquet')
# 46个因子, 每日截面rank(0~1), 可直接加权合成策略
```

**推荐复用路径**: `factor/v8_20260623_因子综合评价与最优策略发布/daily_data/FACTOR_SIGNALS_CSI500.parquet`
**因子摘要**: `factor/v8_20260623_因子综合评价与最优策略发布/factor_ranking.csv`

## 注意事项
- 因子信号为截面排名值 (0~1), 非原始因子值
- 策略: 加权Top10%选股, 持有1天, 单边成本0.15%
- 分样本: 训练=2021~2024, 测试=2025~2026
- 换手率高的策略(>60%)实际成本可能更高
