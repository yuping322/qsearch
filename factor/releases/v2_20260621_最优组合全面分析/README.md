# v2 最优组合全面分析

> 发布日期: 2026-06-21
> 本版为对全部因子研究结果的全面总结、分析、归档

---

## 目录结构

```
v2_20260621_最优组合全面分析/
  README.md           # 本文件 - 发布说明
  strategy.json       # M6_积极Alpha 最优策略配置
  factors/            # 因子定义文件 (单因子详情)
    F15_mf_vol_ratio.json
    F7_high_pct_52w.json
    F10_anti_beta.json
    MF_Composite.json
  daily_data/         # 日级因子数据 (可直接加载使用)
    FACTOR_DAILY_RETURNS.csv     # 12个单因子日收益率
    STRATEGY_DAILY_RETURNS.csv   # 35个策略日收益率
    FACTOR_BENCHMARK.csv         # 因子/策略绩效统计
    TOP3_STRATEGY_RETURNS.csv    # Top3策略日收益率
    README.md                   # 数据说明
  verify/             # 验证脚本
```

## 发布内容

| 项目 | 值 | 说明 |
|:----|:---|:-----|
| 最优策略 | **M6_积极Alpha** | Calmar=0.637, Sharpe=0.883, AnnRet=17.57% |
| 次优策略1 | **M2_S9极致低回撤** | Calmar=0.604, Sharpe=0.831, MDD=-25.43% |
| 次优策略2 | **M3_双MF引擎** | Calmar=0.589, Sharpe=0.814, MDD=-25.82% |
| 成熟参考 | **S5_低波动率动量** | Calmar=0.51, Sharpe=0.787, 经多版本验证 |
| 数据周期 | 2020-04 ~ 2025-12 | 1390+交易日 |
| 选股池 | CSI500 | Top 10%做多 |
| 换手率 | 每5个交易日 | 年化约50次 |

## 最优组合策略 (M6_积极Alpha)

| 因子 | 权重 | 族 | 单因子Sharpe | 角色 |
|:----|:---:|:--:|:----------:|:----|
| F15 资金流强度 | 30% | MoneyFlow | 0.645 | 最强Alpha引擎 |
| F7 52周新高 | 30% | Momentum | 0.501 | 趋势增强 |
| F10 AntiBeta | 20% | AntiBeta | 0.444 | 市场中性保护 |
| MF_Composite | 20% | MoneyFlow | ~0.55 | 资金流复合增强 |

## 低回撤方案 (M2_S9极致低回撤)

如需更低回撤优先:
| 因子 | 权重 | 族 | 单因子MDD | 角色 |
|:----|:---:|:--:|:--------:|:----|
| F15 资金流强度 | 25% | MoneyFlow | -36.3% | 主Alpha |
| F3 20日低波动(空)| 25% | LowVol | -28.7% | 回撤保护底座 |
| F7 52周新高 | 20% | Momentum | -50.9% | 趋势主攻 |
| F10 AntiBeta | 15% | AntiBeta | -37.6% | 贝塔中性 |
| MF_Composite | 15% | MoneyFlow | -30.8% | Alpha增强 |

## 纯OHLCV方案 (无资金流数据时)

| 因子 | 权重 | 族 | 单因子Sharpe | 角色 |
|:----|:---:|:--:|:----------:|:----|
| F7 52周新高 | 25% | Momentum | 0.501 | 主Alpha |
| F3 20日低波动(空)| 25% | LowVol | 0.285 | 回撤保护 |
| F5 VWAP偏离 | 20% | Technical | 0.394 | 稳定信号 |
| F10 AntiBeta | 15% | AntiBeta | 0.444 | 贝塔中性 |
| F2 10日动量 | 15% | Momentum | 0.279 | 趋势 |

---

> **复用方式**: 把 daily_data/ 目录下的 CSV 复制到其他项目中直接加载即可。
> **确认**: /factor/releases/v2_20260621_最优组合全面分析/daily_data/ 下的文件就是可复用的。
> **平台**: JoinQuant/BigQuant/RiceQuant 上使用 factors/*.json 中的公式 + verify/*.py 脚本。
