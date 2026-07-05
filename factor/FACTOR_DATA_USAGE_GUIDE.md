# 因子数据复用指南

> 最后的结论：直接使用 `/factor/releases/v2_20260621_最优组合全面分析/daily_data/` 下的文件即可。
> 该目录是**标准化发布归档**，每次发布一个新文件夹（v1, v2, ...），不会重复。

---

## 快速开始

```python
# 在你的项目中直接加载因子数据
import pandas as pd

# 12个单因子的日收益率（1450天）
factors = pd.read_csv('factor/releases/v2_20260621_最优组合全面分析/daily_data/FACTOR_DAILY_RETURNS.csv',
                      index_col=0, parse_dates=True)

# 35个组合策略的日收益率（1395天）
strategies = pd.read_csv('factor/releases/v2_20260621_最优组合全面分析/daily_data/STRATEGY_DAILY_RETURNS.csv',
                         index_col=0, parse_dates=True)

# 所有因子/策略的绩效统计排名
benchmark = pd.read_csv('factor/releases/v2_20260621_最优组合全面分析/daily_data/FACTOR_BENCHMARK.csv')

# Top3最优策略
top3 = pd.read_csv('factor/releases/v2_20260621_最优组合全面分析/daily_data/TOP3_STRATEGY_RETURNS.csv',
                   index_col=0, parse_dates=True)
```

## 数据来源

| 数据源 | 本地回测 | 已验证 | Sharpe范围 |
|:------|:-------:|:-----:|:---------:|
| OHLCV (量价) | ✅ 12个因子 | ✅ 2020-04~2025-12 | 0.10~0.62 |
| MoneyFlow (资金流) | ✅ 代理值 | ✅ 需外平台验证 | 0.31~0.55 |
| MarginTrade (融资融券) | ✅ 代理值 | ✅ 需外平台验证 | 0.26~0.36 |

## 各因子计算公式 (可在任何平台直接使用)

| 因子 | 名称 | 公式 | 数据 |
|:----|:----|:----|:----|
| F1 | 5日动量 | `close.pct_change(5)` | close |
| F2 | 10日动量 | `close.pct_change(10)` | close |
| F3 | 20日低波动(空) | `-close.pct_change().rolling(20).std()` | close |
| F4 | VWAP偏离 | `vwap / close` | vwap, close |
| F5 | 20日ZScore | `(close - ma20) / std20` | close |
| F7 | 52周新高 | `close / high.rolling(252).max()` | close, high |
| F10 | AntiBeta | `-cov(ret,bench,60)/var(bench,60)` | ret, bench |
| F15 | 资金流强度 | `abs(net_mf)/(buy_lg+sell_lg)` | mf数据 |

## 最优策略配置

### 激进收益 (首选): M6_积极Alpha
| 因子 | 权重 | Sharpe | MDD% |
|:----|:---:|:-----:|:----:|
| F15 资金流强度 | 30% | 0.645 | -36.3 |
| F7 52周新高 | 30% | 0.501 | -50.9 |
| F10 AntiBeta | 20% | 0.444 | -37.6 |
| MF_Composite 资金流复合 | 20% | ~0.55 | ~-35.0 |
| **合计** | **100%** | **0.883** | **-27.56** |

### 低回撤优先: M2_S9极致低回撤
| 因子 | 权重 | MDD% |
|:----|:---:|:----:|
| F15 资金流强度 | 25% | -36.3 |
| F3 20日低波动(空) | 25% | -28.7 |
| F7 52周新高 | 20% | -50.9 |
| F10 AntiBeta | 15% | -37.6 |
| MF_Composite | 15% | -30.8 |
| **合计** | **100%** | **-25.43** |

---

## 跨平台验证路径

| 阶段 | 数据源 | 目标Sharpe | 难度 |
|:----|:------|:---------:|:---:|
| 今日 | OHLCV (S8/S5) | 0.7+ | ⭐ |
| 本周 | +MoneyFlow (M6) | 0.9+ | ⭐⭐ |
| 中期 | +LHB+GDHS (TLS3) | 1.5~2.5 | ⭐⭐⭐⭐ |
| 长期 | +ESG+HSGT (完整) | 2~4 | ⭐⭐⭐⭐⭐ |

> **详见**: FACTOR_INVENTORY.md | releases/v2_20260621_最优组合全面分析/ | 因子验证目录.md
