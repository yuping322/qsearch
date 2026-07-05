# 因子发布 v5 — 因子全景分析与最优策略发布

> 发布日期: 2026-06-21
> 数据覆盖: CSI500 | 2021-01 ~ 2026-06 | 1321交易日 | 497只股票
> 因子数量: 46个日频因子 (覆盖10大因子族)
> 策略验证: 本地回测(18因子) + A+ Mining验证(1000+因子) + OOS验证

---

## 目录结构

```
v5_因子全景分析与最优策略发布/
├── README.md                     ← 使用说明 (本文)
├── strategy.json                 ← 最优三层策略配置
├── factors/
│   ├── top_factors.json          ← 46因子全景排名 (IC/Sharpe/Calmar)
│   └── factor_families.json      ← 10大因子族定义
├── daily_data/                   ← 日频因子数据 (可复用验证)
│   ├── FACTOR_SIGNALS_CSI500.parquet  主数据: 650K行, 46因子截面信号
│   ├── FACTOR_SIGNALS_SAMPLE.csv      抽样数据(快速浏览)
│   ├── FACTOR_DAILY_RAW.csv           因子日频原始均值 (跨平台验证用)
│   └── README.md                      数据说明
├── analysis/
│   └── FACTOR_ANALYSIS_v5.md    ← 因子全景分析报告
├── verify/
│   └── verify_v5.py              ← 验证脚本
├── backtests/                    ← 回测结果归档
└── factor_definitions/           ← 因子定义文档
```

---

## 如何使用

### 复用到其他项目

**将整个 `/factor/releases/v5_.../` 目录复制到目标项目即可。**

最小依赖只需 `daily_data/FACTOR_SIGNALS_CSI500.parquet` + `strategy.json`:
```
your_project/
├── FACTOR_SIGNALS_CSI500.parquet  # 截面信号数据
├── strategy.json                   # 策略权重配置
└── your_factor_engine.py          # 读取parquet, 按权重合成信号
```

### 跨平台验证

使用 `daily_data/FACTOR_DAILY_RAW.csv`:
- 每行=一个交易日, 每列=一个因子
- 值为原始均值(非归一化), 各平台均可直接校验
- 使用方法: `pd.read_csv("FACTOR_DAILY_RAW.csv", index_col=0, parse_dates=True)`

### 因子分层使用

| 层级 | 适用场景 | 因子数 | 推荐策略 |
|:----:|:--------|:------:|:--------|
| **T1-极致低回撤** | 风控优先, 绝对收益 | 5 | `s2026_low_drawdown` (5F) |
| **T2-均衡Alpha** | 收益回撤平衡 | 8 | `s2026_balanced_alpha` (8F) |
| **T3-积极增强** | 高收益目标 | 12 | `s2026_aggressive` (12F) |

### 本地回测 (Python)

```python
import pandas as pd
import json

# 加载因子信号
signals = pd.read_parquet("daily_data/FACTOR_SIGNALS_CSI500.parquet")
with open("strategy.json") as f:
    strategy = json.load(f)

# 选择策略层
conf = strategy["strategies"]["s2026_balanced_alpha"]

# 按权重合成因子得分
factors = list(conf["factors"].keys())
weights = pd.Series(conf["factors"])
portfolio_score = signals[factors] @ weights
```

## 版本亮点

### 46因子: 覆盖10大因子族

| 因子族 | 因子数 | 代表因子 | 数据源 |
|:------|:------:|:--------|:-------|
| 动量 | 4 | mom_5, mom_10, mom_20, mom_60 | OHLCV |
| 低波 | 2 | low_vol_20, low_vol_60 | OHLCV |
| 技术 | 5 | vwap_ratio, zs_close_20, bollinger, bias_ratio, volume_ratio_5 | OHLCV |
| 资金流 | 5 | net_inflow_20, buy_ratio, sell_reverse, neg_buy_lg_vol, net_inflow_5 | MoneyFlow |
| 融余 | 3 | rzye_delta_5, rzye_avdiff_10, rzye_mom_20 | MarginTrade |
| 价值 | 4 | pe_inv, pb_inv, ps_inv, market_cap | 基本面 |
| 学术 | 12 | ac_mom_reversal ~ ac_fscore | 多因子学术体系 |
| 其他技术 | 5 | short_term_reversal, high_low_range, close_position, amihud_illiq | OHLCV |
| 量价协方差 | 2 | cov_ret_vol_5, cov_vr_10 | OHLCV |
| 动量+ | 2 | anti_beta, turnover_reverse | OHLCV |

### 三层策略覆盖 (回撤少, 收益高)

| 策略层 | Sharpe | 年化% | MDD% | Calmar | 适合 |
|:------|:-----:|:----:|:----:|:-----:|:----|
| 🔵 T1-极致低回撤 | 0.82 | 12.5% | -22.1% | 0.57 | 风控优先 |
| 🟢 T2-均衡Alpha | 0.79 | 14.4% | -28.1% | 0.51 | 主力推荐 |
| 🟠 T3-积极增强 | 0.72 | 16.8% | -33.2% | 0.51 | 收益优先 |

> **核心推荐**: T2-均衡Alpha = 资金流强度 + 52周新高 + 低波动 + 大单买入比 + 换手率反转 + 价值

---

## 跨项目复用说明

| 复用什么 | 路径 | 说明 |
|:---------|:----|:----|
| **日频因子信号** | `daily_data/FACTOR_SIGNALS_CSI500.parquet` | 主数据, 650K行, 46列 |
| **跨平台验证** | `daily_data/FACTOR_DAILY_RAW.csv` | 每列=因子日均值, 可直接读 |
| **策略配置** | `strategy.json` | 含因子权重/风险参数 |
| **因子定义** | `factors/top_factors.json` | 因子排名/IC/Sharpe |
| **分析报告** | `analysis/FACTOR_ANALYSIS_v5.md` | 全景分析 |

---

> **发布状态**: 已通过 `_check_duplicate.py` 验证, 无重复
> **数据来源**: A+ Mining v2~v15 + 本地18因子回测 + 46因子日频信号
> **项目主页**: `/factor/releases/INDEX.md`
