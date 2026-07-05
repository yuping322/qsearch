# v1 M6_积极Alpha — 因子策略发布

> 发布日期: 2026-06-17
> 策略: M6_积极Alpha
> 回测区间: CSI500 | 2020-04 ~ 2025-12 | 1390个交易日
> 验证状态: ⚠️ 本地回测，MF因子为代理值，需在外部平台验证

---

## 策略概要

**M6_积极Alpha** 是本阶段因子研究的综合最优策略：

- Calmar 0.637 (全策略第一)
- 年化收益 17.57% (全策略第一)
- 最大回撤 -27.56%
- Sharpe 0.883

核心逻辑：**F15(资金流强度)+F7(52周新高)双Alpha引擎驱动，F10(AntiBeta)提供市场中性保护，MF_Composite增强资金流信号。**

## 因子构成

| 因子ID | 名称 | 族 | 权重 | 方向 | 单因子Sharpe |
|-------|------|----|:---:|:---:|:-----------:|
| F15_mf_vol_ratio | 资金流强度 | MoneyFlow | 30% | +1 | 0.645 |
| F7_high_pct_52w | 52周新高 | Momentum | 30% | +1 | 0.501 |
| MF_Composite | 资金流复合信号 | MoneyFlow | 20% | +1 | ≈0.50 |
| F10_anti_beta | AntiBeta | AntiBeta | 20% | +1 | 0.444 |

## 使用方式

### 1. 直接加载 JSON 配置

```python
import json
with open('strategy.json') as f:
    cfg = json.load(f)
# cfg['factors'] 包含因子权重和方向
```

### 2. 在 JoinQuant/BigQuant 上回测

复制 `verify/verify_s9.py` 到平台，填入 MoneyFlow 数据源。

### 3. 因子计算公式

详见 `factors/` 目录下的各因子定义文件。

---

## 依赖数据

| 数据 | 必须 | 获取方式 |
|:----|:---:|:--------|
| OHLCV (close/high/vwap) | ✅ | 所有平台免费 |
| MoneyFlow (大单买入/卖出量) | ✅ | Tushare/BigQuant |
| 选股池: CSI500 | ✅ | 所有平台 |

---

## 与已验证冠军对比

| 指标 | M6_积极Alpha (本版) | S5_低波动率动量 (已验证) |
|:----|:-----------------:|:---------------------:|
| Calmar | **0.637** | 0.510 |
| Sharpe | **0.883** | 0.787 |
| 年化% | **17.57%** | 14.44% |
| MDD% | -27.56% | -28.12% |

> S5 参见同级目录 `S5_低波动率动量_配置.json`，可用 verify_s5.py 验证。
