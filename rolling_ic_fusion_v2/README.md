# Rolling IC Factor Fusion — 滚动IC加权因子融合策略

F7(52周新高) + F15(资金流) + F3(20日低波) + F4(60日低波) + F10(Anti-Beta)
→ 滚动IC动态加权 → Top50选股 → 每5个交易日调仓

**最佳结果**：Sharpe **0.633** | 年化 **+9.85%** | MDD **-15.33%** | Calmar **0.643**

---

## 快速开始

```bash
pip install pandas numpy scipy pyarrow

cd rolling_ic_fusion_v2
python run.py
```

预期输出：~15-18秒后，控制台显示回测指标，结果保存到 `results/` 目录。

---

## 项目结构

```
rolling_ic_fusion_v2/
├── config.py              # 全部参数集中管理
├── factor_engine.py       # F7/F15/F3/F4/F10 因子计算
├── ic_engine.py           # 滚动IC计算 + 权重映射
├── backtest.py            # 回测引擎 + NAV跟踪 + 业绩评估
├── run.py                 # 运行入口，数据加载→因子计算→回测
├── param_sweep.py         # 参数敏感性扫描
├── param_sweep_v2.py      # 增强版参数扫描（因子子集+平滑系数）
├── README.md              # 本文件
├── docs/
│   ├── research_summary.md    # 调研总结文档（设计思路+详细结果）
│   └── strategy_profile.md    # 策略画像（适用场景+风险+实盘注意）
└── results/
    ├── metrics.json           # 回测指标（最新最佳）
    ├── nav.csv                # 每日NAV序列
    ├── param_sweep.json       # 参数扫描结果（旧版）
    ├── param_sweep_v2.json    # 参数扫描结果（新版，含因子子集）
    ├── weight_evolution.json  # 因子权重变化历史
    └── trade_records.json     # 交易记录
```

---

## 依赖

```bash
pip install pandas numpy scipy pyarrow
```

数据为本地parquet文件，路径在 `config.py` 中配置：
- `data/stocks/` — OHLCV日线
- `data/tushare/moneyflow/` — 资金流数据
- `data/universe/csi500_2026-06.txt` — 股票池

---

## 策略逻辑

```
每日截面Rank IC → 30日滚动均值 → positive加权(IC≤0归零) → 平滑(α=0.80)
    ↓
复合得分 → Top50选股 → 持有5日 → 波动率/NAV风控
```

**核心思路**：让IC（信息系数）动态决定每个因子当前的有效性。有效因子多投、无效因子少投。不是等权也不是固定比例。

---

## 参数调优

| 参数 | 建议值 | 说明 |
|:----|:-----:|:-----|
| IC_WINDOW | 30 | 30日滚动最优（vs 20/40/45/60） |
| WEIGHT_METHOD | positive | IC≤0自动归零 |
| SMOOTH_ALPHA | 0.80 | 0.80最优（vs 0.60/0.70/0.90） |
| TOP_N | 50 | CSI500约500只，选Top10% |
| COST | 0.0015 | 双边0.30%（需根据实际佣金调整） |

修改 `config.py` 中的对应变量即可。

---

## 预期结果

| 指标 | 值 |
|:----|:----:|
| Sharpe | 0.60~0.65 |
| 年化收益 | +9~10% |
| 最大回撤 | -14~16% |
| Calmar | 0.55~0.65 |
| 日胜率 | 53~55% |
| 数据范围 | 2024-03 ~ 2026-06 (2.2年) |

---

## 回测结果（2024-03 ~ 2026-06）

```
年化收益:   +9.85%
基准收益:   +20.59%
Sharpe:     0.633
最大回撤:   -15.33%
Calmar:     0.643
日胜率:     54.1%

逐年:
  2024: Sharpe=0.744  年化+14.42%
  2025: Sharpe=0.357  年化+4.81%
  2026: Sharpe=0.890  年化+17.89%
```

---

## 注意事项

1. **本策略跑输CSI500基准**（2026除外）。适合追求稳健替代理财的配置，不适合追求指数超额的投资者。
2. **资金流数据覆盖短**（2023年底起），仅支持~600天的IC计算。IC统计可能存在小样本偏差。
3. **成本敏感**：双边0.30%成本下年化换手费用约5.4%。实际佣金需要确认。
4. **F15资金流因子在5日框架下IC接近0**。该因子的有效性和现有文献结论不一致，建议持续监控。

---

## 许可

QSearch 量化因子研究项目的一部分。内部使用。
