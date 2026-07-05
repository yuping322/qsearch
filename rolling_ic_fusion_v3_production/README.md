# Rolling IC Factor Fusion — 滚动IC加权因子融合策略 v3

**F7(52周新高) + F15(资金流) + F3(20日低波) + F4(60日低波) + F10(Anti-Beta)**
→ 滚动IC动态加权 → Top50选股 → 每5交易日调仓

## 快速开始

```bash
cd rolling_ic_fusion_v3_production
python run.py
```

预期输出时间: ~15-18秒
结果保存到 `results/` 目录

## 核心逻辑

```
因子池: F7(动量) + F15(资金流) + F3(20日低波) + F4(60日低波) + F10(Anti-Beta)
         ↓
每日截面Rank IC → 30日滚动均值 → positive加权(IC≤0归零) → 指数平滑(α=0.80)
         ↓
复合得分 → Top50选股 → 持有5日 → 波动率/NAV双层风控
```

**区别于等权融合**：因子权重由滚动IC动态决定，有效因子多投、无效因子少投。
不是拍脑袋的比例分配。

## 最佳参数

| 参数 | 值 | 说明 |
|:----|:--:|:-----|
| IC窗口 | 30 | 30日滚动最优 |
| 权重方法 | positive | IC≤0自动归零 |
| 平滑系数 | 0.80 | 稳定性与响应速度平衡 |
| 选股数量 | Top50 | CSI500的~10% |
| 持有期 | 5个交易日 | 非重叠 |
| 双边成本 | 0.30% | 含滑点 |

## 预期结果

| 指标 | 值 |
|:----|:----:|
| Sharpe | 0.60~0.65 |
| 年化收益% | +9~10% |
| 最大回撤% | -14~-16% |
| Calmar | 0.55~0.65 |
| 日胜率 | 53~55% |
| 数据范围 | 2024-03 ~ 2026-06 (2.2年) |

## 项目结构

```
rolling_ic_fusion_v3_production/
├── config.py                 # 全部参数集中管理
├── factor_engine.py          # 5因子计算 (F7/F15/F3/F4/F10)
├── ic_engine.py              # 滚动IC + 权重映射 + 复合得分
├── backtest.py               # 回测引擎 + NAV跟踪 + 业绩评估
├── param_sweep.py            # 参数敏感性扫描
├── run.py                    # 运行入口（支持命令行参数）
├── README.md                 # 本文件
├── docs/
│   ├── research_summary.md   # 调研思路总结
│   └── strategy_profile.md   # 策略画像（场景/风险/实盘）
└── results/                  # 运行结果
```

## 文件说明

| 文件 | 功能 |
|:----|:-----|
| `config.py` | 所有可调参数集中配置 |
| `factor_engine.py` | 5个因子的计算和截面z-score归一化 |
| `ic_engine.py` | Rank IC计算/滚动IC/权重映射/复合得分 |
| `backtest.py` | 完整回测流程/风控/NAV/业绩评估 |
| `run.py` | 数据加载→因子计算→回测→输出 |
| `param_sweep.py` | 参数敏感性扫描（IC窗口/平滑/权重方法/因子子集） |

## 依赖

```bash
pip install pandas numpy scipy pyarrow
```

数据为本地parquet文件，路径在 `config.py` 中配置:
- `data/stocks/` — OHLCV日线
- `data/tushare/moneyflow/` — 资金流
- `data/universe/csi500_2026-06.txt` — 股票池

## 参数调优

```bash
# 修改 config.py 中的对应变量
IC_WINDOW = 30        # 30/40/45/60
WEIGHT_METHOD = "positive"  # positive/softmax
SMOOTH_ALPHA = 0.80    # 0.60/0.70/0.80/0.90
TOP_N = 50            # 选股数量
COST = 0.0015         # 单边成本
```

## 结果输出

运行完成后 `results/` 目录包含:

| 文件 | 格式 | 内容 |
|:----|:----|:-----|
| `metrics.json` | JSON | 完整回测指标（Sharpe/年化/MDD/IC统计/逐年分解） |
| `nav.csv` | CSV | 每日策略NAV和基准NAV |
| `trade_records.json` | JSON | 每期交易记录（入场/出场/股票数/仓位） |
| `weight_evolution.json` | JSON | 因子权重变化历史 |

## 注意事项

1. **跑输基准**：本策略2024-2025跑输CSI500，2026跑赢。适合追求稳健，不适合追求指数超额
2. **数据覆盖**：资金流从2023年底起，仅~600天，IC统计有小样本偏差
3. **成本敏感**：双边0.30%年化换手费约5.4%，需低佣金PB
4. **F15悖论**：F15的IC统计≈0，但去掉后策略Sharpe从0.633暴跌到0.185
5. **因子冗余**：F3/F4相关系数0.96，F10与F3/F4相关系数0.81，5因子≈2.5独立信号

## 策略来源

本策略源自 QSearch 全历史调研（11个分支，50+版本，1095个有效因子）的精炼成果。
核心因子来自MoneyFlow家族(F15)和动量家族(F7) + 低波防御家族(F3/F4/F10)。
