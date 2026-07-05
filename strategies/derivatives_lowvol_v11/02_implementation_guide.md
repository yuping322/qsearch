# Derivatives Low-Vol v11 — 实施指南

## 一、环境依赖

### 1.1 Python环境

```
Python >= 3.9
pandas >= 1.5
numpy >= 1.23
scipy >= 1.9        # 统计检验
pyarrow >= 10       # Parquet读写
```

可选:
```
tushare              # 实时数据获取 (token需配置)
```

### 1.2 数据依赖

| 文件 | 路径 | 说明 |
|------|------|------|
| daily_factors_v11_csi500.csv | output/ | v11因子数据 (1321个交易日, 497只股票) |
| stock_returns_v9.parquet | output/ | 个股收益率 (含fwd_ret_5) |
| index_data.parquet | data/cross_asset/ | 指数价格 (CSI500) |
| stock_names.parquet | data/ | 股票名称缓存 (可选) |

### 1.3 目录结构

```
strategies/derivatives_lowvol_v11/
├── 01_research_summary.md        # 研究总结
├── 02_implementation_guide.md     # 本文件: 实施指南
├── 03_risk_and_limitations.md     # 风险与限制
├── README.md                      # 快速入口
├── code/
│   ├── __init__.py
│   ├── utils.py                   # 工具函数
│   ├── factor_pipeline.py         # 因子加载/排序
│   ├── portfolio_construction.py  # 组合构建/风控
│   ├── performance_engine.py      # 回测/评估
│   └── run_weekly_selection.py    # 主入口
├── config/
│   └── strategy.yaml              # 策略配置
├── results/                       # 输出目录
│   ├── v11_strategy_weekly.parquet  # 回测结果
│   ├── v11_strategy_stats.json      # 统计指标
│   └── weekly_picks_*.csv          # 每周选股
└── scripts/
    └── create_results.py          # 结果生成脚本
```

---

## 二、运行流程

### 2.1 查看最新选股

```bash
cd /Users/yuping/Downloads/git/qsearch

# 方式1: 直接运行模块 (从qsearch根目录)
python3 -m strategies.derivatives_lowvol_v11.code.run_weekly_selection

# 方式2: 指定日期
python3 -m strategies.derivatives_lowvol_v11.code.run_weekly_selection \
    --date 2026-06-18

# 方式3: 指定选股数量
python3 -m strategies.derivatives_lowvol_v11.code.run_weekly_selection \
    --top-n 20
```

### 2.2 运行完整回测

```bash
python3 -m strategies.derivatives_lowvol_v11.code.run_weekly_selection \
    --full-backtest
```

### 2.3 运行实时选股 (需要Tushare)

```bash
python3 -m strategies.derivatives_lowvol_v11.code.run_weekly_selection \
    --live
```

---

## 三、每周调仓流程

### 3.1 步骤图

```
周五15:00收盘
    ↓
(1) 加载最新因子数据 (daily_factors_v11_csi500.csv)
    ↓
(2) 按 v11_ens_all 排序, 取Top 15
    ↓
(3) 检查风险限制:
    - 单只权重 ≤ 10%
    - 行业集中度 ≤ 30%
    - 连续亏损 ≥ 3周? 暂停
    - CSI500周涨 > 3%? 暂停或减半
    ↓
(4) 生成买入清单 + 权重
    ↓
(5) 卖出旧仓位 (持有满5天)
    ↓
(6) 以收盘价买入新仓位
    ↓
(7) 设置止损: 单只-4%硬止损
    ↓
下周五重复
```

### 3.2 注意事项

1. **必须收盘价成交**: 基于日频因子, 盘中价不可靠
2. **严禁隔周持仓**: 策略依赖5天窗口, 超过5天反转信号失效
3. **观察CSI500**: 周涨>3%时暂停买入, 等回调再进
4. **止损不犹豫**: 单只-4%无条件止损, 不要扛

---

## 四、监控指标

### 4.1 每日检查

| 指标 | 阈值 | 动作 |
|------|------|------|
| 单只P&L | -4% | 止损卖出 |
| CSI500当日 | 涨>2% | 关注但暂不动作 |
| 行业集中度 | >30% | 减仓超标行业 |

### 4.2 每周检查

| 指标 | 正常 | 警告 | 暂停 |
|------|------|------|------|
| 周收益 | >0% | 连续2周亏损 | 连续3周亏损 |
| 超额收益 | >0% | 连续2周负超额 | 连续3周负超额 |
| 胜率 | >50% | <40% | <30% |
| CSI500周涨 | <3% | 3-5% | >5% |

### 4.3 月度检查

| 指标 | 正常 | 需审查 |
|------|------|-------|
| Sharpe (滚动20周) | >0.8 | <0.5 |
| 策略收益衰减（制度依赖）
| 选股集中度 | 前10占<35% | 前10占>45% |
| 因子衰减（制度依赖）

---

## 五、实时数据获取

### 5.1 配置Tushare

```python
import os
os.environ["TUSHARE_TOKEN"] = "your_token_here"
```

或在策略配置文件中设置:
```yaml
data:
  tushare_token: "your_token_here"
```

### 5.2 获取个股实时价格

```python
from strategies.derivatives_lowvol_v11.code.run_weekly_selection import run_live

# 获取最新期选股+实时价格
picks = run_live()
```

---

## 六、参数调优建议

### 6.1 可调参数

| 参数 | 默认值 | 范围 | 说明 |
|------|-------|------|------|
| top_n | 15 | 5-30 | 选股数, 越小收益高但波动大 |
| ranking_col | v11_ens_all | 15个ensemble | 切换不同聚合方式 |
| holding_days | 5 | 3-20 | 持有天数 |
| stop_loss | -4% | -3% ~ -6% | 单只止损线 |
| max_position | 10% | 5%-20% | 单只上限 |

### 6.2 推荐参数组合

**稳健型** (推荐初次使用):
- top_n=15, v11_ens_all, holding_days=5, stop_loss=-4%

**进取型**:
- top_n=10, v11_ens_decorr, holding_days=5, stop_loss=-5%

**防御型**:
- top_n=20, v11_ens_bc, holding_days=5, stop_loss=-3%

