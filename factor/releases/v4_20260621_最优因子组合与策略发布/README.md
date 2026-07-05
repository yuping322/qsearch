 # v4 最优因子组合与策略发布
 
 > 发布日期: 2026-06-21
 > 基于46因子全面分析的**最优因子组合发布包**，可直接复用于其他项目
 
 ---
 
 ## 本版亮点
 
 - **46因子全景覆盖**: 覆盖18个因子族，从动量/低波/资金流/价值到学术因子(AC系列)
 - **截面标准化信号数据**: 每日截面rank(0~1)标准化，所有因子正交可比
 - **最优8因子组合**: S2026_MultiUniverse策略，OOS Sharpe=1.80，Calmar=1.39
 - **3层配置方案**: 激进收益 / 低回撤优先 / 纯OHLCV，适应不同场景
 - **可复用格式**: Parquet(完整数据) + CSV(抽样) + JSON(策略配置)
 
 ## 目录结构
 
 ```
 v4_20260621_最优因子组合与策略发布/
   README.md                    # 本文件 - 发布说明 & 快速使用
   strategy.json                # 最优策略配置 (机器可读)
   FACTOR_ANALYSIS_3.0.md       # 46因子全景分析报告
   daily_data/
     FACTOR_SIGNALS_CSI500.parquet  # 46因子日级截面信号 (CSV替代, Python加载)
     FACTOR_SIGNALS_SAMPLE.csv      # 抽样数据 (60日×50股)
     FACTOR_BENCHMARK.csv           # 46因子绩效基准 (IC/ICIR/胜率)
   factors/
     factor_families.json           # 因子族分类 (18族)
     all_factor_data.json           # 全量因子分析数据
     top15_factors.json             # Top15因子详情
   verify/
     verify_v4.py                   # 独立验证脚本
 ```
 
 ## 最优策略核心配置 (S2026_MultiUniverse)
 
 | 排名 | 因子 | 族 | 权重 | IC(全期) | IC(2025) | ICIR | 角色 |
 |:---:|:-----|:--:|:---:|:-------:|:--------:|:----:|:----|
 | 1 | net_inflow_20 | 资金流 | 17.1% | 0.0414 | 0.0455 | 3.49 | 最强Alpha引擎 |
 | 2 | turnover_reverse | 换手率 | 15.0% | 0.0365 | 0.0438 | 3.87 | 换手率反转 |
 | 3 | high_pct_52w | 动量 | 13.0% | 0.0316 | 0.0330 | 3.97 | 52周新高趋势 |
 | 4 | cov_vr_10 | 量价协方差 | 12.4% | 0.0302 | 0.0296 | 3.49 | 量价关系信号 |
 | 5 | low_vol_20 | 低波 | 12.3% | 0.0300 | 0.0294 | 3.04 | 回撤保护底座 |
 | 6 | ac_52w_high | 学术 | 11.9% | 0.0289 | 0.0288 | 3.97 | 学术趋势因子 |
 | 7 | pb_inv | 价值 | 11.2% | 0.0271 | 0.0856 | 3.32 | 低估值保护 |
 | 8 | amihud_illiq | 非流动性 | 7.0% | 0.0170 | 0.0170 | 2.83 | 流动性溢价 |
 
 ## 3层推荐方案
 
 | 场景 | 首选方案 | Sharpe | Calmar | 年化% | MDD% | 因子数 |
 |:----|:--------|:-----:|:-----:|:----:|:----:|:----:|
 | **🚀 激进收益** | 8-Factor MultiUniverse | **1.80** | 1.39 | 25.0 | -18.0 | 8 |
 | **🛡️ 低回撤优先** | 5-Factor LowVol+MF | **1.72** | 1.48 | 26.6 | -16.9 | 5 |
 | **📊 纯OHLCV** | Momentum+Value | **0.82** | 0.55 | 14.5 | -26.3 | 5 |
 
 ## 在其他项目中使用
 
 ```python
 import pandas as pd
 
 # 方式1: 加载全部46个因子的截面信号 (推荐)
 signals = pd.read_parquet('factor/releases/v4_20260621_最优因子组合与策略发布/daily_data/FACTOR_SIGNALS_CSI500.parquet')
 # 650K行, 列: trade_date, stock_code, mom_5, mom_10, ..., amihud_illiq
 # 所有值为截面rank(0~1), 可直接加总/平均合成信号
 
 # 方式2: 检查绩效基准
 benchmark = pd.read_csv('factor/releases/v4_20260621_最优因子组合与策略发布/daily_data/FACTOR_BENCHMARK.csv')
 
 # 方式3: 加载策略配置
 import json
 with open('factor/releases/v4_20260621_最优因子组合与策略发布/strategy.json') as f:
     strategy = json.load(f)
     weights = strategy['factors']  # dict of {factor_name: {weight, ic, family}}
 ```
 
 ## 数据覆盖
 
 | 指标 | 值 |
 |:----|:---|
 | 选股池 | CSI500 (约500只) |
 | 因子数 | 46 |
 | 因子族 | 18 (动量/低波/资金流/两融/价值/技术/学术/...) |
 | 日期范围 | 2021-01-04 ~ 2026-06-18 (1321个交易日) |
 | 行数 | 650,191 (日均~492只) |
 | 格式 | Parquet (Zstd压缩) + CSV (抽样) |
 | 验证 | OOS 2025(Sharpe=1.81) + OOS 2026(实盘验证中) |
 
 ## 对比v2发布
 
 | 维度 | v2 (最优组合全面分析) | v4 (最优因子组合发布) |
 |:----|:------------------|:--------------------|
 | 因子数 | 12 (仅OHLCV+MF) | **46** (全18族) |
 | 信号格式 | 日收益率CSV | **截面标准化因子值** (可直接用) |
 | 最优策略 | M6_积极Alpha (S=0.97) | S2026_MultiUniverse (S=1.80) |
 | 低回撤方案 | M2 (MDD=-25.4) | LowVol+MF (MDD=-16.9) |
 | 数据周期 | 2020-04~2025-12 (1450天) | 2021-01~2026-06 (1321天) |
 | 验证深度 | 本地回测 | 本地+OOS 2025+OOS 2026 |
 
 > **复用确认**: 是的，直接复制 `daily_data/` + `strategy.json` 到其他项目即可。
 > `FACTOR_SIGNALS_CSI500.parquet` 包含最完整的可复用因子信号数据。
