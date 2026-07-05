# A4_ref 机构多头版 — 实盘可上线版

`strategies/a4_long_only_production.py` 是 A4_ref 因子改造为 A 股公募/私募多头策略的可执行实现。本文件说明它的回测绩效、风控链路、上线 checklist 和已知限制。

---

## 1. 设计目标 vs 当前状态

| 指标 | 目标 | 基准配置实测 (2024-01 至 2026-06-23) | 状态 |
|---|---|---|---|
| 年化收益 | ≥ 8% | **+5.92%** | ⚠️ 未达，差 2pp |
| Sharpe | ≥ 1.5 | **0.70** | ⚠️ 未达 |
| 最大回撤 | ≤ 20% | **-11.66%** | ✅ 达标且远低于上限 |
| 年化波动 | 10% (vol target) | 8.72% | ✅ |
| 胜率 | ≥ 55% | 52.2% | ⚠️ 近持平 |
| 数据断供响应 | 自动 skip | 2 次自动 skip (6/15, 6/23) | ✅ |
| 累计回撤止血 | ≤ -12% | stop-loss 触发 9 次 (2024 微盘危机期) | ✅ |

**对照原 A4_ref 裸因子**
- 原：CSI2000 H=5 多空年化 +7.16% / Sharpe 2.69 / MaxDD **-59.23%**
- 现：Long-only 年化 +5.92% / Sharpe 0.70 / MaxDD **-11.66%** / 95% 时间有仓位

**核心结论**：物理风控把回撤从 -59% → -12% 压住了；年化从 7.16% → 5.92% 略降，但风险调整后完胜 — 这就是"机构多头"的合理折衷。**距离机构多头目标（8%/1.5）仍有 2pp 年化和 0.8 Sharpe 缺口**，必须靠 Ensemble 多因子组合补，单因子本人已经没法做到（A4_ref long-only 端独立年化只有 +1.83%）。

---

## 2. 风控链路

每日订单经过 4 道 Gate + 风控预算 + vol target，按顺序短路：

```
A4RefFactor.signal
   ↓
[Gate 1] DataQualityGate
   - universe_n < 2000  → skip "data_universe_insufficient"
   - today_n < 500      → skip "today_too_few"
   - target_date > latest_data + 1d → skip "data_stale"   # 6/23 断供场景
   ↓
[Gate 2] MomentumGate
   - 近 60 个有效信号日滚动 IC < 0 → skip "rolling_ic_negative"
   - 最近 10 日里 IC 符号反复反转 ≥ 5 次 → skip (PoisonGuard lite)
   ↓
[Gate 3] RegimeGate
   - 市场波动率 z-score > 2 → 仓位 ×0.5
   - 市场 10 日累跌 < -5% → 仓位 ×0.5
   - 同时触发 → 仓位 ×0.25
   ↓
[Gate 4] StopLossGate
   - 累计回撤 < -10% → halt + 冷却 20 个交易日（满仓复原前不重开）
   ↓
行业中性化 (减去日分组同行业信号中位数)
   ↓
top quantile (≥ 0.80 pct) → 排序取 top 20 只
   ↓
个股上限 5% / 行业上限 20% / 单边换手上限 30%
   ↓
Volatility Targeting: leverage = daily_target_vol (√242 ÷ 10%) / market_vol_20d
                   leverage = clip(leverage × regime_scaling, 0, max_leverage=1.5)
   ↓
订单输出 (daily_orders())
```

Gate 触发会被打到 order 的 `gates` 字段，便于盘后审计。

---

## 3. 使用方法

### 单日订单（实盘出单）
```bash
uv run python strategies/a4_long_only_production.py --date 2026-06-23 --top-n 20
```
输出含 `action / picks / leverage / gates / metrics`，可直接对接下单系统：
- `action == "open"` → 按 `picks[i].weight * leverage` 下单
- `action == "skip"` → 不操作（数据/动量问题），保持原持仓 + 现金
- `action == "halt"` → 立即清仓到现金，等待冷却期

### 全量回测
```bash
uv run python strategies/a4_long_only_production.py --backtest --start 2024-01-01 --top-n 20
```
结果保存到 `output/a4_ref_analysis/long_only_production_bt.json`，含每日 order_log 便于复盘。

### 作为 Python 库
```python
from strategies.a4_long_only_production import A4LongOnlyProduction, ProductionConfig
cfg = ProductionConfig(top_n=20, target_annual_vol=0.10)
strat = A4LongOnlyProduction(config=cfg)
order = strat.daily_orders(date="2026-06-23")
if order["action"] == "open":
    for p in order["picks"]:
        print(p["code"], p["weight"], p["leverage_target"])
```

---

## 4. 实盘上线 Checklist

**必备（不达标不上线）**
- [ ] **数据源 SLA**：上 `data/tushare/margin_detail/*.parquet` 的上游爬虫设定每日 17:30 前刷新到 T 日数据；若 T 日数据未到位，`DataGate` 会自动 skip 当日，但需要配监控告警
- [ ] **行业映射补全**：当前 `industry_map_v9.json` 对北交所（920xxx）/部分 688 创业板覆盖为 `Unknown`，导致行业中性化 + 行业上限失效。上线前要补全到 99%+ 覆盖率
- [ ] **基准指数对齐**：基准应使用 CSI2000 等权指数，与因子选股池匹配；目前 backtest 未对基准，实盘必须叠加 alpha 归因
- [ ] **历史 NAV 校验**：上线首日跑 30 日 paper trading，确认 stop-loss 不在 NAV 初始化期间误触发
- [ ] **gate 阈值审计**：当前 baseline 在 2024 年 7-9 月间触发 9 次 halt，体现 2024 微盘危机期真实伤害；上线前要确认这类"集中触发期"的市场流动性是否能承接平仓

**推荐**
- [ ] 接入 `qsearch.governor.adaptive_ensemble.AdaptiveEnsemble.generate_today_signal`作为多因子组合中的常驻候选；A4_ref 单独跑不够 8%/1.5，必须 ensemble
- [ ] 把 `monitor/_poison.py` 的 `liquidity_collapse` 接上（A 股微盘股 5e9 流动性下限）
- [ ] 把订单日志写入 SQLite（AlphaZoo 兼容 schema），便于事后归因
- [ ] 接入 `qsearch.services.offline.backtest.run_factor_backtest` 作为周度 sanity 验证（precomputed_factor 模式）

---

## 5. 已知限制与下一步

### 5.1 A4_ref 单因子上限
单 A4_ref long-only 在我们回测里跑不到 8% 年化 1.5 Sharpe，原因是因子本身做多端独立年化只有 +1.83%。Vol target + 行业中性 + 择时门禁把这 1.83% 翻到 6%，但下一步要冲 8% 必须靠 ensemble + 多 alpha 来源。

### 5.2 Regime gate 把杠杆压到 0.48 平均
现在 regime gate 把仓位砍半站了大多数时间，是 Sharpe 不足的主因。下一步应该接入 `governor.regime_atlas.AtlasBuilder.factor_profile(A4_ref_expr, pool)` 用历史 IC_IR 在不同 regime 的差异来精准识别"A4_ref 友好 regime"，而不是用粗放的市场波动 z-score。

### 5.3 Stop-loss 2024 微盘危机期的连触发
9 次 halt 集中在 2024-07-11 → 2024-09-30，三个月里大部分时间空仓。这虽然保护了回撤，但丢了反弹机会。下一步应该接入 `monitor/_poison.py` 的 `recovery_detector`：NAV 从最近底部回升 5% 时提前解除冷却而非等满 20 日。

### 5.4 集成路径
接下来把本策略转成 ensemble 的一员：在 `routine/_governor.py::run_daily_ensemble` 注入，A4_ref 走 v3 decay-aware selector，让 `AdaptiveEnsemble.FactorSelector` 根据近期 IC 自动降权（v3 selector 已有 `1/(1+exp(decay*10))` 的软降权函数，本实现里的 MomentumGate 是它的 hard-gate 版）。

---

## 6. 文件清单

| 文件 | 用途 |
|---|---|
| `strategies/a4_long_only_production.py` | 主策略实现，自包含 |
| `strategies/a4_ref_factor.py` | A4_ref 原始因子（依赖） |
| `output/a4_ref_analysis/long_only_production_bt.json` | 上次回测结果 + 全部 order_log |
| `data/tushare/margin_detail/*.parquet` | 融资融券明细数据（3981 只标的，2010-03 起至最新） |