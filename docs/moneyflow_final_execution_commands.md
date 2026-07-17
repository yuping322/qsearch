# 资金流修复最终执行命令

这份文档只保留当前最值得跑的命令，不再讨论概念。

---

## 1. 主候选和基线

- 主候选：`flow_stable_value_turn`
- 次候选：`flow_calm_flow_turn`、`flow_netmf_tech`
- 价格修复基线：`anti_mom_decay_repair`
- 顺势入口：`E5c`

---

## 2. 先跑门控对照

```bash
python3 scripts/evaluate_beta_alpha_regimes.py \
  --factor-dir output/multi_direction_mining \
  --market-dir data \
  --out output/moneyflow_divergence_research/beta_alpha_regime_final.json \
  --horizon 3 \
  --top-pct 0.20 \
  --gate-quantile 0.80
```

用途：

- 重新确认 `E5c` 的 gate 作用
- 看 moneyflow 修复是否能在门控好窗口里补位

---

## 3. 再跑持有期对照

```bash
python3 scripts/evaluate_beta_alpha_hold_period.py \
  --hold-days 3 \
  --rebalance 1 \
  --top-pct 0.20
```

```bash
python3 scripts/evaluate_beta_alpha_hold_period.py \
  --hold-days 5 \
  --rebalance 1 \
  --top-pct 0.20
```

用途：

- 检查 D3 / D5 是否比 D1 更稳
- 检查补位策略是否需要更长持有

---

## 4. 最终判断看什么

主候选要同时满足：

- 成本后为正
- Sharpe > 0.5
- 2024 / 2025 / 2026 不全部反向
- 与 `E5c` 不高度重叠
- 与 `anti_mom_decay_repair` 不是同一层复述

---

## 5. 如果只保留一个最重要的对照

优先跑：

```bash
python3 scripts/evaluate_beta_alpha_regimes.py \
  --factor-dir output/multi_direction_mining \
  --market-dir data \
  --out output/moneyflow_divergence_research/beta_alpha_regime_final.json \
  --horizon 3 \
  --top-pct 0.20 \
  --gate-quantile 0.80
```

因为它最直接地回答：

> `flow_stable_value_turn` 作为 moneyflow 修复主候选，能不能在 `E5c` 的门控框架里真正形成互补。

