# E5c Handoff

当前主版本是 `E5c`。

## 一句话结论

这是目前这条 beta + alpha 主线里最值得保留的版本，真实 alpha 可用，容量可控，持有拉长后更强。

## 当前主版本

- `beta`: `factor_basis_mom_ic + factor_basis_mtrend_lowvol`
- `alpha`: `factor_basis_ic_sma20`
- `score_mode`: `continuous_zscore_mean`
- `preferred_holding_days`: `10`
- `preferred_top_pct`: `0.20 / 0.25 / 0.30`

## 如何验证

```bash
python3 scripts/validate_e5c_assets.py
python3 scripts/print_e5c_config.py
```

## 主要参考

- [`docs/beta_alpha_e5c_launchpad.md`](./beta_alpha_e5c_launchpad.md)
- [`docs/beta_alpha_e5c_runbook.md`](./beta_alpha_e5c_runbook.md)
- [`docs/beta_alpha_e5c_decision.md`](./beta_alpha_e5c_decision.md)

## 下一步

1. 优先扩展连续打分篮子
2. 再观察更稳定的 beta 替代项
3. 保持 `10` 天主窗口不变，先别回到硬阈值

