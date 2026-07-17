# E5c Final Closeout

这条主线已经收口到当前主版本 `E5c`。

## 为什么它成立

- 代理实验里它是正向且最强的入口之一
- 双门结构优于单门
- `10` 天持有优于更短持有
- 更宽的连续打分篮子还能保住容量
- 成本下也能站住
- 2024 / 2025 为正，2026 的短持还有韧性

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
python3 scripts/validate_e5c_doc_links.py
```

## 后续推进

1. 优先扩展连续打分篮子
2. 再看更稳定的 beta 替代项
3. 继续保持 `10` 天主窗口，不回到硬阈值

## 结论

这是一条真实 alpha、容量可控、可以继续迭代的主线。

