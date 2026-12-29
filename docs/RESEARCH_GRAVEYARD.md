# 研究墓碑总账（Research Graveyard）

> **铁律**：实验代码、临时脚本与大文件不合入主仓，但**失败结论与封板理由必须落盘进本文件并提交 `main`**。
> 开任何新因子 / 策略课题前，先检索本表；命中 **`CLOSED`** 且未满足 **重开条件** 的方向，直接止损、严禁重跑。

## 记录规范（每条必含 6 项）

1. **状态与日期**（`CLOSED` / `SUPERSEDED`）
2. **数据与代码锚点**（快照 ID、样本区间、股票池、关键提交 SHA）
3. **已否决假设与定量结果**（含扣费后净超额、显著性、多重检验、换手、重合度与延迟 1 日）
4. **坑点 / Bug 留档**（区分“真失效”与“代码口径错杀”）
5. **不合入决定**（明确不修改 FC / SAA 的哪部分）
6. **重开条件（Re-open Trigger）**（唯一允许重测的客观变化）

---

## 封板记录索引

| ID | 方向 | 状态 | 日期 | 数据锚点 | 一句话结论 |
|---|---|---|---|---|---|
| `RG-2026-001` | 传统日频量价 / 换手 / 股息表达式继续挖掘（任务 B） | `CLOSED` | 2026-12-29 | `snap_20261228215238_c5b6bd6b6e` (`2018-01-02 ~ 2026-12-18`) | 预注册 H1/H2/H3 全部 `FAIL`（`0/3` 过多重检验）；不再向 FC 新增传统日频公式 |

---

### `RG-2026-001`｜`[CLOSED]` 传统日频量价 / 换手 / 股息表达式继续挖掘（任务 B，2026-12-29）

- **状态**：`CLOSED`（预注册 `FAIL 3/3`，正式封板，暂不扩展）
- **验证锚点**：
  - 数据快照：`Shared_Quant_Market_Data_FullA` 只读快照 `snap_20261228215238_c5b6bd6b6e`（`COMMITTED`，`2018-01-02 ~ 2026-12-18`，`5838` 只 × `2175` 日，`364/364` 分片 SHA-256 校验通过；截断于 `2026-12-18` 以对齐 `adj_factor` 与 `stk_limit_price`）。
  - 历史对照归档：QSearch GitHub Actions 运行 `52206239480`（`fc_monitor_20261228_022111`）。
  - 仓库锚点：FC `5a587ca`、FE `630243f`、QSearch `52ea6a1`、SAA `9fcedfe`。
  - PIT 说明：`index_weight`（沪深300/中证500/中证1000）与 `name_history`（ST 历史）为真 PIT；`meta/industry` 为 `2026-12-28` 静态快照（主/对照对称使用）。
  - 多重检验：家族 `α = 0.05`（Bonferroni 单条阈值 `p < 0.0167`），原始 NW p-value `[0.6927, 0.2847, 0.9773]`，BH-FDR q-value `[0.9773, 0.8540, 0.9773]`，Bonferroni 通过 **`0/3`**。
- **已否决假设（严禁事后反向、换窗口或补过滤重测）**：
  - **H1 `amount_stability_20d`（`fc_trad_h1_amount_stability_20d`）**：真数据确认与 Fortress V8 `amt_cv20` 第 26 行起误差 **`0.000e+00`**（同公式马甲）。控制行业 + `ln_mv` + `low_turnover_20d` 后，残差组合（年双边换手 `1912%`）在 `0bp / 15bp / 20bp / 40bp` 净超额为 `+3.27% / +0.43% (t=0.40, p=0.6927) / -0.52% / -4.30%`，延迟 1 日 `15bp = +0.51%`，`LBYO = -0.23%`；在 `low_turnover_20d` 组合内单项替换 `turn_stability_20_60` 仅差 **`+0.04%/yr` (`t=0.05, p=0.9623`)**，TopQ 重合 `64.6%`、分数相关 `0.842`。
  - **H2 `overnight_intraday_rank_decomp_20d`（`fc_trad_h2_overnight_intraday_rank_decomp_20d`）**：与原 `ind_neutral_ov_minus_id_20d` 股票级 Spearman 分数相关 **`0.916`**、TopQ 重合 **`77.5%`**、净超额相关 **`0.866`**。`15bp` 价差 `+1.27%/yr`（`t=1.07, p=0.2847, boot_p=0.164`）不显著，延迟 1 日降至 `+0.75%`（`t=0.83`），且行业集中度更高（Top1 `13.5%` vs `11.4%`）；年双边换手 `1956%` vs `1982%`，`40bp` 压力下两者绝对超额双负（**`-0.83%` / `-2.16%`**）。
  - **H3 `ind_neutral_div_yield_ttm`（`fc_trad_h3_ind_neutral_div_yield_ttm`）**：在真 PIT 中证 1800 E1（Top40/Exit80、流通市值加权、单股 6%/行业 20% 上限、30D 调仓）内替换原 `dv_ttm` 后，年双边换手由 **`182%` 暴涨至 `408%`**，最大回撤恶化 **`-4.12%`**（`-12.79% → -16.92%`）；`0bp / 15bp / 20bp / 40bp` 价差为 `+0.42% / +0.09% (t=0.03, p=0.9773) / -0.02% / -0.47%`，延迟 1 日 `-0.18%`，`LBYO = -2.17%`，`2023H2–2026` 锁盒区间 `15bp` 价差 **`-3.78%/yr`**。
- **关键坑点留档（避免日后误判）**：
  - `vol_price_corr_20d` 在 `af69de9`（运行 `52206239480`）被判 `BROKEN/RETIRED`（IC `-0.0004`）系 **Bug 错杀**：`qsearch/lib/expression.py` `_ts_dual` 漏 `.reindex(df.index)`，`fe_admission_bridge.py` 用 `np.asarray()` 剥离索引导致跨股票/跨日期错位。QSearch HEAD `52ea6a1` 修复后真数据复验与 FC `neg_pv_corr_20d` 截面 Spearman 相关 **`1.0000`**、日 RankIC 相关 **`0.99991`**（纯同源别名，非新因子）；注意直接对未按 `trade_date` 排序的 `long_df` 调用 `parse_expression` 仍不满足行序不变性。
  - `af69de9` `factor_monitor.py` 覆盖率分子未与 `eligible` 求交集导致 `latest_cov = 1.0411`（`> 1.0`）；HEAD `52ea6a1` 已修复为 `1.0000`。
  - 传统高 IC 因子普遍“IC 高但多头弱”：`cl_resid_low_turn_vol`（IC `+0.0800`，近 1Y TopQ **`-2.1%`**）、`cl_resid_low_vol`（IC `+0.0880`，近 1Y TopQ **`-0.3%`**）。
- **不合入决定**：不向 `factor-compute` 新增上述传统日频公式，不修改 `short-alpha-admission` 策略（`Fortress V8`、`V8b`、`zz1800_div_lowto_capwt_30d_v1`）。
- **重开条件（Re-open Trigger）**：**仅当**满足以下任一客观变化时允许重开：
  1. 引入非传统日频常规字段的新数据源（分钟/盘口微结构、精确 PIT 事件/公告/一致预期修正、深度财报取证）；
  2. 实盘单边综合摩擦成本降至 **`< 5 bp`**。
  否则严禁再对现有日频 OHLCV / 换手 / 股息字段进行公式排列组合重测。
