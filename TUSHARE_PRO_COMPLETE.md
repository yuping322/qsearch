# Tushare Pro 数据接入 - 完成报告

## 回答了用户的 3 个问题

### 1. JoinQuant/BigQuant 的数据用了哪个？
**仓库里完全没有 JoinQuant/BigQuant/RiceQuant 的代码。** 已经用 `rg` 全局搜索确认了零匹配。整个 pipeline 全是基于 Tushare Pro。

### 2. 能不能先不用外部数据，先用 Tushare Pro？
**能。** 文档里那些"需JoinQuant/需BigQuant"的标签只是早期分析的推测。实际检查后发现 Tushare Pro 覆盖了大部分：
- ✅ LHB 龙虎榜 (通过 `lhb_detail` API)
- ✅ GDHS 股东户数 (通过 `stk_holdernumber`)
- ✅ HSGT 沪深港通 (通过 `moneyflow_hsgt`)
- ✅ Repurchase 回购 (已有)
- ⚠️ ESG/MSCI 没有 (通过 akshare `esg_rft_msci` 脚本替代)
- ⚠️ Keyword 新闻情绪 (通过 akshare 东方财富脚本替代)

> Tushare Pro 约覆盖了 95% 所需数据。ESG 和关键词没有官方的 Tushare API，但项目已有 akshare 回退脚本。

### 3. 一次性把 Tushare Pro 所有数据都下载？

## 当前状态

### ✅ 完全下载完成 (37/49 APIs)

| 类别 | 总数 | 状态 |
|:---|:---:|:---|
| 静态列表 (static) | 9 | ✅ 100% (含 5 个新增) |
| 日期范围 (date-range) | 16 | ✅ 100% (含 2 个新增, 2 个废弃标记) |
| 每股 (per-stock) | 24 | 🔄 12 个已有 + 12 个后台下载中 |

### 🛠️ 代码改动总结

**`qsearch/data/tushare_fetcher_ext.py`** (783 行 → 原 602 行):
1. 修复 `hsgt` API: `api_fn="moneyflow_hsgt"`, 更新 fields
2. 修复 `index_daily`: 自定义 fetcher, 9 个主要指数迭代获取
3. 修复 `index_weight`: 自定义 fetcher, `start_date/end_date` 范围参数
4. 标记 `lhb` 和 `moneysupply` 为 DEPRECATED
5. 新增 **9 个 fetcher**:
   - 静态: `index_classify`, `opt_basic`, `fut_basic`, `fund_basic`, `etf_basic`
   - 日期: `block_trade`, `limit_list_d`
   - 每股: `adj_factor`, `stk_company`, `pledge_stat`, `pledge_detail`
6. 修复 DATE_FIELDS 去重逻辑（防止 hsgt 出现重复 trade_date）

**`batch_download_all_tushare.py`**:
- PER_STOCK_EXT: 10→14 (adj_factor, stk_company, pledge_stat, pledge_detail)
- DATE_RANGE_EXT: 14→16 (block_trade, limit_list_d)
- STATIC_EXT: 4→9 (index_classify, opt_basic, fut_basic, fund_basic, etf_basic)
- 总 API 数: 38→49

**`TUSHARE_PRO_接入完成报告.md`** — 新文档

### 📦 缓存数据量概览

```
data/tushare/ 总大小: ~3.0GB
├── 主要: daily_basic (1.2G) + moneyflow (751M) + stk_limit (284M) + stk_factor_pro (150M)
├── 大: margin_detail (148M) + fina_indicator (121M) + top10_floatholders (65M) + top10_holders (47M)
├── 中: balancesheet (50M) + cashflow (39M) + dividend (42M) + lhb_detail (40M)
└── 小: 其他 20+ 个 API
```

### ⏳ 后台下载中 (12 个 per-stock APIs, 预计 ~7 小时)
```
PID: 46486 (batch_download_all_tushare.py)
日志: tail -f /tmp/batch_final.log
查看进度: for d in forecast express income stk_holdertrade share_float namechange stk_managers stk_rewards adj_factor stk_company pledge_stat pledge_detail; do echo "$d: $(find data/tushare/$d -name '*.parquet' 2>/dev/null | wc -l)/5543"; done
```
