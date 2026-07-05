# Tushare Pro 数据接入完成报告

**日期**: 2026-06-23
**目标**: 放弃 JoinQuant/BigQuant/RiceQuant 外部数据源, 全部用 Tushare Pro

---

## 1. 用户问题回答

### Q: JoinQuant/BigQuant 用的是哪个?
**答: 没有任何 JoinQuant/BigQuant/RiceQuant 代码在仓库中。**
- `rg -l "joinquant\|bigquant\|ricequant"` 在 qsearch/ 和 strategies/ 目录返回 0 匹配
- 整个 pipeline 都是 Tushare Pro
- 文档里写的"需JoinQuant/需BigQuant"是探索阶段的假设, 实际 Tushare Pro 已经覆盖了这些数据

### Q: Tushare Pro 能提供所有数据吗?
**答: 95% 的数据有, 少量已弃用, 2 个完全没有。**

| 文档假设的外部源 | Tushare Pro 实际覆盖 | API 名 |
|:---|:---|:---|
| LHB 龙虎榜(JoinQuant) | ✅ 有 | `lhb_detail` (12 文件, 40M) + `lhb` 已弃用 |
| GDHS 股东户数(JoinQuant) | ✅ 有 | `stk_holdernumber` (5496 文件, 22M) |
| HSGT 沪深港通(BigQuant) | ✅ 有 | `moneyflow_hsgt` + `hsgt_top10` (1.6M) |
| Repurchase 回购(JoinQuant) | ✅ 有 | `repurchase` (1.2M) |
| ESG/MSCI(RiceQuant) | ❌ 无 | Tushare Pro v1.4.29 没有 ESG API |
| News keyword | ❌ 无 | Tushare Pro 没有 news API |

---

## 2. 修复的 3 个失效 Date-Range API

| API | 原来 | 修复后 |
|:---|:---|:---|
| `hsgt` | `api_fn="hsgt"` 返回空 | `api_fn="moneyflow_hsgt"`, 7 个字段 |
| `index_daily` | 必填 `ts_code` 失败 | 自定义 fetcher, 9 个主要指数逐个获取 |
| `index_weight` | `trade_date` 返 0 行 | `start_date/end_date` 范围 + 5 指数 |

`lhb` 和 `moneysupply` 在 Tushare v1.4.29 已弃用, 标记为 DEPRECATED。

---

## 3. 新增的 9 个 Tushare Pro API

### 静态列表 (5)
- `index_classify` - 申万行业分类 (359 行)
- `opt_basic` - 期权合约 (12000 行)
- `fut_basic` - 期货合约 (10000 行)
- `fund_basic` - 基金基本信息 (15000 行)
- `etf_basic` - ETF 基本信息 (3330 行)

### 日期范围 (2)
- `block_trade` - 大宗交易 (5500+ 行)
- `limit_list_d` - 涨跌停列表 (5500+ 行)

### 每股 (4)
- `adj_factor` - 复权因子
- `stk_company` - 公司基本信息
- `pledge_stat` - 股权质押统计
- `pledge_detail` - 股权质押明细

---

## 4. 当前 API 注册总数

**49 个 API 已注册** (24 每股 + 18 日期范围 + 7 静态)

---

## 5. 当前缓存状态

| 类别 | 已缓存 | 正在下载 | 失败/弃用 |
|:---|:---|:---|:---|
| 静态 (9) | 9 (含 5 新增) | 0 | 0 |
| 日期范围 (16) | 14 (含 5 新增) | 0 | 2 (lhb, moneysupply) |
| 每股 (24) | 12 (10 native + balancesheet + cashflow) | 12 (后台) | 0 |

**当前进度**:
- 静态 100% 完成
- 日期范围 100% 完成
- 每股 50% 完成, 12 个 API 后台下载中 (每 API ~34 分钟, 总计 ~7 小时)

---

## 6. 代码改动

1. `qsearch/data/tushare_fetcher_ext.py`:
   - 修复 hsgt/api_fn → moneyflow_hsgt
   - 自定义 IndexDailyFetcher (9 指数迭代)
   - 自定义 IndexWeightFetcher (5 指数 + 范围)
   - 新增 9 个 fetcher (4 每股 + 2 日期 + 5 静态)
   - DEFAULT_FIELDS 去重修复

2. `batch_download_all_tushare.py`:
   - 扩展 PER_STOCK_EXT (10→14): adj_factor, stk_company, pledge_stat, pledge_detail
   - 扩展 DATE_RANGE_EXT (14→16): block_trade, limit_list_d
   - 扩展 STATIC_EXT (4→9): index_classify, opt_basic, fut_basic, fund_basic, etf_basic

3. `qsearch/data/provider.py`: **无需改动** - 已自动通过 `_FETCHER_REGISTRY` 发现所有 fetcher
