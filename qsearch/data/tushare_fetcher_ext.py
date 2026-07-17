"""
Tushare Pro extended fetchers — 28 additional APIs across 3 categories.

Categories:
  - Per-stock fetchers  (10 APIs): forecast, express, stk_holdertrade, etc.
  - Date-range fetchers (14 APIs): index_daily, lhb, hsgt, margin, etc.
  - Static-list fetchers (4 APIs): stock_basic, index_basic, ths_index, ths_member

Auto-registered via register_extended_fetchers() called from tushare_fetcher.py.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime
from typing import Any

import pandas as pd

from qsearch.data.tushare_fetcher import (
    TushareFetcher,
    _get_ts_pro,
    _DEFAULT_BATCH_SIZE,
    _DEFAULT_DELAY,
    _get_cache_range,
    from_ts_code,
    to_ts_code,
    safe_filename,
)

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════
# New Base Classes
# ═══════════════════════════════════════════════════════════════════

class TushareDateRangeFetcher(TushareFetcher):
    """Base class for date-range-based Tushare fetchers.

    These APIs are fetched by date range rather than per stock.
    Data is cached as a single all.parquet file.
    Supports optional single_stock_param for APIs that can filter by stock code.
    """

    single_stock_param: str | None = None

    def fetch(
        self,
        stock_codes: list[str] | None = None,
        start_date: str = "2000-01-01",
        end_date: str = datetime.now().strftime("%Y-%m-%d"),
        fields: list[str] | None = None,
        force_refresh: bool = False,
        **kwargs,
    ) -> pd.DataFrame:
        """Fetch date-range data. If single_stock_param is set and stock_codes
        is provided, fetches per stock. Otherwise fetches the full date range."""
        fields = fields or self.DEFAULT_FIELDS
        cache_path = self._cache_api_dir() / "all.parquet"

        if not force_refresh and cache_path.exists():
            rng = _get_cache_range(cache_path)
            if rng and rng[0] <= pd.Timestamp(start_date) and rng[1] >= pd.Timestamp(end_date):
                logger.info(f"[{self.API_NAME}] Cache covers full range, skipping fetch")
                return self._load_all_cache(start_date, end_date, fields)

        df = self._fetch_date_range(start_date, end_date, fields)
        if df is not None and len(df) > 0:
            self._save_cache(cache_path, df)
        return self._load_all_cache(start_date, end_date, fields)

    def _fetch_date_range(
        self,
        start_date: str,
        end_date: str,
        fields: list[str] | None = None,
    ) -> pd.DataFrame:
        """Override in subclasses to implement the actual API call."""
        raise NotImplementedError

    def _load_all_cache(
        self,
        start_date: str | None = None,
        end_date: str | None = None,
        fields: list[str] | None = None,
    ) -> pd.DataFrame:
        cache_path = self._cache_api_dir() / "all.parquet"
        if not cache_path.exists():
            return pd.DataFrame()
        try:
            df = pd.read_parquet(cache_path)
            if df.empty:
                return df
            if "trade_date" in df.columns:
                df["trade_date"] = pd.to_datetime(df["trade_date"])
                if start_date:
                    df = df[df["trade_date"] >= pd.Timestamp(start_date)]
                if end_date:
                    df = df[df["trade_date"] <= pd.Timestamp(end_date)]
            if fields:
                keep = [c for c in fields if c in df.columns]
                df = df[keep]
            return df
        except Exception as e:
            logger.warning(f"[{self.API_NAME}] Load cache failed: {e}")
            return pd.DataFrame()


class TushareStaticListFetcher(TushareFetcher):
    """Base class for static list Tushare fetchers (stock_basic, index_basic, etc.).

    Cached as a single static.parquet file. No date range or stock filtering.
    """

    def fetch_static(self, fields: list[str] | None = None) -> pd.DataFrame:
        """Fetch the static list from Tushare and cache it."""
        fields = fields or self.DEFAULT_FIELDS
        cache_path = self._cache_api_dir() / "static.parquet"

        df = self._fetch_static(fields)
        if df is not None and len(df) > 0:
            self._save_cache(cache_path, df)
        return self._load_static_cache(fields)

    def _fetch_static(self, fields: list[str] | None = None) -> pd.DataFrame:
        """Override in subclasses to implement the actual API call."""
        raise NotImplementedError

    def _load_static_cache(
        self, fields: list[str] | None = None
    ) -> pd.DataFrame:
        cache_path = self._cache_api_dir() / "static.parquet"
        if not cache_path.exists():
            return pd.DataFrame()
        try:
            df = pd.read_parquet(cache_path)
            if fields:
                keep = [c for c in fields if c in df.columns]
                df = df[keep]
            return df
        except Exception as e:
            logger.warning(f"[{self.API_NAME}] Load cache failed: {e}")
            return pd.DataFrame()


# ═══════════════════════════════════════════════════════════════════
# Factory Functions
# ═══════════════════════════════════════════════════════════════════

def _make_standard_per_stock_fetcher(
    api_name: str,
    ts_fields: list[str],
    date_col: str = "trade_date",
    rename_map: dict[str, str] | None = None,
    api_fn: str | None = None,
    extra_api_params: dict[str, Any] | None = None,
    description: str = "",
) -> type[TushareFetcher]:
    """Create a per-stock fetcher with standard boilerplate.

    Creates a TushareFetcher subclass that calls pro.{api_name}() with
    ts_code, start_date, end_date, and fields parameters.
    """
    if api_fn is None:
        api_fn = api_name
    if rename_map is None:
        rename_map = {"ts_code": "stock_code"}
    if extra_api_params is None:
        extra_api_params = {}

    class _Fetcher(TushareFetcher):
        API_NAME = api_name
        DEFAULT_FIELDS = list(dict.fromkeys(
            [date_col, "stock_code"] + [f for f in ts_fields if f not in ("ts_code", date_col)]
        ))
        SUPPORTS_BATCH_CODES = True

        def _fetch_batch(self, ts_codes, start_date, end_date, fields=None):
            pro = _get_ts_pro()
            api = getattr(pro, api_fn)
            start = start_date.replace("-", "")
            end = end_date.replace("-", "")
            all_rows = []
            for ts_code in ts_codes:
                try:
                    params = {
                        "ts_code": ts_code,
                        "start_date": start,
                        "end_date": end,
                        "fields": ",".join(ts_fields),
                    }
                    params.update(extra_api_params)
                    df = api(**params)
                    if df is not None and not df.empty:
                        all_rows.append(df)
                except Exception as e:
                    logger.warning(f"[{api_name}] {ts_code} failed: {e}")
                time.sleep(TushareFetcher.delay)
            if not all_rows:
                return pd.DataFrame()
            result = pd.concat(all_rows, ignore_index=True)
            for old_col, new_col in rename_map.items():
                if old_col in result.columns:
                    result = result.rename(columns={old_col: new_col})
            if "stock_code" in result.columns:
                result["stock_code"] = result["stock_code"].apply(from_ts_code)
            if date_col in result.columns:
                result[date_col] = pd.to_datetime(result[date_col])
            return result

    _Fetcher.__name__ = f"{api_name.title().replace('_', '')}Fetcher"
    _Fetcher.__qualname__ = _Fetcher.__name__
    _Fetcher.__doc__ = f"pro.{api_fn} — {description}"
    return _Fetcher


def _make_standard_date_range_fetcher(
    api_name: str,
    ts_fields: list[str],
    date_col: str = "trade_date",
    rename_map: dict[str, str] | None = None,
    api_fn: str | None = None,
    extra_api_params: dict[str, Any] | None = None,
    description: str = "",
) -> type[TushareDateRangeFetcher]:
    """Create a date-range fetcher with standard boilerplate."""
    if api_fn is None:
        api_fn = api_name
    if rename_map is None:
        rename_map = {"ts_code": "stock_code"}

    class _Fetcher(TushareDateRangeFetcher):
        API_NAME = api_name
        # Dedup while preserving order
        DEFAULT_FIELDS = list(dict.fromkeys([date_col] + [f for f in ts_fields if f not in ("ts_code", date_col)]))
        SUPPORTS_BATCH_CODES = False

        def _fetch_date_range(self, start_date, end_date, fields=None):
            pro = _get_ts_pro()
            api = getattr(pro, api_fn)
            start = start_date.replace("-", "")
            end = end_date.replace("-", "")
            try:
                params = {
                    "start_date": start,
                    "end_date": end,
                    "fields": ",".join(ts_fields),
                }
                params.update(extra_api_params or {})
                df = api(**params)
                if df is not None and not df.empty:
                    for old_col, new_col in rename_map.items():
                        if old_col in df.columns:
                            df = df.rename(columns={old_col: new_col})
                    if "stock_code" in df.columns:
                        df["stock_code"] = df["stock_code"].apply(from_ts_code)
                    if date_col in df.columns:
                        df[date_col] = pd.to_datetime(df[date_col])
                    return df
            except Exception as e:
                logger.warning(f"[{api_name}] date-range fetch failed: {e}")
            return pd.DataFrame()

    _Fetcher.__name__ = f"{api_name.title().replace('_', '')}Fetcher"
    _Fetcher.__qualname__ = _Fetcher.__name__
    _Fetcher.__doc__ = f"pro.{api_fn} — {description}"
    return _Fetcher


def _make_standard_static_fetcher(
    api_name: str,
    ts_fields: list[str],
    rename_map: dict[str, str] | None = None,
    api_fn: str | None = None,
    extra_api_params: dict[str, Any] | None = None,
    description: str = "",
) -> type[TushareStaticListFetcher]:
    """Create a static list fetcher with standard boilerplate."""
    if api_fn is None:
        api_fn = api_name
    if rename_map is None:
        rename_map = {}

    class _Fetcher(TushareStaticListFetcher):
        API_NAME = api_name
        DEFAULT_FIELDS = [f for f in ts_fields if f != "ts_code"]
        SUPPORTS_BATCH_CODES = False

        def _fetch_static(self, fields=None):
            pro = _get_ts_pro()
            api = getattr(pro, api_fn)
            try:
                params = {"fields": ",".join(ts_fields)}
                params.update(extra_api_params or {})
                df = api(**params)
                if df is not None and not df.empty:
                    for old_col, new_col in rename_map.items():
                        if old_col in df.columns:
                            df = df.rename(columns={old_col: new_col})
                    if "stock_code" in df.columns:
                        df["stock_code"] = df["stock_code"].apply(from_ts_code)
                    return df
            except Exception as e:
                logger.warning(f"[{api_name}] static fetch failed: {e}")
            return pd.DataFrame()

    _Fetcher.__name__ = f"{api_name.title().replace('_', '')}Fetcher"
    _Fetcher.__qualname__ = _Fetcher.__name__
    _Fetcher.__doc__ = f"pro.{api_fn} — {description}"
    return _Fetcher


# ═══════════════════════════════════════════════════════════════════
# Per-Stock Fetchers (10 APIs)
# ═══════════════════════════════════════════════════════════════════

ForecastFetcher = _make_standard_per_stock_fetcher(
    "forecast",
    ["ts_code", "end_date", "ann_date", "type", "p_change_min", "p_change_max",
     "net_profit_min", "net_profit_max", "last_parent_net"],
    date_col="ann_date",
    description="业绩预告: 净利润预测区间, 增长率上下限",
)

ExpressFetcher = _make_standard_per_stock_fetcher(
    "express",
    ["ts_code", "end_date", "ann_date", "revenue", "profit", "total_assets",
     "weighted_roe"],
    date_col="ann_date",
    description="业绩快报: 营收/利润/总资产预览",
)

IncomeFetcher = _make_standard_per_stock_fetcher(
    "income",
    ["ts_code", "end_date", "ann_date", "revenue", "operate_profit",
     "total_profit", "n_income", "oper_cost", "sell_expense",
     "admin_expense", "finance_expense", "fare_value_chg",
     "invest_income", "operate_income", "basic_eps", "diluted_eps"],
    date_col="end_date",
    rename_map={"ts_code": "stock_code", "end_date": "stat_date"},
    description="利润表: 营业收入/成本/利润/每股收益",
)

BalancesheetFetcher = _make_standard_per_stock_fetcher(
    "balancesheet",
    ["ts_code", "end_date", "ann_date", "total_assets", "total_liab",
     "total_equity", "cash_equivalents", "account_receiv", "inventories",
     "goodwill", "fixed_assets", "intang_assets", "minority_int",
     "paidup_cap", "cap_reserve", "surplus_reserve", "retained_earnings"],
    date_col="end_date",
    rename_map={"ts_code": "stock_code", "end_date": "stat_date"},
    description="资产负债表: 资产/负债/权益明细",
)

CashflowFetcher = _make_standard_per_stock_fetcher(
    "cashflow",
    ["ts_code", "end_date", "ann_date", "c_fr_sale_sg", "c_fr_operate",
     "n_cashflow_act", "c_fr_invest", "n_cashflow_inv",
     "c_fr_finance", "n_cashflow_fin",
     "depreciation_exp", "amortization_exp"],
    date_col="end_date",
    rename_map={"ts_code": "stock_code", "end_date": "stat_date"},
    description="现金流量表: 经营/投资/筹资现金流",
)

StkHoldertradeFetcher = _make_standard_per_stock_fetcher(
    "stk_holdertrade",
    ["ts_code", "ann_date", "holder_name", "in_de", "vol", "amount",
     "price", "change_ratio"],
    date_col="ann_date",
    description="股东增减持: 股东买卖/增减量价",
)

ShareFloatFetcher = _make_standard_per_stock_fetcher(
    "share_float",
    ["ts_code", "trade_date", "float_share", "float_ratio", "change"],
    description="限售解禁: 流通股/比例/变化",
)

NamechangeFetcher = _make_standard_per_stock_fetcher(
    "namechange",
    ["ts_code", "name", "start_date", "ann_date", "change_reason"],
    date_col="ann_date",
    description="更名: 股票名称/变更原因",
)

StkManagersFetcher = _make_standard_per_stock_fetcher(
    "stk_managers",
    ["ts_code", "name", "gender", "title", "ann_date", "compensation"],
    date_col="ann_date",
    extra_api_params={"is_detail": ""},
    description="管理层: 姓名/职位/薪酬",
)

StkRewardsFetcher = _make_standard_per_stock_fetcher(
    "stk_rewards",
    ["ts_code", "name", "reward_amt", "reward_pct", "ann_date"],
    date_col="ann_date",
    description="股权激励: 激励金额/比例",
)

# Additional per-stock fetchers (price adjustments, pledges, company info)
AdjFactorFetcher = _make_standard_per_stock_fetcher(
    "adj_factor",
    ["ts_code", "trade_date", "adj_factor"],
    description="复权因子: 复权系数(用于价格调整)",
)

StkCompanyFetcher = _make_standard_per_stock_fetcher(
    "stk_company",
    ["ts_code", "exchange", "chairman", "manager", "secretary",
     "reg_capital", "setup_date", "province", "city", "website",
     "email", "employees", "main_business", "business_scope"],
    description="公司基本信息: 董事长/注册地/主营业务",
)

PledgeStatFetcher = _make_standard_per_stock_fetcher(
    "pledge_stat",
    ["ts_code", "end_date", "pledge_count", "unrest_pledge",
     "rest_pledge", "total_share", "pledge_ratio"],
    description="股权质押统计: 质押次数/比例",
)

PledgeDetailFetcher = _make_standard_per_stock_fetcher(
    "pledge_detail",
    ["ts_code", "ann_date", "holder_name", "pledge_amount",
     "start_date", "end_date", "is_release", "release_date"],
    description="股权质押明细: 股东/质押金额/起止日",
)





# ═══════════════════════════════════════════════════════════════════
# Date-Range Fetchers (14 APIs)
# ═══════════════════════════════════════════════════════════════════

class IndexDailyFetcher(TushareDateRangeFetcher):
    """Iterates through all major index codes (CSI300/500/1000/SZ50/KC50/HS300/ZZ500/ZZ1000).

    Tushare pro.index_daily() requires ts_code, so we fetch each major index and concat.
    Cached as a single all.parquet file with index_code column.
    """
    API_NAME = "index_daily"
    DEFAULT_FIELDS = ["index_code", "trade_date", "open", "high", "low", "close", "vol", "amount", "pct_chg", "change"]
    SUPPORTS_BATCH_CODES = False
    MAJOR_INDICES = [
        "000300.SH",  # CSI300
        "000905.SH",  # CSI500
        "000852.SH",  # CSI1000
        "000016.SH",  # SZ50
        "000688.SH",  # STAR50
        "399006.SZ",  # ChiNext
        "399905.SZ",  # CSI500 (Shenzhen)
        "000001.SH",  # SSE Composite
        "399001.SZ",  # SZSE Composite
    ]

    def _fetch_date_range(self, start_date, end_date, fields=None):
        pro = _get_ts_pro()
        start = start_date.replace("-", "")
        end = end_date.replace("-", "")
        all_rows = []
        ts_fields = ["ts_code", "trade_date", "open", "high", "low", "close", "pre_close", "change", "pct_chg", "vol", "amount"]
        for ts_code in self.MAJOR_INDICES:
            try:
                df = pro.index_daily(
                    ts_code=ts_code,
                    start_date=start,
                    end_date=end,
                    fields=",".join(ts_fields),
                )
                if df is not None and not df.empty:
                    all_rows.append(df)
            except Exception as e:
                logger.warning(f"[index_daily] {ts_code} failed: {e}")
            time.sleep(self.delay)
        if not all_rows:
            return pd.DataFrame()
        result = pd.concat(all_rows, ignore_index=True)
        result = result.rename(columns={"ts_code": "index_code"})
        if "index_code" in result.columns:
            pass
        if "trade_date" in result.columns:
            result["trade_date"] = pd.to_datetime(result["trade_date"])
        return result

class IndexWeightFetcher(TushareDateRangeFetcher):
    """Iterates through major index codes, fetching weight data via start_date/end_date range.

    Tushare pro.index_weight() requires index_code AND start_date/end_date range.
    Per-day single trade_date returns 0 rows. Range works.
    Cached as a single all.parquet file.
    """
    API_NAME = "index_weight"
    DEFAULT_FIELDS = ["index_code", "trade_date", "con_code", "weight"]
    SUPPORTS_BATCH_CODES = False
    MAJOR_INDICES = [
        "000300.SH",  # CSI300
        "000905.SH",  # CSI500
        "000852.SH",  # CSI1000
        "000016.SH",  # SZ50
        "000688.SH",  # STAR50
    ]

    def _fetch_date_range(self, start_date, end_date, fields=None):
        pro = _get_ts_pro()
        start = start_date.replace("-", "")
        end = end_date.replace("-", "")
        all_rows = []
        ts_fields = ["index_code", "con_code", "trade_date", "weight"]
        for index_code in self.MAJOR_INDICES:
            try:
                df = pro.index_weight(
                    index_code=index_code,
                    start_date=start,
                    end_date=end,
                    fields=",".join(ts_fields),
                )
                if df is not None and not df.empty:
                    all_rows.append(df)
            except Exception as e:
                logger.warning(f"[index_weight] {index_code} failed: {e}")
            time.sleep(self.delay)
        if not all_rows:
            return pd.DataFrame()
        result = pd.concat(all_rows, ignore_index=True)
        result = result.rename(columns={"con_code": "constituent_code"})
        if "trade_date" in result.columns:
            result["trade_date"] = pd.to_datetime(result["trade_date"])
        return result

LhbFetcher = _make_standard_date_range_fetcher(
    "lhb",
    ["trade_date", "ts_code", "name", "close", "pct_chg",
     "buy_amount", "sell_amount", "net_amount",
     "buy_count", "sell_count", "total_amount"],
    rename_map={"ts_code": "stock_code"},
    description="龙虎榜: 买卖金额/净额/机构参与 (DEPRECATED in tushare v1.4.29, use lhb_detail instead)",
)

LhbDetailFetcher = _make_standard_date_range_fetcher(
    "lhb_detail",
    ["trade_date", "ts_code", "buy", "sell", "amount", "buy_amount", "sell_amount",
     "buy_count", "sell_count"],
    rename_map={"ts_code": "stock_code"},
    description="龙虎榜明细: 买卖席位/金额/排名",
)

HsgtFetcher = _make_standard_date_range_fetcher(
    "hsgt",
    ["trade_date", "ggt_ss", "ggt_sz", "hgt", "sgt", "north_money", "south_money"],
    api_fn="moneyflow_hsgt",
    description="沪深港通汇总: 南北向资金/成交(actual API: moneyflow_hsgt)",
)

HsgtTop10Fetcher = _make_standard_date_range_fetcher(
    "hsgt_top10",
    ["trade_date", "ts_code", "name", "buy_amount", "sell_amount",
     "net_amount"],
    rename_map={"ts_code": "stock_code"},
    description="沪深港通十大: 北向资金十大活跃股",
)

MarginFetcher = _make_standard_date_range_fetcher(
    "margin",
    ["trade_date", "rzye", "rzmre", "rqmcl", "rqyl", "rzrqye"],
    description="融资融券汇总: 两融余额/买入/偿还",
)

RepurchaseFetcher = _make_standard_date_range_fetcher(
    "repurchase",
    ["trade_date", "ts_code", "repurchase_vol", "repurchase_amount",
     "high_price", "low_price"],
    rename_map={"ts_code": "stock_code"},
    description="股票回购: 回购量/金额/价格区间",
)

ShiborFetcher = _make_standard_date_range_fetcher(
    "shibor",
    ["date", "on", "1w", "2w", "1m", "3m", "6m", "9m", "1y"],
    date_col="date",
    rename_map={"date": "trade_date"},
    description="Shibor: 隔夜/1周/3月等利率",
)

MoneysupplyFetcher = _make_standard_date_range_fetcher(
    "moneysupply",
    ["month", "m2", "m1", "m0", "m2_yoy", "m1_yoy", "m0_yoy"],
    date_col="month",
    rename_map={"month": "trade_date"},
    description="货币供应量: M2/M1/M0及同比 (REMOVED in tushare v1.4.29, no replacement)",
)

StkAccountFetcher = _make_standard_date_range_fetcher(
    "stk_account",
    ["date", "new_shares", "new_funds", "total", "active_users"],
    date_col="date",
    rename_map={"date": "trade_date"},
    description="股票账户: 新开/总户/活跃",
)

TradeCalFetcher = _make_standard_date_range_fetcher(
    "trade_cal",
    ["exchange", "cal_date", "is_open", "pretrade_date"],
    date_col="cal_date",
    rename_map={"cal_date": "trade_date", "exchange": "exchange"},
    description="交易日历: 交易日/非交易日",
)

NewShareFetcher = _make_standard_date_range_fetcher(
    "new_share",
    ["ts_code", "name", "ipo_date", "issue_price", "issue_amount",
     "list_date", "winning_rate"],
    date_col="list_date",
    rename_map={"ts_code": "stock_code"},
    extra_api_params={"end_date": datetime.now().strftime("%Y%m%d")},
    description="新股: 发行价/量/上市日期/中签率",
)

# Additional date-range fetchers
BlockTradeFetcher = _make_standard_date_range_fetcher(
    "block_trade",
    ["trade_date", "ts_code", "price", "vol", "amount", "buyer", "seller"],
    rename_map={"ts_code": "stock_code"},
    description="大宗交易: 成交价/数量/买卖方",
)

LimitListDFetcher = _make_standard_date_range_fetcher(
    "limit_list_d",
    ["trade_date", "ts_code", "industry", "name", "close", "pct_chg",
     "amount", "limit_amount", "float_mv", "total_mv", "turnover_rate",
     "fd_amount", "first_time", "last_time", "open_times",
     "up_stat", "limit_times", "limit", "board"],
    rename_map={"ts_code": "stock_code"},
    description="涨跌停列表: 当日涨停/跌停个股明细",
)




DailyFetcher = _make_standard_date_range_fetcher(
    "daily",
    ["ts_code", "trade_date", "open", "high", "low", "close",
     "pre_close", "vol", "amount", "pct_chg"],
    rename_map={"ts_code": "stock_code"},
    description="日线行情: 开高低收/成交量/成交额",
)


# ═══════════════════════════════════════════════════════════════════
# Static-List Fetchers (4 APIs)
# ═══════════════════════════════════════════════════════════════════

StockBasicFetcher = _make_standard_static_fetcher(
    "stock_basic",
    ["ts_code", "name", "area", "industry", "list_date", "delist_date",
     "is_hs", "exchange", "market"],
    rename_map={"ts_code": "stock_code"},
    extra_api_params={"list_status": "L"},
    description="股票列表: 名称/行业/上市日/交易所",
)

IndexBasicFetcher = _make_standard_static_fetcher(
    "index_basic",
    ["ts_code", "name", "market", "publisher", "index_type",
     "category", "base_date", "base_point", "list_date"],
    rename_map={"ts_code": "index_code"},
    extra_api_params={"market": "MSCI"},
    description="指数列表: 名称/发布方/基日/基点",
)

ThsIndexFetcher = _make_standard_static_fetcher(
    "ths_index",
    ["ts_code", "name", "count", "list_date"],
    rename_map={"ts_code": "index_code"},
    description="同花顺概念: 概念板块/股票数",
)

ThsMemberFetcher = _make_standard_static_fetcher(
    "ths_member",
    ["ts_code", "con_code", "in_date", "out_date"],
    rename_map={"ts_code": "index_code", "con_code": "stock_code"},
    description="同花顺概念成分: 成分股/入出时间",
)

# Additional static-list fetchers
IndexClassifyFetcher = _make_standard_static_fetcher(
    "index_classify",
    ["index_code", "industry_name", "level", "industry_code", "is_pub",
     "parent", "category"],
    rename_map={"industry_name": "name", "industry_code": "code"},
    description="申万行业分类: 行业/级别/编码",
)

OptBasicFetcher = _make_standard_static_fetcher(
    "opt_basic",
    ["ts_code", "exchange", "name", "per_unit", "opt_code",
     "opt_type", "call_put", "exercise_type", "exercise_price",
     "maturity_month", "list_price", "list_date", "delist_date"],
    description="期权合约: 名称/类型/行权价/到期日",
)

FutBasicFetcher = _make_standard_static_fetcher(
    "fut_basic",
    ["ts_code", "symbol", "exchange", "name", "fut_code",
     "list_date", "delist_date", "last_dtrade_date",
     "last_ddate", "quote_unit", "multiplier"],
    description="期货合约: 名称/上市日/乘数",
)

FundBasicFetcher = _make_standard_static_fetcher(
    "fund_basic",
    ["ts_code", "name", "management", "custodian", "fund_type",
     "found_date", "list_date", "issue_date", "benchmark",
     "delist_date", "exp_return"],
    description="基金基本信息: 名称/管理人/类型",
)

EtfBasicFetcher = _make_standard_static_fetcher(
    "etf_basic",
    ["ts_code", "csname", "extname", "cname", "index_code",
     "index_name", "exchange", "list_date", "delist_date", "mgr_name"],
    description="ETF基本信息: 名称/跟踪指数/管理人",
)





# ═══════════════════════════════════════════════════════════════════
# Registry
# ═══════════════════════════════════════════════════════════════════

EXTENDED_FETCHERS: dict[str, tuple[type, str]] = {
    # Per-stock
    "forecast":        (ForecastFetcher,        "业绩预告: 净利润预测区间"),
    "express":         (ExpressFetcher,         "业绩快报: 营收利润预览"),
    "income":          (IncomeFetcher,          "利润表: 营收成本利润"),
    "balancesheet":    (BalancesheetFetcher,    "资产负债表: 资产负债权益"),
    "cashflow":        (CashflowFetcher,        "现金流量表: 三表现金流"),
    "stk_holdertrade": (StkHoldertradeFetcher,  "股东增减持"),
    "share_float":     (ShareFloatFetcher,      "限售解禁: 流通股变化"),
    "namechange":      (NamechangeFetcher,      "股票更名"),
    "stk_managers":    (StkManagersFetcher,     "管理层信息"),
    "stk_rewards":     (StkRewardsFetcher,      "股权激励"),
    "adj_factor":      (AdjFactorFetcher,       "复权因子"),
    "stk_company":     (StkCompanyFetcher,      "公司基本信息"),
    "pledge_stat":     (PledgeStatFetcher,      "股权质押统计"),
    "pledge_detail":   (PledgeDetailFetcher,    "股权质押明细"),
    # Date-range
    "index_daily":     (IndexDailyFetcher,      "指数日线行情"),
    "index_weight":    (IndexWeightFetcher,     "指数权重"),
    "lhb":             (LhbFetcher,             "龙虎榜"),
    "lhb_detail":      (LhbDetailFetcher,       "龙虎榜明细"),
    "hsgt":            (HsgtFetcher,            "沪深港通汇总"),
    "hsgt_top10":      (HsgtTop10Fetcher,       "沪深港通十大活跃"),
    "margin":          (MarginFetcher,          "融资融券汇总"),
    "repurchase":      (RepurchaseFetcher,      "股票回购"),
    "shibor":          (ShiborFetcher,          "Shibor利率"),
    "moneysupply":     (MoneysupplyFetcher,     "货币供应量"),
    "stk_account":     (StkAccountFetcher,      "股票账户统计"),
    "trade_cal":       (TradeCalFetcher,        "交易日历"),
    "new_share":       (NewShareFetcher,        "新股发行"),
    "daily":           (DailyFetcher,           "日线行情"),
    "block_trade":     (BlockTradeFetcher,      "大宗交易"),
    "limit_list_d":    (LimitListDFetcher,      "涨跌停列表"),
    # Static list
    "stock_basic":     (StockBasicFetcher,      "股票列表"),
    "index_basic":     (IndexBasicFetcher,      "指数列表"),
    "ths_index":       (ThsIndexFetcher,        "同花顺概念板块"),
    "ths_member":      (ThsMemberFetcher,       "同花顺成分股"),
    "index_classify":  (IndexClassifyFetcher,   "申万行业分类"),
    "opt_basic":       (OptBasicFetcher,        "期权合约"),
    "fut_basic":       (FutBasicFetcher,        "期货合约"),
    "fund_basic":      (FundBasicFetcher,       "基金基本信息"),
    "etf_basic":       (EtfBasicFetcher,        "ETF基本信息"),
}


def register_extended_fetchers():
    """Register all extended fetchers into the main _FETCHER_REGISTRY."""
    from qsearch.data.tushare_fetcher import _FETCHER_REGISTRY
    for name, (cls, desc) in EXTENDED_FETCHERS.items():
        if name not in _FETCHER_REGISTRY:
            _FETCHER_REGISTRY[name] = (cls, desc)
