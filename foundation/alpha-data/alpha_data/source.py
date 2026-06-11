"""QuantGPT 本地 Parquet 数据源 — DuckDB 批量读取。

直接读取 QuantGPT ``data/`` 目录下的 parquet 文件，
实现 ``analysis_v2`` 的 ``AbstractDataSource`` 接口。

数据目录结构::

    data/
    ├── stocks/           # 个股日线 OHLCV (每只股票一个 parquet)
    │   ├── _index.parquet
    │   ├── sh_600000.parquet
    │   └── ...
    ├── factors/          # 估值因子 PE/PB/PS (每只股票一个 parquet)
    ├── fundamentals/     # 基本面财务指标
    ├── benchmark/        # 基准指数收益率
    ├── industry/         # 行业分类 (按月快照)
    ├── universe/         # 指数成分股列表
    └── dividends/        # 分红数据
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_QUANTGPT_ROOT = Path(__file__).resolve().parent.parent.parent.parent


def _normalize_date(d: str | None) -> str | None:
    if d is None:
        return None
    s = str(d)
    if re.match(r"^\d{8}$", s) and 1900 <= int(s[:4]) <= 2099:
        return f"{s[:4]}-{s[4:6]}-{s[6:8]}"
    return s


def _sym_to_file(symbol: str) -> str:
    """Convert symbol like 'sh.600000' to file name 'sh_600000'."""
    return symbol.replace(".", "_").replace("/", "_")


class QuantGPTDataSource:
    """读取 QuantGPT ``data/`` 目录下本地 parquet 文件的数据源。

    用法::

        ds = QuantGPTDataSource()
        daily = ds.get_stock_daily(["000001.XSHE"], start_date="2024-01-01")
    """

    def __init__(self, data_root: str | Path | None = None) -> None:
        self._data_root = Path(data_root) if data_root else _QUANTGPT_ROOT / "data"
        if not self._data_root.exists():
            raise FileNotFoundError(f"Data root not found: {self._data_root}")

        self._stock_dir = self._data_root / "stocks"
        self._factor_dir = self._data_root / "factors"
        self._fund_dir = self._data_root / "fundamentals"
        self._benchmark_dir = self._data_root / "benchmark"
        self._industry_dir = self._data_root / "industry"
        self._universe_dir = self._data_root / "universe"
        self._dividend_dir = self._data_root / "dividends"

        self._con = duckdb.connect()
        self._available = True

    # ── stock daily ──────────────────────────────────────────────

    def get_stock_daily(
        self,
        symbols: str | list[str],
        start_date: str | None = None,
        end_date: str | None = None,
        count: int | None = None,
        adjust: str = "qfq",
    ) -> pd.DataFrame | dict[str, pd.DataFrame]:
        single = isinstance(symbols, str)
        sym_list = [symbols] if single else list(symbols)
        # stock_code in parquet uses sh.600000 format; file names use sh_600000
        raw_syms = sym_list  # keep original (e.g. "sh.600000") for matching

        parts: list[pd.DataFrame] = []
        for s in sym_list:
            raw = s.split(".")[0] if "." in s else s
            fname = _sym_to_file(s)
            f = self._stock_dir / f"{fname}.parquet"
            if not f.exists():
                continue
            df = self._con.execute(f"SELECT * FROM '{f}'").fetchdf()
            if df.empty:
                continue
            df["stock_code"] = s  # use original symbol for matching
            parts.append(df)

        if not parts:
            empty = pd.DataFrame()
            return {s: empty for s in sym_list} if not single else empty

        panel = pd.concat(parts, ignore_index=True)
        panel = panel.sort_values(["trade_date", "stock_code"]).reset_index(drop=True)

        # date filter
        if start_date:
            panel = panel[panel["trade_date"] >= pd.Timestamp(start_date)]
        if end_date:
            panel = panel[panel["trade_date"] <= pd.Timestamp(end_date)]
        if count:
            dates = sorted(panel["trade_date"].unique())
            if len(dates) > count:
                cutoff = dates[-count]
                panel = panel[panel["trade_date"] >= cutoff]

        # rename to AbstractDataSource convention
        panel = panel.rename(columns={
            "trade_date": "date",
            "stock_code": "symbol",
        })
        panel["date"] = pd.to_datetime(panel["date"])

        if single:
            out = panel[panel["symbol"] == raw_syms[0]].copy()
            out = out.set_index("date").drop(columns=["symbol"])
            return out

        result: dict[str, pd.DataFrame] = {}
        for s in raw_syms:
            sub = panel[panel["symbol"] == s].copy()
            if sub.empty:
                result[s] = pd.DataFrame()
            else:
                result[s] = sub.set_index("date").drop(columns=["symbol"])
        return result

    def get_stock_minute(self, symbol: str, date: str, freq: str = "5min") -> pd.DataFrame:
        return pd.DataFrame()

    def get_call_auction(self, symbol: str, date: str) -> pd.DataFrame:
        return pd.DataFrame()

    def get_market_spot(self, date: str) -> pd.DataFrame:
        return pd.DataFrame()

    # ── valuation ────────────────────────────────────────────────

    def get_valuation(
        self,
        symbols: str | list[str],
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame | dict[str, pd.DataFrame]:
        single = isinstance(symbols, str)
        sym_list = [symbols] if single else list(symbols)
        raw_syms = [s.split(".")[0] for s in sym_list]

        parts: list[pd.DataFrame] = []
        for s in sym_list:
            raw = s.split(".")[0] if "." in s else s
            fname = _sym_to_file(s)
            f = self._factor_dir / f"{fname}.parquet"
            if not f.exists():
                continue
            df = self._con.execute(f"SELECT * FROM '{f}'").fetchdf()
            if df.empty:
                continue
            df["stock_code"] = raw
            parts.append(df)

        if not parts:
            empty = pd.DataFrame()
            return {s: empty for s in sym_list} if not single else empty

        panel = pd.concat(parts, ignore_index=True)
        panel = panel.sort_values(["trade_date", "stock_code"]).reset_index(drop=True)
        if start_date:
            panel = panel[panel["trade_date"] >= pd.Timestamp(start_date)]
        if end_date:
            panel = panel[panel["trade_date"] <= pd.Timestamp(end_date)]

        panel = panel.rename(columns={
            "trade_date": "date",
            "stock_code": "symbol",
            "pe": "pe_ratio",
            "pb": "pb_ratio",
            "ps": "ps_ratio",
        })
        panel["date"] = pd.to_datetime(panel["date"])

        if single:
            out = panel[panel["symbol"] == raw_syms[0]].copy()
            return out.set_index("date").drop(columns=["symbol"])
        result: dict[str, pd.DataFrame] = {}
        for s in raw_syms:
            sub = panel[panel["symbol"] == s].copy()
            result[s] = sub.set_index("date").drop(columns=["symbol"]) if not sub.empty else pd.DataFrame()
        return result

    def get_index_valuation(self, index_symbol: str, start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
        return pd.DataFrame()

    # ── financial ────────────────────────────────────────────────

    def get_financial(
        self, symbol: str, table: str = "income", period: str = "quarterly"
    ) -> pd.DataFrame:
        raw = symbol.split(".")[0] if "." in symbol else symbol
        fname = _sym_to_file(symbol)
        f = self._fund_dir / f"{fname}.parquet"
        if not f.exists():
            return pd.DataFrame()
        df = self._con.execute(f"SELECT * FROM '{f}'").fetchdf()
        if df.empty:
            return df
        df = df.rename(columns={"stock_code": "symbol"})
        df["pub_date"] = pd.to_datetime(df["pub_date"])
        df["stat_date"] = pd.to_datetime(df["stat_date"])
        df = df.set_index("pub_date")
        return df

    def get_finance_indicators(
        self, symbol: str, start_date: str | None = None, end_date: str | None = None
    ) -> pd.DataFrame:
        raw = symbol.split(".")[0] if "." in symbol else symbol
        fname = _sym_to_file(symbol)
        f = self._fund_dir / f"{fname}.parquet"
        if not f.exists():
            return pd.DataFrame()
        df = self._con.execute(f"SELECT * FROM '{f}'").fetchdf()
        if df.empty:
            return df
        df = df.rename(columns={"stock_code": "symbol"})
        df["pub_date"] = pd.to_datetime(df["pub_date"])
        if start_date:
            df = df[df["pub_date"] >= pd.Timestamp(start_date)]
        if end_date:
            df = df[df["pub_date"] <= pd.Timestamp(end_date)]
        return df.set_index("pub_date")

    def get_dividend(self, symbol: str) -> pd.DataFrame:
        return pd.DataFrame()

    def get_financial_batch(
        self, symbols: list[str], table: str = "income", period: str = "quarterly"
    ) -> dict[str, pd.DataFrame]:
        result: dict[str, pd.DataFrame] = {}
        for s in symbols:
            df = self.get_financial(s, table=table, period=period)
            if not df.empty:
                result[s] = df
        return result

    # ── index & industry ─────────────────────────────────────────

    def get_index_daily(
        self, symbol: str, start_date: str | None = None, end_date: str | None = None, count: int | None = None
    ) -> pd.DataFrame:
        # map symbol to benchmark file
        bm_map = {
            "000300.XSHG": "benchmark_hs300",
            "000905.XSHG": "benchmark_zz500",
            "000688.XSHG": "benchmark_csi1000",
            "000016.XSHG": "benchmark_sz50",
            "000001.XSHG": "benchmark_hs300",
        }
        fname = bm_map.get(symbol, f"benchmark_{symbol.split('.')[0]}")
        f = self._benchmark_dir / f"{fname}.parquet"
        if not f.exists():
            return pd.DataFrame()
        df = self._con.execute(f"SELECT * FROM '{f}'").fetchdf()
        if df.empty:
            return df
        df = df.rename(columns={"trade_date": "date", "daily_return": "change_pct"})
        df["date"] = pd.to_datetime(df["date"])
        df["change_pct"] = df["change_pct"] * 100
        if start_date:
            df = df[df["date"] >= pd.Timestamp(start_date)]
        if end_date:
            df = df[df["date"] <= pd.Timestamp(end_date)]
        if count:
            df = df.tail(count)
        return df.set_index("date")

    def get_index_components(self, index_symbol: str, date: str) -> list[str]:
        # load the latest universe file for this index
        pattern = {
            "000300.XSHG": "hs300",
            "000905.XSHG": "zz500",
            "000688.XSHG": "csi1000",
            "000016.XSHG": "sz50",
            "csi500": "zz500",
            "csi1000": "csi1000",
            "hs300": "hs300",
            "sz50": "sz50",
        }.get(index_symbol, index_symbol.lower())

        files = sorted(self._universe_dir.glob(f"*{pattern}*.txt"))
        if not files:
            files = sorted(self._universe_dir.glob(f"all_a_*.txt"))
        if not files:
            return []
        lines = files[-1].read_text(encoding="utf-8").strip().splitlines()
        return [l.strip() for l in lines if l.strip()]

    def get_industry_daily(self, industry_name: str, start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
        return pd.DataFrame()

    def get_industry_list(self, level: str = "sw_l1") -> list[str]:
        return []

    def get_industry_classification(self, symbols: list[str], level: str = "sw_l1") -> pd.DataFrame:
        # load latest industry snapshot
        files = sorted(self._industry_dir.glob("*.parquet"))
        if not files:
            return pd.DataFrame(columns=["symbol", "industry", "industry_code"])
        df = self._con.execute(f"SELECT * FROM '{files[-1]}'").fetchdf()
        sym_set = set(symbols)
        df = df[df["stock_code"].isin(sym_set)].copy()
        df = df.rename(columns={"stock_code": "symbol"})
        if "industry_code" not in df.columns:
            df["industry_code"] = ""
        return df[["symbol", "industry", "industry_code"]]

    # ── macro (not available) ────────────────────────────────────

    def get_bond_yield(self, start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
        return pd.DataFrame()

    def get_cpi_data(self, start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
        return pd.DataFrame()

    def get_ppi_data(self, start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
        return pd.DataFrame()

    def get_pmi_index(self, start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
        return pd.DataFrame()

    def get_gdp(self, start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
        return pd.DataFrame()

    def get_foreign_trade(self, start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
        return pd.DataFrame()

    def get_m2_supply(self, start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
        return pd.DataFrame()

    def get_social_financing(self, start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
        return pd.DataFrame()

    def get_shibor_rate(self, start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
        return pd.DataFrame()

    def get_gold_price(self, start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
        return pd.DataFrame()

    def get_crude_oil(self, start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
        return pd.DataFrame()

    def get_currency_exchange_rate(self, start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
        return pd.DataFrame()

    def get_macro_indicator(self, indicator_type: str, start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
        return pd.DataFrame()

    def get_macro_series(self, indicators: list[str], start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
        return pd.DataFrame()

    # ── money flow ───────────────────────────────────────────────

    def get_money_flow(self, symbol: str, start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
        return pd.DataFrame()

    def get_north_money(self, start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
        return pd.DataFrame()

    def get_north_money_holdings(self, symbol: str, start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
        return pd.DataFrame()

    # ── auxiliary ────────────────────────────────────────────────

    def get_trading_calendar(
        self, start_date: str | None = None, end_date: str | None = None, count: int | None = None
    ) -> pd.DatetimeIndex:
        dates = self._con.execute(
            "SELECT DISTINCT trade_date FROM '/Users/fengzhi/Downloads/git2/QuantGPT/data/stocks/sh_600000.parquet' ORDER BY trade_date"
        ).fetchdf()["trade_date"]
        if start_date:
            dates = dates[dates >= pd.Timestamp(start_date)]
        if end_date:
            dates = dates[dates <= pd.Timestamp(end_date)]
        if count:
            dates = dates.tail(count)
        return pd.DatetimeIndex(dates.sort_values())

    def get_stock_info(self, symbol: str) -> dict:
        raw = symbol.split(".")[0]
        f = self._stock_dir / f"{raw}.parquet"
        if not f.exists():
            return {"name": raw, "industry": "", "list_date": None, "delist_date": None}
        df = self._con.execute(f"SELECT MIN(trade_date) as list_date FROM '{f}'").fetchdf()
        list_date = df["list_date"].iloc[0]
        return {
            "name": raw,
            "industry": "",
            "list_date": str(list_date.date()) if pd.notna(list_date) else None,
            "delist_date": None,
        }

    def get_ah_premium(self, symbol: str, start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
        return pd.DataFrame()

    def get_margin_trading(self, symbol: str, start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
        return pd.DataFrame()

    # ── trading events ───────────────────────────────────────────

    def get_dragon_tiger_list(self, date: str) -> pd.DataFrame:
        return pd.DataFrame()

    def get_dragon_tiger_summary(self, symbol: str, start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
        return pd.DataFrame()

    def get_limit_up_pool(self, date: str, pool_type: str = "today") -> pd.DataFrame:
        return pd.DataFrame()

    def get_limit_down_pool(self, date: str) -> pd.DataFrame:
        return pd.DataFrame()

    def get_limit_stats(self, start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
        return pd.DataFrame()

    def get_limit_list(self, symbol: str, start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
        return pd.DataFrame()

    def get_block_deal(self, symbol: str, start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
        return pd.DataFrame()

    def get_block_deal_summary(self, date: str) -> pd.DataFrame:
        return pd.DataFrame()

    # ── corporate events ─────────────────────────────────────────

    def get_equity_pledge(self, symbol: str, start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
        return pd.DataFrame()

    def get_restricted_release(self, symbol: str | None = None, start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
        return pd.DataFrame()

    def get_goodwill_data(self, symbol: str, start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
        return pd.DataFrame()

    def get_repurchase_data(self, symbol: str, start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
        return pd.DataFrame()

    def get_performance_forecast(self, symbol: str, start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
        return pd.DataFrame()

    def get_performance_express(self, symbol: str, start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
        return pd.DataFrame()

    def get_institutional_research(self, symbol: str, start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
        return pd.DataFrame()

    # ── concept ──────────────────────────────────────────────────

    def get_concept_list(self) -> pd.DataFrame:
        return pd.DataFrame()

    def get_concept_constituents(self, concept_code: str) -> pd.DataFrame:
        return pd.DataFrame()

    def get_stock_industry(self, symbol: str) -> dict:
        return {}

    def get_name_history(self, symbol: str) -> pd.DataFrame:
        return pd.DataFrame()

    def get_st_stocks(self) -> list[str]:
        return []

    # ── fund & convertible bond ──────────────────────────────────

    def get_etf_list(self) -> pd.DataFrame:
        return pd.DataFrame()

    def get_etf_hist(self, symbol: str, start_date: str | None = None, end_date: str | None = None, count: int | None = None) -> pd.DataFrame:
        return pd.DataFrame()

    def get_fund_nav(self, symbol: str, start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
        return pd.DataFrame()

    def get_convert_bond_list(self) -> pd.DataFrame:
        return pd.DataFrame()

    def get_convert_bond_hist(self, symbol: str, start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
        return pd.DataFrame()

    def get_fund_portfolio(self, fund_code: str) -> pd.DataFrame:
        return pd.DataFrame()

    def get_lof_list(self) -> pd.DataFrame:
        return pd.DataFrame()

    # ── shareholder ──────────────────────────────────────────────

    def get_top_shareholders(self, symbol: str, start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
        return pd.DataFrame()

    def get_top10_float_shareholders(self, symbol: str, start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
        return pd.DataFrame()

    def get_institution_holdings(self, symbol: str, start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
        return pd.DataFrame()

    def get_shareholder_changes(self, symbol: str, start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
        return pd.DataFrame()

    # ── misc ─────────────────────────────────────────────────────

    def is_available(self) -> bool:
        return self._available

    def get_supported_markets(self) -> list[str]:
        return ["A"]

    def list_series(self, symbol: str, category: str | None = None) -> list[Any]:
        return []

    def describe_series(self, series_id: str) -> Any:
        raise NotImplementedError

    def _normalize_symbol(self, symbol: str | None) -> str | None:
        if symbol is None:
            return None
        return symbol.split(".")[0] if "." in symbol else symbol

    def _normalize_date(self, date: str | None) -> str | None:
        return _normalize_date(date)

    def _set_datetime_index(self, df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame()
        df = df.copy()
        if date_col in df.columns:
            df[date_col] = pd.to_datetime(df[date_col])
            df = df.set_index(date_col)
        df.index = pd.DatetimeIndex(df.index)
        return df.sort_index()

    def _to_numeric_cols(self, df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
        for col in cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        return df

    def _normalize_df_columns(self, df: pd.DataFrame, col_map: dict[str, str]) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame()
        return df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

    def _empty_df(self) -> pd.DataFrame:
        return pd.DataFrame()

    def _require_available(self) -> None:
        if not self._available:
            raise RuntimeError(f"{type(self).__name__} data source is not available")
