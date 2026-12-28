"""QSearch DataProvider backed by quant-data-platform (``qdata``).

Replaces the removed legacy ``qsearch.data`` package with a fail-closed,
strictly causal adapter over the canonical ``qdata`` read-only ``DataClient``.

Design invariants
-----------------
1. **Single source of truth**: all market, alternative, industry, and PIT
   fundamental data is read from ``qdata`` (never synthetic/mock fallbacks).
2. **Strict ordering & zero cross-stock leakage**: every returned long table is
   sorted by ``["stock_code", "trade_date"]`` with a clean ``RangeIndex`` and
   derived columns (``returns``, ``vwap``, ``adv20``) are computed strictly
   within each ``stock_code`` group.
3. **PIT-safe merges**: optional PIT datasets (such as ``fina_indicator``) are
   aligned via backward ``merge_asof`` on ``pub_date <= trade_date`` so future
   disclosures can never leak into historical rows.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

UNIVERSE_INDEX_CODES: dict[str, str | None] = {
    "hs300": "000300.SH",
    "000300.sh": "000300.SH",
    "csi500": "000905.SH",
    "zz500": "000905.SH",
    "000905.sh": "000905.SH",
    "csi800": "000906.SH",
    "zz800": "000906.SH",
    "000906.sh": "000906.SH",
    "csi1000": "000852.SH",
    "zz1000": "000852.SH",
    "000852.sh": "000852.SH",
    "sz50": "000016.SH",
    "000016.sh": "000016.SH",
    "csi2000": "932000.CSI",
    "932000.csi": "932000.CSI",
    "all_a": None,
    "full_a": None,
    "small_scale": None,
}

# Maps legacy QSearch / Tushare API names to canonical qdata dataset names.
TUSHARE_TO_QDATA_DATASET: dict[str, str] = {
    "daily_basic": "daily_basic",
    "stk_limit": "stk_limit_price",
    "stk_limit_price": "stk_limit_price",
    "moneyflow": "money_flow",
    "money_flow": "money_flow",
    "margin_detail": "margin_trading",
    "margin_trading": "margin_trading",
    "north_holdings": "north_holdings",
    "news_sentiment": "news_sentiment_daily",
    "news_sentiment_daily": "news_sentiment_daily",
    "hot_rank": "stock_hot_rank",
    "stock_hot_rank": "stock_hot_rank",
    "st_history": "st_history",
    "fina_indicator": "fina_indicator",
}

# High-frequency daily/near-real-time alternative datasets merged when present.
_DEFAULT_ALT_DATASETS: tuple[str, ...] = (
    "daily_basic",
    "money_flow",
    "stk_limit_price",
    "margin_trading",
    "north_holdings",
    "news_sentiment_daily",
    "stock_hot_rank",
    "st_history",
)

_PRICE_RENAME_MAP: dict[str, str] = {
    "symbol": "stock_code",
    "ts_code": "stock_code",
    "code": "stock_code",
    "date": "trade_date",
    "change_pct": "pct_change",
}

_DROP_INTERNAL_COLS: frozenset[str] = frozenset({"_source", "fetch_date"})


def _import_qdata() -> tuple[Any, Any, Any, Any]:
    """Import ``qdata`` lazily with an actionable error if unavailable."""
    try:
        from qdata import DataQuery, ResultStatus, __version__, open_client
        if not __version__.startswith("2."):
            raise RuntimeError("Install qdata v2 with pip install -r requirements-qdata.txt")
        from qdata.api.models import Filter
    except ImportError as exc:
        raise ImportError(
            "quant-data-platform (`qdata`) is required by qsearch.data.DataProvider. "
            "Install it via `pip install -e /path/to/quant-data-platform`."
        ) from exc
    return open_client, DataQuery, Filter, ResultStatus


def _resolve_qdata_root(qdata_root: str | Path | None) -> Path:
    """Resolve the qdata canonical lake root directory (fail-closed)."""
    candidates: list[str | Path] = []
    if qdata_root is not None:
        candidates.append(qdata_root)
    for env_key in ("QDATA_ROOT", "QDATA_MARKET_DATA_DIR", "QUANT_DATA_PLATFORM_ROOT", "QDATA_LAKE_ROOT"):
        val = os.environ.get(env_key)
        if val:
            candidates.append(val)
    for cand in candidates:
        p = Path(cand).expanduser()
        if p.name in {"market_data", "snapshots"}:
            p = p.parent
        if p.is_dir():
            return p
    raise RuntimeError(
        "qdata root directory not configured or does not exist. "
        "Pass `qdata_root=...` to DataProvider or set the `QDATA_ROOT` environment variable."
    )


def _normalize_long_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize symbol/date column names and drop internal provenance columns."""
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    rename = {k: v for k, v in _PRICE_RENAME_MAP.items() if k in out.columns and v not in out.columns}
    if rename:
        out = out.rename(columns=rename)
    drop_cols = [c for c in _DROP_INTERNAL_COLS if c in out.columns]
    if drop_cols:
        out = out.drop(columns=drop_cols)
    if "stock_code" in out.columns:
        out["stock_code"] = out["stock_code"].astype(str)
    if "trade_date" in out.columns:
        out["trade_date"] = pd.to_datetime(out["trade_date"])
    return out


def _daily_valuation(frame: pd.DataFrame) -> pd.DataFrame:
    """Match the daily_basic convention without using later revisions."""
    if frame.empty:
        return frame
    out = frame.copy()
    if "pub_date" in out.columns:
        published = pd.to_datetime(out["pub_date"], errors="coerce")
        if getattr(published.dt, "tz", None) is not None:
            published = published.dt.tz_localize(None)
        td = pd.to_datetime(out["trade_date"], errors="coerce")
        if getattr(td.dt, "tz", None) is not None:
            td = td.dt.tz_localize(None)
        out["_pub_ts"] = published
        out = out.loc[published.notna() & (published <= td)].copy()
        out = out.sort_values(["_pub_ts", "stock_code", "trade_date"], kind="mergesort")
        out = out.drop_duplicates(["stock_code", "trade_date"], keep="last")
        out = out.drop(columns=["pub_date", "_pub_ts"], errors="ignore")
    else:
        out = out.drop_duplicates(["stock_code", "trade_date"], keep="last")
    for source, field in (("market_cap", "total_mv"), ("circulating_market_cap", "circ_mv")):
        if source in out.columns:
            out[field] = pd.to_numeric(out[source], errors="coerce") / 10000.0
    if "pb_ratio" in out.columns:
        out["pb"] = out["pb_ratio"]
    # Free-float turnover (turnover_rate_f) has no equivalent here.
    return out.dropna(axis=1, how="all")


class QDataProvider:
    """Canonical QSearch ``DataProvider`` backed by ``qdata.DataClient``."""

    def __init__(
        self,
        qdata_root: str | Path | None = None,
        snapshot: str = "latest",
        *,
        client: Any | None = None,
        default_adjustment: str = "hfq",
    ) -> None:
        self._qdata_root = Path(qdata_root).expanduser() if qdata_root is not None else None
        self._snapshot = snapshot
        self._client = client
        self._default_adjustment = default_adjustment

    def _get_client(self) -> Any:
        if self._client is None:
            open_client, _, _, _ = _import_qdata()
            root = _resolve_qdata_root(self._qdata_root)
            snapshot = self._snapshot
            if snapshot == "latest":
                snapshot = os.environ.get("QDATA_SNAPSHOT_ID", "").strip() or "latest"
            if snapshot == "latest":
                snapshot = (root / "snapshots" / "CURRENT").read_text(encoding="utf-8").strip()
            if not snapshot or snapshot == "latest" or Path(snapshot).name != snapshot:
                raise RuntimeError(f"Invalid qdata snapshot id: {snapshot!r}")
            manifest = root / "snapshots" / f"{snapshot}.json"
            state = json.loads(manifest.read_text(encoding="utf-8"))
            if (state.get("snapshot_id") != snapshot or state.get("status") != "COMMITTED"
                    or not state.get("partitions")):
                raise RuntimeError(f"Invalid qdata publication: {manifest}")
            self._qdata_root = root
            self._client = open_client(root, snapshot=snapshot).snapshot(snapshot)
            self._snapshot = snapshot
        return self._client

    def _query_dataset(
        self,
        dataset: str,
        *,
        instruments: Sequence[str] = (),
        start: str | None = None,
        end: str | None = None,
        columns: Sequence[str] = (),
        filters: Sequence[Any] = (),
        adjustment: str = "none",
        all_revisions: bool = False,
        optional: bool = False,
    ) -> pd.DataFrame:
        _, DataQuery, _, ResultStatus = _import_qdata()
        client = self._get_client()
        query = DataQuery(
            dataset=dataset,
            instruments=tuple(instruments) if instruments else (),
            start=start or None,
            end=end or None,
            columns=tuple(columns) if columns else (),
            filters=tuple(filters) if filters else (),
            snapshot_id=self._snapshot,
            adjustment=adjustment,
            all_revisions=all_revisions,
        )
        result = client.query(query)
        for warning in getattr(result, "warnings", ()):
            if warning.code in {"PARTITION_UNREADABLE", "ADJ_FACTOR_MISSING", "ADJ_FACTOR_UNUSABLE"}:
                raise RuntimeError(f"{warning.code}: {warning.message}")

        if result.status in (ResultStatus.FAILED, ResultStatus.UNSUPPORTED):
            raise RuntimeError(f"qdata query failed for dataset={dataset}: {result.warnings}")
        if result.status == ResultStatus.MISSING and optional:
            # FullA publishes canonical names. Only switch when a table is
            # absent from the pinned publication, never on a failed read.
            if dataset == "daily_basic":
                valuation = self._query_dataset(
                    "stock_valuation", instruments=instruments, start=start, end=end,
                    all_revisions=True, optional=True,
                )
                return _daily_valuation(valuation)
            if dataset == "fina_indicator":
                return self._query_dataset(
                    "finance_indicators", instruments=instruments, start=start, end=end,
                    all_revisions=True, optional=True,
                )
            if dataset == "industry":
                return self._query_dataset("stock_info", optional=True)
        if result.status in (ResultStatus.MISSING, ResultStatus.EMPTY):
            return pd.DataFrame()
        return _normalize_long_frame(result.data)

    def load_pit_universe_snapshots(
        self,
        universe: str = "all_a",
        start_date: str = "",
        end_date: str = "",
    ) -> pd.DataFrame:
        """Load historical PIT index constituent snapshots (no survivorship bias).

        Prefers ``index_weight`` (historical monthly snapshots) and falls back
        to ``index_components`` only when ``index_weight`` is unavailable.
        Returns an empty DataFrame for ``all_a`` / ``full_a`` / ``small_scale``.
        """
        key = (universe or "all_a").strip().lower()
        if key not in UNIVERSE_INDEX_CODES:
            raise ValueError(f"Unknown universe: {universe!r}. Known: {sorted(UNIVERSE_INDEX_CODES)}")
        index_code = UNIVERSE_INDEX_CODES[key]
        if index_code is None:
            return pd.DataFrame(columns=["trade_date", "stock_code"])

        _, _, Filter, _ = _import_qdata()
        snap_df = pd.DataFrame()
        for dataset_name in ("index_weight", "index_components"):
            part = self._query_dataset(
                dataset_name,
                end=end_date or None,
                filters=(Filter("index_code", "eq", index_code),),
                optional=True,
            )
            if not part.empty and "stock_code" in part.columns:
                snap_df = part
                if dataset_name == "index_components":
                    logger.warning(
                        "[QDataProvider] `index_weight` unavailable for %s; falling back to "
                        "`index_components`. Multi-year windows may carry survivorship bias.",
                        index_code,
                    )
                break

        if snap_df.empty or "stock_code" not in snap_df.columns:
            return pd.DataFrame(columns=["trade_date", "stock_code"])

        out = snap_df.copy()
        out["stock_code"] = out["stock_code"].astype(str)
        if "trade_date" in out.columns and out["trade_date"].notna().any():
            out["trade_date"] = pd.to_datetime(out["trade_date"]).dt.tz_localize(None).dt.normalize()
            out = out.dropna(subset=["trade_date", "stock_code"])
            out = out.drop_duplicates(subset=["trade_date", "stock_code"], keep="last")
            if start_date:
                start_ts = pd.Timestamp(start_date).normalize()
                before = out.loc[out["trade_date"] < start_ts]
                on_or_after = out.loc[out["trade_date"] >= start_ts]
                if not before.empty:
                    latest_before = before["trade_date"].max()
                    out = pd.concat(
                        [before.loc[before["trade_date"] == latest_before], on_or_after],
                        ignore_index=True,
                    )
                else:
                    out = on_or_after
            out = out.sort_values(["trade_date", "stock_code"]).reset_index(drop=True)
            if start_date and end_date:
                span_days = (pd.Timestamp(end_date) - pd.Timestamp(start_date)).days
                if span_days > 45 and out["trade_date"].nunique() <= 1:
                    logger.warning(
                        "[QDataProvider] Only %d constituent snapshot(s) found for %s over %d days "
                        "(%s ~ %s); verify `index_weight` history to avoid survivorship bias.",
                        int(out["trade_date"].nunique()),
                        index_code,
                        span_days,
                        start_date,
                        end_date,
                    )
        else:
            out["trade_date"] = pd.NaT
            out = out.drop_duplicates(subset=["stock_code"], keep="last").reset_index(drop=True)

        return out[["trade_date", "stock_code"]]

    @staticmethod
    def _build_pit_membership_series(df: pd.DataFrame, snap_df: pd.DataFrame) -> pd.Series:
        """Map strictly causal forward-filled PIT membership onto ``df`` rows."""
        if df.empty:
            return pd.Series(dtype=bool, index=df.index)
        if snap_df.empty:
            return pd.Series(True, index=df.index, dtype=bool)
        if "trade_date" not in snap_df.columns or snap_df["trade_date"].isna().all():
            members = set(snap_df["stock_code"].astype(str).unique())
            return df["stock_code"].astype(str).isin(members)

        snap = snap_df.dropna(subset=["trade_date", "stock_code"]).copy()
        snap["trade_date"] = pd.to_datetime(snap["trade_date"]).dt.tz_localize(None).dt.normalize()
        snap["stock_code"] = snap["stock_code"].astype(str)
        snap = snap.drop_duplicates(subset=["trade_date", "stock_code"], keep="last")
        snap["_m"] = 1.0
        snap_piv = snap.pivot(index="trade_date", columns="stock_code", values="_m")

        row_dates = pd.to_datetime(df["trade_date"]).dt.tz_localize(None).dt.normalize()
        trade_dates = pd.DatetimeIndex(sorted(row_dates.unique()))
        symbols = pd.Index(sorted(df["stock_code"].astype(str).unique()))
        all_dates = trade_dates.union(snap_piv.index).sort_values()

        # Absent symbols on a snapshot date are NOT members (0.0); forward-fill strictly (never bfill!).
        filled = (
            snap_piv.fillna(0.0)
            .reindex(index=all_dates)
            .ffill()
            .reindex(index=trade_dates, columns=symbols)
            .fillna(0.0)
        )
        member_matrix = filled.to_numpy(dtype=np.float64) > 0.5
        date_pos = filled.index.get_indexer(row_dates)
        sym_pos = filled.columns.get_indexer(df["stock_code"].astype(str))
        valid = (date_pos >= 0) & (sym_pos >= 0)
        result = np.zeros(len(df), dtype=bool)
        if valid.any():
            result[valid] = member_matrix[date_pos[valid], sym_pos[valid]]
        return pd.Series(result, index=df.index, dtype=bool)

    def resolve_universe(
        self,
        universe: str = "all_a",
        as_of_date: str | None = None,
    ) -> list[str]:
        """Resolve a universe name to PIT index member stock codes on ``as_of_date``.

        Returns an empty list for ``all_a`` / ``full_a`` (meaning no instrument
        filter). For named indices (``hs300``, ``csi500``, ``csi800``, ``csi1000``, etc.),
        returns members from the latest ``index_weight`` snapshot (falling back to
        ``index_components``) on or before ``as_of_date``.
        """
        snap_df = self.load_pit_universe_snapshots(universe, end_date=as_of_date or "")
        if snap_df.empty or "stock_code" not in snap_df.columns:
            return []
        if "trade_date" in snap_df.columns and snap_df["trade_date"].notna().any():
            latest_dt = snap_df["trade_date"].max()
            snap_df = snap_df.loc[snap_df["trade_date"] == latest_dt]
        return sorted(snap_df["stock_code"].dropna().astype(str).unique().tolist())

    def load_price_data(
        self,
        universe: str = "all_a",
        start_date: str = "",
        end_date: str = "",
        *,
        adjustment: str | None = None,
        stock_codes: Sequence[str] | None = None,
        include_alt: bool = True,
        pit_filter: bool = True,
    ) -> pd.DataFrame:
        """Load strictly causal, PIT-safe, scale-matched OHLCV + alt data.

        - For named index universes (when ``stock_codes`` is None), queries ALL
          historical ever-members from ``index_weight`` snapshots across
          ``[start_date, end_date]`` and attaches a strictly forward-filled
          ``in_universe`` boolean column (no end-date survivorship bias).
        - When ``adjustment != "none"``, scales unadjusted ``amount / volume``
          by ``close / raw_close`` so ``vwap`` matches the adjusted price scale.
        - Set ``pit_filter=False`` to retain continuous pre-entry history for
          rolling indicators while letting ``long_to_wide_panel`` mask
          ``eligible`` using ``in_universe``.
        """
        adj = adjustment if adjustment is not None else self._default_adjustment
        if adj == "qfq":
            logger.warning(
                "[QDataProvider] adjustment='qfq' anchors to snapshot max date in qdata "
                "and can introduce lookahead into historical price levels; prefer 'hfq' for PIT research."
            )

        instruments: Sequence[str] = ()
        snap_df = pd.DataFrame(columns=["trade_date", "stock_code"])
        if stock_codes is not None:
            instruments = tuple(str(s) for s in stock_codes)
        else:
            snap_df = self.load_pit_universe_snapshots(
                universe, start_date=start_date, end_date=end_date
            )
            if not snap_df.empty:
                instruments = tuple(sorted(snap_df["stock_code"].dropna().astype(str).unique().tolist()))

        df = self._query_dataset(
            "stock_daily",
            instruments=instruments,
            start=start_date or None,
            end=end_date or None,
            adjustment=adj,
            optional=False,
        )
        if df.empty:
            raise RuntimeError(
                f"No stock_daily data returned from qdata for universe={universe!r}, "
                f"start_date={start_date!r}, end_date={end_date!r}"
            )

        df = (
            df.drop_duplicates(subset=["stock_code", "trade_date"], keep="last")
            .sort_values(["stock_code", "trade_date"])
            .reset_index(drop=True)
        )

        # Causal per-stock derived columns (zero cross-stock leakage)
        if "returns" not in df.columns and "close" in df.columns:
            df["returns"] = df.groupby("stock_code", sort=False)["close"].pct_change(fill_method=None)
        if "vwap" not in df.columns and "amount" in df.columns and "volume" in df.columns:
            vol = df["volume"].to_numpy(dtype=np.float64, na_value=np.nan)
            amt = df["amount"].to_numpy(dtype=np.float64, na_value=np.nan)
            close = (
                df["close"].to_numpy(dtype=np.float64, na_value=np.nan)
                if "close" in df.columns
                else np.full(len(df), np.nan)
            )
            if adj != "none" and "close" in df.columns:
                raw_df = self._query_dataset(
                    "stock_daily",
                    instruments=df["stock_code"].unique().tolist(),
                    start=start_date or None,
                    end=end_date or None,
                    columns=("symbol", "date", "close"),
                    adjustment="none",
                    optional=True,
                )
                if not raw_df.empty and {"stock_code", "trade_date", "close"}.issubset(raw_df.columns):
                    raw_sub = (
                        raw_df[["stock_code", "trade_date", "close"]]
                        .drop_duplicates(subset=["stock_code", "trade_date"], keep="last")
                        .rename(columns={"close": "__raw_close__"})
                    )
                    merged_raw = df[["stock_code", "trade_date"]].merge(
                        raw_sub, on=["stock_code", "trade_date"], how="left"
                    )
                    raw_close = merged_raw["__raw_close__"].to_numpy(dtype=np.float64, na_value=np.nan)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        adj_ratio = np.where(
                            (raw_close > 0.0) & np.isfinite(raw_close) & np.isfinite(close),
                            close / raw_close,
                            1.0,
                        )
                        raw_vwap = np.where((vol > 0.0) & (amt > 0.0), amt / vol, raw_close)
                        vwap = raw_vwap * adj_ratio
                        df["vwap"] = np.where(np.isfinite(vwap) & (vwap > 0.0), vwap, close)
                else:
                    logger.warning(
                        "[QDataProvider] Raw unadjusted close unavailable to scale VWAP for adjustment=%r; "
                        "falling back to adjusted close.",
                        adj,
                    )
                    df["vwap"] = close
            else:
                with np.errstate(divide="ignore", invalid="ignore"):
                    vwap = np.where((vol > 0.0) & (amt > 0.0), amt / vol, close)
                    df["vwap"] = np.where(np.isfinite(vwap) & (vwap > 0.0), vwap, close)
        if "adv20" not in df.columns and "amount" in df.columns:
            df["adv20"] = df.groupby("stock_code", sort=False)["amount"].transform(
                lambda s: s.rolling(20, min_periods=1).mean()
            )

        # Attach strictly causal PIT universe membership column
        df["in_universe"] = self._build_pit_membership_series(df, snap_df)

        if include_alt:
            alt_df = self.load_all_tushare(
                api_names=list(_DEFAULT_ALT_DATASETS),
                stock_codes=df["stock_code"].unique().tolist(),
                start_date=start_date,
                end_date=end_date,
            )
            if not alt_df.empty:
                new_cols = [c for c in alt_df.columns if c not in ("stock_code", "trade_date") and c not in df.columns]
                if new_cols:
                    df = df.merge(
                        alt_df[["stock_code", "trade_date"] + new_cols],
                        on=["stock_code", "trade_date"],
                        how="left",
                    )

        if pit_filter and "in_universe" in df.columns:
            df = df.loc[df["in_universe"]].copy()

        return df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)

    load_market_data = load_price_data

    def load_industry_map(self) -> pd.DataFrame:
        """Load stock-to-industry mapping from qdata ``industry`` dataset."""
        df = self._query_dataset("industry", optional=True)
        if df.empty or "stock_code" not in df.columns:
            return pd.DataFrame(columns=["stock_code", "industry"])
        if "industry" not in df.columns and "industry_l1" in df.columns:
            df = df.rename(columns={"industry_l1": "industry"})
        cols = [c for c in ("stock_code", "industry", "industry_l2", "industry_l3") if c in df.columns]
        return df[cols].drop_duplicates(subset=["stock_code"], keep="last").reset_index(drop=True)

    def load_fundamental_data(
        self,
        price_df: pd.DataFrame,
        fields: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        """Merge daily valuation (``daily_basic``) and optional PIT ``fina_indicator``."""
        if price_df is None or price_df.empty:
            return price_df
        out = price_df.copy()
        out["trade_date"] = pd.to_datetime(out["trade_date"])
        out["stock_code"] = out["stock_code"].astype(str)

        stocks = out["stock_code"].unique().tolist()
        start_s = out["trade_date"].min().strftime("%Y-%m-%d")
        end_s = out["trade_date"].max().strftime("%Y-%m-%d")
        requested = set(fields) if fields else None

        # 1. Daily valuation & market-cap fields (daily_basic)
        basic_df = self._query_dataset(
            "daily_basic",
            instruments=stocks,
            start=start_s,
            end=end_s,
            optional=True,
        )
        if not basic_df.empty and {"stock_code", "trade_date"}.issubset(basic_df.columns):
            basic_df = basic_df.drop_duplicates(subset=["stock_code", "trade_date"], keep="last")
            add_cols = [
                c for c in basic_df.columns
                if c not in ("stock_code", "trade_date")
                and c not in out.columns
                and (requested is None or c in requested)
            ]
            if add_cols:
                out = out.merge(
                    basic_df[["stock_code", "trade_date"] + add_cols],
                    on=["stock_code", "trade_date"],
                    how="left",
                )

        # 2. Optional PIT financial indicators via strict backward merge_asof on pub_date <= trade_date
        if requested is not None:
            remaining = requested - set(out.columns)
        else:
            remaining = set()
        if remaining:
            fina_df = self._query_dataset(
                "fina_indicator",
                instruments=stocks,
                end=end_s,
                all_revisions=True,
                optional=True,
            )
            if not fina_df.empty and {"stock_code", "pub_date"}.issubset(fina_df.columns):
                fina_df = fina_df.copy()
                fina_df["pub_date"] = pd.to_datetime(fina_df["pub_date"], errors="coerce")
                fina_df = fina_df.dropna(subset=["pub_date"])
                fina_cols = [c for c in fina_df.columns if c in remaining and c not in out.columns]
                if fina_cols and not fina_df.empty:
                    # merge_asof requires global sort by join key (date)
                    left = out.sort_values(["trade_date", "stock_code"]).reset_index(drop=True)
                    period_col = next((c for c in ("report_date", "end_date") if c in fina_df.columns), None)
                    right_cols = ["stock_code", "pub_date"] + (
                        [period_col] if period_col and period_col not in fina_cols else []
                    ) + fina_cols
                    sort_keys = ["pub_date", "stock_code"] + ([period_col] if period_col else [])
                    right = (
                        fina_df[right_cols]
                        .sort_values(sort_keys, kind="mergesort")
                        .drop_duplicates(subset=["stock_code", "pub_date"], keep="last")
                    )
                    if period_col and period_col not in fina_cols:
                        right = right.drop(columns=[period_col])
                    out = pd.merge_asof(
                        left,
                        right,
                        left_on="trade_date",
                        right_on="pub_date",
                        by="stock_code",
                        direction="backward",
                    ).drop(columns=["pub_date"], errors="ignore")

        return out.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)

    def load_all_tushare(
        self,
        api_names: Sequence[str] | None = None,
        stock_codes: Sequence[str] | None = None,
        start_date: str = "",
        end_date: str = "",
    ) -> pd.DataFrame:
        """Load and outer-join qdata daily/alt datasets mapped from legacy API names."""
        names = list(api_names) if api_names else list(_DEFAULT_ALT_DATASETS)
        merged: pd.DataFrame | None = None
        seen_datasets: set[str] = set()

        for api_name in names:
            dataset = TUSHARE_TO_QDATA_DATASET.get(api_name)
            if not dataset or dataset in seen_datasets or dataset == "fina_indicator":
                continue
            seen_datasets.add(dataset)
            part = self._query_dataset(
                dataset,
                instruments=tuple(stock_codes) if stock_codes else (),
                start=start_date or None,
                end=end_date or None,
                optional=True,
            )
            if part.empty or not {"stock_code", "trade_date"}.issubset(part.columns):
                logger.warning(
                    "load_all_tushare: dataset %r (api=%r) is empty or missing keys; skipping gracefully.",
                    dataset,
                    api_name,
                )
                continue
            part = part.drop_duplicates(subset=["stock_code", "trade_date"], keep="last")
            if merged is None:
                merged = part
            else:
                new_cols = [c for c in part.columns if c not in ("stock_code", "trade_date") and c not in merged.columns]
                if new_cols:
                    merged = merged.merge(
                        part[["stock_code", "trade_date"] + new_cols],
                        on=["stock_code", "trade_date"],
                        how="outer",
                    )

        if merged is None:
            return pd.DataFrame()
        return merged.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)

    def load_panel(
        self,
        universe: str = "all_a",
        start_date: str = "",
        end_date: str = "",
        *,
        fields: Sequence[str] | None = None,
        adjustment: str | None = None,
        stock_codes: Sequence[str] | None = None,
    ) -> dict[str, pd.DataFrame]:
        """Load aligned ``(trade_date x stock_code)`` wide panels for factor evaluation."""
        df = self.load_price_data(
            universe=universe,
            start_date=start_date,
            end_date=end_date,
            adjustment=adjustment,
            stock_codes=stock_codes,
        )
        cols = list(fields) if fields else [c for c in df.columns if c not in ("stock_code", "trade_date")]
        panels: dict[str, pd.DataFrame] = {}
        for col in cols:
            if col in df.columns:
                panels[col] = df.pivot(index="trade_date", columns="stock_code", values=col).sort_index()
        return panels

    def get_data_info(self) -> dict[str, Any]:
        """Return metadata about the connected qdata snapshot."""
        client = self._get_client()
        return {
            "backend": "qdata",
            "root": str(getattr(client, "root", self._qdata_root or "")),
            "snapshot_id": getattr(client, "resolved_snapshot_id", None),
            "datasets": list(client.datasets()) if hasattr(client, "datasets") else [],
        }


# Canonical alias expected by all 44 legacy `from qsearch.data.provider import DataProvider` call sites
DataProvider = QDataProvider
