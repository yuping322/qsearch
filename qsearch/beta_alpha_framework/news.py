"""Keyword/news event features for beta-aware stock selection."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from qsearch.beta_alpha_framework.config import FrameworkConfig

NEWS_KEYWORDS_BY_BETA: dict[str, tuple[str, ...]] = {
    "tech_hard_manufacturing": ("AI", "人工智能", "算力", "芯片", "半导体", "光模块", "CPO", "PCB", "机器人"),
    "ai_compute_communication": ("AI", "人工智能", "算力", "光模块", "CPO", "通信", "数据中心"),
    "semiconductor": ("芯片", "半导体", "光刻", "存储", "晶圆", "封测"),
    "electronics_pcb": ("PCB", "消费电子", "AI手机", "AI PC", "电子"),
    "robotics_equipment": ("机器人", "人形机器人", "自动化", "减速器"),
    "pharma_innovation": ("创新药", "临床", "管线", "医保", "出海", "BD", "医药"),
    "dividend_defense": ("分红", "股息", "红利", "回购", "中特估", "银行", "煤炭"),
    "cyclical_resources": ("涨价", "黄金", "铜", "铝", "煤炭", "化工", "资源"),
}


def _resolve_data_root(config: FrameworkConfig) -> Path:
    root = Path(config.data_root)
    if not root.is_absolute():
        root = Path.cwd() / root
    return root


def _normalize_stock_code(code: str) -> str:
    value = str(code)
    pure = value.split(".")[0]
    if pure.startswith("6"):
        return f"sh.{pure}"
    return f"sz.{pure}"


def _extract_stock_codes(text: str, primary_code: str) -> list[str]:
    codes = set(re.findall(r"(?<!\d)([036]\d{5})(?!\d)", text))
    if primary_code and primary_code != "nan":
        codes.add(str(primary_code).split(".")[0])
    return sorted(codes)


def _signal_dates(publish_ts: pd.Series, trade_dates: list[pd.Timestamp]) -> pd.Series:
    calendar = pd.Series(pd.to_datetime(trade_dates).sort_values().unique())
    if calendar.empty:
        return pd.Series(pd.NaT, index=publish_ts.index)
    raw_dates = publish_ts.dt.normalize()
    after_close = publish_ts.dt.hour.ge(15)
    target = raw_dates.where(~after_close, raw_dates + pd.Timedelta(days=1))
    pos = np.searchsorted(calendar.values.astype("datetime64[ns]"), target.values.astype("datetime64[ns]"), side="left")
    out = pd.Series(pd.NaT, index=publish_ts.index, dtype="datetime64[ns]")
    valid = pos < len(calendar)
    out.loc[valid] = calendar.iloc[pos[valid]].to_numpy()
    return out


def _expand_event_horizon(events: pd.DataFrame, trade_dates: list[pd.Timestamp], horizon: int = 5) -> pd.DataFrame:
    if events.empty:
        return events
    calendar = pd.Series(pd.to_datetime(trade_dates).sort_values().unique())
    date_to_pos = {d: i for i, d in enumerate(calendar)}
    rows = []
    for row in events.itertuples(index=False):
        start = pd.Timestamp(row.trade_date)
        pos = date_to_pos.get(start)
        if pos is None:
            continue
        for lag in range(horizon):
            if pos + lag >= len(calendar):
                break
            out = row._asdict()
            out["trade_date"] = calendar.iloc[pos + lag]
            out["event_lag"] = lag
            out["event_decay"] = 1.0 / (1.0 + lag)
            rows.append(out)
    return pd.DataFrame(rows)


def build_news_event_features(panel: pd.DataFrame, config: FrameworkConfig) -> pd.DataFrame:
    root = _resolve_data_root(config)
    news_path = root / "tushare" / "keyword" / "news_all.parquet"
    if not news_path.exists():
        return pd.DataFrame(columns=["trade_date", "stock_code", "beta_id", "news_event_score"])

    news = pd.read_parquet(news_path)
    required = {"发布时间", "stock_code"}
    if not required.issubset(news.columns):
        return pd.DataFrame(columns=["trade_date", "stock_code", "beta_id", "news_event_score"])

    news = news.copy()
    news["publish_ts"] = pd.to_datetime(news["发布时间"], errors="coerce")
    news = news.dropna(subset=["publish_ts", "stock_code"])
    if news.empty:
        return pd.DataFrame(columns=["trade_date", "stock_code", "beta_id", "news_event_score"])

    trade_dates = sorted(pd.to_datetime(panel["trade_date"]).dropna().unique())
    news["trade_date"] = _signal_dates(news["publish_ts"], trade_dates)
    news = news.dropna(subset=["trade_date"])
    if news.empty:
        return pd.DataFrame(columns=["trade_date", "stock_code", "beta_id", "news_event_score"])

    text_cols = [c for c in ["关键词", "新闻标题", "新闻内容"] if c in news.columns]
    news["event_text"] = news[text_cols].fillna("").astype(str).agg(" ".join, axis=1)
    news["mentioned_codes"] = [_extract_stock_codes(text, code) for text, code in zip(news["event_text"], news["stock_code"])]
    news = news.explode("mentioned_codes").dropna(subset=["mentioned_codes"]).copy()
    news["stock_code"] = news["mentioned_codes"].map(_normalize_stock_code)
    text = news["event_text"]
    rows = []
    base = news[["trade_date", "stock_code"]].copy()
    for beta_id, keywords in NEWS_KEYWORDS_BY_BETA.items():
        mask = pd.Series(False, index=news.index)
        for keyword in keywords:
            mask |= text.str.contains(keyword, case=False, na=False, regex=False)
        matched = base.loc[mask].copy()
        if matched.empty:
            continue
        matched["beta_id"] = beta_id
        rows.append(matched)
    if not rows:
        return pd.DataFrame(columns=["trade_date", "stock_code", "beta_id", "news_event_score"])

    events = pd.concat(rows, ignore_index=True)
    events = _expand_event_horizon(events, trade_dates, horizon=5)
    if events.empty:
        return pd.DataFrame(columns=["trade_date", "stock_code", "beta_id", "news_event_score"])
    counts = (
        events.groupby(["trade_date", "stock_code", "beta_id"], as_index=False)
        .agg(news_event_count=("stock_code", "size"), news_event_weight=("event_decay", "sum"), news_event_min_lag=("event_lag", "min"))
    )
    counts["news_event_raw"] = np.log1p(counts["news_event_weight"])
    counts["news_event_score"] = counts.groupby("trade_date")["news_event_raw"].rank(pct=True).fillna(0.5)
    return counts
