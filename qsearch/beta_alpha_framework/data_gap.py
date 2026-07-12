"""Data coverage diagnostics for the beta + alpha research framework."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from qsearch.beta_alpha_framework.config import CONCEPT_KEYWORDS_BY_BETA, FrameworkConfig


def _resolve_data_root(config: FrameworkConfig) -> Path:
    root = Path(config.data_root)
    if not root.is_absolute():
        root = Path.cwd() / root
    return root


def build_data_gap_report(
    config: FrameworkConfig,
    *,
    concept_lifecycle: pd.DataFrame,
    news_event_context: pd.DataFrame,
    etf_carrier_board: pd.DataFrame,
    etf_lifecycle: pd.DataFrame,
) -> pd.DataFrame:
    root = _resolve_data_root(config)
    rows = []

    ths_index_path = root / "tushare" / "ths_index" / "static.parquet"
    ths_member_path = root / "tushare" / "ths_member" / "static.parquet"
    matched_concepts = 0
    matched_member_indices = 0
    if ths_index_path.exists():
        ths_index = pd.read_parquet(ths_index_path)
        names = ths_index.get("name", pd.Series(dtype=str)).astype(str)
        mask = pd.Series(False, index=ths_index.index)
        for keywords in CONCEPT_KEYWORDS_BY_BETA.values():
            for keyword in keywords:
                mask |= names.str.contains(keyword, case=False, na=False, regex=False)
        matched_concepts = int(mask.sum())
        if ths_member_path.exists():
            ths_member = pd.read_parquet(ths_member_path, columns=["index_code"])
            matched_member_indices = int(len(set(ths_index.loc[mask, "index_code"]) & set(ths_member["index_code"])))
    concept_source = concept_lifecycle["concept_source"].value_counts().to_dict() if not concept_lifecycle.empty and "concept_source" in concept_lifecycle else {}
    rows.append(
        {
            "source": "ths_concept_member",
            "status": "ok" if matched_member_indices > 5 else "gap_fallback_to_industry",
            "rows": int(matched_member_indices),
            "coverage_note": f"matched_concepts={matched_concepts}, matched_member_indices={matched_member_indices}, lifecycle_source={concept_source}",
            "next_action": "refresh Tushare ths_member with full concept members",
        }
    )

    fund_daily_dir = root / "tushare" / "fund_daily"
    fund_daily_rows = 0
    if fund_daily_dir.exists():
        files = list(fund_daily_dir.glob("*.parquet"))
        for path in files[:20]:
            try:
                fund_daily_rows += len(pd.read_parquet(path, columns=["trade_date"]))
            except Exception:
                pass
    rows.append(
        {
            "source": "fund_daily_etf_prices",
            "status": "ok" if len(etf_lifecycle) > 0 else "missing_or_unusable",
            "rows": int(len(etf_lifecycle) if len(etf_lifecycle) > 0 else fund_daily_rows),
            "coverage_note": f"etf_carriers={len(etf_carrier_board)}, etf_lifecycle_rows={len(etf_lifecycle)}",
            "next_action": "download fund_daily for ETF carrier list to enable ETF phase signals",
        }
    )

    rows.append(
        {
            "source": "keyword_news_events",
            "status": "ok_partial" if len(news_event_context) > 0 else "missing",
            "rows": int(len(news_event_context)),
            "coverage_note": (
                f"date_range={news_event_context['trade_date'].min()}..{news_event_context['trade_date'].max()}"
                if len(news_event_context) > 0 and "trade_date" in news_event_context
                else "no usable news events"
            ),
            "next_action": "add theme/industry news history; current keyword news is recent and sparse",
        }
    )
    return pd.DataFrame(rows)
