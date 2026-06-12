"""Factor family classification utilities.

Lifts the FIELD_FAMILIES + get_families logic from scripts/bt_v17,
backtest_v13_definitive, and backtest_v14_comprehensive into a reusable
qgrid.engine primitive.

Design contract:
    1. `FIELD_FAMILIES` is a canonical mapping of family name → set of
       field keywords used for substring matching.
    2. `classify_fields()` takes a set of field names and returns the
       matching families.
    3. `classify_expression()` extracts fields from an expression string
       and classifies them (naive keyword-based extraction).
"""

from __future__ import annotations

FIELD_FAMILIES: dict[str, set[str]] = {
    "price":      {"close", "open", "high", "low", "vwap", "returns"},
    "volume":     {"volume", "amount", "turnover_rate", "turnover_rate_f"},
    "value":      {"pe", "pb", "ps", "pcf", "market_cap"},
    "growth":     {"revenue", "net_profit", "profit_qoq", "roe_q", "roa_q"},
    "quality":    {"roe", "roa", "gross_margin", "net_margin", "eps_ttm"},
    "momentum":   {"rsi", "macd", "ema", "wma", "sma", "ts_delta", "ts_corr"},
    "volatility": {"ts_std", "ts_skew", "ts_kurt", "range"},
    "liquidity":  {"turnover", "amount", "volume", "north_flow"},
    "sentiment":  {"north_avg_inflow", "margin_buy", "margin_balance", "pledge"},
    "debt":       {"debt_ratio", "equity_multiplier", "asset_turnover", "cfo_to_np", "dividend_yield", "np_margin"},
    "industry":   {"industry", "sector", "group_rank", "indneutralize"},
    "size":       {"market_cap", "bps"},
}


def classify_fields(fields: set[str] | list[str] | str) -> set[str]:
    """Classify a collection of field names into factor families.

    Args:
        fields: A set/list of field names, or a single field name string.

    Returns:
        A set of family names. If no families match, returns {"other"}.

    Example:
        >>> classify_fields({"close", "volume", "roe"})
        {"price", "volume", "quality"}
    """
    if isinstance(fields, str):
        fields = {fields}
    else:
        fields = set(fields)

    families: set[str] = set()
    for f in fields:
        f_lower = f.lower()
        for fam, members in FIELD_FAMILIES.items():
            if any(m in f_lower for m in members):
                families.add(fam)

    return families or {"other"}


def classify_expression(expression: str) -> set[str]:
    """Naively extract field-like tokens from an expression string
    and classify them into families.

    This is a lightweight heuristic — it splits on non-alphanumeric
    characters and checks each token against FIELD_FAMILIES keywords.
    For robust expression parsing, use quantgpt.services.expression.

    Args:
        expression: A factor expression string, e.g.
                    "ts_corr(close, volume, 20)".

    Returns:
        A set of family names.

    Example:
        >>> classify_expression("ts_corr(close, volume, 20)")
        {"price", "volume"}
    """
    import re
    # Split on non-alphanumeric (but keep letters, digits, underscores)
    tokens = set(re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", expression))
    return classify_fields(tokens)
