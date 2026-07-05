"""DataFrame/Series shape coercion utilities — pure pandas, zero qsearch dependencies.

All functions in this module are standalone utilities for converting between
long and wide DataFrame formats. They belong in lib/ because they are used
by engine/, portfolio/, and potentially other layers.
"""

from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)


def to_wide(
    x: "Union[pd.DataFrame, pd.Series]",
    name_hint: str = "value",
) -> pd.DataFrame:
    """Coerce a long/wide factor/returns input to a wide DataFrame.

    Accepts:
        - DataFrame wide: index=trade_date, columns=stock_code
        - Series MultiIndex (trade_date, stock_code): unstacked
        - DataFrame long: columns include trade_date + stock_code + value

    Returns a DataFrame with DatetimeIndex (sorted) and stock_code columns.
    """
    if isinstance(x, pd.DataFrame):
        if {"trade_date", "stock_code"}.issubset(x.columns):
            # Long format → pivot to wide
            return x.pivot(
                index="trade_date",
                columns="stock_code",
                values=x.columns.difference(["trade_date", "stock_code"])[0],
            )
        # Assume already wide
        out = x.copy()
        if not isinstance(out.index, pd.DatetimeIndex):
            try:
                out.index = pd.to_datetime(out.index)
            except Exception as e:
                raise ValueError(
                    f"{name_hint}: cannot convert index to DatetimeIndex: {e}"
                )
        return out.sort_index()

    if isinstance(x, pd.Series):
        if isinstance(x.index, pd.MultiIndex) and x.index.names == [
            "trade_date",
            "stock_code",
        ]:
            return x.unstack("stock_code").sort_index()
        # Single index assumed to be trade_date
        if not isinstance(x.index, pd.DatetimeIndex):
            try:
                x.index = pd.to_datetime(x.index)
            except Exception as e:
                raise ValueError(
                    f"{name_hint}: cannot convert Series index to DatetimeIndex: {e}"
                )
        return x.to_frame(name_hint).sort_index()

    raise TypeError(
        f"{name_hint}: expected DataFrame or Series, got {type(x)}"
    )
