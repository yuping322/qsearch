"""OHLCV long-frame helpers for evaluating mined (promoted) expression factors in the monitor.

The monitor needs the qsearch expression engine's input shape: a long frame with columns
``trade_date, stock_code, open, high, low, close, volume, amount, returns, vwap, adv20``.
Prices come from a panel provider (the coarse-lake provider supplies causal HFQ prices),
so mined expressions are evaluated on the same adjusted prices the monitor uses.

``vwap`` is approximated by the typical price ``(high + low + close) / 3``: the lake has
no unit-consistent adjusted VWAP, and a scale-free proxy is safer than a wrong-unit one.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
import pandas as pd

BASE_FIELDS: tuple[str, ...] = ("open", "high", "low", "close", "volume", "amount")
DERIVED_FIELDS: tuple[str, ...] = ("returns", "vwap", "adv20")
ALL_FIELDS: tuple[str, ...] = BASE_FIELDS + DERIVED_FIELDS

_DEPENDS: dict[str, tuple[str, ...]] = {
    "returns": ("close",),
    "vwap": ("high", "low", "close"),
    "adv20": ("amount",),
}
_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def expression_fields(expression: str) -> tuple[str, ...]:
    """Market fields referenced by ``expression`` (always includes ``close``)."""
    toks = set(_TOKEN_RE.findall(expression))
    wanted = {f for f in ALL_FIELDS if f in toks} | {"close"}
    return tuple(f for f in ALL_FIELDS if f in wanted)


def load_market_panels(
    provider: Any,
    start: str | None,
    end: str | None,
    fields: Iterable[str],
) -> dict[str, pd.DataFrame]:
    """Wide ``date x symbol`` panels for ``fields`` (derived fields computed causally)."""
    need: set[str] = set()
    for f in fields:
        if f not in ALL_FIELDS:
            raise ValueError(f"Unsupported market field {f!r}; supported: {ALL_FIELDS}")
        need.add(f)
        need.update(_DEPENDS.get(f, ()))
    panels: dict[str, pd.DataFrame] = {}
    for f in BASE_FIELDS:
        if f in need:
            panels[f] = provider.load(f"daily.{f}", start, end, 0).astype(np.float64)
    out: dict[str, pd.DataFrame] = {}
    for f in fields:
        if f in BASE_FIELDS:
            out[f] = panels[f]
        elif f == "returns":
            out[f] = panels["close"].pct_change(fill_method=None)
        elif f == "vwap":
            out[f] = (panels["high"] + panels["low"] + panels["close"]) / 3.0
        elif f == "adv20":
            out[f] = panels["amount"].rolling(20, min_periods=5).mean()
    return out


def panels_to_long(panels: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Stack wide panels into the long frame consumed by qsearch expressions."""
    cols: dict[str, pd.Series] = {}
    for name, wide in panels.items():
        w = wide.rename_axis(index="trade_date", columns="stock_code")
        cols[name] = w.stack()
    long_df = pd.concat(cols, axis=1).reset_index()
    long_df["stock_code"] = long_df["stock_code"].astype(str)
    return long_df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)


def expression_supported(expression: str) -> bool:
    """True if ``expression`` parses and evaluates on the monitor's OHLCV fields.

    Evaluated on a tiny synthetic frame, so it is cheap and needs no market data.
    """
    from qsearch.engine.fe_admission_bridge import evaluate_qsearch_expression_wide

    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2024-01-02", periods=40)
    syms = [f"{i:06d}.SZ" for i in range(1, 7)]
    close = pd.DataFrame(
        10.0 * np.exp(np.cumsum(rng.normal(0, 0.01, (40, 6)), axis=0)), index=dates, columns=syms
    )
    panels = {
        "open": close * 0.99,
        "high": close * 1.01,
        "low": close * 0.98,
        "close": close,
        "volume": pd.DataFrame(rng.uniform(1e5, 2e5, (40, 6)), index=dates, columns=syms),
    }
    panels["amount"] = panels["volume"] * close
    panels["returns"] = close.pct_change(fill_method=None)
    panels["vwap"] = (panels["high"] + panels["low"] + close) / 3.0
    panels["adv20"] = panels["amount"].rolling(20, min_periods=5).mean()
    try:
        evaluate_qsearch_expression_wide(expression, panels_to_long(panels))
    except Exception:
        return False
    return True


__all__ = [
    "ALL_FIELDS",
    "expression_supported",
    "expression_fields",
    "load_market_panels",
    "panels_to_long",
]
