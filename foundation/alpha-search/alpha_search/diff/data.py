"""Data bridge for DiffSearch — uses QuantGPT's DataProvider directly.

Replaces diff_alpha_poc/data.py: no synthetic data fallback, no pandas-to-numpy
pivot logic. Uses DataProvider.load_price_data() and converts directly to
PyTorch tensors via matrix construction.
"""
import logging

import numpy as np
import pandas as pd

# BUG-AUDIT fix (Bug 10): defer torch loading via importlib. See soft_ops.py
# for the full rationale — a module-level `import torch` here defeats the
# lazy __getattr__ loader in qgrid.engine.diff.__init__.
import importlib as _il

_torch_spec = _il.util.find_spec("torch")
if _torch_spec is not None:
    torch = _il.import_module("torch")
else:
    torch = None  # type: ignore[assignment]

from alpha_engine.data.provider import DataProvider
from .config import VAR_NAMES

# R15 (2026-06-08): classification of "infrastructure gap" VAR_NAMES
# — fields that ``_is_diff_compatible`` accepts (so high-quality GA
# seeds like ``rank(roe_waa)`` are not silently rejected) but that
# have no upstream parquet column or derivation hook. The data
# loader logs a WARNING for each occurrence and zero-fills the
# tensor. Exposed at module scope so the R15 regression tests
# (tests/test_p15_r15_var_names_expansion.py) can pin the set, and
# so future audits can spot the all-zero pattern in P5 outputs.
NO_DATA_SOURCE_FIELDS: set[str] = {
    # P1.6: big_order_net_pct is registered in MONEY_FLOW_VARIABLES
    # but no data has been fetched yet (fetch_margin_data /
    # fetch_north_net_inflow don't populate it).
    "big_order_net_pct",
    # R15: money-flow aggregates with no 5d-rolling derivation hook.
    "north_avg_inflow_5d", "margin_buy_amount", "margin_sell_amount",
    # R15: limit-up / limit-down flags (no producer pipeline yet).
    "limit_up_flag", "limit_down_flag",
    # R15: dividend / cash-flow ratios not in the loader.
    "dividend_yield", "ocf_to_profit", "cfo_to_np",
    # R15: DuPont decomposition and equity-multiplier.
    "dupont_roe", "dupont_asset_turn", "equity_multiplier",
}

logger = logging.getLogger(__name__)


# BUG-AUDIT (2026-06-10): guard against torch-free hosts. The
# module-level torch import above silently sets ``torch = None``
# when the dependency is missing so the lazy loader in
# ``quantgpt/engine/diff/__init__.py`` keeps working for
# torch-free submodules like ``formula_to_tree``. ``load_diffsearch_data``
# uses ``torch.zeros`` / ``torch.tensor`` heavily (lines 155, 163,
# 177, 230) so it must raise a clear RuntimeError instead of an
# ``AttributeError: 'NoneType' object has no attribute 'zeros'``
# when called on a host without torch.
if torch is None:  # pragma: no cover - host-dependent
    _TORCH_MISSING_MSG = (
        "load_diffsearch_data requires the optional 'torch' dependency. "
        "Install it with `pip install torch` or skip DiffSearch. The diff "
        "module's lazy loader deliberately defers the torch import so other "
        "torch-free entry points (formula_to_tree, init_from_formula) keep "
        "working without it."
    )
else:
    _TORCH_MISSING_MSG = ""


def load_diffsearch_data(
    universe: str = "hs300",
    start_date: str = "2024-01-01",
    end_date: str = "2025-01-01",
    horizon: int = 5,
    max_stocks: int = 100,
    price_df: pd.DataFrame | None = None,
) -> dict:
    """Load A-share data as PyTorch tensors for diff-alpha training.

    Returns dict with:
        var_tensors: {name: (T, N) torch.Tensor}
        forward_returns: (T, N) torch.Tensor
        stock_names: list[str]
        dates: list[str]
        n_dates: int
        n_stocks: int
    """
    # BUG-AUDIT (2026-06-10): see the module-level _TORCH_MISSING_MSG
    # docstring. Raising here (instead of letting ``torch.zeros(...)``
    # raise ``AttributeError: 'NoneType' object has no attribute
    # 'zeros'`` deep inside the function) gives the operator an
    # actionable error pointing at the real missing dependency.
    if torch is None:
        raise RuntimeError(_TORCH_MISSING_MSG)

    provider = DataProvider()
    if price_df is not None:
        df = price_df.copy()
    else:
        df = provider.load_price_data(
            universe=universe,
            start_date=start_date,
            end_date=end_date,
        )

    if 'vwap' not in df.columns:
        df['vwap'] = df['amount'] / df['volume'].replace(0, np.nan)
    df['vwap'] = df['vwap'].fillna(df['close'])

    # BUG-1: load fundamental data (pe/pb/roe/eps_ttm/bps) so VAR_NAMES
    # entries are present in df.columns and the trainer won't KeyError.
    # Note: provider.load_price_data() already merged MONEY_FLOW_VARIABLES
    # (north_net_inflow / margin_balance / etc.) into df before returning.
    df = provider.load_fundamental_data(df)

    # BUG-FIX (2026-06-05): derive turnover_rate from volume/adv20 when
    # the underlying parquet doesn't carry a `turnover_rate` column. This
    # gives DiffSearch a non-zero signal for `rank(ts_delta(turnover_rate, 5))`
    # style seeds produced by GA theme_generator. See services/expression.py:245
    # for the canonical formula and core/config/diff.py:16 for VAR_NAMES.
    if 'turnover_rate' not in df.columns and 'volume' in df.columns:
        df_sorted_for_adv = df.sort_values(['stock_code', 'trade_date'])
        adv20 = (
            df_sorted_for_adv
            .groupby('stock_code')['volume']
            .transform(lambda s: s.rolling(window=20, min_periods=5).mean())
        )
        adv20 = adv20.replace(0, np.nan)
        adv20 = adv20.fillna(df_sorted_for_adv['volume'])
        # Map back to original df index — adv20 is indexed by sorted order.
        adv20.index = df_sorted_for_adv.index
        df['turnover_rate'] = (df_sorted_for_adv['volume'] / adv20).fillna(0.0)
        logger.info("[DiffSearch] Derived turnover_rate = volume/adv20 (rolling 20d)")

    # BUG-FIX (2026-06-05): classify missing VAR_NAMES into "no-data-source"
    # vs "should-have-data" so P5 logs can distinguish a hard infrastructure
    # gap from a transient missing parquet column. All missing columns still
    # default to 0.0 to keep the var_tensors dict complete; the
    # classification is purely diagnostic.
    # P1.6 (2026-06-05): big_order_net_pct is registered in
    # MONEY_FLOW_VARIABLES but no data has been fetched yet
    # (fetch_margin_data / fetch_north_net_inflow don't populate it). Mark
    # it as a known gap so the loader logs the warning and audits can see
    # it rather than silently treating it as a transient missing column.
    #
    # R15 (2026-06-08): ``NO_DATA_SOURCE_FIELDS`` lives at module
    # scope (see top of file) so tests and audits can import it. The
    # loop below classifies each missing column as either an
    # "infrastructure gap" (WARNING) or a transient missing column
    # (INFO), and zero-fills both.
    for vn in VAR_NAMES:
        if vn not in df.columns:
            df[vn] = 0.0
            if vn in NO_DATA_SOURCE_FIELDS:
                logger.warning(
                    f"[DiffSearch] VAR '{vn}' has no data source — using 0.0 "
                    f"(infrastructure gap, P5 will not produce signal on this field)"
                )
            else:
                logger.info(
                    f"[DiffSearch] VAR '{vn}' not in data, filling with zeros "
                    f"(no upstream parquet column; not a hard gap)"
                )

    df = df.sort_values(['trade_date', 'stock_code']).reset_index(drop=True)

    stock_codes = sorted(df['stock_code'].unique()[:max_stocks])
    df = df[df['stock_code'].isin(stock_codes)]

    dates = sorted(df['trade_date'].unique())
    n_stocks = len(stock_codes)
    n_dates = len(dates)

    date_to_idx = {d: i for i, d in enumerate(dates)}
    stock_to_idx = {s: j for j, s in enumerate(stock_codes)}

    var_tensors = {}
    for var_name in VAR_NAMES:
        if var_name not in df.columns:
            logger.info("[DiffSearch] Column '%s' not in data, filling with zeros", var_name)
            var_tensors[var_name] = torch.zeros((n_dates, n_stocks), dtype=torch.float32)
            continue
        # Defensive: dtype check first, then coerce values. The dtype check
        # alone misses object-dtype columns whose values are mixed
        # (e.g. polluted rows from a bad merge produce strings like "汽车整车"
        # in a numeric column).
        if not np.issubdtype(df[var_name].dtype, np.number):
            logger.warning(f"[DiffSearch] Skipping non-numeric column '{var_name}' for diff search (dtype={df[var_name].dtype})")
            var_tensors[var_name] = torch.zeros((n_dates, n_stocks), dtype=torch.float32)
            continue
        try:
            pivot = df.pivot_table(values=var_name, index='trade_date',
                                   columns='stock_code', aggfunc='last')
            pivot = pivot.reindex(index=dates, columns=stock_codes)
            # Force numeric conversion per-column. pd.to_numeric only accepts
            # 1-D input, so we apply it column-wise and let errors="coerce"
            # turn any straggler string into NaN. This is what the original
            # raw `.values.astype(np.float32)` would crash on (e.g. "汽车整车"
            # polluting a column after a bad merge).
            coerced = pivot.apply(lambda c: pd.to_numeric(c, errors='coerce'))
            mat = coerced.to_numpy(dtype=np.float32, na_value=np.nan)
            _fill_forward(mat)
            var_tensors[var_name] = torch.tensor(mat, dtype=torch.float32)
        except (ValueError, TypeError) as e:
            logger.warning(
                f"[DiffSearch] Skipping column '{var_name}' due to non-numeric values: {e}"
            )
            continue

    df_sorted = df.sort_values(['stock_code', 'trade_date'])
    df_sorted['fwd_close'] = df_sorted.groupby('stock_code')['close'].shift(-horizon)
    df_sorted['fwd_ret'] = df_sorted['fwd_close'] / df_sorted['close'] - 1
    pivot_fwd = df_sorted.pivot_table(values='fwd_ret', index='trade_date',
                                      columns='stock_code', aggfunc='last')
    pivot_fwd = pivot_fwd.reindex(index=dates, columns=stock_codes)
    fwd_ret = pivot_fwd.values.astype(np.float32)
    _fill_forward(fwd_ret)

    # BUG-AUDIT (2026-06-07, BUG-LEAF-01): wire the industry and pool
    # leaf tensors into soft_ops at data-load time. Previously the
    # setters ``set_industry_leaf`` / ``set_pool_leaf`` were defined in
    # soft_ops.py:593-604 but never called, so ``_INDUSTRY_LEAF`` and
    # ``_POOL_LEAF`` stayed ``None`` and every call to
    # ``industry_zscore(...)`` / ``pool_rank(...)`` silently fell back
    # to a global zscore / group_rank(zeros). We now construct the
    # per-stock (T, N) industry and pool tensors from the loaded
    # var_tensors and inject them into soft_ops' module globals.
    # If the columns are missing (e.g. parquet without industry), the
    # leaf stays ``None`` and the op falls back to global — the
    # documented behaviour.
    try:
        from .soft_ops import set_industry_leaf, set_pool_leaf
        if "industry" in var_tensors and "pool" in var_tensors:
            set_industry_leaf(var_tensors["industry"])
            set_pool_leaf(var_tensors["pool"])
            logger.info(
                "[DiffSearch] industry and pool leaves injected into soft_ops"
            )
        else:
            missing = [k for k in ("industry", "pool") if k not in var_tensors]
            logger.info(
                f"[DiffSearch] industry/pool leaves not set (missing: "
                f"{missing}); industry_zscore / pool_rank will fall back "
                f"to global zscore / group_rank(zeros) for this run"
            )
    except ImportError:
        # torch not available — soft_ops module-level setters are still
        # defined but the leaf tensors would be useless anyway. Skip.
        pass

    logger.info(f"[DiffSearch] Data ready: {n_dates} days x {n_stocks} stocks, "
                f"{len(var_tensors)} variables, horizon={horizon}")

    return {
        'var_tensors': var_tensors,
        'forward_returns': torch.tensor(fwd_ret, dtype=torch.float32),
        'date_indices': torch.arange(n_dates),
        'stock_names': stock_codes,
        'dates': [str(d.date()) for d in dates],
        'n_dates': n_dates,
        'n_stocks': n_stocks,
    }


def _fill_forward(mat: np.ndarray):
    """In-place forward-fill NaNs along the time axis, then back-fill remaining.

    The matrix is laid out as (n_dates, n_stocks). For each *stock* (axis=1)
    we want to carry the last observed value forward across missing days
    — never to substitute another stock's value for the same date, which
    would contaminate factor tensors and forward returns with cross-stock
    leakage. Pre-fix this helper filled along axis=1 (across stocks),
    effectively using the leftmost non-NaN stock's value for any missing
    stock on a given day. See Bug 23.
    """
    if mat.ndim != 2:
        # Defensive: a 1-D or 3-D array would be silently mishandled by
        # np.maximum.accumulate(..., axis=1) below. Bail out with a clear
        # error rather than producing nonsense.
        raise ValueError(
            f"_fill_forward expects a 2-D (n_dates, n_stocks) matrix; got shape {mat.shape}"
        )

    # Forward-fill along axis=0 (time). For each column (stock), propagate
    # the most-recently-seen non-NaN value to all subsequent NaN rows in
    # that column.
    mask = np.isnan(mat)
    if mask.all():
        mat[:] = 0.0
        return
    n_dates, n_stocks = mat.shape
    col_idx = np.broadcast_to(np.arange(n_stocks), (n_dates, n_stocks))

    # Per-column indices of the last non-NaN row. ``np.arange`` is
    # broadcast to a column vector so the resulting ``last_valid`` has
    # the same (n_dates, n_stocks) shape as ``mask``.
    last_valid = np.where(
        ~mask,
        np.arange(n_dates)[:, None],
        0,
    )
    last_valid = np.maximum.accumulate(last_valid, axis=0)
    # Gather the carried-forward values row-wise.
    mat[:] = mat[last_valid, col_idx]

    # Back-fill any leading NaNs that had no earlier observation.
    mask2 = np.isnan(mat)
    if mask2.any():
        last_valid2 = np.where(
            ~mask2,
            np.arange(n_dates)[:, None],
            n_dates - 1,
        )
        last_valid2 = np.minimum.accumulate(last_valid2[::-1], axis=0)[::-1]
        mat[:] = mat[last_valid2, col_idx]

    np.nan_to_num(mat, nan=0.0, copy=False)
