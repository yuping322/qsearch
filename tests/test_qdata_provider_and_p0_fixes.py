"""Regression tests for Step 1 (qdata DataProvider) and Step 2 (P0 core fixes).

Covers:
1. qsearch.data.provider.DataProvider backed by qdata DataClient (price, alt,
   industry, PIT fundamental merge_asof, wide panel, fail-closed missing root).
2. ExpressionParser & parse_expression defaulting to strict_causal=True.
3. Evaluator defaulting to delay=1 (T+1) and use_mock_fallback=False.
4. batch_rank_ic_optimized / batch_rank_ic / batch_rank_ic_fast:
   - (trade_date, stock_code) row-order invariance (no silent misalignment)
   - T+1 default forward return (close[T+1+H] / close[T+1] - 1)
5. rust_bridge per-stock returns (no cross-stock boundary leakage).
6. GASearch: no NameError on fallback/Any, no global BASE_FACTORS mutation,
   pruned_space respected in mutation/diversity, arity-safe theme_weighted_mutation,
   run_and_save forwarding holding_period, end-to-end GA run.
7. LLM clients: dynamic field_registry prompt, float-preserving formula cleanup,
   fail-closed circuit breaker, and AsyncDeepSeekClient passing _ops_prompt().
"""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest


def _make_sample_long_market(n_dates: int = 35, n_stocks: int = 8, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-02", periods=n_dates)
    stocks = [f"00000{i}.SZ" for i in range(1, n_stocks + 1)]
    rows = []
    for s_idx, sym in enumerate(stocks):
        base = 10.0 + s_idx * 5.0
        rets = rng.normal(0.0005, 0.015, size=n_dates)
        closes = base * np.cumprod(1.0 + rets)
        for d_idx, dt in enumerate(dates):
            c = float(closes[d_idx])
            rows.append(
                {
                    "trade_date": dt,
                    "stock_code": sym,
                    "open": c * (1.0 - 0.002),
                    "high": c * 1.01,
                    "low": c * 0.99,
                    "close": c,
                    "volume": float(1_000_000 + s_idx * 50_000 + d_idx * 1000),
                    "amount": float(c * (1_000_000 + s_idx * 50_000)),
                    "turnover_rate": float(0.02 + 0.005 * s_idx),
                }
            )
    return pd.DataFrame(rows)


class _StubQDataClient:
    """Contract-faithful stub matching qdata.DataClient.query(DataQuery) -> DataResult."""

    def __init__(
        self,
        datasets: dict[str, pd.DataFrame],
        root: str = "/stub/qdata",
        *,
        adj_factors: dict[str, float] | None = None,
    ):
        self._datasets = datasets
        self.root = root
        self.resolved_snapshot_id = "snap_20261225"
        self._adj_factors = dict(adj_factors or {})

    def datasets(self) -> tuple[str, ...]:
        return tuple(self._datasets.keys())

    def query(self, query) -> SimpleNamespace:
        from qdata.api.models import ResultStatus

        df = self._datasets.get(query.dataset)
        if df is None:
            return SimpleNamespace(data=pd.DataFrame(), status=ResultStatus.MISSING, warnings=())
        out = df.copy()
        if query.instruments and "symbol" in out.columns:
            out = out[out["symbol"].isin(query.instruments)]
        for flt in query.filters:
            if flt.op == "eq" and flt.field in out.columns:
                out = out[out[flt.field] == flt.value]
        if "date" in out.columns:
            if query.start is not None:
                out = out[pd.to_datetime(out["date"]) >= pd.Timestamp(query.start)]
            if query.end is not None:
                out = out[pd.to_datetime(out["date"]) <= pd.Timestamp(query.end)]
        if query.dataset == "stock_daily" and query.adjustment == "hfq" and self._adj_factors and not out.empty:
            ratio = out["symbol"].map(self._adj_factors).fillna(1.0).astype(float)
            for col in ("open", "high", "low", "close", "pre_close"):
                if col in out.columns:
                    out[col] = out[col].astype(float) * ratio
        if query.columns:
            keep = [c for c in query.columns if c in out.columns]
            if keep:
                out = out[keep]
        status = ResultStatus.COMPLETE if not out.empty else ResultStatus.EMPTY
        return SimpleNamespace(data=out.reset_index(drop=True), status=status, warnings=())


def test_qdata_provider_missing_root_fails_closed(monkeypatch):
    from qsearch.data.provider import DataProvider

    for key in ("QDATA_ROOT", "QUANT_DATA_PLATFORM_ROOT", "QDATA_LAKE_ROOT"):
        monkeypatch.delenv(key, raising=False)

    dp = DataProvider()
    with pytest.raises(RuntimeError, match="qdata root directory not configured"):
        dp.load_price_data(universe="all_a")


def test_qdata_provider_end_to_end_pit_and_alt_merge():
    pytest.importorskip("qdata")
    from qsearch.data.provider import DataProvider

    dates = pd.bdate_range("2025-01-02", periods=6)
    stock_daily = pd.DataFrame(
        [
            {"symbol": "000002.SZ", "date": dt, "open": 20.0 + i, "high": 21.0 + i, "low": 19.5 + i, "close": 20.5 + i, "volume": 2000.0, "amount": 41000.0, "change_pct": 1.0}
            for i, dt in enumerate(dates)
        ]
        + [
            {"symbol": "000001.SZ", "date": dt, "open": 10.0 + i, "high": 11.0 + i, "low": 9.5 + i, "close": 10.5 + i, "volume": 1000.0, "amount": 10500.0, "change_pct": 0.5}
            for i, dt in enumerate(dates)
        ]
    )
    money_flow = pd.DataFrame(
        [{"symbol": "000001.SZ", "date": dt, "net_inflow": 123.0 + i} for i, dt in enumerate(dates)]
    )
    industry = pd.DataFrame(
        [
            {"symbol": "000001.SZ", "industry_l1": "银行"},
            {"symbol": "000002.SZ", "industry_l1": "地产"},
        ]
    )
    index_components = pd.DataFrame(
        [{"index_code": "000300.SH", "date": dates[0], "symbol": "000001.SZ"}]
    )
    fina_indicator = pd.DataFrame(
        [
            {"symbol": "000001.SZ", "report_date": "2024-12-31", "pub_date": dates[3], "roe": 18.5},
        ]
    )

    client = _StubQDataClient(
        {
            "stock_daily": stock_daily,
            "money_flow": money_flow,
            "industry": industry,
            "index_components": index_components,
            "fina_indicator": fina_indicator,
        }
    )
    dp = DataProvider(client=client)

    assert dp.resolve_universe("hs300", as_of_date="2025-01-10") == ["000001.SZ"]
    df = dp.load_price_data(universe="all_a", start_date="2025-01-02", end_date="2025-01-10")

    assert list(df["stock_code"].unique()) == ["000001.SZ", "000002.SZ"]
    for sym, grp in df.groupby("stock_code"):
        assert pd.isna(grp["returns"].iloc[0]), f"{sym} first return leaked across stocks!"
        assert grp["returns"].iloc[1:].notna().all()
    assert "net_inflow" in df.columns
    assert "pct_change" in df.columns
    assert "vwap" in df.columns and "adv20" in df.columns

    df_f = dp.load_fundamental_data(df, fields=["roe"])
    s1 = df_f[df_f["stock_code"] == "000001.SZ"].sort_values("trade_date")
    assert s1["roe"].iloc[:3].isna().all(), "Future pub_date leaked into pre-disclosure dates!"
    assert (s1["roe"].iloc[3:] == 18.5).all()

    ind = dp.load_industry_map()
    assert set(ind["industry"]) == {"银行", "地产"}
    panels = dp.load_panel(universe="all_a", fields=["close", "net_inflow"])
    assert panels["close"].shape == (6, 2)
    assert dp.get_data_info()["backend"] == "qdata"


def test_qdata_provider_pit_universe_no_survivorship_bias():
    pytest.importorskip("qdata")
    from qsearch.data.provider import DataProvider
    from qsearch.engine.fe_admission_bridge import long_to_wide_panel

    dates = pd.bdate_range("2025-01-02", periods=6)
    stock_daily = pd.DataFrame(
        [
            {"symbol": "000001.SZ", "date": dt, "open": 10.0, "high": 11.0, "low": 9.5, "close": 10.5, "volume": 1000.0, "amount": 10200.0}
            for dt in dates
        ]
        + [
            {"symbol": "000002.SZ", "date": dt, "open": 20.0, "high": 21.0, "low": 19.5, "close": 20.5, "volume": 2000.0, "amount": 40500.0}
            for dt in dates
        ]
    )
    # 000001.SZ is in HS300 on dates[0..2], removed on dates[3]; 000002.SZ enters on dates[3]
    index_weight = pd.DataFrame(
        [
            {"index_code": "000300.SH", "date": dates[0], "symbol": "000001.SZ", "weight": 1.0},
            {"index_code": "000300.SH", "date": dates[3], "symbol": "000002.SZ", "weight": 1.0},
        ]
    )
    # Poisoned end-date snapshot in index_components (only survivor 000002.SZ)
    index_components = pd.DataFrame(
        [{"index_code": "000300.SH", "date": dates[5], "symbol": "000002.SZ"}]
    )

    client = _StubQDataClient(
        {
            "stock_daily": stock_daily,
            "index_weight": index_weight,
            "index_components": index_components,
        }
    )
    dp = DataProvider(client=client)

    df_pit = dp.load_price_data(universe="hs300", start_date="2025-01-02", end_date="2025-01-10", pit_filter=True)
    s1_dates = sorted(df_pit.loc[df_pit["stock_code"] == "000001.SZ", "trade_date"].tolist())
    s2_dates = sorted(df_pit.loc[df_pit["stock_code"] == "000002.SZ", "trade_date"].tolist())
    assert s1_dates == list(dates[:3])
    assert s2_dates == list(dates[3:])

    df_cont = dp.load_price_data(universe="hs300", start_date="2025-01-02", end_date="2025-01-10", pit_filter=False)
    assert len(df_cont) == 12
    panel = long_to_wide_panel(df_cont, execution_price_col="open", volume_col="volume")
    assert panel.eligible.loc[dates[:3], "000001.SZ"].all()
    assert (~panel.eligible.loc[dates[3:], "000001.SZ"]).all()
    assert (~panel.eligible.loc[dates[:3], "000002.SZ"]).all()
    assert panel.eligible.loc[dates[3:], "000002.SZ"].all()


def test_qdata_provider_hfq_vwap_scale_matches_adjusted_close():
    pytest.importorskip("qdata")
    from qsearch.data.provider import DataProvider

    dates = pd.bdate_range("2025-01-02", periods=4)
    raw_rows = [
        {"symbol": "000001.SZ", "date": dt, "open": 10.0, "high": 10.5, "low": 9.8, "close": 10.2, "volume": 1000.0, "amount": 10100.0}
        for dt in dates
    ]
    client = _StubQDataClient(
        {"stock_daily": pd.DataFrame(raw_rows)},
        adj_factors={"000001.SZ": 100.0},
    )
    dp = DataProvider(client=client, default_adjustment="hfq")
    df = dp.load_price_data(universe="all_a", start_date="2025-01-02", end_date="2025-01-10")

    expected_raw_vwap = 10100.0 / 1000.0
    expected_adj_vwap = expected_raw_vwap * 100.0
    assert np.allclose(df["vwap"].to_numpy(), expected_adj_vwap, rtol=1e-9, atol=1e-9)
    assert (df["vwap"] >= df["low"]).all() and (df["vwap"] <= df["high"]).all()
    ratio = df["close"] / df["vwap"]
    assert np.allclose(ratio.to_numpy(), 10.2 / expected_raw_vwap, rtol=1e-9, atol=1e-9)


def test_expression_parser_defaults_to_strict_causal():
    from qsearch.lib.expression import ExpressionParser, parse_expression

    assert ExpressionParser().strict_causal is True
    with pytest.raises(ValueError, match="lookahead"):
        parse_expression("ts_shift(close, -1)")
    with pytest.raises(ValueError, match="lookahead"):
        parse_expression("delay(close, -3)")
    assert callable(parse_expression("ts_shift(close, 1)"))


def test_evaluator_defaults_t_plus_1_and_no_mock_fallback():
    from qsearch.engine.evaluator import Evaluator

    ev = Evaluator()
    assert ev.delay == 1
    assert ev.use_mock_fallback is False


def test_batch_rank_ic_row_order_invariance_and_t_plus_1_default():
    from qsearch.infra.rust_bridge import batch_rank_ic_optimized
    from qsearch.services.offline.batch_ic import batch_rank_ic

    df_by_stock = _make_sample_long_market(n_dates=40, n_stocks=10, seed=11)
    df_by_stock = df_by_stock.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
    c_t1 = df_by_stock.groupby("stock_code")["close"].shift(-1)
    c_t6 = df_by_stock.groupby("stock_code")["close"].shift(-6)
    true_t1_signal = (c_t6 / c_t1 - 1.0).to_numpy(dtype=np.float64)

    df_by_date = df_by_stock.copy()
    df_by_date["_sig"] = true_t1_signal
    df_by_date = df_by_date.sort_values(["trade_date", "stock_code"]).reset_index(drop=True)
    sig_by_date = df_by_date.pop("_sig").to_numpy(dtype=np.float64)

    res_stock = batch_rank_ic_optimized({"f1": true_t1_signal}, df_by_stock, holding_period=5)
    res_date = batch_rank_ic_optimized({"f1": sig_by_date}, df_by_date, holding_period=5)
    assert res_stock[0].ic_mean == pytest.approx(1.0, abs=1e-4)
    assert res_date[0].ic_mean == pytest.approx(res_stock[0].ic_mean, abs=1e-6)

    res_py = batch_rank_ic({"f1": sig_by_date}, df_by_date, holding_period=5)
    assert res_py[0].ic_mean == pytest.approx(1.0, abs=1e-4)

    c_t0 = df_by_stock["close"]
    t0_only_signal = (c_t1 / c_t0 - 1.0).to_numpy(dtype=np.float64)
    res_t0 = batch_rank_ic_optimized({"t0_only": t0_only_signal}, df_by_stock, holding_period=5)
    assert abs(res_t0[0].ic_mean) < 0.35


def test_ga_no_global_mutation_pruned_space_and_e2e_run():
    from qsearch.engine.ga import search as ga_mod

    orig_base = list(ga_mod.BASE_FACTORS)
    ga = ga_mod.GASearch(
        base_factors=["close", "volume"],
        population_size=12,
        n_generations=2,
        random_state=42,
    )
    assert ga_mod.BASE_FACTORS == orig_base
    assert ga.delay == 1
    assert ga.pruned_space is not None
    assert ga.pruned_space.resolve_base() == ["close", "volume"]

    mutated = ga_mod.theme_weighted_mutation("ts_rank(close, 5)", [], all_theme_ops={"ts_zscore", "rank"})
    assert "ts_ts_" not in mutated and "rank(" not in mutated.replace("ts_rank(", "")

    df = _make_sample_long_market(n_dates=30, n_stocks=8, seed=99)
    df_by_date = df.sort_values(["trade_date", "stock_code"]).reset_index(drop=True)
    res = ga.run(df_by_date, holding_period=5, verbose=False)
    assert res.n_generations >= 1
    assert res.best.expression != ""


def test_ga_run_and_save_forwards_holding_period():
    from qsearch.engine.ga.search import GAResult, GASearch, Individual

    ga = GASearch(population_size=4, n_generations=1)
    captured = {}

    def _fake_run(market_df, holding_period=5, verbose=True):
        captured["holding_period"] = holding_period
        return GAResult(best=Individual(expression="rank(close)"), passed=[], history=[], n_generations=1)

    with patch.object(ga, "run", side_effect=_fake_run):
        ga.run_and_save(_make_sample_long_market(10, 4), zoo=None, holding_period=20, verbose=False)  # type: ignore[arg-type]

    assert captured["holding_period"] == 20


def test_llm_dynamic_fields_float_cleanup_circuit_breaker_and_async_ops():
    from qsearch.core.field_registry import LLM_AGENT_ALLOW_FIELDS
    from qsearch.engine.llm.async_client import AsyncDeepSeekClient
    from qsearch.engine.llm.client import AlphaPortrait, DeepSeekClient, _fields_prompt

    fp = _fields_prompt(max_fields=200)
    assert "buy_elg_vol" in fp and "vwap" in fp
    for f in ("close", "volume", "vwap"):
        assert f in LLM_AGENT_ALLOW_FIELDS and f in fp

    client = DeepSeekClient(api_key="dummy-key")
    fake_raw = (
        "1. rank(close * 1.5 - ts_mean(close, 20))\n"
        "2. zscore(volume / 2.0 + adv20)\n"
        "3. ts_rank(returns * 0.15, 10)\n"
    )
    portrait = AlphaPortrait(name="test", logic="test", pseudo_code="rank(close)")
    with patch.object(client, "_call", return_value=fake_raw):
        formulas = client.batch_generate_formulas(portrait, n=3)
    assert formulas == [
        "rank(close * 1.5 - ts_mean(close, 20))",
        "zscore(volume / 2.0 + adv20)",
        "ts_rank(returns * 0.15, 10)",
    ]

    client._circuit_open_until = time.time() + 60.0
    client._consecutive_failures = 5
    with pytest.raises(RuntimeError, match="Circuit breaker OPEN"):
        client._call("sys", "user")

    async_client = AsyncDeepSeekClient(api_key="dummy-key")
    captured_sys = {}

    async def _fake_acall(sys_prompt, user_prompt, **kwargs):
        captured_sys["prompt"] = sys_prompt
        return '[{"name": "p1", "logic": "l1", "pseudo_code": "rank(close)", "param_sets": [{}]}]'

    with patch.object(async_client, "_call", side_effect=_fake_acall):
        res = asyncio.run(async_client.batch_generate_portraits({}, n=1))
    assert len(res) == 1
    assert "ts_mean" in captured_sys["prompt"]
