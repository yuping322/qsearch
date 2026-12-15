"""Pytest adversarial & extreme disaster-injection suite for L3a V3.0 JoinQuant strategy."""

from __future__ import annotations

import ast
import builtins
import datetime
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_PATH = Path(__file__).resolve().parent.parent / "strategies" / "jq_champion_l3a_v3.py"


class _MockCol:
    def __init__(self, name: str):
        self.name = name

    def in_(self, vals):
        return ("in", self.name, list(vals))

    def __gt__(self, other):
        return ("gt", self.name, other)

    def __le__(self, other):
        return ("le", self.name, other)


class _MockTable:
    def __init__(self, prefix: str):
        self.code = _MockCol(f"{prefix}.code")
        self.pe_ratio = _MockCol(f"{prefix}.pe_ratio")
        self.pb_ratio = _MockCol(f"{prefix}.pb_ratio")
        self.turnover_ratio = _MockCol(f"{prefix}.turnover_ratio")
        self.bonus_amount_rmb = _MockCol(f"{prefix}.bonus_amount_rmb")
        self.a_registration_date = _MockCol(f"{prefix}.a_registration_date")


class _MockQuery:
    def __init__(self, *cols):
        self.cols = cols
        self.filters = []

    def filter(self, *conds):
        self.filters.extend(conds)
        return self


class _MockFinance:
    STK_XR_XD = _MockTable("xrxd")

    def __init__(self, runner):
        self._runner = runner

    def run_query(self, q):
        return self._runner(q)


class _MockLog:
    def __init__(self):
        self.messages = []

    def set_level(self, *args, **kwargs):
        pass

    def info(self, msg):
        self.messages.append(("INFO", msg))

    def warn(self, msg):
        self.messages.append(("WARN", msg))


class _MockCurItem:
    def __init__(self, last_price=10.0, high_limit=11.0, low_limit=9.0, paused=False, is_st=False, name="测试股"):
        self.last_price = last_price
        self.high_limit = high_limit
        self.low_limit = low_limit
        self.paused = paused
        self.is_st = is_st
        self.name = name


class _MockPos:
    def __init__(self, total_amount: int, value: float):
        self.total_amount = total_amount
        self.value = value


class _MockPortfolio:
    def __init__(self, total_value=1_000_000.0, available_cash=1_000_000.0, positions=None):
        self.total_value = total_value
        self.available_cash = available_cash
        self.positions = positions if positions is not None else {}


class _MockContext:
    def __init__(self, cur_dt=datetime.datetime(2025, 6, 10, 15, 10), portfolio=None):
        self.current_dt = cur_dt
        self.previous_date = (cur_dt - datetime.timedelta(days=1)).date()
        self.portfolio = portfolio if portfolio is not None else _MockPortfolio()


class _MockG:
    pass


def _load_v3():
    code = SCRIPT_PATH.read_text(encoding="utf-8")
    jq_mod = types.ModuleType("jqdata")
    jq_mod.valuation = _MockTable("val")
    jq_mod.query = lambda *cols: _MockQuery(*cols)
    jq_mod.OrderCost = lambda **kw: kw
    jq_mod.PriceRelatedSlippage = lambda x: x
    sys.modules["jqdata"] = jq_mod

    mod = types.ModuleType("jq_l3a_v3_under_test")
    mod.g = _MockG()
    mod.log = _MockLog()
    mod.set_benchmark = lambda *a, **kw: None
    mod.set_option = lambda *a, **kw: None
    mod.set_order_cost = lambda *a, **kw: None
    mod.set_slippage = lambda *a, **kw: None
    mod.run_daily = lambda *a, **kw: None
    mod.orders = []
    mod.order_target_value = lambda sym, val: mod.orders.append((sym, float(val)))
    mod.finance = _MockFinance(lambda q: pd.DataFrame())
    exec(compile(code, str(SCRIPT_PATH), "exec"), mod.__dict__)
    return mod, code


def test_a1_joinquant_syntax_constraints():
    _, src = _load_v3()
    tree = ast.parse(src)
    assert not any(isinstance(n, ast.JoinedStr) for n in ast.walk(tree))
    assert not any(isinstance(n, ast.MatMult) for n in ast.walk(tree))
    assert not any(
        isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "sum"
        for n in ast.walk(tree)
    )
    assert not any(isinstance(n, ast.Attribute) and n.attr == "to_numpy" for n in ast.walk(tree))


def test_a2_single_industry_20pct_cap():
    mod, _ = _load_v3()
    ranked = [f"{i:06d}.XSHG" for i in range(1, 41)]
    ind_map = {s: ("801780" if idx < 12 else f"IND_{idx}") for idx, s in enumerate(ranked)}
    picks = mod._select_with_buffer_and_industry_cap(ranked, [], ind_map, top_n=20, buffer_n=80, max_per_ind=4)
    assert len(picks) == 20
    assert len([s for s in picks if ind_map[s] == "801780"]) == 4


def test_a3_buffer80_retention():
    mod, _ = _load_v3()
    ranked = [f"{i:06d}.XSHG" for i in range(1, 101)]
    ind_map = {s: f"IND_{i % 25}" for i, s in enumerate(ranked)}
    picks = mod._select_with_buffer_and_industry_cap(
        ranked, ["000050.XSHG", "000090.XSHG"], ind_map, top_n=20, buffer_n=80, max_per_ind=4
    )
    assert "000050.XSHG" in picks
    assert "000090.XSHG" not in picks


def test_a4_pit_dv_ttm_cap_10pct():
    mod, _ = _load_v3()
    mod.finance = _MockFinance(
        lambda q: pd.DataFrame([
            {"code": "600001.XSHG", "bonus_amount_rmb": 20.0, "a_registration_date": datetime.date(2025, 5, 1)},
            {"code": "600002.XSHG", "bonus_amount_rmb": 5.0, "a_registration_date": datetime.date(2025, 5, 1)},
        ])
    )
    dv = mod._fetch_pit_dv_ttm(
        ["600001.XSHG", "600002.XSHG"],
        datetime.date(2025, 6, 9),
        pd.Series({"600001.XSHG": 10.0, "600002.XSHG": 10.0}),
    )
    assert abs(dv["600001.XSHG"] - 10.0) < 1e-6
    assert abs(dv["600002.XSHG"] - 5.0) < 1e-6


def test_a5_three_tranche_cold_start_and_rotation():
    mod, _ = _load_v3()
    ctx = _MockContext()
    mod.initialize(ctx)
    all_syms = [f"{i:06d}.XSHG" for i in range(1, 51)]
    mod._get_pit_union_universe = lambda c: all_syms
    mod._fetch_industry_map = lambda syms, dt: {s: f"IND_{i % 20}" for i, s in enumerate(syms)}
    mod._score_l3a_universe = lambda c, p: pd.Series(np.linspace(1.0, 0.1, len(p)), index=p)
    mod.compute_signals_after_close(ctx)
    assert mod.g.initialized
    assert all(len(t) == 20 for t in mod.g.tranches)
    assert mod.g.rot_idx == 1

    mod.g.need_exec = False
    for _ in range(2, 11):
        mod.compute_signals_after_close(ctx)
    assert not mod.g.need_exec

    mod._score_l3a_universe = lambda c, p: pd.Series(np.linspace(0.1, 1.0, len(p)), index=p)
    mod.compute_signals_after_close(ctx)
    assert mod.g.need_exec
    assert mod.g.rot_idx == 2


def test_a6_defensive_80_10_10_weight_conservation():
    mod, _ = _load_v3()
    ctx = _MockContext()
    mod.initialize(ctx)
    mod.g.tranches = [["600001.XSHG", "600002.XSHG"]] * 3
    mod.g.defensive_weight = 0.20
    tw = mod._build_target_weights()
    assert abs(builtins.sum(tw.values()) - 1.0) < 1e-6
    assert abs(tw[mod.g.bond_etf] - 0.10) < 1e-6
    assert abs(tw[mod.g.gold_etf] - 0.10) < 1e-6


def test_d1_half_api_outage_resilience():
    mod, _ = _load_v3()
    ctx = _MockContext()
    mod.initialize(ctx)
    syms = [f"{i:06d}.XSHG" for i in range(1, 61)]
    dates = pd.date_range("2025-01-01", periods=125, freq="B")
    cnt = {"t": 0}

    def flaky_price(chunk, **kw):
        half = chunk[: len(chunk) // 2] if len(chunk) > 1 else chunk
        return pd.DataFrame([{"time": d, "code": s, "close": 10.0 + i * 0.01} for d in dates for i, s in enumerate(half)])

    def flaky_turn(q, **kw):
        cnt["t"] += 1
        if cnt["t"] % 2 == 1:
            raise RuntimeError("50% API timeout")
        codes = q.filters[0][2]
        return pd.DataFrame([{"day": d, "code": s, "turnover_ratio": 1.5} for d in dates[-20:] for s in codes])

    mod.get_price = flaky_price
    mod.get_fundamentals_continuously = flaky_turn
    mod.get_fundamentals = lambda q, date: pd.DataFrame([{"code": s, "pe_ratio": 12.0, "pb_ratio": 1.8} for s in q.filters[0][2]])
    mod.finance = _MockFinance(lambda q: (_ for _ in ()).throw(RuntimeError("XRXD timeout")))
    mod.g.max_query_rows = 200
    sc = mod._score_l3a_universe(ctx, syms)
    assert len(sc) > 0
    assert np.isfinite(sc.values).all()


def test_d2_d3_all_limit_down_and_next_day_resume_retry():
    mod, _ = _load_v3()
    port = _MockPortfolio(1_000_000.0, 0.0, {"600001.XSHG": _MockPos(50000, 500_000.0), "600002.XSHG": _MockPos(50000, 500_000.0)})
    ctx = _MockContext(portfolio=port)
    mod.initialize(ctx)
    mod.g.tranches = [["600003.XSHG"]] * 3
    mod.g.need_exec = True
    mod.get_current_data = lambda: {
        "600001.XSHG": _MockCurItem(last_price=9.0, low_limit=9.0),
        "600002.XSHG": _MockCurItem(last_price=9.0, low_limit=9.0),
        "600003.XSHG": _MockCurItem(last_price=9.0, low_limit=9.0),
    }
    mod.execute_rebalance_at_open(ctx)
    assert [o for o in mod.orders if o[1] == 0.0] == []
    assert mod.g.pending_exits == {"600001.XSHG", "600002.XSHG"}

    mod.orders.clear()
    mod.get_current_data = lambda: {
        "600001.XSHG": _MockCurItem(last_price=10.0, low_limit=9.0, paused=True),
        "600002.XSHG": _MockCurItem(last_price=10.0, low_limit=9.0, paused=False),
    }
    mod.execute_rebalance_at_open(ctx)
    assert [o[0] for o in mod.orders if o[1] == 0.0] == ["600002.XSHG"]
    assert mod.g.pending_exits == {"600001.XSHG"}


def test_d4_dirty_prices_and_duplicate_rows():
    mod, _ = _load_v3()
    ctx = _MockContext()
    mod.initialize(ctx)
    dates = pd.date_range("2025-01-01", periods=125, freq="B")
    mod.get_price = lambda chunk, **kw: pd.DataFrame([
        row
        for d in dates
        for row in (
            {"time": d, "code": "600001.XSHG", "close": 10.0},
            {"time": d, "code": "600001.XSHG", "close": 10.5},
            {"time": d, "code": "600002.XSHG", "close": 0.0},
            {"time": d, "code": "600003.XSHG", "close": -5.0},
            {"time": d, "code": "600004.XSHG", "close": np.inf},
        )
    ])
    mat = mod._fetch_close_matrix(["600001.XSHG", "600002.XSHG", "600003.XSHG", "600004.XSHG"], ctx.previous_date, 125)
    assert abs(mat["600001.XSHG"].iloc[-1] - 10.5) < 1e-6
    assert mat["600002.XSHG"].isna().all()
    assert mat["600003.XSHG"].isna().all()
    assert mat["600004.XSHG"].isna().all()


def test_d5_d6_d7_d8_delisted_limit_up_zero_nav_and_budget_scale():
    # D5: delisted holding missing from cur_data
    mod, _ = _load_v3()
    ctx = _MockContext(portfolio=_MockPortfolio(500_000.0, 100_000.0, {"000000.XSHE": _MockPos(1000, 10_000.0)}))
    mod.initialize(ctx)
    mod.g.tranches = [["600001.XSHG"]] * 3
    mod.g.need_exec = True
    mod.get_current_data = lambda: {"600001.XSHG": _MockCurItem(last_price=10.0)}
    mod.execute_rebalance_at_open(ctx)
    assert "000000.XSHE" in mod.g.pending_exits

    # D6: limit-up buy blocked
    mod, _ = _load_v3()
    ctx = _MockContext(portfolio=_MockPortfolio(1_000_000.0, 1_000_000.0, {}))
    mod.initialize(ctx)
    mod.g.tranches = [["600001.XSHG", "600002.XSHG"]] * 3
    mod.g.need_exec = True
    mod.get_current_data = lambda: {
        "600001.XSHG": _MockCurItem(last_price=11.0, high_limit=11.0),
        "600002.XSHG": _MockCurItem(last_price=10.0, high_limit=11.0),
    }
    mod.execute_rebalance_at_open(ctx)
    assert [o[0] for o in mod.orders if o[1] > 0] == ["600002.XSHG"]

    # D7: total_value <= 0 safe no-op
    mod, _ = _load_v3()
    ctx = _MockContext(portfolio=_MockPortfolio(0.0, 0.0, {}))
    mod.initialize(ctx)
    mod.g.tranches = [["600001.XSHG"]] * 3
    mod.g.need_exec = True
    mod.execute_rebalance_at_open(ctx)
    assert mod.orders == []

    # D8: locked sell proportionally scales buy budget
    mod, _ = _load_v3()
    ctx = _MockContext(portfolio=_MockPortfolio(1_000_000.0, 500_000.0, {"600099.XSHG": _MockPos(50000, 500_000.0)}))
    mod.initialize(ctx)
    mod.g.tranches = [["600001.XSHG", "600002.XSHG"]] * 3
    mod.g.need_exec = True
    mod.get_current_data = lambda: {
        "600099.XSHG": _MockCurItem(last_price=9.0, low_limit=9.0),
        "600001.XSHG": _MockCurItem(last_price=10.0, high_limit=11.0),
        "600002.XSHG": _MockCurItem(last_price=10.0, high_limit=11.0),
    }
    mod.execute_rebalance_at_open(ctx)
    total_bought = builtins.sum(o[1] for o in mod.orders if o[1] > 0)
    assert 400_000.0 < total_bought <= 485_001.0
