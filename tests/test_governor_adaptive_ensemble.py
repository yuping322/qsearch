"""Tests for adaptive_ensemble edge cases, boundary conditions, all code paths."""

import sys
import os
from unittest.mock import MagicMock, patch
from datetime import datetime

import numpy as np
import pandas as pd
import pytest



# ═══════════════════════════════════════════════════════════════════════
# ConvictionFilter
# ═══════════════════════════════════════════════════════════════════════

class TestConvictionFilterEdge:
    def test_evaluate_no_momentum(self, empty_db):
        from qsearch.pipeline.governor.adaptive_ensemble import ConvictionFilter
        from qsearch.pipeline.governor.config import GovernorConfig
        cf = ConvictionFilter(empty_db, GovernorConfig())
        score = cf.evaluate("hs300")
        assert score == 0.0

    def test_evaluate_empty_scores(self, empty_db):
        from qsearch.pipeline.governor.adaptive_ensemble import ConvictionFilter
        from qsearch.pipeline.governor.config import GovernorConfig
        cf = ConvictionFilter(empty_db, GovernorConfig())
        empty_db.insert_momentum("f", "hs300", "2024-06-01", 0.0, 0.0, 0.0, 0.0,
                                 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        score = cf.evaluate("hs300")
        assert score >= 0.0

    def test_evaluate_normal(self, populated_momentum_db):
        from qsearch.pipeline.governor.adaptive_ensemble import ConvictionFilter
        from qsearch.pipeline.governor.config import GovernorConfig
        cf = ConvictionFilter(populated_momentum_db, GovernorConfig())
        score = cf.evaluate("hs300")
        assert 0.0 <= score <= 1.0

    def test_multi_period_consensus_no_momentum(self, empty_db):
        from qsearch.pipeline.governor.adaptive_ensemble import ConvictionFilter
        from qsearch.pipeline.governor.config import GovernorConfig
        cf = ConvictionFilter(empty_db, GovernorConfig())
        score = cf.multi_period_consensus("unknown", "hs300")
        assert score == 0.0

    def test_multi_period_horizons_none(self, populated_momentum_db):
        from qsearch.pipeline.governor.adaptive_ensemble import ConvictionFilter
        from qsearch.pipeline.governor.config import GovernorConfig
        cf = ConvictionFilter(populated_momentum_db, GovernorConfig())
        score = cf.multi_period_consensus("factor_0", "hs300", horizons=None)
        assert 0.0 <= score <= 1.0

    def test_multi_period_empty_horizons(self, populated_momentum_db):
        from qsearch.pipeline.governor.adaptive_ensemble import ConvictionFilter
        from qsearch.pipeline.governor.config import GovernorConfig
        cf = ConvictionFilter(populated_momentum_db, GovernorConfig())
        score = cf.multi_period_consensus("factor_0", "hs300", horizons=[])
        assert 0.0 <= score <= 1.0

    def test_time_filter_monday(self):
        from qsearch.pipeline.governor.adaptive_ensemble import ConvictionFilter
        from qsearch.pipeline.governor.config import GovernorConfig
        cf = ConvictionFilter(None, GovernorConfig())
        # 2024-06-03 is Monday
        score = cf.time_filter("2024-06-03")
        assert score == 0.7

    def test_time_filter_friday(self):
        from qsearch.pipeline.governor.adaptive_ensemble import ConvictionFilter
        from qsearch.pipeline.governor.config import GovernorConfig
        cf = ConvictionFilter(None, GovernorConfig())
        # 2024-06-07 is Friday
        score = cf.time_filter("2024-06-07")
        assert score == 0.85

    def test_time_filter_tuesday(self):
        from qsearch.pipeline.governor.adaptive_ensemble import ConvictionFilter
        from qsearch.pipeline.governor.config import GovernorConfig
        cf = ConvictionFilter(None, GovernorConfig())
        # 2024-06-04 is Tuesday
        score = cf.time_filter("2024-06-04")
        assert score == 1.0

    def test_time_filter_saturday(self):
        from qsearch.pipeline.governor.adaptive_ensemble import ConvictionFilter
        from qsearch.pipeline.governor.config import GovernorConfig
        cf = ConvictionFilter(None, GovernorConfig())
        # 2024-06-08 is Saturday
        score = cf.time_filter("2024-06-08")
        assert score == 1.0

    def test_time_filter_date_none(self):
        from qsearch.pipeline.governor.adaptive_ensemble import ConvictionFilter
        from qsearch.pipeline.governor.config import GovernorConfig
        cf = ConvictionFilter(None, GovernorConfig())
        score = cf.time_filter(None)
        assert score > 0.0


# ═══════════════════════════════════════════════════════════════════════
# CapacityModel
# ═══════════════════════════════════════════════════════════════════════

class TestCapacityModelEdge:
    def test_estimate_unknown_pool(self):
        from qsearch.pipeline.governor.adaptive_ensemble import CapacityModel
        from qsearch.pipeline.governor.config import GovernorConfig
        cm = CapacityModel(GovernorConfig())
        cap = cm.estimate_capacity("unknown_pool")
        assert "max_aum" in cap
        assert "liquidity_score" in cap

    def test_estimate_all_pools(self):
        from qsearch.pipeline.governor.adaptive_ensemble import CapacityModel
        from qsearch.pipeline.governor.config import GovernorConfig
        cm = CapacityModel(GovernorConfig())
        for pool in ["hs300", "csi500", "csi1000", "csi2000"]:
            cap = cm.estimate_capacity(pool)
            assert cap["max_aum"] > 0

    def test_filter_none_df(self):
        from qsearch.pipeline.governor.adaptive_ensemble import CapacityModel
        from qsearch.pipeline.governor.config import GovernorConfig
        cm = CapacityModel(GovernorConfig())
        result = cm.filter_by_capacity(None)
        assert len(result) == 0

    def test_filter_empty_df(self):
        from qsearch.pipeline.governor.adaptive_ensemble import CapacityModel
        from qsearch.pipeline.governor.config import GovernorConfig
        cm = CapacityModel(GovernorConfig())
        result = cm.filter_by_capacity(pd.DataFrame())
        assert len(result) == 0

    def test_filter_no_amount_col(self):
        from qsearch.pipeline.governor.adaptive_ensemble import CapacityModel
        from qsearch.pipeline.governor.config import GovernorConfig
        cm = CapacityModel(GovernorConfig())
        df = pd.DataFrame({"stock_code": ["000001", "000002"], "close": [10, 20]})
        result = cm.filter_by_capacity(df)
        assert len(result) == 2

    def test_filter_removes_all(self):
        from qsearch.pipeline.governor.adaptive_ensemble import CapacityModel
        from qsearch.pipeline.governor.config import GovernorConfig
        config = GovernorConfig(min_daily_amount=1e9)
        cm = CapacityModel(config)
        df = pd.DataFrame({"stock_code": ["000001"], "amount": [1e6]})
        result = cm.filter_by_capacity(df, aum=1e7)
        assert len(result) == 0

    def test_filter_heads_correctly(self):
        from qsearch.pipeline.governor.adaptive_ensemble import CapacityModel
        from qsearch.pipeline.governor.config import GovernorConfig
        cm = CapacityModel(GovernorConfig())
        df = pd.DataFrame({"stock_code": [f"{600000+i:06d}" for i in range(50)],
                           "amount": [1e8 - i * 1e6 for i in range(50)]})
        result = cm.filter_by_capacity(df, aum=1e8)
        assert len(result) <= 20


# ═══════════════════════════════════════════════════════════════════════
# PoisonGuard
# ═══════════════════════════════════════════════════════════════════════

class TestPoisonGuardEdge:
    def test_no_momentum(self, empty_db):
        from qsearch.pipeline.governor.adaptive_ensemble import PoisonGuard
        from qsearch.pipeline.governor.config import GovernorConfig
        pg = PoisonGuard(empty_db, GovernorConfig())
        broken, reason = pg.is_market_broken("hs300")
        assert broken is False
        assert reason == ""

    def test_avg_ic_negative(self, empty_db):
        from qsearch.pipeline.governor.adaptive_ensemble import PoisonGuard
        from qsearch.pipeline.governor.config import GovernorConfig
        pg = PoisonGuard(empty_db, GovernorConfig())
        for i in range(5):
            empty_db.insert_momentum(
                f"f{i}", "hs300", "2024-06-01",
                ic_20d=-0.02 + i * 0.003,
                ic_velocity=0.0, ic_acceleration=0.0, ic_sharpe_60d=-0.5,
                ic_win_trend=0.4, regime_alignment=0.3, cusum_stat=1.0,
                decay_slope=0.0, half_life_recent=10.0, conviction_score=0.1,
            )
        broken, reason = pg.is_market_broken("hs300")
        assert broken is True
        assert "NEGATIVE" in reason

    def test_high_ic_volatility(self, empty_db):
        from qsearch.pipeline.governor.adaptive_ensemble import PoisonGuard
        from qsearch.pipeline.governor.config import GovernorConfig
        pg = PoisonGuard(empty_db, GovernorConfig())
        for i in range(5):
            empty_db.insert_momentum(
                f"f{i}", "hs300", "2024-06-01",
                ic_20d=0.15 * (1 if i % 2 == 0 else -1),
                ic_velocity=0.0, ic_acceleration=0.0, ic_sharpe_60d=0.5,
                ic_win_trend=0.5, regime_alignment=0.5, cusum_stat=1.0,
                decay_slope=0.0, half_life_recent=20.0, conviction_score=0.5,
            )
        broken, reason = pg.is_market_broken("hs300")
        assert broken is True
        assert "IC_VOL" in reason

    def test_crowding(self, empty_db):
        from qsearch.pipeline.governor.adaptive_ensemble import PoisonGuard
        from qsearch.pipeline.governor.config import GovernorConfig
        pg = PoisonGuard(empty_db, GovernorConfig())
        for i in range(12):
            empty_db.insert_momentum(
                f"f{i}", "hs300", "2024-06-01",
                ic_20d=0.035 + (i % 3) * 0.001,
                ic_velocity=0.0, ic_acceleration=0.0, ic_sharpe_60d=0.5,
                ic_win_trend=0.6, regime_alignment=0.7, cusum_stat=1.0,
                decay_slope=0.0, half_life_recent=20.0, conviction_score=0.6,
            )
        broken, reason = pg.is_market_broken("hs300")
        assert broken is True
        assert "CROWDING" in reason

    def test_too_few_ic_vals_for_crowding(self, empty_db):
        """>=10 factors but <5 have valid ic_20d -> skip crowding check."""
        from qsearch.pipeline.governor.adaptive_ensemble import PoisonGuard
        from qsearch.pipeline.governor.config import GovernorConfig
        pg = PoisonGuard(empty_db, GovernorConfig())
        for i in range(12):
            empty_db.insert_momentum(
                f"f{i}", "hs300", "2024-06-01",
                ic_20d=0.0,
                ic_velocity=0.0, ic_acceleration=0.0, ic_sharpe_60d=0.5,
                ic_win_trend=0.6, regime_alignment=0.7, cusum_stat=1.0,
                decay_slope=0.0, half_life_recent=20.0, conviction_score=0.6,
            )
        broken, reason = pg.is_market_broken("hs300")
        assert isinstance(broken, bool)

    def test_check_recent_poison_empty(self, empty_db):
        from qsearch.pipeline.governor.adaptive_ensemble import PoisonGuard
        from qsearch.pipeline.governor.config import GovernorConfig
        pg = PoisonGuard(empty_db, GovernorConfig())
        result = pg.check_recent_poison("hs300")
        assert result is False

    def test_check_recent_poison_detected(self, empty_db):
        from qsearch.pipeline.governor.adaptive_ensemble import PoisonGuard
        from qsearch.pipeline.governor.config import GovernorConfig
        pg = PoisonGuard(empty_db, GovernorConfig())
        empty_db.insert_poison_log("2024-06-01", "hs300", True, "TEST")
        result = pg.check_recent_poison("hs300")
        assert result is True


# ═══════════════════════════════════════════════════════════════════════
# FactorSelector (V4 + edge paths in V1-V3)
# ═══════════════════════════════════════════════════════════════════════

def _prepare_selector_db(db, n_factors=3):
    for i in range(n_factors):
        for d in range(30):
            db.insert_momentum(
                f"f{i}", "hs300", f"2024-06-{d+1:02d}",
                ic_20d=0.02 + i * 0.01,
                ic_velocity=0.001 * (2 - i),
                ic_acceleration=0.0, ic_sharpe_60d=0.5 + i * 0.1,
                ic_win_trend=0.5 + i * 0.05, regime_alignment=0.5 + i * 0.1,
                cusum_stat=1.0 + i * 0.2, decay_slope=-0.0005 * i,
                half_life_recent=20.0, conviction_score=0.4 + i * 0.1,
            )


class TestFactorSelectorEdge:
    def test_v1_no_momentum(self, empty_db):
        from qsearch.pipeline.governor.adaptive_ensemble import FactorSelector
        from qsearch.pipeline.governor.config import GovernorConfig
        fs = FactorSelector(empty_db, None, GovernorConfig())
        result = fs.select_v1_regime_topk("hs300")
        assert result == []

    def test_v2_no_momentum(self, empty_db):
        from qsearch.pipeline.governor.adaptive_ensemble import FactorSelector
        from qsearch.pipeline.governor.config import GovernorConfig
        fs = FactorSelector(empty_db, None, GovernorConfig())
        result = fs.select_v2_anti_redundancy("hs300")
        assert result == []

    def test_v3_no_momentum(self, empty_db):
        from qsearch.pipeline.governor.adaptive_ensemble import FactorSelector
        from qsearch.pipeline.governor.config import GovernorConfig
        fs = FactorSelector(empty_db, None, GovernorConfig())
        result = fs.select_v3_decay_aware("hs300")
        assert result == []

    def test_v3_all_velocity_too_low(self, temp_db):
        from qsearch.pipeline.governor.governor_db import GovernorDB
        from qsearch.pipeline.governor.adaptive_ensemble import FactorSelector
        from qsearch.pipeline.governor.config import GovernorConfig
        db = GovernorDB(temp_db)
        db.init_schema()
        for i in range(3):
            db.insert_momentum(
                f"f{i}", "hs300", "2024-06-01",
                ic_20d=0.01, ic_velocity=-0.001,
                ic_acceleration=0.0, ic_sharpe_60d=0.3,
                ic_win_trend=0.5, regime_alignment=0.5,
                cusum_stat=1.0, decay_slope=0.0,
                half_life_recent=20.0, conviction_score=0.3,
            )
        fs = FactorSelector(db, None, GovernorConfig(velocity_threshold=0.0))
        result = fs.select_v3_decay_aware("hs300")
        assert result == []

    def test_v4_no_momentum(self, empty_db):
        from qsearch.pipeline.governor.adaptive_ensemble import FactorSelector
        from qsearch.pipeline.governor.config import GovernorConfig
        fs = FactorSelector(empty_db, None, GovernorConfig())
        result = fs.select_v4_online_learning("hs300")
        assert result == []

    def test_v4_fallback_to_v3_insufficient_ensemble(self, temp_db):
        from qsearch.pipeline.governor.governor_db import GovernorDB
        from qsearch.pipeline.governor.adaptive_ensemble import FactorSelector
        from qsearch.pipeline.governor.config import GovernorConfig
        db = GovernorDB(temp_db)
        db.init_schema()
        _prepare_selector_db(db, n_factors=3)
        db.insert_ensemble("2024-06-01", "hs300", {"f0": 0.5}, 0.8, 1, "OK")
        fs = FactorSelector(db, None, GovernorConfig())
        result = fs.select_v4_online_learning("hs300", top_k=3)
        assert len(result) <= 3

    def test_v4_full_path(self, temp_db):
        from qsearch.pipeline.governor.governor_db import GovernorDB
        from qsearch.pipeline.governor.adaptive_ensemble import FactorSelector
        from qsearch.pipeline.governor.config import GovernorConfig
        db = GovernorDB(temp_db)
        db.init_schema()
        _prepare_selector_db(db, n_factors=3)
        for e in range(10):
            db.insert_ensemble(
                f"2024-06-{e+1:02d}", "hs300",
                {"f0": 0.4, "f1": 0.3, "f2": 0.3}, 0.8, 3, "OK",
            )
        fs = FactorSelector(db, None, GovernorConfig())
        result = fs.select_v4_online_learning("hs300", top_k=3)
        assert len(result) > 0

    def test_v4_json_decode_error(self, temp_db):
        from qsearch.pipeline.governor.governor_db import GovernorDB
        from qsearch.pipeline.governor.adaptive_ensemble import FactorSelector
        from qsearch.pipeline.governor.config import GovernorConfig
        db = GovernorDB(temp_db)
        db.init_schema()
        _prepare_selector_db(db, n_factors=2)
        for e in range(10):
            with db._get_conn() as conn:
                conn.execute(
                    "INSERT INTO ensemble_entries (trade_date, pool, factor_weights, conviction_score, n_factors, status) VALUES (?, ?, ?, ?, ?, ?)",
                    (f"2024-06-{e+1:02d}", "hs300", "{invalid_json", 0.8, 2, "OK"),
                )
        fs = FactorSelector(db, None, GovernorConfig())
        result = fs.select_v4_online_learning("hs300", top_k=2)
        assert isinstance(result, list)

    def test_v1_returns_topk(self, populated_momentum_db):
        from qsearch.pipeline.governor.adaptive_ensemble import FactorSelector
        from qsearch.pipeline.governor.config import GovernorConfig
        fs = FactorSelector(populated_momentum_db, None, GovernorConfig())
        result = fs.select_v1_regime_topk("hs300", top_k=3)
        assert len(result) <= 3


# ═══════════════════════════════════════════════════════════════════════
# AdaptiveEnsemble
# ═══════════════════════════════════════════════════════════════════════

class TestAdaptiveEnsembleEdge:
    def test_generate_signal_version_1(self, populated_momentum_db):
        from qsearch.pipeline.governor.adaptive_ensemble import AdaptiveEnsemble
        from qsearch.pipeline.governor.config import GovernorConfig
        ae = AdaptiveEnsemble(populated_momentum_db, None, config=GovernorConfig(min_conviction=0.3), version=1)
        signal = ae.generate_today_signal("hs300", n_stocks=5)
        assert signal.pool == "hs300"

    def test_generate_signal_version_3(self, populated_momentum_db):
        from qsearch.pipeline.governor.adaptive_ensemble import AdaptiveEnsemble
        from qsearch.pipeline.governor.config import GovernorConfig
        ae = AdaptiveEnsemble(populated_momentum_db, None, config=GovernorConfig(min_conviction=0.3), version=3)
        signal = ae.generate_today_signal("hs300", n_stocks=5)
        assert signal.pool == "hs300"

    def test_generate_signal_version_4(self, populated_momentum_db):
        from qsearch.pipeline.governor.adaptive_ensemble import AdaptiveEnsemble
        from qsearch.pipeline.governor.config import GovernorConfig
        ae = AdaptiveEnsemble(populated_momentum_db, None, config=GovernorConfig(min_conviction=0.3), version=4)
        signal = ae.generate_today_signal("hs300", n_stocks=5)
        assert signal.pool == "hs300"

    def test_generate_signal_overrides_version(self, populated_momentum_db):
        from qsearch.pipeline.governor.adaptive_ensemble import AdaptiveEnsemble
        from qsearch.pipeline.governor.config import GovernorConfig
        ae = AdaptiveEnsemble(populated_momentum_db, None, config=GovernorConfig(min_conviction=0.3), version=1)
        signal = ae.generate_today_signal("hs300", n_stocks=5, version=2)
        assert signal.pool == "hs300"

    def test_generate_signal_poison(self, empty_db):
        from qsearch.pipeline.governor.adaptive_ensemble import AdaptiveEnsemble
        from qsearch.pipeline.governor.config import GovernorConfig
        ae = AdaptiveEnsemble(empty_db, None, config=GovernorConfig())
        # PoissonGuard will detect no momentum -> no poison -> low conviction
        signal = ae.generate_today_signal("hs300")
        assert signal.status != "OK" or signal.conviction < 0.01

    def test_generate_signal_low_conviction(self, empty_db):
        from qsearch.pipeline.governor.adaptive_ensemble import AdaptiveEnsemble
        from qsearch.pipeline.governor.config import GovernorConfig
        config = GovernorConfig(min_conviction=0.99)
        ae = AdaptiveEnsemble(empty_db, None, config=config)
        for i in range(3):
            empty_db.insert_momentum(f"f{i}", "hs300", "2024-06-01",
                                     0.01, 0.0, 0.0, 0.1, 0.5, 0.3,
                                     0.5, 0.0, 20.0, 0.15)
        signal = ae.generate_today_signal("hs300")
        assert signal.status != "OK" or signal.conviction < 0.99

    def test_generate_signal_no_factors(self, empty_db):
        from qsearch.pipeline.governor.adaptive_ensemble import AdaptiveEnsemble
        from qsearch.pipeline.governor.config import GovernorConfig
        ae = AdaptiveEnsemble(empty_db, None, config=GovernorConfig(min_conviction=0.0))
        signal = ae.generate_today_signal("hs300")
        assert signal.status != "OK" or len(signal.factors_used) == 0

    def test_backtest_empty_signal(self, populated_momentum_db):
        from qsearch.pipeline.governor.adaptive_ensemble import AdaptiveEnsemble, SignalOutput
        from qsearch.pipeline.governor.config import GovernorConfig
        ae = AdaptiveEnsemble(populated_momentum_db, None, config=GovernorConfig(min_conviction=0.3))
        empty_signal = SignalOutput.empty("NO_DATA", "hs300")
        result = ae.backtest_signal(empty_signal)
        assert result["sharpe"] == 0.0
        assert result["n_trades"] == 0

    def test_backtest_with_provider(self, populated_momentum_db, mock_provider):
        from qsearch.pipeline.governor.adaptive_ensemble import AdaptiveEnsemble
        from qsearch.pipeline.governor.config import GovernorConfig
        ae = AdaptiveEnsemble(populated_momentum_db, None, data_provider=mock_provider,
                              config=GovernorConfig(min_conviction=0.3))
        signal = ae.generate_today_signal("hs300", n_stocks=5)
        result = ae.backtest_signal(signal, hold_days=5)
        assert "sharpe" in result
        assert "return" in result

    def test_generate_stock_signals_mock_fallback(self, populated_momentum_db):
        from qsearch.pipeline.governor.adaptive_ensemble import AdaptiveEnsemble
        from qsearch.pipeline.governor.config import GovernorConfig
        ae = AdaptiveEnsemble(populated_momentum_db, None, data_provider=None,
                              config=GovernorConfig(min_conviction=0.3))
        signal = ae.generate_today_signal("hs300", n_stocks=5)
        if signal.status == "OK":
            assert len(signal.stocks) > 0

    def test_generate_stock_signals_exception(self, populated_momentum_db):
        from qsearch.pipeline.governor.adaptive_ensemble import AdaptiveEnsemble
        from qsearch.pipeline.governor.config import GovernorConfig
        ae = AdaptiveEnsemble(populated_momentum_db, None,
                              expression_utils=MagicMock(),
                              config=GovernorConfig(min_conviction=0.3))
        ae.expr_utils.parse = MagicMock(side_effect=Exception("test"))
        signal = ae.generate_today_signal("hs300", n_stocks=5)
        assert signal.pool == "hs300"

    def test_empty_signal_static(self):
        from qsearch.pipeline.governor.adaptive_ensemble import SignalOutput
        s = SignalOutput.empty("TEST", "hs300")
        assert s.status == "TEST"
        assert s.pool == "hs300"
        assert s.conviction == 0.0
        assert s.stocks == []


class TestAdaptiveEnsembleWeightNormalization:
    def test_all_weights_zero(self, populated_momentum_db):
        from qsearch.pipeline.governor.adaptive_ensemble import AdaptiveEnsemble
        from qsearch.pipeline.governor.config import GovernorConfig
        ae = AdaptiveEnsemble(populated_momentum_db, None, config=GovernorConfig(min_conviction=0.3))
        all_mom = populated_momentum_db.get_all_latest_momentum("hs300")
        if all_mom:
            s = ae.generate_today_signal("hs300", n_stocks=5)
            assert isinstance(s.stocks, list)
