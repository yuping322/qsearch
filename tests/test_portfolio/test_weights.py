"""Tests for WeightAnchoring"""
import pytest
from qsearch.portfolio import WeightAnchoring, PortfolioConfig


class TestWeightAnchoring:
    def test_empty(self):
        wa = WeightAnchoring()
        assert wa.compute_weights([]) == []

    def test_equal_weight(self):
        wa = WeightAnchoring()
        stocks = [
            {"stock_code": "000001", "conviction": 0.8},
            {"stock_code": "000002", "conviction": 0.6},
            {"stock_code": "000003", "conviction": 0.4},
            {"stock_code": "000004", "conviction": 0.2},
        ]
        result = wa.compute_weights(stocks, method="equal")
        assert len(result) == 4
        for r in result:
            assert r["weight"] == pytest.approx(0.25)

    def test_conviction_weight(self):
        wa = WeightAnchoring()
        stocks = [
            {"stock_code": "A", "conviction": 0.8},
            {"stock_code": "B", "conviction": 0.2},
        ]
        result = wa.compute_weights(stocks, method="conviction")
        assert result[0]["weight"] == pytest.approx(0.8)
        assert result[1]["weight"] == pytest.approx(0.2)

    def test_clipped_conviction(self):
        config = PortfolioConfig(conviction_clip_low=0.1, conviction_clip_high=0.9)
        wa = WeightAnchoring(config)
        stocks = [
            {"stock_code": "A", "conviction": 0.05},  # 被 clip 到 0.1
            {"stock_code": "B", "conviction": 0.95},  # 被 clip 到 0.9
        ]
        result = wa.compute_weights(stocks, method="clipped_conviction")
        total = 0.1 + 0.9
        assert result[0]["weight"] == pytest.approx(0.1 / total)
        assert result[1]["weight"] == pytest.approx(0.9 / total)

    def test_rank_weight(self):
        wa = WeightAnchoring()
        stocks = [
            {"stock_code": "A", "conviction": 0.8},
            {"stock_code": "B", "conviction": 0.6},
            {"stock_code": "C", "conviction": 0.4},
        ]
        result = wa.compute_weights(stocks, method="rank")
        # rank weights: 3/6, 2/6, 1/6
        assert result[0]["weight"] == pytest.approx(3.0 / 6)
        assert result[1]["weight"] == pytest.approx(2.0 / 6)
        assert result[2]["weight"] == pytest.approx(1.0 / 6)

    def test_fallback_score_field(self):
        wa = WeightAnchoring()
        stocks = [
            {"stock_code": "A", "score": 0.7},
            {"stock_code": "B", "score": 0.3},
        ]
        result = wa.compute_weights(stocks, method="conviction")
        assert result[0]["weight"] == pytest.approx(0.7)
        assert result[1]["weight"] == pytest.approx(0.3)

    def test_unknown_method(self):
        wa = WeightAnchoring()
        with pytest.raises(ValueError, match="Unknown weight method"):
            wa.compute_weights([{"stock_code": "A"}], method="unknown")
