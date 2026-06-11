"""验证数据验证问题：Pydantic验证器和关键输入验证缺失"""

import pytest
from pydantic import ValidationError

from qsearch.api.routes.backtest_tasks import AutoBacktestRequest
from qsearch.engine.evaluator import Evaluator


class TestPydanticValidation:
    """测试Pydantic验证器使用是否正确"""

    def test_invalid_date_format_rejected(self):
        """测试非法日期格式是否被拒绝"""
        invalid_dates = [
            "2024-1-1",           # 缺少前导零
            "24-01-01",           # 两位年份
            "2024/01/01",         # 斜杠分隔符
            "20240101",           # 无分隔符
            "2024-13-01",         # 无效月份
            "2024-02-30",         # 无效日期
            "not-a-date",         # 完全无效
        ]
        for date in invalid_dates:
            with pytest.raises(ValidationError) as exc_info:
                AutoBacktestRequest(
                    prompt="测试因子",
                    start_date=date,
                    end_date="2024-12-31"
                )
            assert "date" in str(exc_info.value).lower() or "日期" in str(exc_info.value)

    def test_valid_date_format_accepted(self):
        """测试合法日期格式是否被接受"""
        request = AutoBacktestRequest(
            prompt="测试因子",
            start_date="2024-01-01",
            end_date="2024-12-31"
        )
        assert request.start_date == "2024-01-01"
        assert request.end_date == "2024-12-31"


class TestUniverseValidation:
    """测试universe名称验证"""

    def test_invalid_universe_rejected(self):
        """测试非法universe名称是否被拒绝"""
        invalid_universes = [
            "invalid_universe",
            "HS300",             # 大小写错误
            "HS 300",            # 包含空格
            "random_pool",
            "S&P500",            # 不支持的指数
            "nyse100",           # 不支持的交易所
        ]
        for universe in invalid_universes:
            with pytest.raises(ValidationError) as exc_info:
                AutoBacktestRequest(
                    prompt="测试因子",
                    universe=universe
                )
            assert "universe" in str(exc_info.value).lower()

    def test_valid_universe_accepted(self):
        """测试合法universe名称是否被接受"""
        valid_universes = ["hs300", "csi500", "csi1000", "all_a", "small_scale", "sz50"]
        for universe in valid_universes:
            request = AutoBacktestRequest(
                prompt="测试因子",
                universe=universe
            )
            assert request.universe == universe


class TestHorizonValidation:
    """测试Evaluator中horizon参数验证"""

    def test_negative_horizon_should_be_rejected(self):
        """测试负数horizon是否被拒绝"""
        evaluator = Evaluator(use_mock_fallback=True)
        with pytest.raises((ValueError, ValidationError)) as exc_info:
            evaluator.evaluate("rank(close / open - 1)", horizon=-5)
        assert "horizon" in str(exc_info.value).lower() or "positive" in str(exc_info.value).lower()

    def test_zero_horizon_should_be_rejected(self):
        """测试零horizon是否被拒绝"""
        evaluator = Evaluator(use_mock_fallback=True)
        with pytest.raises((ValueError, ValidationError)) as exc_info:
            evaluator.evaluate("rank(close / open - 1)", horizon=0)
        assert "horizon" in str(exc_info.value).lower() or "positive" in str(exc_info.value).lower()

    def test_valid_horizon_accepted(self):
        """测试合法horizon是否被接受"""
        evaluator = Evaluator(use_mock_fallback=True)
        result = evaluator.evaluate("rank(close / open - 1)", horizon=5)
        assert result is not None


class TestQuantityValidation:
    """测试股票数量等数量参数验证"""

    def test_negative_n_groups_should_be_rejected(self):
        """测试负数n_groups是否被拒绝"""
        with pytest.raises(ValidationError):
            AutoBacktestRequest(
                prompt="测试因子",
                n_groups=-1
            )

    def test_zero_n_groups_should_be_rejected(self):
        """测试零n_groups是否被拒绝"""
        with pytest.raises(ValidationError):
            AutoBacktestRequest(
                prompt="测试因子",
                n_groups=0
            )

    def test_n_groups_below_min_rejected(self):
        """测试n_groups小于最小值是否被拒绝"""
        with pytest.raises(ValidationError):
            AutoBacktestRequest(
                prompt="测试因子",
                n_groups=1  # ge=2
            )

    def test_n_groups_above_max_rejected(self):
        """测试n_groups大于最大值是否被拒绝"""
        with pytest.raises(ValidationError):
            AutoBacktestRequest(
                prompt="测试因子",
                n_groups=25  # le=20
            )

    def test_negative_holding_period_rejected(self):
        """测试负数holding_period是否被拒绝"""
        with pytest.raises(ValidationError):
            AutoBacktestRequest(
                prompt="测试因子",
                holding_period=-1
            )

    def test_zero_holding_period_rejected(self):
        """测试零holding_period是否被拒绝"""
        with pytest.raises(ValidationError):
            AutoBacktestRequest(
                prompt="测试因子",
                holding_period=0
            )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])