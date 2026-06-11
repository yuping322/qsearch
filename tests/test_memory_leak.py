import gc
import sys
import time
import tracemalloc
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from qsearch.engine.evaluator import _DATA_CACHE
from qsearch.pipeline.context import PipelineContext, PipelineConfig


class TestDataCacheLeak:
    """验证 _DATA_CACHE 内存泄漏问题"""

    @pytest.fixture(autouse=True)
    def setup(self):
        _DATA_CACHE.clear()
        gc.collect()
        yield
        _DATA_CACHE.clear()

    def test_data_cache_no_size_limit(self):
        """验证 _DATA_CACHE 无大小限制"""
        assert hasattr(_DATA_CACHE, "__len__"), "_DATA_CACHE 应该是一个 dict"

        for i in range(100):
            _DATA_CACHE[f"key_{i}"] = pd.DataFrame({"a": range(1000)})

        assert len(_DATA_CACHE) == 100, "_DATA_CACHE 应该积累所有条目，无大小限制"

    def test_data_cache_no_eviction_mechanism(self):
        """验证 _DATA_CACHE 无驱逐/清理机制"""
        initial_keys = set()
        for i in range(50):
            key = f"test_key_{i}"
            _DATA_CACHE[key] = pd.DataFrame({"col": range(100)})
            initial_keys.add(key)

        assert len(_DATA_CACHE) >= 50

        for key in initial_keys:
            assert key in _DATA_CACHE, "旧条目应该仍然在缓存中，没有LRU或eviction机制"

    def test_memory_grows_linearly_with_cache(self):
        """验证内存使用随缓存增长而线性增长"""
        tracemalloc.start()

        def get_cache_size():
            return sum(
                sys.getsizeof(v) + sys.getsizeof(k)
                for k, v in _DATA_CACHE.items()
            )

        initial_size = get_cache_size()
        initial_memory = tracemalloc.get_traced_memory()[0]

        sizes = []
        for i in range(10):
            df = pd.DataFrame({"data": range(10000)})
            _DATA_CACHE[f"key_{i}"] = df
            sizes.append(get_cache_size())

        final_memory = tracemalloc.get_traced_memory()[0]
        tracemalloc.stop()

        assert all(sizes[i] < sizes[i + 1] for i in range(len(sizes) - 1)), \
            "缓存大小应该单调递增"

        memory_increase = final_memory - initial_memory
        assert memory_increase > 0, "缓存应该占用额外内存"


class TestDoubleCachingProblem:
    """验证双重缓存问题"""

    @pytest.fixture(autouse=True)
    def setup(self):
        _DATA_CACHE.clear()
        gc.collect()
        yield
        _DATA_CACHE.clear()

    def test_context_cache_and_evaluator_cache_both_used(self):
        """验证 context.py 同时写入两个缓存"""
        mock_provider = MagicMock()
        mock_df = pd.DataFrame({
            "trade_date": pd.date_range("2024-01-01", periods=100),
            "stock_code": ["000001"] * 100,
            "close": range(100),
            "open": range(100),
        })
        mock_provider.load_price_data.return_value = mock_df

        config = PipelineConfig(
            start_date="2024-01-01",
            end_date="2024-03-01",
            horizon=5,
        )
        context = PipelineContext(config)
        context._provider = mock_provider

        context.get_market_df("hs300")

        context_cache_key = "hs300_2024-01-01_2024-03-01"
        assert context_cache_key in context._data_cache, \
            "PipelineContext._data_cache 应该包含数据"

        eval_cache_key = "hs300_2024-01-01_2024-03-01"
        assert eval_cache_key in _DATA_CACHE, \
            "evaluator._DATA_CACHE 应该包含相同数据的副本 (双重缓存)"

    def test_duplicate_data_in_both_caches(self):
        """验证同一数据被存储两次（两份DataFrame copy）"""
        mock_provider = MagicMock()
        mock_df = pd.DataFrame({
            "trade_date": pd.date_range("2024-01-01", periods=100),
            "stock_code": ["000001"] * 100,
            "close": range(100),
            "open": range(100),
        })
        mock_provider.load_price_data.return_value = mock_df

        config = PipelineConfig(
            start_date="2024-01-01",
            end_date="2024-03-01",
            horizon=5,
        )
        context = PipelineContext(config)
        context._provider = mock_provider

        context.get_market_df("hs300")

        context_cache_key = "hs300_2024-01-01_2024-03-01"
        eval_cache_key = "hs300_2024-01-01_2024-03-01"

        context_df = context._data_cache[context_cache_key]
        eval_df = _DATA_CACHE[eval_cache_key]

        assert context_df is not eval_df, \
            "两个缓存中的 DataFrame 应该是不同的对象 (因为 .copy())"

        pd.testing.assert_frame_equal(context_df, eval_df), \
            "但内容应该相同"


class TestMemoryLeakVerification:
    """综合验证内存泄漏问题"""

    @pytest.fixture(autouse=True)
    def setup(self):
        _DATA_CACHE.clear()
        gc.collect()
        yield
        _DATA_CACHE.clear()

    def test_repeated_access_accumulates_without_cleanup(self):
        """验证反复访问会累积数据且无清理"""
        tracemalloc.start()

        mock_provider = MagicMock()
        mock_df = pd.DataFrame({
            "trade_date": pd.date_range("2024-01-01", periods=100),
            "stock_code": ["000001"] * 100,
            "close": range(100),
            "open": range(100),
        })
        mock_provider.load_price_data.return_value = mock_df

        config = PipelineConfig(
            start_date="2024-01-01",
            end_date="2024-03-01",
            horizon=5,
        )

        initial_cache_len = len(_DATA_CACHE)

        for i in range(5):
            context = PipelineContext(config)
            context._provider = mock_provider
            context.get_market_df(f"universe_{i}")

        final_cache_len = len(_DATA_CACHE)

        memory_info = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        assert final_cache_len > initial_cache_len + 3, \
            f"每次 get_market_df 都写入 _DATA_CACHE，缓存应该增长 (从 {initial_cache_len} 到 {final_cache_len})"

    def test_no_cache_clear_in_context_close(self):
        """验证 PipelineContext.close() 不清理 _DATA_CACHE"""
        _DATA_CACHE.clear()
        gc.collect()

        mock_provider = MagicMock()
        mock_df = pd.DataFrame({
            "trade_date": pd.date_range("2024-01-01", periods=100),
            "stock_code": ["000001"] * 100,
            "close": range(100),
            "open": range(100),
        })
        mock_provider.load_price_data.return_value = mock_df

        config = PipelineConfig(
            start_date="2024-01-01",
            end_date="2024-03-01",
            horizon=5,
        )
        context = PipelineContext(config)
        context._provider = mock_provider

        context.get_market_df("hs300")
        assert len(_DATA_CACHE) > 0, "_DATA_CACHE 应该有数据"

        context.close()

        assert len(_DATA_CACHE) > 0, \
            "PipelineContext.close() 不清理 _DATA_CACHE，导致内存泄漏"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
