"""Tests for exception handling - verify silent exceptions are properly fixed."""

import inspect

import pytest


class TestBareExceptInZoo:
    """Test that zoo.py reconnect() exceptions are properly logged (not silent)."""

    def test_reconnect_logs_wal_checkpoint_error(self):
        """reconnect() step 1: WAL checkpoint failure should be logged, not silent.

        v3.x refactor: the explicit `WAL checkpoint failed` step was removed
        in favor of the broader `WAL 损坏` (WAL corrupted) path: if checkpoint
        raises, we now go straight to WAL/SHM cleanup rather than logging
        a separate 'checkpoint failed' message. The contract is still that
        any WAL-related failure is logged at warning level.
        """
        from qsearch.engine.zoo import AlphaZoo
        source = inspect.getsource(AlphaZoo.reconnect)
        assert "logger.warning" in source, "reconnect should use logger.warning"
        # The actual log message used in the current code.
        assert ("WAL 损坏" in source
                or "WAL checkpoint failed" in source
                or "WAL/SHM cleanup failed" in source), (
            "should log WAL-related failures (checkpoint / corrupted / cleanup)"
        )

    def test_reconnect_logs_close_error(self):
        """reconnect() step 2: connection close failure should be logged."""
        from qsearch.engine.zoo import AlphaZoo
        source = inspect.getsource(AlphaZoo.reconnect)
        # The actual log message is "旧连接 close 失败" (old connection close failed).
        assert ("close old connection failed" in source
                or "旧连接 close 失败" in source), "should log close failures"

    def test_reconnect_logs_reconnect_error(self):
        """reconnect() step 3: reconnect failure should be logged."""
        from qsearch.engine.zoo import AlphaZoo
        source = inspect.getsource(AlphaZoo.reconnect)
        # The actual log message is "数据库重连失败" (database reconnect failed).
        assert ("direct reconnect failed" in source
                or "数据库重连失败" in source), "should log reconnect failures"

    def test_reconnect_logs_wal_cleanup_error(self):
        """reconnect() step 4: WAL/SHM cleanup failure should be logged."""
        from qsearch.engine.zoo import AlphaZoo
        source = inspect.getsource(AlphaZoo.reconnect)
        assert "WAL/SHM cleanup failed" in source, "should log WAL cleanup failures"

    def test_no_bare_pass_in_reconnect(self):
        """Verify reconnect() no longer uses bare except:pass.

        Note: only check executable code lines, not comments/docstrings which
        may legitimately mention the old buggy pattern for context.
        """
        from qsearch.engine.zoo import AlphaZoo
        source = inspect.getsource(AlphaZoo.reconnect)
        for line in source.split('\n'):
            stripped = line.strip()
            # Skip pure comment lines.
            if stripped.startswith('#'):
                continue
            assert "except Exception: pass" not in stripped, "should not have bare except:pass"
            assert "except: pass" not in stripped, "should not have bare except:pass"


class TestBareExceptInEvaluator:
    """Test that evaluator.py exceptions are properly logged."""

    def test_spearman_rank_ic_logs_error(self):
        """Spearman rank-IC calculation failure should be logged as warning."""
        from qsearch.engine.evaluator import Evaluator
        source = inspect.getsource(Evaluator._compute_real_metrics)
        assert "logger.warning" in source, "Spearman rank-IC failure should log warning"

    def test_no_bare_pass_in_metrics(self):
        """Verify no bare 'except Exception: pass' in Evaluator._compute_real_metrics."""
        from qsearch.engine.evaluator import Evaluator
        source = inspect.getsource(Evaluator._compute_real_metrics)
        bare_patterns = ["except Exception: pass", "except Exception : pass"]
        for pattern in bare_patterns:
            assert pattern not in source, f"should not have bare '{pattern}'"


class TestExceptionHandlingBestPractices:
    """Test proper exception handling patterns in the codebase."""

    def test_logger_imported_in_zoo(self):
        """zoo.py should have a logger for exception logging."""
        from qsearch.engine import zoo
        assert zoo.logger is not None, "zoo.py should have a logger"

    def test_evaluator_logger_available(self):
        """evaluator.py should have a logger for exception logging."""
        from qsearch.engine import evaluator
        assert evaluator.logger is not None, "evaluator.py should have a logger"
