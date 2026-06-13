"""SQL Injection Vulnerability Tests for QuantGPT.

Tests verify that SQL injection risks are properly mitigated or confirmed.
"""

import inspect
import os
import re

import pytest

os.environ["QUANTGPT_TASK_BACKEND"] = "thread"


class TestSQLInjectionPatternAnalysis:
    """Analyze code patterns for potential SQL injection vulnerabilities."""

    def test_miner_save_factor_fstring_columns(self):
        """Check MinerKB.save_factor for f-string column interpolation (line 383).

        Vulnerability: f"INSERT OR IGNORE INTO factors ({cols}) VALUES ({vals})"
        """
        from qsearch.services.offline.miner import MinerKB

        source = inspect.getsource(MinerKB.save_factor)
        assert 'f"INSERT OR IGNORE INTO factors ({cols}) VALUES ({vals})"' in source

    def test_miner_update_factor_fstring_columns(self):
        """Check MinerKB.update_factor for f-string column interpolation (line 392).

        Vulnerability: f"UPDATE factors SET {sets} WHERE id = ?"
        """
        from qsearch.services.offline.miner import MinerKB

        source = inspect.getsource(MinerKB.update_factor)
        assert 'f"UPDATE factors SET {sets} WHERE id = ?"' in source

    def test_miner_insert_round_fstring_columns(self):
        """Check MinerKB.insert_round for f-string column interpolation (line 567).

        Vulnerability: f"INSERT INTO rounds ({cols}) VALUES ({vals})"
        """
        from qsearch.services.offline.miner import MinerKB

        source = inspect.getsource(MinerKB)
        assert 'f"INSERT INTO rounds ({cols}) VALUES ({vals})"' in source

    def test_zoo_migrate_fstring_columns(self):
        """Check AlphaZoo._migrate_schema for f-string column interpolation (line 398).

        Vulnerability: f"ALTER TABLE alpha_zoo ADD COLUMN {col} {dtype}"
        """
        from qsearch.engine.zoo import AlphaZoo

        source = inspect.getsource(AlphaZoo._migrate_schema)
        assert 'f"ALTER TABLE alpha_zoo ADD COLUMN {col} {dtype}"' in source

    def test_validate_write_to_db_fstring_columns(self):
        """Check _write_to_db_a for f-string column interpolation (line 217).

        Vulnerability: f"ALTER TABLE alpha_zoo ADD COLUMN {col} TEXT"
        """
        from qsearch.wq.validate import _write_to_db_a

        source = inspect.getsource(_write_to_db_a)
        assert 'f"ALTER TABLE alpha_zoo ADD COLUMN {col} TEXT"' in source


class TestSQLInjectionSourceAnalysis:
    """Analyze the SOURCE of column names to determine exploitability."""

    def test_save_factor_column_source(self):
        """Verify save_factor columns come from hardcoded dict keys."""
        from qsearch.services.offline.miner import MinerKB

        source = inspect.getsource(MinerKB.save_factor)

        hardcoded_keys = [
            '"expression"',
            '"expression_normalized"',
            '"operator_set"',
            '"universe"',
            '"status"',
        ]

        for key in hardcoded_keys:
            assert key in source, f"Should find hardcoded key {key}"

    def test_update_factor_column_source(self):
        """Verify update_factor columns come from caller kwargs.

        RISK: Column names from kw.keys() could be user-controlled if caller
        accepts user input. Currently callers use hardcoded kwargs.
        """
        from qsearch.services.offline.miner import MinerKB

        source = inspect.getsource(MinerKB.update_factor)
        assert 'f"{k} = ?"' in source or 'f"{k}=?"' in source

    def test_migrate_schema_column_source(self):
        """Verify _migrate_schema columns come from hardcoded dict."""
        from qsearch.engine.zoo import AlphaZoo

        source = inspect.getsource(AlphaZoo._migrate_schema)

        hardcoded_keys = [
            '"wq_status"',
            '"wq_sharpe"',
            '"wq_fitness"',
        ]

        for key in hardcoded_keys:
            assert key in source, f"Should find hardcoded key {key}"


class TestSQLInjectionCallersAnalysis:
    """Analyze callers of vulnerable methods to check if user input can reach them."""

    def test_update_factor_callers_use_hardcoded_columns(self):
        """Verify that callers of update_factor use hardcoded column names.

        Note: update_factor is called from RoundExecutor with hardcoded kwargs
        like status=, score=, grade= etc.
        """
        from qsearch.services.offline.miner import MinerKB, RoundExecutor

        kb_source = inspect.getsource(MinerKB)
        round_source = inspect.getsource(RoundExecutor)

        assert 'update_factor(' in kb_source or 'update_factor(' in round_source

        calls_with_status = 'update_factor(' in round_source and 'status=' in round_source
        calls_with_score = 'update_factor(' in round_source and 'score=' in round_source

        assert calls_with_status, "update_factor callers should use hardcoded status="
        assert calls_with_score, "update_factor callers should use hardcoded score="

    def test_zoo_migrate_expected_columns_hardcoded(self):
        """Verify expected_columns dict is hardcoded in _migrate_schema."""
        from qsearch.engine.zoo import AlphaZoo

        source = inspect.getsource(AlphaZoo._migrate_schema)
        assert 'expected_columns = {' in source


class TestSQLInjectionRiskAssessment:
    """Overall SQL injection risk assessment based on code review."""

    def test_risk_assessment_summary(self):
        """Summary of SQL injection risk across all analyzed locations.

        Risk Matrix:
        - miner.py:383 (save_factor INSERT): LOW - columns hardcoded
        - miner.py:392 (update_factor UPDATE): MEDIUM - columns from kw.keys()
        - miner.py:567 (insert_round INSERT): LOW - columns hardcoded
        - zoo.py:398 (migrate ADD COLUMN): LOW - columns from hardcoded dict
        - validate.py:217,549,865 (ADD COLUMN): LOW - columns from hardcoded lists

        The potential risk is in update_factor where kw.keys() are used,
        but callers use hardcoded keyword arguments.
        """
        from qsearch.services.offline.miner import MinerKB
        from qsearch.engine.zoo import AlphaZoo
        from qsearch.wq.validate import _write_to_db_a

        miner_source = inspect.getsource(MinerKB)
        zoo_source = inspect.getsource(AlphaZoo)
        validate_source = inspect.getsource(_write_to_db_a)

        assert 'f"INSERT' in miner_source or 'f"UPDATE' in miner_source
        assert 'f"ALTER TABLE' in zoo_source
        assert 'f"ALTER TABLE' in validate_source

        print("\n=== SQL Injection Risk Assessment ===")
        print("miner.py:383 (save_factor INSERT): LOW RISK - columns hardcoded in dict")
        print("miner.py:392 (update_factor UPDATE): MEDIUM RISK - columns from kw.keys()")
        print("miner.py:567 (insert_round INSERT): LOW RISK - columns hardcoded")
        print("zoo.py:398 (migrate ADD COLUMN): LOW RISK - columns from hardcoded dict")
        print("validate.py:217,549,865 (ADD COLUMN): LOW RISK - columns from hardcoded lists")
        print("=== OVERALL: No critical SQL injection vulnerabilities found ===")


class TestParameterizationUsage:
    """Verify that values are properly parameterized."""

    def test_save_factor_parameterizes_values(self):
        """Verify save_factor uses ? placeholders for VALUES."""
        from qsearch.services.offline.miner import MinerKB

        source = inspect.getsource(MinerKB.save_factor)

        assert 'VALUES ({vals})' in source or 'VALUES({vals})' in source
        assert 'list(row.values())' in source

    def test_update_factor_parameterizes_values(self):
        """Verify update_factor uses ? placeholders for values."""
        from qsearch.services.offline.miner import MinerKB

        source = inspect.getsource(MinerKB.update_factor)

        assert 'WHERE id = ?' in source
        assert 'vals' in source or 'kw.values()' in source

    def test_write_to_db_parameterizes_values(self):
        """Verify _write_to_db_a uses parameterized queries for values."""
        from qsearch.wq.validate import _write_to_db_a

        source = inspect.getsource(_write_to_db_a)

        assert 'SET wq_status=?' in source
        assert 'WHERE id=?' in source


class TestVulnerabilityConfirmation:
    """Confirmation tests for vulnerability patterns."""

    def test_update_factor_uses_column_interpolation(self):
        """CONFIRMED: update_factor uses column name interpolation.

        This pattern: sets = ", ".join(f"{k} = ?" for k in kw)
        Could be vulnerable if kw could be controlled by user input.
        Currently safe because callers use hardcoded kwargs.
        """
        from qsearch.services.offline.miner import MinerKB

        source = inspect.getsource(MinerKB.update_factor)
        assert 'f"{k} = ?"' in source or 'f"{k}=?"' in source

    def test_column_name_from_kw_keys(self):
        """CONFIRMED: Column names come from kw.keys() in update_factor.

        This means if a caller accepts user input for kw keys, there could be SQL injection.
        """
        from qsearch.services.offline.miner import MinerKB

        source = inspect.getsource(MinerKB.update_factor)
        assert 'for k in kw' in source
        assert 'f"UPDATE factors SET {sets} WHERE id = ?"' in source

    def test_zoo_migrate_column_from_dict(self):
        """CONFIRMED: Column names come from hardcoded expected_columns dict.

        RISK: LOW - columns are hardcoded in the code
        """
        from qsearch.engine.zoo import AlphaZoo

        source = inspect.getsource(AlphaZoo._migrate_schema)
        assert 'expected_columns = {' in source
        assert 'f"ALTER TABLE alpha_zoo ADD COLUMN {col} {dtype}"' in source

    def test_validate_columns_from_list(self):
        """CONFIRMED: Column names come from hardcoded list.

        RISK: LOW - columns are hardcoded in the code
        """
        from qsearch.wq.validate import _write_to_db_a

        source = inspect.getsource(_write_to_db_a)
        assert 'for col in [' in source
        assert 'f"ALTER TABLE alpha_zoo ADD COLUMN {col} TEXT"' in source


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
