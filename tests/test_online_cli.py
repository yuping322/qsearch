"""Tests for qsearch.online.cli — CLI interface.

Covers:
  1. Parser construction
  2. List command
  3. Update command
  4. Stats command
  5. Show command
  6. Scan command
  7. Edge cases
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest


@pytest.fixture
def temp_db():
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    path = tmp.name
    tmp.close()
    yield path
    if os.path.exists(path):
        os.unlink(path)


@pytest.fixture
def governor_db(temp_db):
    from qsearch.governor.governor_db import GovernorDB
    db = GovernorDB(temp_db)
    db.init_schema()
    db.init_online_schema()
    return db


@pytest.fixture
def manager(governor_db):
    from qsearch.governor.ingestion import ActiveFactorsManager
    return ActiveFactorsManager(governor_db)


@pytest.fixture
def sample_factors(manager):
    factors = [
        {"expression": "rank(close / open)", "family": "momentum", "pool": "hs300",
         "offline_rank_ic": 0.08, "offline_ic_ir": 0.6},
        {"expression": "rank(volume / adv20)", "family": "liquidity", "pool": "csi500",
         "offline_rank_ic": 0.05, "offline_ic_ir": 0.4},
        {"expression": "rank(roe)", "family": "quality", "pool": "hs300",
         "offline_rank_ic": 0.03, "offline_ic_ir": 0.3},
    ]
    for f in factors:
        manager.add_factor(f)
    return manager


# ══════════════════════════════════════════════════════════════════
# Parser
# ══════════════════════════════════════════════════════════════════


class TestParser:
    def test_build_parser(self):
        from qsearch.routine._online_cli import build_parser
        parser = build_parser()
        assert parser is not None

    def test_parser_list_command(self):
        from qsearch.routine._online_cli import build_parser
        parser = build_parser()
        args = parser.parse_args(["list"])
        assert args.command == "list"

    def test_parser_list_with_filters(self):
        from qsearch.routine._online_cli import build_parser
        parser = build_parser()
        args = parser.parse_args(["list", "--status", "active", "--family", "momentum", "--pool", "hs300"])
        assert args.status == "active"
        assert args.family == "momentum"
        assert args.pool == "hs300"

    def test_parser_update_command(self):
        from qsearch.routine._online_cli import build_parser
        parser = build_parser()
        args = parser.parse_args(["update", "1", "--status", "inactive"])
        assert args.command == "update"
        assert args.id == 1
        assert args.status == "inactive"

    def test_parser_update_with_notes(self):
        from qsearch.routine._online_cli import build_parser
        parser = build_parser()
        args = parser.parse_args(["update", "1", "--status", "paused", "--notes", "testing"])
        assert args.notes == "testing"

    def test_parser_stats_command(self):
        from qsearch.routine._online_cli import build_parser
        parser = build_parser()
        args = parser.parse_args(["stats"])
        assert args.command == "stats"

    def test_parser_show_command(self):
        from qsearch.routine._online_cli import build_parser
        parser = build_parser()
        args = parser.parse_args(["show", "1"])
        assert args.command == "show"
        assert args.id == 1

    def test_parser_scan_command(self):
        from qsearch.routine._online_cli import build_parser
        parser = build_parser()
        args = parser.parse_args(["scan"])
        assert args.command == "scan"

    def test_parser_scan_with_lookback(self):
        from qsearch.routine._online_cli import build_parser
        parser = build_parser()
        args = parser.parse_args(["scan", "--lookback", "30"])
        assert args.lookback == 30

    def test_parser_no_command(self):
        from qsearch.routine._online_cli import build_parser
        parser = build_parser()
        args = parser.parse_args([])
        assert args.command is None


# ══════════════════════════════════════════════════════════════════
# List Command
# ══════════════════════════════════════════════════════════════════


class TestCmdList:
    def test_list_empty(self, temp_db):
        from qsearch.routine._online_cli import cmd_list
        from qsearch.routine._online_cli import build_parser
        parser = build_parser()
        args = parser.parse_args(["list", "--db-path", temp_db])
        result = cmd_list(args)
        assert result == 0

    def test_list_with_factors(self, sample_factors, temp_db):
        from qsearch.routine._online_cli import cmd_list
        from qsearch.routine._online_cli import build_parser
        parser = build_parser()
        args = parser.parse_args(["list", "--db-path", temp_db])
        result = cmd_list(args)
        assert result == 0

    def test_list_filter_status(self, sample_factors, temp_db):
        from qsearch.routine._online_cli import cmd_list
        from qsearch.routine._online_cli import build_parser
        parser = build_parser()
        args = parser.parse_args(["list", "--status", "active", "--db-path", temp_db])
        result = cmd_list(args)
        assert result == 0

    def test_list_filter_family(self, sample_factors, temp_db):
        from qsearch.routine._online_cli import cmd_list
        from qsearch.routine._online_cli import build_parser
        parser = build_parser()
        args = parser.parse_args(["list", "--family", "momentum", "--db-path", temp_db])
        result = cmd_list(args)
        assert result == 0

    def test_list_filter_pool(self, sample_factors, temp_db):
        from qsearch.routine._online_cli import cmd_list
        from qsearch.routine._online_cli import build_parser
        parser = build_parser()
        args = parser.parse_args(["list", "--pool", "hs300", "--db-path", temp_db])
        result = cmd_list(args)
        assert result == 0


# ══════════════════════════════════════════════════════════════════
# Update Command
# ══════════════════════════════════════════════════════════════════


class TestCmdUpdate:
    def test_update_status(self, sample_factors, temp_db):
        from qsearch.routine._online_cli import cmd_update
        from qsearch.routine._online_cli import build_parser
        parser = build_parser()
        args = parser.parse_args(["update", "1", "--status", "inactive", "--db-path", temp_db])
        result = cmd_update(args)
        assert result == 0

    def test_update_with_notes(self, sample_factors, temp_db):
        from qsearch.routine._online_cli import cmd_update
        from qsearch.routine._online_cli import build_parser
        parser = build_parser()
        args = parser.parse_args(["update", "1", "--status", "paused", "--notes", "test notes", "--db-path", temp_db])
        result = cmd_update(args)
        assert result == 0

    def test_update_nonexistent(self, temp_db):
        from qsearch.routine._online_cli import cmd_update
        from qsearch.routine._online_cli import build_parser
        parser = build_parser()
        args = parser.parse_args(["update", "999", "--status", "active", "--db-path", temp_db])
        result = cmd_update(args)
        assert result == 1


# ══════════════════════════════════════════════════════════════════
# Stats Command
# ══════════════════════════════════════════════════════════════════


class TestCmdStats:
    def test_stats_empty(self, temp_db):
        from qsearch.routine._online_cli import cmd_stats
        from qsearch.routine._online_cli import build_parser
        parser = build_parser()
        args = parser.parse_args(["stats", "--db-path", temp_db])
        result = cmd_stats(args)
        assert result == 0

    def test_stats_with_factors(self, sample_factors, temp_db):
        from qsearch.routine._online_cli import cmd_stats
        from qsearch.routine._online_cli import build_parser
        parser = build_parser()
        args = parser.parse_args(["stats", "--db-path", temp_db])
        result = cmd_stats(args)
        assert result == 0


# ══════════════════════════════════════════════════════════════════
# Show Command
# ══════════════════════════════════════════════════════════════════


class TestCmdShow:
    def test_show_factor(self, sample_factors, temp_db):
        from qsearch.routine._online_cli import cmd_show
        from qsearch.routine._online_cli import build_parser
        parser = build_parser()
        args = parser.parse_args(["show", "1", "--db-path", temp_db])
        result = cmd_show(args)
        assert result == 0

    def test_show_nonexistent(self, temp_db):
        from qsearch.routine._online_cli import cmd_show
        from qsearch.routine._online_cli import build_parser
        parser = build_parser()
        args = parser.parse_args(["show", "999", "--db-path", temp_db])
        result = cmd_show(args)
        assert result == 1


# ══════════════════════════════════════════════════════════════════
# Scan Command
# ══════════════════════════════════════════════════════════════════


class TestCmdScan:
    def test_scan_no_candidates(self, temp_db):
        from qsearch.routine._online_cli import cmd_scan
        from qsearch.routine._online_cli import build_parser
        parser = build_parser()
        args = parser.parse_args(["scan", "--db-path", temp_db])
        result = cmd_scan(args)
        assert result == 0


# ══════════════════════════════════════════════════════════════════
# Main Entry Point
# ══════════════════════════════════════════════════════════════════


class TestMain:
    def test_main_no_args(self):
        from qsearch.routine._online_cli import main
        result = main([])
        assert result == 1

    def test_main_list(self, temp_db):
        from qsearch.routine._online_cli import main
        result = main(["list", "--db-path", temp_db])
        assert result == 0

    def test_main_stats(self, temp_db):
        from qsearch.routine._online_cli import main
        result = main(["stats", "--db-path", temp_db])
        assert result == 0

    def test_main_invalid_command(self):
        from qsearch.routine._online_cli import main
        result = main(["invalid_command"])
        assert result == 1
