from __future__ import annotations

import sys
from pathlib import Path


OPS = Path(__file__).resolve().parents[1] / "ops"
if str(OPS) not in sys.path:
    sys.path.insert(0, str(OPS))

from regime_check import _coverage_health


def test_coverage_health_passes_complete_inputs():
    status, coverage = _coverage_health(1000, 1000, 1000)
    assert status == "PASS"
    assert coverage["stock_daily_coverage"] == 1.0
    assert coverage["stk_limit_coverage"] == 1.0


def test_coverage_health_warns_on_thin_limit_snapshot():
    status, coverage = _coverage_health(1000, 980, 700)
    assert status == "WARN"
    assert coverage["stock_daily_coverage"] == 0.98
    assert coverage["stk_limit_coverage"] == 0.7


def test_coverage_health_blocks_on_thin_price_snapshot():
    status, coverage = _coverage_health(1000, 799, 1000)
    assert status == "BLOCK"
    assert coverage["stock_daily_coverage"] == 0.799
