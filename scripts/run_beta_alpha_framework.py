#!/usr/bin/env python3
"""Run the beta + alpha framework PoC from the repository root."""

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


if __name__ == "__main__":
    runpy.run_module("qsearch.beta_alpha_framework", run_name="__main__")
