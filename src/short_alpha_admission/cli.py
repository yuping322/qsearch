from __future__ import annotations

import sys
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parents[3]
    script = root / "run_admission.py"
    import runpy

    sys.argv[0] = str(script)
    runpy.run_path(str(script), run_name="__main__")
    return 0
