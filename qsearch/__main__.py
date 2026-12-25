"""Entry point for ``python -m qsearch``."""

from __future__ import annotations

import sys


def main() -> int:
    from qsearch.cli.__main__ import main as cli_main

    return int(cli_main() or 0)


if __name__ == "__main__":
    sys.exit(main())
