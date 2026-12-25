"""Entry point for ``python -m qsearch.routine``."""

from __future__ import annotations

import sys


def main() -> int:
    from qsearch.cli.__main__ import main as cli_main

    return cli_main(["routine", *sys.argv[1:]])


if __name__ == "__main__":
    raise SystemExit(main())
