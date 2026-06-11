"""Unified CLI entry for qgrid.

Usage:
  python -m qgrid.cli <subcommand> [options]
  quantgpt <subcommand> [options]

Design note: we do NOT use argparse subparsers because an empty subparser
swallows ``--help`` before the subcommand's own argument parser runs.  Instead
we manually dispatch based on the first positional arg and forward remaining
args to the subcommand unchanged.
"""
import importlib
import sys

SUBCOMMANDS = {
    "backtest": ("qgrid.cli.backtest", "main"),
    "factors": ("qgrid.cli.factors", "main"),
    "fundamentals": ("qgrid.cli.fundamentals", "main"),
    "market": ("qgrid.cli.market", "main"),
    "prewarm": ("qgrid.cli.prewarm", "main"),
    "universes": ("qgrid.cli.universes", "main"),
    "data": ("qgrid.cli.data", "main"),
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print("QuantGPT unified CLI")
        print(f"  Usage: {sys.argv[0]} <subcommand> [options]")
        print("  Subcommands:")
        max_w = max(len(k) for k in SUBCOMMANDS)
        for name, (mod, _func) in SUBCOMMANDS.items():
            print(f"    {name:{max_w}}  {mod}")
        print()
        print(f"  Run '{sys.argv[0]} <subcommand> --help' for subcommand options.")
        sys.exit(0)

    cmd = sys.argv[1]
    if cmd not in SUBCOMMANDS:
        print(f"Error: unknown subcommand '{cmd}'.", file=sys.stderr)
        print(f"  Choices: {', '.join(sorted(SUBCOMMANDS))}", file=sys.stderr)
        print(f"  Run '{sys.argv[0]} --help' for usage.", file=sys.stderr)
        sys.exit(2)

    module_name, func_name = SUBCOMMANDS[cmd]
    module = importlib.import_module(module_name)
    func = getattr(module, func_name)
    # Replace argv so the subcommand sees only its own args: prog name + remaining
    old_argv = sys.argv
    sys.argv = [f"{old_argv[0]} {cmd}"] + old_argv[2:]
    try:
        func()
    finally:
        sys.argv = old_argv


if __name__ == "__main__":
    main()
