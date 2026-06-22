"""Unified CLI entry for qsearch.

Usage:
  python -m qsearch.cli <subcommand> [options]
  qsearch <subcommand> [options]

Design note: we do NOT use argparse subparsers because an empty subparser
swallows ``--help`` before the subcommand's own argument parser runs.  Instead
we manually dispatch based on the first positional arg and forward remaining
args to the subcommand unchanged.
"""
import importlib
import sys

SUBCOMMANDS = {
    "backtest": ("qsearch.cli.backtest", "main"),
    "eval-batch": ("qsearch.cli.eval_batch", "main"),
    "export-eval-batch": ("qsearch.cli.eval_batch", "export_eval_batch_main"),
    "import-certificates": ("qsearch.cli.eval_batch", "import_certificates_main"),
    "factors": ("qsearch.cli.factors", "main"),
    "fundamentals": ("qsearch.cli.fundamentals", "main"),
    "tier": ("qsearch.cli.tier", "main"),
    "market": ("qsearch.cli.market", "main"),
    "prewarm": ("qsearch.cli.prewarm", "main"),
    "universes": ("qsearch.cli.universes", "main"),
    "prod": ("qsearch.cli.production", "main"),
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
