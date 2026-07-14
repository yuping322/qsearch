#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
ROOT = PROJECT.parent
SRC = PROJECT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from short_alpha_admission.reporting.builder import build_views
from short_alpha_admission.reporting.renderer import render_packet
from short_alpha_admission.reporting.server import serve
from short_alpha_admission.reporting.source import RunSource


def _build(args: argparse.Namespace) -> int:
    source = RunSource.open(Path(args.run_dir), verify_hashes=not args.skip_hashes)
    paper = RunSource.open(Path(args.paper_dir), verify_hashes=not args.skip_hashes) if args.paper_dir else None
    views = build_views(source, paper, PROJECT / "strategy_cards")
    output = Path(args.output_dir) if args.output_dir else PROJECT.parent / "output" / "short_alpha_review" / "reviews" / source.run_id
    if output.exists() and any(output.iterdir()) and not args.overwrite:
        raise FileExistsError(f"review packet exists; use --overwrite: {output}")
    if output.exists() and args.overwrite:
        for child in output.iterdir():
            if child.is_dir():
                import shutil
                shutil.rmtree(child)
            else:
                child.unlink()
    render_packet(views, output)
    print(output)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Build and serve a read-only human review packet")
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="build static HTML review packet")
    build.add_argument("--run-dir", required=True)
    build.add_argument("--paper-dir")
    build.add_argument("--output-dir")
    build.add_argument("--overwrite", action="store_true")
    build.add_argument("--skip-hashes", action="store_true")
    build.set_defaults(func=_build)
    serve_parser = sub.add_parser("serve", help="serve a packet and append local review notes")
    serve_parser.add_argument("--packet", required=True)
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8765)
    serve_parser.set_defaults(func=lambda args: serve(Path(args.packet), args.host, args.port))
    args = parser.parse_args()
    result = args.func(args)
    return int(result or 0)


if __name__ == "__main__":
    raise SystemExit(main())
