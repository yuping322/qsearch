#!/usr/bin/env python3
"""Pipeline watcher — monitors OHLCV download, then auto-launches extended data.

Run in background:
    screen -dmS pipeline_watcher bash -c '
        .venv/bin/python3 -u scripts/pipeline_watcher.py 2>&1 | tee /tmp/pipeline_watcher.log
    '

Monitor:
    tail -f /tmp/pipeline_watcher.log
"""

import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

STOCKS_DIR = PROJECT_ROOT / "data" / "stocks"
UNIVERSE_PATH = PROJECT_ROOT / "data" / "universe" / "all_a_2026-06.txt"
LOG_FILE = Path("/tmp/pipeline_watcher.log")
OHLCV_LOG = Path("/tmp/tushare_ohlcv.log")
OHLCV_SCREEN = "tushare_ohlcv"
EXT_SCREEN = "tushare_ext"
EXT_SCRIPT = PROJECT_ROOT / "scripts" / "download_tushare_extended.py"

# Expected total A-stock count
TOTAL_STOCKS = len(UNIVERSE_PATH.read_text().strip().split()) if UNIVERSE_PATH.exists() else 5528


def log(msg: str):
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def count_stock_files() -> int:
    return len(list(STOCKS_DIR.glob("*.parquet")))


def is_ohlcv_stalled() -> bool:
    """Check if OHLCV screen session is alive and producing output."""
    result = subprocess.run(
        ["screen", "-S", OHLCV_SCREEN, "-X", "hardcopy", "-h", "/tmp/screen_hcheck"],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        return True
    return False


def main():
    log(f"Pipeline watcher started. Total expected stocks: {TOTAL_STOCKS}")
    log(f"Stocks directory: {STOCKS_DIR}")
    log(f"OHLCV log: {OHLCV_LOG}")
    log(f"Extended script: {EXT_SCRIPT}")
    log("")

    # Phase 1: Wait for OHLCV to complete
    last_count = -1
    stall_counter = 0
    max_stall = 10  # 5 minutes without progress

    while True:
        n = count_stock_files()
        pct = n / TOTAL_STOCKS * 100

        if n != last_count:
            stall_counter = 0
            ok_line = "?"
            fail_line = "?"
            elapsed = "?"

            # Try to get latest progress from OHLCV log
            if OHLCV_LOG.exists():
                lines = OHLCV_LOG.read_text().strip().split("\n")
                for line in reversed(lines):
                    if "done (ok=" in line:
                        ok_line = line
                        break

            log(f"OHLCV progress: {n}/{TOTAL_STOCKS} ({pct:.1f}%) | {ok_line}")
            last_count = n
        else:
            stall_counter += 1

        # Check if complete: >= 95% or screen exited
        if n >= TOTAL_STOCKS * 0.95:
            log(f"\n✅ OHLCV download complete! {n}/{TOTAL_STOCKS} files")
            break

        # Check if stalled
        screen_alive = subprocess.run(
            ["screen", "-S", OHLCV_SCREEN, "-X", "hardcopy", "-h", "/tmp/screen_hcheck2"],
            capture_output=True, text=True,
        ).returncode == 0

        if not screen_alive:
            log(f"\n⚠️  OHLCV screen session ended. Final count: {n}/{TOTAL_STOCKS}")
            break

        if stall_counter >= max_stall:
            log(f"\n⚠️  OHLCV stalled for {max_stall * 30}s at {n}/{TOTAL_STOCKS}")
            break

        time.sleep(30)

    # Phase 2: Launch extended data download
    log(f"\n{'='*50}")
    log(f"🚀 Launching Tushare extended data download...")
    log(f"{'='*50}")

    cmd = (
        f'screen -dmS {EXT_SCREEN} bash -c \''
        f'source .venv/bin/activate && '
        f'python3 -u {EXT_SCRIPT} 2>&1 | tee /tmp/tushare_extended.log'
        f'\''
    )

    result = subprocess.run(cmd, shell=True, cwd=str(PROJECT_ROOT),
                            capture_output=True, text=True)
    if result.returncode == 0:
        log(f"✅ Extended data download launched in screen '{EXT_SCREEN}'")
        log(f"   Monitor: tail -f /tmp/tushare_extended.log")
        log(f"   Attach: screen -r {EXT_SCREEN}")
    else:
        log(f"❌ Failed to launch extended data: {result.stderr}")
        sys.exit(1)

    log(f"\nPipeline complete. Auto-launch done.")


if __name__ == "__main__":
    main()
