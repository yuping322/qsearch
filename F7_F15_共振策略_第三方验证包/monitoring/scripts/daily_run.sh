#!/usr/bin/env zsh
# ── F7+F15 M6_积极Alpha 每日运行脚本 ──
# 用法: ./scripts/daily_run.sh [mode]
#   mode: picks(默认)/all/full
# 定时任务: 0 17 * * 1-5 /path/to/scripts/daily_run.sh picks

SCRIPT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$SCRIPT_DIR"

MODE="${1:-all}"
VENV_PYTHON="${SCRIPT_DIR}/../../../.venv/bin/python"

if [[ ! -x "$VENV_PYTHON" ]]; then
    echo "ERROR: Python not found at $VENV_PYTHON"
    echo "Trying system python3..."
    VENV_PYTHON=python3
fi

echo "============================================"
echo "  F7+F15 M6_积极Alpha — Daily Run"
echo "  $(date '+%Y-%m-%d %H:%M:%S')"
echo "  Mode: $MODE"
echo "============================================"

time "$VENV_PYTHON" monitor.py "$MODE"

echo ""
echo "Done at $(date '+%H:%M:%S')"
