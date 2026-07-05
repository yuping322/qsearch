#!/bin/bash
# A4_ref Factor 每日选股脚本 (Cron Ready)
# 用法: ./scripts/live_picks.sh [--date YYYY-MM-DD]

set -euo pipefail

# 切换到项目根目录
cd "$(dirname "$0")/.."

# 使用项目 venv
VENV=".venv"
if [ -d "$VENV" ]; then
    PYTHON="$VENV/bin/python3"
elif command -v python3 &>/dev/null; then
    PYTHON=python3
else
    echo "ERROR: No python3 found"
    exit 1
fi

DATE_ARG=""
if [ $# -eq 2 ] && [ "$1" = "--date" ]; then
    DATE_ARG="--date $2"
fi

echo "[A4Ref LivePicks] $(date '+%Y-%m-%d %H:%M')"
echo "[A4Ref LivePicks] Running daily picks..."

$PYTHON factor/a4_ref_factor.py --daily $DATE_ARG --top-n 20

echo "[A4Ref LivePicks] Done"
