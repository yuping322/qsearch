#!/bin/bash
# One operational entrypoint for the forward paper book.  It never routes live
# orders: a failed refresh exits before a paper session can be created.
set -euo pipefail

ROOT="/Users/yuping/Downloads/git/qsearch"
PROJECT="$ROOT/short_alpha_admission_system"
PYTHON="$ROOT/.venv/bin/python"
PROFILE="$PROJECT/config/strategy_profiles/forward_paper_v1.yaml"
BOOK_ID="forward_paper_daily_v5"
TRADE_DATE="${1:-$(date +%F)}"
LOG_DIR="$ROOT/logs"
LOCK_FILE="/tmp/qsearch_forward_paper_daily.lock"
LOG_FILE="$LOG_DIR/forward_paper_${TRADE_DATE//-/}.log"

mkdir -p "$LOG_DIR"

if [ -e "$LOCK_FILE" ]; then
    LOCK_PID="$(cat "$LOCK_FILE" 2>/dev/null || true)"
    if [ -n "$LOCK_PID" ] && kill -0 "$LOCK_PID" 2>/dev/null; then
        printf '[%s] pipeline already running (pid=%s); skip\n' "$(date '+%F %T')" "$LOCK_PID" >> "$LOG_FILE"
        exit 0
    fi
    rm -f "$LOCK_FILE"
fi
trap 'rm -f "$LOCK_FILE"' EXIT
printf '%s\n' "$$" > "$LOCK_FILE"

cd "$ROOT"
printf '[%s] refresh %s\n' "$(date '+%F %T')" "$TRADE_DATE" >> "$LOG_FILE"
env PYTHONPATH="$PROJECT/src" "$PYTHON" -u "$PROJECT/ops/daily_refresh.py" \
    refresh --trade-date "$TRADE_DATE" --profile "$PROFILE" >> "$LOG_FILE" 2>&1

printf '[%s] forward paper %s\n' "$(date '+%F %T')" "$TRADE_DATE" >> "$LOG_FILE"
env PYTHONPATH="$PROJECT/src" "$PYTHON" -u "$PROJECT/run_paper.py" \
    --book-kind FORWARD --trade-date "$TRADE_DATE" --run-id "$BOOK_ID" \
    --profile "$PROFILE" --no-gen-html >> "$LOG_FILE" 2>&1

printf '[%s] completed %s\n' "$(date '+%F %T')" "$TRADE_DATE" >> "$LOG_FILE"
