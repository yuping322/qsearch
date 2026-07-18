#!/bin/bash
# One operational entrypoint for the forward paper book.  It never routes live
# orders: a failed refresh exits before a paper session can be created.
set -euo pipefail

ROOT="/Users/yuping/Downloads/git/qsearch"
PROJECT="$ROOT/short_alpha_admission_system"
PYTHON="$ROOT/.venv/bin/python"
PROFILE="$PROJECT/config/strategy_profiles/forward_paper_v2.yaml"
BOOK_ID="forward_paper_daily_v6"
TRADE_DATE="${1:-$(date +%F)}"
LOG_DIR="$ROOT/logs"
LOCK_FILE="/tmp/qsearch_forward_paper_daily.lock"
LOG_FILE="$LOG_DIR/forward_paper_${TRADE_DATE//-/}.log"
MAX_ATTEMPTS="${QSEARCH_PIPELINE_MAX_ATTEMPTS:-2}"
RETRY_DELAY_SECONDS="${QSEARCH_PIPELINE_RETRY_DELAY_SECONDS:-300}"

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

notify_failure() {
    local stage="$1"
    local message="short-alpha forward paper ${stage} failed for ${TRADE_DATE}; see ${LOG_FILE}"
    printf '[%s] ALERT %s\n' "$(date '+%F %T')" "$message" >> "$LOG_FILE"
    command -v logger >/dev/null 2>&1 && logger -t qsearch-short-alpha -- "$message" || true
}

run_with_retry() {
    local stage="$1"
    shift
    local attempt=1
    while [ "$attempt" -le "$MAX_ATTEMPTS" ]; do
        if "$@" >> "$LOG_FILE" 2>&1; then
            return 0
        fi
        printf '[%s] %s attempt %s/%s failed\n' "$(date '+%F %T')" "$stage" "$attempt" "$MAX_ATTEMPTS" >> "$LOG_FILE"
        if [ "$attempt" -lt "$MAX_ATTEMPTS" ]; then
            sleep "$RETRY_DELAY_SECONDS"
        fi
        attempt=$((attempt + 1))
    done
    notify_failure "$stage"
    return 1
}

cd "$ROOT"
printf '[%s] refresh %s\n' "$(date '+%F %T')" "$TRADE_DATE" >> "$LOG_FILE"
run_with_retry refresh env PYTHONPATH="$PROJECT/src" "$PYTHON" -u "$PROJECT/ops/daily_refresh.py" \
    refresh --trade-date "$TRADE_DATE" --profile "$PROFILE"

printf '[%s] forward paper %s\n' "$(date '+%F %T')" "$TRADE_DATE" >> "$LOG_FILE"
run_with_retry forward_paper env PYTHONPATH="$PROJECT/src" "$PYTHON" -u "$PROJECT/run_paper.py" \
    --book-kind FORWARD --trade-date "$TRADE_DATE" --run-id "$BOOK_ID" \
    --profile "$PROFILE" --no-gen-html

env PYTHONPATH="$PROJECT/src" "$PYTHON" -u "$PROJECT/ops/forward_paper_check.py" \
    --book "$ROOT/output/short_alpha_review/paper/$BOOK_ID" --trade-date "$TRADE_DATE" >> "$LOG_FILE" 2>&1 || true

printf '[%s] completed %s\n' "$(date '+%F %T')" "$TRADE_DATE" >> "$LOG_FILE"
