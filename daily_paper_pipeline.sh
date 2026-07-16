#!/bin/bash
# Daily Paper Pipeline wrapper
# 1. Incremental data update (Tushare)
# 2. Run daily paper session for the latest trading date
#
# Schedule: daily at 18:00 CST (10:00 UTC) after market close
#
set -euo pipefail

ROOT="/Users/yuping/Downloads/git/qsearch"
PROJECT="$ROOT/short_alpha_admission_system"
VENV_Q="$ROOT/.venv"
VENV_P="$PROJECT/.venv"
LOG_DIR="$ROOT/logs"
PAPER_OUT="$ROOT/output/short_alpha_review/paper"
LOCK_FILE="/tmp/daily_paper_pipeline.lock"
LOG_FILE="$LOG_DIR/daily_paper_$(date +\%Y\%m\%d).log"

mkdir -p "$LOG_DIR"

# ── Lock ──────────────────────────────────────────────────────────
if [ -f "$LOCK_FILE" ]; then
    echo "[$(date '+%T')] Another pipeline is running, skipping." >> "$LOG_FILE"
    exit 0
fi
trap 'rm -f "$LOCK_FILE"' EXIT
echo $$ > "$LOCK_FILE"

export TUSHARE_TOKEN="4b33969578cd316eb788f60605711745360834aded78ac672f2a0537"

# ── Step 1: Data Update ──────────────────────────────────────────
echo "" >> "$LOG_FILE"
echo "========================================" >> "$LOG_FILE"
echo "[$(date '+%Y-%m-%d %T')] Step 1: Incremental data update" >> "$LOG_FILE"
echo "========================================" >> "$LOG_FILE"

cd "$ROOT"
"$VENV_Q/bin/python3" -u scripts/incremental_update.py >> "$LOG_FILE" 2>&1

echo "[$(date '+%Y-%m-%d %T')] Data update complete" >> "$LOG_FILE"

# ── Step 1.5: PIT publish time audit (LHB) ──────────────────
echo "" >> "$LOG_FILE"
echo "========================================" >> "$LOG_FILE"
echo "[$(date '+%Y-%m-%d %T')] Step 1.5: PIT publish time audit (LHB)" >> "$LOG_FILE"
echo "========================================" >> "$LOG_FILE"

cd "$PROJECT"
"$VENV_P/bin/python3" -u tools/pit_lhb_audit.py >> "$LOG_FILE" 2>&1

echo "[$(date '+%Y-%m-%d %T')] PIT audit complete" >> "$LOG_FILE"


# ── Step 2: Determine last trading date ─────────────────────────
echo "" >> "$LOG_FILE"
echo "========================================" >> "$LOG_FILE"
echo "[$(date '+%Y-%m-%d %T')] Step 2: Determine last trading date" >> "$LOG_FILE"
echo "========================================" >> "$LOG_FILE"

TRADE_DATE=$("$VENV_Q/bin/python3" -c "
from pathlib import Path
import pandas as pd
from datetime import datetime, timezone

bm = Path('$ROOT/data/benchmark/benchmark_csi1000.parquet')
if not bm.exists():
    print(datetime.now(timezone.utc).strftime('%Y-%m-%d'))
else:
    df = pd.read_parquet(bm)
    # Use the latest date
    latest = pd.to_datetime(df['trade_date']).max()
    print(latest.strftime('%Y-%m-%d'))
" 2>>"$LOG_FILE")

echo "[$(date '+%Y-%m-%d %T')] Trade date: $TRADE_DATE" >> "$LOG_FILE"

# ── Step 3: Run daily paper ─────────────────────────────────────
echo "" >> "$LOG_FILE"
echo "========================================" >> "$LOG_FILE"
echo "[$(date '+%Y-%m-%d %T')] Step 3: Paper daily ($TRADE_DATE)" >> "$LOG_FILE"
echo "========================================" >> "$LOG_FILE"

# Clean last run (paper_daily creates new session each day, no cleanup needed)
cd "$PROJECT"
 "$VENV_P/bin/python3" -u run_paper.py \
    --trade-date "$TRADE_DATE" \
    --run-id paper_latest \
    --output-root "$PAPER_OUT" \
    --weights "e5c=0.35,industry_heat=0.25,lhb_overlay=0.05,structure_repair=0.10,moneyflow_confirm=0.05,flow_calm_flow_turn=0.05" \
    >> "$LOG_FILE" 2>&1

echo "[$(date '+%Y-%m-%d %T')] Paper daily complete" >> "$LOG_FILE"
echo "" >> "$LOG_FILE"
echo "=== Pipeline complete ===" >> "$LOG_FILE"
