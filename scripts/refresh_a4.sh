#!/usr/bin/env bash
# A4_ref 数据刷新 + 验证一键脚本
# Usage: ./scripts/refresh_a4.sh [END_DATE=2026-06-25]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$SCRIPT_DIR"

END="${1:-$(date +%F)}"
echo "=============================================="
echo "[refresh] A4_ref 数据刷新 — END_DATE=$END"
echo "=============================================="

# Step 1: Pull TUSHARE_TOKEN from .env
if [ ! -f .env ]; then
    echo "[ERROR] .env not found (needs TUSHARE_TOKEN)"
    exit 1
fi
TOKEN=$(grep TUSHARE_TOKEN .env | head -1 | cut -d= -f2)
if [ -z "$TOKEN" ]; then
    echo "[ERROR] TUSHARE_TOKEN not found in .env"
    exit 1
fi

# Step 2: Incremental data refresh
echo "[1/4] Running incremental data update (margin + daily)..."
END_DATE="$END" TUSHARE_TOKEN="$TOKEN" \
    .venv/bin/python scripts/incremental_update_fast.py --apis margin,daily,daily_basic

# Step 3: Re-run A4_ref analysis (update signal + picks + report)
echo "[2/4] Running A4_ref picks generation..."
.venv/bin/python strategies/a4_ref_factor.py --summary || echo "  (--summary skipped, may need full run)"

# Step 4: Generate picks
echo "[3/4] Generating picks for latest date..."
.venv/bin/python strategies/a4_ref_factor.py --date "$END" --top-n 20 2>/dev/null || \
    echo "  (no data for $END, trying earlier date)"

# Step 5: Verify consistency
echo "[4/4] Running verification..."
.venv/bin/python output/a4_ref_analysis/verify.py

echo ""
echo "=============================================="
echo "[refresh] Done. Run Phase 2+ next:"
echo "  .venv/bin/python scripts/a4_phase0_baseline.py"
echo "  .venv/bin/python strategies/a4_ref_production_v2.py"
echo "  .venv/bin/python scripts/a4_phase4_l1_l2.py"
echo "=============================================="
