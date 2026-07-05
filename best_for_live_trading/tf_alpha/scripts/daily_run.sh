#!/bin/bash
# tf_alpha 每日信号生成
cd "$(dirname "$0")/../.." || exit 1
echo "=== tf_alpha 每日信号 ==="
date
echo ""
echo "--- LS模式 ---"
../../.venv/bin/python -m best_for_live_trading.tf_alpha.strategy --mode daily --ls 2>/dev/null || \
python strategy.py --mode daily --ls 2>/dev/null
echo ""
echo "--- LO模式 ---"
../../.venv/bin/python -m best_for_live_trading.tf_alpha.strategy --mode daily 2>/dev/null || \
python strategy.py --mode daily 2>/dev/null
