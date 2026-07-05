#!/bin/bash
# A4_ref Factor 快速前向回测
set -euo pipefail

cd "$(dirname "$0")/.."
VENV=".venv"
[ -d "$VENV" ] && PYTHON="$VENV/bin/python3" || PYTHON=python3

CONFIG=${1:-"csi2000_h5"}
case "$CONFIG" in
    csi2000_h5)  TOP_N=20 ;;
    csi2000_h10) TOP_N=10 ;;
    csi1000_h5)  TOP_N=20 ;;
    *) echo "Unknown config: $CONFIG"; exit 1 ;;
esac

echo "[A4Ref ForwardBT] Config=$CONFIG TopN=$TOP_N"
$PYTHON factor/a4_ref_factor.py --backtest --top-n $TOP_N
echo "[A4Ref ForwardBT] Done"
