#!/bin/bash
# A4_ref Factor 数据更新脚本
# 注意: 需要配置 tushare token
# 用法: ./scripts/update_data.sh

set -euo pipefail

cd "$(dirname "$0")/.."

VENV=".venv"
if [ -d "$VENV" ]; then
    PYTHON="$VENV/bin/python3"
else
    PYTHON=python3
fi

echo "[A4Ref UpdateData] $(date '+%Y-%m-%d %H:%M')"
echo "[A4Ref UpdateData] WARNING: 数据更新需要 tushare API + broker 连接"
echo "[A4Ref UpdateData] 目前数据源通过 symlink 指向主数据目录: data/tushare/ -> ../../data/tushare/"
echo "[A4Ref UpdateData] 请先在主项目根目录运行数据更新脚本, 或在本目录配置独立数据源"
echo ""
echo "[A4Ref UpdateData] 数据目录结构:"
echo "  data/tushare/margin_detail/   ← 融资明细 (parquet, 每票一个文件)"
echo "  data/returns_panel.parquet    ← 日收益率面板"
echo "  data/stock_names.parquet      ← 股票名称映射"
echo "  data/industry_map_v9.json     ← 行业分类映射"
echo ""
echo "[A4Ref UpdateData] Done (stub — no actual data fetch configured)"
