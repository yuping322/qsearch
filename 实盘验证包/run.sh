#!/bin/bash
# 实盘验证包 — 一键运行
set -e
cd "$(dirname "$0")/.."
echo "=== QSearch 实盘验证流水线 ==="
echo ""

# 检查虚拟环境
if [ ! -f .venv/bin/python3 ]; then
    echo "创建虚拟环境..."
    python3 -m venv .venv
fi
source .venv/bin/activate

# 运行流水线
echo "运行完整流水线..."
python3 实盘验证包/code/run_live.py --all

echo ""
echo "完成！结果保存在 实盘验证包/results/"
echo "  - pipeline_results.json (完整结果)"
echo "  - verdict.json (最终判定)"
