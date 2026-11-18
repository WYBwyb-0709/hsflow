#!/usr/bin/env bash
# hsflow 测试启动脚本 (Linux/macOS)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "============================================"
echo "  hsflow - 高超声速飞行器设计套件"
echo "  测试套件 (Python $(python3 --version 2>&1 | cut -d' ' -f2))"
echo "============================================"
echo

echo "[1/3] 安装依赖..."
pip install -q -e ".[dev]" 2>&1 | tail -5 || pip install -q numpy scipy torch Pillow scikit-learn

echo
echo "[2/3] 运行核心测试..."
python3 -m pytest tests/ -v --tb=short
TEST_EXIT=$?

echo
echo "[3/3] 快速冒烟测试..."
python3 tests/test_core.py -v
CORE_EXIT=$?

echo
if [ $TEST_EXIT -eq 0 ]; then
    echo "[OK] 全部测试通过!"
else
    echo "[WARN] 部分测试失败, 退出码: $TEST_EXIT"
fi

exit $TEST_EXIT
