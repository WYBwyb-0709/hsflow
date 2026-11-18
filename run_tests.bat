@echo off
REM hsflow 测试启动脚本 (Windows)
setlocal enabledelayedexpansion

echo ============================================
echo  hsflow - 高超声速飞行器设计套件
echo  测试套件 (Python %PYTHON_VERSION%)
echo ============================================

cd /d "%~dp0"

REM 检查 Python
python --version
if %ERRORLEVEL% NEQ 0 (
    echo 错误: 未找到 Python, 请先安装 Python 3.10+
    exit /b 1
)

echo.
echo [1/3] 安装依赖...
pip install -q -e ".[dev]" || pip install -q numpy scipy torch Pillow scikit-learn

echo.
echo [2/3] 运行核心测试...
python -m pytest tests/ -v --tb=short
set TEST_EXIT=%ERRORLEVEL%

echo.
echo [3/3] 快速冒烟测试 (无 GPU 也可运行)...
python tests/test_core.py -v
set CORE_EXIT=%ERRORLEVEL%

echo.
if %TEST_EXIT% EQU 0 (
    echo [OK] 全部测试通过!
) else (
    echo [WARN] 部分测试失败, 退出码: %TEST_EXIT%
)

exit /b %TEST_EXIT%
