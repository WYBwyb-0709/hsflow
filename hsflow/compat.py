# -*- coding: utf-8 -*-
"""跨平台兼容层: Windows 7/8/10/11 与 Linux 统一适配 + 依赖自举。"""
import os
import sys
import subprocess
import importlib

# ---------------------------------------------------------------------------
# 平台探测
# ---------------------------------------------------------------------------
IS_WINDOWS = sys.platform.startswith("win")


def _windows_version():
    """返回 (主版本字符串, 是否 Win7)。非 Windows 返回 ('', False)。"""
    if not IS_WINDOWS:
        return "", False
    try:
        ver = sys.getwindowsversion()  # type: ignore[attr-defined]
        major, build = ver.major, ver.build
        # Win7: 6.1 / Win8: 6.2-6.3 / Win10-11: 10.0 (build>=22000 为 11)
        if major == 6 and ver.minor == 1:
            return "7", True
        if major == 6:
            return "8", False
        return ("11" if build >= 22000 else "10"), False
    except Exception:
        return "", False


WIN_VERSION, IS_WIN7 = _windows_version()


def ensure_utf8_stdio():
    """Windows 控制台 GBK 编码下打印中文/特殊字符会崩溃, 统一切到 UTF-8 容错输出。"""
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name)
        try:
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    if IS_WINDOWS:
        os.environ.setdefault("PYTHONIOENCODING", "utf-8")


REQUIRED_PACKAGES = ["numpy", "scipy", "matplotlib", "sklearn",
                     "torch", "customtkinter", "PIL"]
OPTIONAL_PACKAGES = ["moderngl", "psutil", "numba"]

# Win7 最高支持 Python 3.8 / torch<=1.10.2, 这些 API 需运行时探测而非假设存在


def missing_packages():
    missing = []
    for pkg in REQUIRED_PACKAGES:
        try:
            importlib.import_module(pkg)
        except Exception:
            missing.append(pkg)
    return missing


def auto_install_dependencies(packages=None, quiet=False):
    """自动安装缺失依赖。返回 True=就绪。"""
    missing = packages if packages is not None else missing_packages()
    if not missing:
        return True
    if not quiet:
        print("缺失依赖: %s" % missing)
    # torch 体积巨大且需按平台选轮子, 不纳入盲装, 提示用户手动安装
    pip_pkgs = [p for p in missing if p != "torch"]
    try:
        if pip_pkgs:
            subprocess.check_call([sys.executable, "-m", "pip", "install", *pip_pkgs])
        if "torch" in missing:
            if not quiet:
                print("PyTorch 需手动安装: "
                      "pip install torch  (GPU 版参照 https://pytorch.org 选择 CUDA 轮子)")
        return not missing_packages()
    except Exception as e:
        if not quiet:
            print("自动安装失败: %s" % e)
        return False


def safe_mkdir(path):
    try:
        os.makedirs(path, exist_ok=True)
        return path
    except Exception:
        return None
