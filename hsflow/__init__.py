# -*- coding: utf-8 -*-
"""
hsflow —— 高超声速飞行器设计套件（跨平台 / CUDA 多卡集群 / OpenGL / CPU 周期优化）

模块一览:
    compat      平台兼容层 (Win7-11 / Linux), 依赖自举
    device      设备探测与管理 (CUDA 多卡 / OpenGL / CPU 线程调优)
    gas         大气模型 + 真实气体热力学 (numpy/torch 双实现)
    grid        CST 翼型 + 全向量化椭圆结构网格生成
    solver      HLLC+RK3 多物理场求解器 (真实气体/粘性/热传导耦合)
    geometry    三维乘波体建模与 STL 导出 (二进制/ASCII)
    render      OpenGL 离屏渲染 (流场伪彩 / STL 三维预览), 自动回退
    optimizer   多设备并行差分进化优化 (代理模型/断点续算)
    distributed torch.distributed 集群并行评估
    cli_main / gui_main / launch_cluster  命令行 / GUI / 集群入口
"""
__version__ = "5.0.1"
__all__ = ["compat", "device", "gas", "grid", "solver", "geometry",
           "render", "optimizer", "distributed",
           "HypersonicOptimizer", "evaluate_design_with_shell",
           "scan_geometry_sweep", "MultiPhysicsSolver", "ViscousShellParams",
           "stop_optimization", "StopOptimizationException",
           "build_3d_vehicle", "export_stl", "export_advanced_stl",
           "create_airfoil_grid", "probe_all", "select_device",
           "device_pool", "render_stl"]

# 顶层公开 API 的惰性导出: 避免 import hsflow 时立刻拉起 torch 全量初始化
_API = {
    "HypersonicOptimizer": ("optimizer", "HypersonicOptimizer"),
    "evaluate_design_with_shell": ("optimizer", "evaluate_design_with_shell"),
    "scan_geometry_sweep": ("optimizer", "scan_geometry_sweep"),
    "MultiPhysicsSolver": ("solver", "MultiPhysicsSolver"),
    "ViscousShellParams": ("solver", "ViscousShellParams"),
    "stop_optimization": ("solver", "stop_optimization"),
    "StopOptimizationException": ("solver", "StopOptimizationException"),
    "build_3d_vehicle": ("geometry", "build_3d_vehicle"),
    "export_stl": ("geometry", "export_stl"),
    "export_advanced_stl": ("geometry", "export_advanced_stl"),
    "create_airfoil_grid": ("grid", "create_airfoil_grid"),
    "probe_all": ("device", "probe_all"),
    "select_device": ("device", "select_device"),
    "device_pool": ("device", "device_pool"),
    "render_stl": ("render", "render_stl"),
}


def __getattr__(name):
    target = _API.get(name)
    if target is None:
        raise AttributeError("module 'hsflow' has no attribute %r" % name)
    import importlib

    value = getattr(importlib.import_module("." + target[0], __name__),
                    target[1])
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(list(globals()) + list(_API)))
