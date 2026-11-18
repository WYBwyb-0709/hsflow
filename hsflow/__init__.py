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
"""

__version__ = "5.0.0"
__all__ = ["compat", "device", "gas", "grid", "solver", "geometry",
           "render", "optimizer", "distributed"]
