# -*- coding: utf-8 -*-
"""
设备管理: CUDA 多卡探测 / OpenGL 探测 / CPU 拓扑与线程调优。

设计目标:
  * 有 N 卡 GPU 时返回 cuda:0..N-1, 支持多卡并行评估与集群;
  * 无 GPU 时针对 CPU 周期做优化: 绑定物理核数线程池, 启用最佳 BLAS 后端;
  * 所有 torch 新 API 均带 hasattr 守卫, 兼容 Win7 上的 torch<=1.10。
"""
import os
import sys

import torch

from . import compat

_CPU_THREADS_SET = False


def cpu_count_logical():
    return os.cpu_count() or 1


def cpu_count_physical():
    """物理核数 (优先 psutil, 失败时估算)。"""
    try:
        import psutil
        return psutil.cpu_count(logical=False) or cpu_count_logical()
    except Exception:
        # 经验估算: 超线程平台物理核≈逻辑核一半, 至少 1
        return max(1, cpu_count_logical() // 2)


def setup_cpu_threads(n_threads=None):
    """按物理核调优 BLAS/OMP 线程, 避免超线程过度订阅浪费 CPU 周期。
    在进程内只生效一次; 必须在大量 numpy/torch 计算前调用。"""
    global _CPU_THREADS_SET
    if _CPU_THREADS_SET:
        return
    n = int(n_threads) if n_threads else cpu_count_physical()
    n = max(1, n)
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, str(n))
    try:
        torch.set_num_threads(n)
    except Exception:
        pass
    _CPU_THREADS_SET = True


def cuda_devices():
    """枚举可用 CUDA 设备, 返回 ['cuda:0', ...]; 不可用返回 []。"""
    if not torch.cuda.is_available():
        return []
    return ["cuda:%d" % i for i in range(torch.cuda.device_count())]


class CudaDeviceInfo(object):
    __slots__ = ("index", "name", "capability", "total_mem_gb", "multi_processor_count")

    def __init__(self, index):
        props = torch.cuda.get_device_properties(index)
        self.index = index
        self.name = props.name
        self.capability = "%d.%d" % (props.major, props.minor)
        self.total_mem_gb = round(props.total_memory / 1024 ** 3, 1)
        self.multi_processor_count = getattr(props, "multi_processor_count", 0)

    def __repr__(self):
        return ("cuda:%d %s | CC %s | %.1f GB | %d SM"
                % (self.index, self.name, self.capability,
                   self.total_mem_gb, self.multi_processor_count))


def probe_all():
    """汇总探测结果, 供 GUI/CLI 展示。"""
    setup_cpu_threads()
    info = {
        "platform": "%s %s" % (("Windows %s" % compat.WIN_VERSION)
                               if compat.IS_WINDOWS else "Linux",
                               "%d.%d.%d" % sys.version_info[:3]),
        "python": "%d.%d.%d" % sys.version_info[:3],
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": getattr(torch.version, "cuda", None),
        "cudnn": getattr(torch.backends, "cudnn", None) and torch.backends.cudnn.version(),
        "gpus": [repr(CudaDeviceInfo(i)) for i in range(torch.cuda.device_count())]
        if torch.cuda.is_available() else [],
        "cpu_logical": cpu_count_logical(),
        "cpu_physical": cpu_count_physical(),
        "opengl": None,
        "nccl_available": torch.distributed.is_nccl_available()
        if hasattr(torch.distributed, "is_nccl_available") else False,
    }
    try:
        from . import render
        info["opengl"] = render.probe_opengl()
    except Exception as e:  # render 模块异常不应阻塞设备探测
        info["opengl"] = {"available": False, "error": str(e)}
    return info


def select_device(requested="auto"):
    """把 'auto'/'cpu'/'cuda'/'cuda:N' 解析为可用 torch 设备字符串。"""
    setup_cpu_threads()
    if requested in (None, "", "auto"):
        return cuda_devices()[0] if cuda_devices() else "cpu"
    if requested == "cpu":
        return "cpu"
    if requested.startswith("cuda"):
        avail = cuda_devices()
        if requested in avail:
            return requested
        if requested == "cuda" and avail:
            return avail[0]
        return "cpu"
    return "cpu"


def device_pool(requested="auto", include_cpu=True):
    """返回用于并行评估的设备池: 所有 GPU (+CPU 视配置)。"""
    setup_cpu_threads()
    gpus = cuda_devices()
    if requested in (None, "", "auto"):
        pool = list(gpus)
        if not pool or include_cpu:
            pool.append("cpu")
        return pool
    if requested == "cpu":
        return ["cpu"]
    if requested == "cuda":
        return gpus or ["cpu"]
    if requested.startswith("cuda:") and requested in gpus:
        return [requested]
    return ["cpu"]


def enable_gpu_tunings(device_str):
    """按设备能力开启数值调优: TF32 (Ampere+), cudnn benchmark。全部带守卫。"""
    if not str(device_str).startswith("cuda"):
        return
    try:
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.benchmark = True
        if hasattr(torch.backends.cuda, "matmul") and \
           hasattr(torch.backends.cuda.matmul, "allow_tf32"):
            torch.backends.cuda.matmul.allow_tf32 = True
        if hasattr(torch.backends, "cudnn") and \
           hasattr(torch.backends.cudnn, "allow_tf32"):
            torch.backends.cudnn.allow_tf32 = True
    except Exception:
        pass


def configure_torch(device_str=None, tf32=None, compile_mode=None):
    """统一启用 GPU 数值调优 + (可选) torch.compile 预热。"""
    enable_gpu_tunings(device_str or "cpu")
    if tf32 is not None:
        try:
            torch.backends.cuda.matmul.allow_tf32 = bool(tf32)
            torch.backends.cudnn.benchmark = bool(tf32)
        except Exception:
            pass
    if compile_mode and hasattr(torch, "compile"):
        os.environ.setdefault("TORCH_COMPILE_DEBUG", "0")


def free_cuda_cache():
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        except Exception:
            pass
