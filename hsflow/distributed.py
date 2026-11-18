# -*- coding: utf-8 -*-
"""
torch.distributed 集群并行: 多节点多卡 "种群级数据并行" DE。

用法 (在每台节点的每张卡/每份进程上启动):
    torchrun --nnodes=2 --nproc_per_node=4 launch_cluster.py --config config.json

原理:
  * rank0 生成 DE 种群并广播;
  * 每个进程把分到的候选个体在本节点 GPU/CPU 池上并行求解;
  * all_gather 汇总目标函数值, 所有 rank 保持同步 (NCCL 或 gloo 自动选择)。
"""
import io
import os
import pickle

import numpy as np
import torch
import torch.distributed as dist

_STATE = {"init": False, "rank": 0, "world": 1, "backend": None}


def setup():
    """初始化进程组 (幂等)。返回 (rank, world_size, backend)。"""
    if _STATE["init"]:
        return _STATE["rank"], _STATE["world"], _STATE["backend"]
    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        _STATE.update(init=True, rank=0, world=1, backend=None)
        return 0, 1, None
    backend = "gloo"
    if torch.cuda.is_available() and dist.is_nccl_available():
        backend = "nccl"
        os.environ.setdefault("NCCL_BLOCKING_WAIT", "1")
    if not dist.is_initialized():
        dist.init_process_group(backend=backend)
        if backend == "nccl":
            local_rank = int(os.environ.get("LOCAL_RANK", 0))
            torch.cuda.set_device(local_rank)
    _STATE.update(init=True,
                  rank=dist.get_rank(),
                  world=dist.get_world_size(),
                  backend=backend)
    return _STATE["rank"], _STATE["world"], _STATE["backend"]


def is_rank0():
    return _STATE["rank"] == 0


def teardown():
    if _STATE["init"] and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    _STATE.update(init=False, rank=0, world=1, backend=None)


# ---------------------------------------------------------------------------
# 对象广播/收集 (pickle → uint8 tensor)
# ---------------------------------------------------------------------------
def _obj_to_tensor(obj, device):
    buf = io.BytesIO()
    pickle.dump(obj, buf)
    data = np.frombuffer(buf.getvalue(), dtype=np.uint8).copy()
    return torch.from_numpy(data).to(device)


def _tensor_to_obj(tensor):
    return pickle.loads(tensor.cpu().numpy().tobytes())


def _cpu():
    return torch.device("cpu")  # 元数据通信始终走 CPU, 避免设备不匹配


def broadcast_object(obj, src=0):
    if not dist.is_initialized():
        return obj
    size = torch.zeros(1, dtype=torch.long, device=_cpu())
    if dist.get_rank() == src:
        t = _obj_to_tensor(obj, _cpu())
        size[0] = t.numel()
    dist.broadcast(size, src=src)
    if dist.get_rank() == src:
        payload = t
    else:
        payload = torch.empty(int(size[0]), dtype=torch.uint8, device=_cpu())
    dist.broadcast(payload, src=src)
    return obj if dist.get_rank() == src else _tensor_to_obj(payload)


def allgather_objects(obj):
    """每个 rank 提交一个对象, 返回按 rank 排序的列表。"""
    if not dist.is_initialized():
        return [obj]
    t = _obj_to_tensor(obj, _cpu())
    size = torch.tensor([t.numel()], dtype=torch.long, device=_cpu())
    sizes = [torch.zeros(1, dtype=torch.long, device=_cpu())
             for _ in range(dist.get_world_size())]
    dist.all_gather(sizes, size)
    sizes = [int(s[0]) for s in sizes]
    max_size = max(sizes)
    padded = torch.zeros(max_size, dtype=torch.uint8, device=_cpu())
    padded[:t.numel()] = t
    buffers = [torch.zeros(max_size, dtype=torch.uint8, device=_cpu())
               for _ in range(dist.get_world_size())]
    dist.all_gather(buffers, padded)
    out = []
    for buf, sz in zip(buffers, sizes):
        out.append(_tensor_to_obj(buf[:sz]))
    return out


# ---------------------------------------------------------------------------
# 种群并行评估 (集群模式)
# ---------------------------------------------------------------------------
def distributed_eval_population(population, eval_func):
    """population: (P, D) ndarray。所有 rank 返回完整 (P,) 目标值。

    本地部分按本 rank 设备池分片 (线程池), 全局按 rank 分块。"""
    population = broadcast_object(np.asarray(population, dtype=float))
    world = dist.get_world_size() if dist.is_initialized() else 1
    rank = dist.get_rank() if dist.is_initialized() else 0

    P = len(population)
    chunks = np.array_split(np.arange(P), world)
    my_idx = chunks[rank]
    my_pop = population[my_idx]

    from .optimizer import ParallelEvaluator  # 延迟导入避免环
    ev = ParallelEvaluator()  # 本地设备池
    objs_my = ev.map(eval_func, list(my_pop), {})

    gathered = allgather_objects([my_idx.tolist(), [float(o) for o in objs_my]])
    objs = np.full(P, np.inf)
    for idx_list, obj_list in gathered:
        objs[np.asarray(idx_list)] = np.asarray(obj_list)
    broadcast_object(objs)  # 保证所有 rank 完全一致
    return objs


def init_distributed(backend="nccl"):
    """别名: 等价于 setup(), 兼容 launch_cluster.py 调用。"""
    return setup()


def get_rank():
    """等价于 is_rank0 的反面: 返回当前 rank 编号。"""
    return _STATE["rank"]


def get_world_size():
    return _STATE["world"]


def is_master():
    """等价于 is_rank0。"""
    return is_rank0()


def barrier():
    if dist.is_initialized():
        dist.barrier()


def reduce_dict(data, op="SUM", src=0):
    """把 dict[str, float] 在所有 rank 间归约, src 为汇总目标 rank。"""
    if not dist.is_initialized():
        return data
    keys = sorted(data.keys())
    vals = torch.tensor([float(data[k]) for k in keys], dtype=torch.float32)
    reduce_op = getattr(dist, op.lower(), dist.ReduceOp.SUM)
    dist.reduce(vals, src, op=reduce_op)
    if dist.get_rank() == src:
        return {k: float(v) for k, v in zip(keys, vals)}
    return {}


def gather_object(obj):
    """等价于 allgather_objects, 但只返回 list 形式 (单对象 wrapper)。"""
    result = allgather_objects(obj)
    return result if isinstance(obj, list) else [obj]


def cluster_info():
    if not dist.is_initialized():
        return "单进程"
    return "rank %d/%d (%s), 主机 %s" % (
        _STATE["rank"], _STATE["world"], _STATE["backend"], os.uname().nodename
        if hasattr(os, "uname") else os.environ.get("COMPUTERNAME", "?"))
