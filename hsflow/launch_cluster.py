#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""分布式集群启动入口:
    torchrun --nproc_per_node=N -m hsflow.launch_cluster --config configs/cluster.json

功能:
  - torch.distributed 初始化 (nccl/gloo)
  - 多卡/多节点同步种群评估
  - Rank 0 负责进化操作、日志、检查点、导出
  - 其余 Rank 仅参与 CFD 并行评估
"""
import sys
import os
import argparse
import json
import time
from pathlib import Path

import torch
import torch.distributed as dist

from hsflow import HypersonicOptimizer, stop_optimization
from hsflow.distributed import (
    init_distributed, get_rank, get_world_size, is_master,
    broadcast_object, barrier, reduce_dict, allgather_objects
)
from hsflow.device import select_device, configure_torch
from hsflow.optimizer import evaluate_design_with_shell
from hsflow.compat import ensure_utf8_stdio
from hsflow.geometry import export_advanced_stl, build_3d_vehicle
from hsflow.render import render_stl


def parse_args():
    p = argparse.ArgumentParser(description="hsflow 分布式优化启动器")
    p.add_argument("--config", required=True, help="配置 JSON 文件")
    p.add_argument("--resume", help="恢复检查点文件")
    p.add_argument("--seed", type=int, default=42, help="随机种子")
    p.add_argument("--backend", default="nccl", choices=["nccl", "gloo"], help="通信后端")
    p.add_argument("--log-interval", type=int, default=1, help="日志间隔(代)")
    p.add_argument("--export-stl", action="store_true", help="导出 STL")
    p.add_argument("--export-png", action="store_true", help="导出预览图")
    p.add_argument("--save-result", help="保存结果 NPZ 路径")
    return p.parse_args()


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def setup_distributed(backend):
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        init_distributed(backend=backend)
    else:
        # 单进程 fallback
        os.environ.setdefault("RANK", "0")
        os.environ.setdefault("WORLD_SIZE", "1")
        os.environ.setdefault("MASTER_ADDR", "localhost")
        os.environ.setdefault("MASTER_PORT", "29500")
        init_distributed(backend=backend)


def distributed_objective(x_list, cfg, device):
    """在所有 Rank 上并行评估种群个体"""
    rank = get_rank()
    world_size = get_world_size()

    # 将种群均匀分发到各 Rank
    n = len(x_list)
    per_rank = (n + world_size - 1) // world_size
    start = rank * per_rank
    end = min(start + per_rank, n)
    local_x = x_list[start:end]

    if not local_x:
        return []

    # 创建本地优化器实例 (仅用于评估)
    local_cfg = cfg.copy()
    local_cfg["device"] = str(device)
    local_cfg["callback"] = None
    local_cfg["log_callback"] = None

    results = []
    for x in local_x:
        if stop_optimization.is_set():
            break
        obj = evaluate_design_with_shell(np.asarray(x), local_cfg)
        results.append(obj)

    # 收集所有结果到 Rank 0
    all_results = allgather_objects(results)
    if is_master():
        # 按原顺序重组
        flat = []
        for r in all_results:
            flat.extend(r)
        return flat
    return []


def main():
    ensure_utf8_stdio()
    args = parse_args()

    # 分布式初始化
    setup_distributed(args.backend)
    rank = get_rank()
    world_size = get_world_size()
    master = is_master()

    # 设备选择
    n_gpu = torch.cuda.device_count()
    device = select_device("auto" if (world_size == 1 or n_gpu == 0)
                           else "cuda:%d" % (rank % n_gpu))
    configure_torch(device, tf32=True, compile_mode="reduce-overhead")

    # 广播配置
    if master:
        cfg = load_config(args.config)
        cfg["device"] = str(device)
        cfg["world_size"] = world_size
        cfg["rank"] = rank
    else:
        cfg = None
    cfg = broadcast_object(cfg)

    if master:
        print("Rank %d: World size: %d, Device: %s" % (rank, world_size, device))
        print("Rank %d: Config: Mach=%s, alt=%sm, alpha=%sdeg" % (
            rank, cfg['Mach'], cfg['altitude'], cfg['alpha']))
        print("Rank %d: Pop: %s, Gen: %s, Grid: %s" % (
            rank, cfg['popsize'], cfg['max_generations'], cfg['grid_level']))

    # 同步种子
    torch.manual_seed(args.seed + rank)
    import numpy as np
    np.random.seed(args.seed + rank)

    # 创建优化器 (仅 Rank 0 完整运行)
    if master:
        opt = HypersonicOptimizer(cfg)

        # 恢复检查点
        if args.resume and os.path.exists(args.resume):
            opt.load_checkpoint(args.resume)
            print("Resumed from %s" % args.resume)

        # 运行优化
        best_x, best_obj = opt.optimize()

        if best_x is not None:
            print("\n=== 优化完成 ===")
            print("最优 L/D = %.4f" % (-best_obj))
            print("最优设计: %s" % np.round(best_x, 4))

            # 导出结果
            if args.export_stl:
                out_stl = cfg.get("output_stl", "output.stl")
                export_advanced_stl(best_x, cfg, out_stl, resolution=cfg["grid_level"])
                print("STL exported: %s" % out_stl)

            if args.export_png:
                out_png = cfg.get("output_png", "output.png")
                lerx = [cfg["lerx_strength"], cfg["lerx_start"], best_x[10],
                        cfg["sweep_deg"], cfg["dihedral_deg"]]
                verts, faces = build_3d_vehicle(best_x, cfg, lerx, resolution=cfg["grid_level"])
                img = render_stl(verts, faces, width=640, height=480)
                from PIL import Image
                Image.fromarray(img).save(out_png)
                print("PNG exported: %s" % out_png)

            if args.save_result:
                np.savez(args.save_result, best_x=best_x, best_obj=best_obj)
                print("Result saved: %s" % args.save_result)
        else:
            print("优化未收敛")
    else:
        # 非主 Rank: 仅参与分布式评估，等待广播信号
        while not stop_optimization.is_set():
            # 通过广播接收种群数据进行评估
            # 实际评估在 distributed_objective 中通过 gather 完成
            time.sleep(0.1)
            barrier()

    barrier()
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()