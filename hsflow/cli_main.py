# -*- coding: utf-8 -*-
"""命令行入口: python -m hsflow.cli_main --config configs/default.json"""
import argparse
import json
import os
import sys
import time

import numpy as np

from . import compat
from .device import probe_all, select_device
from .optimizer import HypersonicOptimizer, evaluate_design_with_shell, scan_geometry_sweep
from .geometry import export_advanced_stl
from .render import render_stl, colormap
from .solver import stop_optimization


def _resolve_config(path):
    """相对配置路径在任意工作目录下都能找到 (回退到包内/项目 configs/)。"""
    if os.path.isabs(path) or os.path.isfile(path):
        return path
    name = os.path.basename(path)
    here = os.path.dirname(os.path.abspath(__file__))
    for base in (here, os.path.dirname(here)):
        cand = os.path.join(base, "configs", name)
        if os.path.isfile(cand):
            return cand
    return path


def _load_config(path):
    with open(_resolve_config(path), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    return cfg


def cmd_probe(args):
    info = probe_all()
    print("平台: %s" % info["platform"])
    print("Python: %s  PyTorch: %s" % (info["python"], info["torch"]))
    print("CUDA: %s (%s)" % (info["cuda_available"], info["cuda_version"]))
    print("GPU: %s" % (info["gpus"] or "无"))
    print("CPU: 逻辑 %d / 物理 %d" % (info["cpu_logical"], info["cpu_physical"]))
    print("OpenGL: %s" % (info["opengl"].get("version", info["opengl"].get("error", "?"))))
    print("NCCL: %s" % info["nccl_available"])


def cmd_optimize(args):
    cfg = _load_config(args.config)
    cfg.setdefault("checkpoint_dir", "./opt_checkpoints")
    os.makedirs(cfg["checkpoint_dir"], exist_ok=True)
    cfg["devices"] = [select_device(cfg.get("device", "auto"))]
    if args.max_gen:
        cfg["max_generations"] = int(args.max_gen)
    if args.pop:
        cfg["popsize"] = int(args.pop)
    if args.grid:
        cfg["grid_level"] = args.grid

    opt = HypersonicOptimizer(cfg)
    if args.resume and os.path.exists(args.resume):
        opt.load_checkpoint(args.resume)
        print("已从断点恢复: %s" % args.resume)

    def cb(pct, msg):
        if args.verbose:
            sys.stdout.write("\r[%3.0f%%] %s" % (pct, msg))
            sys.stdout.flush()

    cfg["callback"] = cb
    cfg["log_callback"] = print
    t0 = time.time()
    best_x, best_obj = opt.optimize()
    print("\n优化完成, 耗时 %.1fs" % (time.time() - t0))
    if best_x is not None:
        print("最优 L/D = %.4f" % (-best_obj))
        print("最优设计向量: %s" % np.round(best_x, 4))
        if args.export_stl:
            export_advanced_stl(best_x, cfg, cfg.get("output_stl", "output.stl"),
                                 resolution=cfg.get("grid_level", "medium"))
            print("STL 已导出: %s" % cfg.get("output_stl", "output.stl"))
        if args.export_png:
            try:
                verts, faces = _stl_for_render(best_x, cfg)
                img = render_stl(verts, faces,
                                 width=cfg.get("render_width", 640),
                                 height=cfg.get("render_height", 480))
                from PIL import Image
                Image.fromarray(img).save(cfg.get("output_png", "output.png"))
                print("预览图已导出: %s" % cfg.get("output_png", "output.png"))
            except Exception as e:
                print("预览图导出失败: %s" % e)
        if args.save_result:
            np.savez(args.save_result, best_x=best_x, best_obj=best_obj)


def cmd_eval(args):
    cfg = _load_config(args.config)
    x = np.array(args.x, dtype=float)
    obj = evaluate_design_with_shell(x, cfg)
    print("L/D = %.4f" % (-obj))


def cmd_scan(args):
    cfg = _load_config(args.config)
    x_vals, ld = scan_geometry_sweep(cfg, n_samples=args.samples)
    for xv, v in zip(x_vals, ld):
        print("span=%.2f  L/D=%.4f" % (xv, v))


def _stl_for_render(opt_vars, params):
    from .geometry import build_3d_vehicle
    lerx = [params.get("lerx_strength", 0.05), params.get("lerx_start", 0.2),
            opt_vars[10], params.get("sweep_deg", 45.0),
            params.get("dihedral_deg", 0.0)]
    verts, faces = build_3d_vehicle(opt_vars, params, lerx,
                                     resolution=params.get("grid_level", "medium"))
    return verts, faces


def _add_opt_args(p):
    """优化相关参数 (根解析器与 optimize 子命令共用)。"""
    p.add_argument("--config", default="configs/default.json")
    p.add_argument("--max-gen", type=int, default=None)
    p.add_argument("--pop", type=int, default=None)
    p.add_argument("--grid", default=None, choices=["coarse", "medium", "fine", "ultra"])
    p.add_argument("--resume", default=None, help="断点 npz 路径")
    p.add_argument("--export-stl", action="store_true")
    p.add_argument("--export-png", action="store_true")
    p.add_argument("--save-result", default=None)
    p.add_argument("--verbose", action="store_true")


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="hsflow",
        description="高超声速飞行器设计套件 (CUDA 多卡 / OpenGL / 跨平台)")
    # 省略子命令时默认执行 optimize: hsflow --config configs/default.json
    _add_opt_args(parser)
    parser.set_defaults(func=cmd_optimize)
    sub = parser.add_subparsers(dest="cmd")

    p = sub.add_parser("probe", help="探测设备 (CUDA/OpenGL/CPU)")
    p.set_defaults(func=cmd_probe)

    p = sub.add_parser("optimize", help="运行差分进化优化")
    _add_opt_args(p)
    p.set_defaults(func=cmd_optimize)

    p = sub.add_parser("eval", help="单点评估")
    p.add_argument("--config", default="configs/default.json")
    p.add_argument("--x", nargs="+", type=float, required=True)
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("scan", help="展长参数扫描")
    p.add_argument("--config", default="configs/default.json")
    p.add_argument("--samples", type=int, default=20)
    p.set_defaults(func=cmd_scan)

    args = parser.parse_args(argv)
    compat.ensure_utf8_stdio()
    try:
        args.func(args)
    except KeyboardInterrupt:
        stop_optimization.set()
        print("\n用户中断, 正在退出...")


if __name__ == "__main__":
    main()