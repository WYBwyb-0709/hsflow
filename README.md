# hsflow - 高超声速飞行器设计与优化套件

基于差分进化 (DE) + CFD 代理模型 + PyTorch 分布式加速的高超声速飞行器气动外形优化工具。

## 特性

- **多保真 CFD 代理**: 欧拉/NS、真实气体 (NASA DPLR 表)、热传导 (等温/绝热壁)
- **差分进化优化**: 种群并行评估、自适应 F/CR、精英保留、检查点断点续传
- **GPU/多卡加速**: CUDA 内核、TF32/Tensor Core、torch.compile、多卡 `torchrun` 集群
- **跨平台 GUI**: PySide6/PyQt6 实时进度、OpenGL 预览、配置可视化编辑
- **导出**: STL (切片/水密)、PNG 预览、NPZ 结果
- **生产级**: 结构化日志、类型注解、单测覆盖、CI 就绪

## 安装

```bash
# 核心依赖 (CPU)
pip install -e .

# GPU 支持 (CUDA 11.8+)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# GUI 依赖
pip install -e ".[gui]"

# 分布式/MPI 支持
pip install -e ".[distributed]"

# 开发依赖
pip install -e ".[dev]"
```

## 快速开始

### CLI 单卡优化

```bash
# 使用默认配置
hsflow --config configs/default.json

# 覆盖关键参数
hsflow --config configs/default.json --max-gen 60 --pop 16 --grid fine --device cuda:0

# 导出 STL/PNG
hsflow --config configs/default.json --export-stl --export-png --save-result result.npz
```

### 分布式集群优化 (多节点/多卡)

```bash
# 单节点 4 卡
torchrun --nproc_per_node=4 -m hsflow.launch_cluster --config configs/cluster.json

# 等价方式 (安装后)
hsflow-cluster --config configs/cluster.json

# 双节点 8 卡 (需免密 SSH + 共享文件系统)
torchrun --nnodes=2 --nproc_per_node=4 --rdzv_backend=c10d --rdzv_endpoint=node1:29500 \
  -m hsflow.launch_cluster --config configs/cluster.json
```

### GUI 可视化

```bash
hsflow-gui
# 或
python -m hsflow.gui_main
```

## 配置文件说明

见 `configs/default.json` 与 `configs/cluster.json`。关键字段:

| 字段 | 说明 | 典型值 |
|------|------|--------|
| `ref_length` | 参考长度 | 1.0 |
| `Mach` | 来流马赫数 | 6.0 ~ 10.0 |
| `altitude` | 高度 | 30000 ~ 50000 m |
| `alpha` | 攻角 | 2.0 ~ 6.0 deg |
| `grid_level` | 网格精度 | coarse / medium / fine / ultra |
| `max_generations` | 最大进化代数 | 30 ~ 80 |
| `popsize` | 种群规模 | 8 ~ 24 (建议为卡数倍数) |
| `enable_shell` | 含机壳几何 | false |
| `use_real_gas` | 真实气体模型 | true |
| `use_thermal` | 热传导求解 | true |
| `thermal_bc_type` | 壁面热边界 | isothermal / adiabatic |
| `lerx_strength` | LERX 强度 | 0.03 ~ 0.08 |
| `lerx_start` | LERX 起始位置 | 0.15 ~ 0.25 |
| `sweep_deg` | 掠翼角 | 40 ~ 60 deg |
| `dihedral_deg` | 翼展角 | -5 ~ 5 deg |
| `device` | 计算设备 | auto / cpu / cuda:0 |

## 输出文件

- `output.stl` - 优化后外形 STL (水密三角网格)
- `output.png` - 离屏渲染预览图
- `result.npz` - 包含 `best_x`, `best_obj` 的 NumPy 归档
- `opt_checkpoints/gen_*.npz` - 每代检查点 (可 `--resume` 恢复)

## 架构概览

```
hsflow/
├── geometry.py      # 几何建模、STL 导出、3D 重建
├── grid.py          # CST 翼型参数化 + Winslow 结构网格生成
├── gas.py           # 大气模型、Sutherland 粘性、真实气体热力学
├── solver.py        # HLLC+RK3 CFD 求解器 (欧拉/NS/真实气体/热传导)
├── optimizer.py     # 差分进化主循环、代理模型、壳层精修
├── distributed.py   # torch.distributed 封装、集群信息
├── device.py        # GPU/CPU 探测、TF32、compile、线程绑定
├── render.py        # OpenGL 离屏渲染 (moderngl/numpy 软光栅回退)
├── cli_main.py      # CLI 入口
├── gui_main.py      # Qt GUI 入口 (PySide6/PyQt6)
├── launch_cluster.py # torchrun 分布式启动入口
├── compat.py        # 跨平台兼容、随机种子、UTF-8
└── __init__.py      # 版本、公开 API
```

## 扩展开发

### 自定义目标函数

```python
from hsflow import HypersonicOptimizer
from hsflow.geometry import build_3d_vehicle

def my_objective(x, cfg):
    # x: 设计向量 (np.ndarray)
    # 返回标量目标值 (越小越好)
    return -compute_L_over_D(x, cfg)

opt = HypersonicOptimizer(cfg)
opt.objective_fn = my_objective
best_x, best_obj = opt.optimize()
```

### 添加新几何参数

1. `geometry.py` 中扩展 `param_bounds()` 与 `decode_design_vector()`
2. `build_3d_vehicle()` 中实现新参数的 3D 建模
3. 更新 `cli_main.py` / `gui_main.py` 对应 UI

## 性能建议

| 场景 | 推荐配置 |
|------|----------|
| 快速验证 (CPU) | `grid=coarse, pop=8, gen=20` |
| 单卡 GPU 生产 | `grid=medium, pop=12, gen=40, device=cuda:0` |
| 多卡集群 | `grid=fine, pop=16~24, gen=60, torchrun --nproc_per_node=N` |
| 高精度最终 | `grid=ultra, pop=32, gen=80, 多节点` |

- 种群大小建议为 GPU 数量的整数倍 (充分利用并行)
- `fine/ultra` 网格耗时显著增加，建议先在 `medium` 跑通流程
- 真实气体 + 热传导 约为完整欧拉模型 2-3x 开销

## 故障排查

| 问题 | 解决 |
|------|------|
| CUDA OOM | 减小 `popsize`、降低 `grid_level`、启用梯度检查点 |
| `torchrun` 连不上 | 检查防火墙、SSH 免密、共享文件系统、NCCL_SOCKET_IFNAME |
| GUI 启动失败 | `pip install PySide6` 或 `PyQt6`，确保桌面环境可用 |
| 优化收敛慢 | 增大 `popsize`、调整 `F/CR`、检查参数边界是否合理 |

## 许可证

MIT License - 详见 `LICENSE` 文件。

## 引用

如在学术工作中使用，请引用:

```
@software{hsflow2024,
  title = {hsflow: Hypersonic Vehicle Design & Optimization Suite},
  author = {hsflow contributors},
  year = {2024},
  url = {https://github.com/WYBwyb-0709/hsflow}
}
```