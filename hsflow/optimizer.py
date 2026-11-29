# -*- coding: utf-8 -*-
"""
单点评估 + 多设备并行差分进化优化 (代理模型辅助 + 断点续算)。

并行策略:
  * ParallelEvaluator: GPU 设备池轮转派发, 多卡同时评估不同候选个体;
  * 集群: WORLD_SIZE>1 时切换到 hsflow.distributed 的跨节点并行 DE;
  * CPU 周期: 无 GPU 时线程池按物理核数运行, numpy 计算全向量化。
"""
import gc
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from .device import device_pool, free_cuda_cache
from .geometry import build_3d_vehicle, export_stl
from .grid import create_airfoil_grid
from .solver import (MultiPhysicsSolver, ViscousShellParams,
                     stop_optimization, StopOptimizationException)

grid_config = {
    'coarse': (60, 40, 1500),
    'medium': (100, 60, 3000),
    'fine': (150, 90, 5000),
    'ultra': (200, 120, 8000),
}
N_RIGID = 11
N_SHELL = 7


# ---------------------------------------------------------------------------
# 单点评估 (串行, GUI/扫描/精修共用)
# ---------------------------------------------------------------------------
def evaluate_design_with_shell(x, params, return_solver=False, device=None):
    if stop_optimization.is_set():
        raise StopOptimizationException("用户中止")
    solver = None
    grid = None
    try:
        n = 5
        upper = x[:n]
        lower = x[n:2 * n]
        span = x[10]
        lerx = [params.get('lerx_strength', 0.05), params.get('lerx_start', 0.2),
                span, params.get('sweep_deg', 45.0), params.get('dihedral_deg', 0.0)]
        shell_params = None
        if params.get('enable_shell') and len(x) >= N_RIGID + N_SHELL:
            sv = x[N_RIGID:N_RIGID + N_SHELL]
            sp = ViscousShellParams()
            (sp.thickness_le, sp.thickness_te, sp.mu0, sp.mu_inf,
             sp.lambda_, sp.power_index, sp.tau_y) = sv
            if params.get('shell_params'):
                sp.penalty_stiffness = params['shell_params'].penalty_stiffness
            shell_params = sp

        n_i, n_j, max_iter = grid_config[params['grid_level']]
        try:
            grid = create_airfoil_grid(upper, lower, lerx, params['ref_length'],
                                       n_i, n_j)
        except Exception as e:
            params.get('log_callback', print)("网格生成失败: %s" % e)
            if return_solver:
                return np.inf, None, None
            return np.inf

        solver = MultiPhysicsSolver(
            grid, params['Mach'], params['altitude'], params['alpha'],
            use_real_gas=params.get('use_real_gas', True),
            use_thermal=params.get('use_thermal', True),
            shell_params=shell_params,
            device=device or params.get('device', 'cpu'),
            thermal_bc_type=params.get('thermal_bc_type', 'isothermal'),
            wall_temperature=params.get('wall_temperature'))
        solver.solve(max_iter=max_iter, report_freq=500,
                     callback=params.get('callback'))
        cl, cd = solver.get_forces()
        obj = -cl / (cd + 1e-12)
        cb = params.get('callback')
        if cb:
            cb(100, "Eval: L/D=%.3f" % (-obj))
        if return_solver:
            return obj, solver, grid
        return obj
    except StopOptimizationException:
        raise
    except Exception as e:
        params.get('log_callback', print)("评估失败: %s" % e)
        if return_solver:
            return np.inf, None, None
        return np.inf
    finally:
        if not return_solver:
            del solver, grid
            free_cuda_cache()
            gc.collect()


def evaluate_full_metrics(x, params):
    """带完整指标的评估 (升阻比/热流/壁温/耗时), 供 GUI 展示与报告。"""
    t0 = time.time()
    obj, solver, grid = evaluate_design_with_shell(x, params, return_solver=True)
    if not np.isfinite(obj) or solver is None:
        return {"success": False, "L/D": 0.0, "time": time.time() - t0}
    cl, cd = solver.get_forces()
    metrics = {
        "success": True,
        "L/D": cl / (cd + 1e-12),
        "cl": cl, "cd": cd,
        "time": time.time() - t0,
        "conv_history": list(solver.conv_history),
    }
    if solver.thermal and solver.thermal_T is not None:
        q = solver.compute_heat_flux()
        metrics["max_heat_flux"] = float(q.max())
        metrics["total_heat"] = float(q.sum())
        metrics["max_wall_temp"] = float(solver.thermal_T[:, 0].max())
    else:
        metrics["max_heat_flux"] = 0.0
        metrics["total_heat"] = 0.0
        metrics["max_wall_temp"] = 0.0
    del solver, grid
    free_cuda_cache()
    gc.collect()
    return metrics


# ---------------------------------------------------------------------------
# 多设备并行评估器
# ---------------------------------------------------------------------------
class ParallelEvaluator(object):
    """设备池轮转: 每次 map 把候选个体均衡派发到 GPU/CPU。"""

    def __init__(self, devices=None):
        self.devices = devices if devices is not None else \
            device_pool("auto", include_cpu=True)
        self.lock = threading.Lock()
        self.next_idx = 0

    def _next_device(self):
        with self.lock:
            dev = self.devices[self.next_idx % len(self.devices)]
            self.next_idx += 1
        return dev

    def map(self, func, xs, base_params):
        """并行评估, 保持输入顺序返回结果列表。"""
        n_dev = len(self.devices)
        if n_dev <= 1:
            return [func(x, base_params) for x in xs]
        chunks = [(x, self._next_device()) for x in xs]

        def run(item):
            x, dev = item
            p = dict(base_params)
            p['device'] = dev
            return func(x, p)

        with ThreadPoolExecutor(max_workers=n_dev) as pool:
            results = list(pool.map(run, chunks))
        return results

    def describe(self):
        return ", ".join(self.devices)


# ---------------------------------------------------------------------------
# 代理模型 (RBF)
# ---------------------------------------------------------------------------
def _fit_rbf(X, y):
    try:
        from scipy.interpolate import RBFInterpolator
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if X.ndim != 2 or len(X) < 3 or len(X) != len(y):
            return None
        return RBFInterpolator(X, y, kernel="thin_plate_spline", smoothing=1e-3)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 优化器
# ---------------------------------------------------------------------------
class HypersonicOptimizer(object):
    """差分进化 (current-to-best/1 + bin) + 代理辅助 + 两阶段壳层精修。"""

    def __init__(self, params):
        self.params = params
        self.checkpoint_dir = params.get('checkpoint_dir', './opt_checkpoints')
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        self.callback = params.get('callback')
        self.log = params.get('log_callback', print)
        self.best_history_callback = None
        self.evaluator = ParallelEvaluator(params.get('devices'))

        n = 5
        self.bounds_rigid = [(0.05, 0.2)] * n + [(-0.2, -0.05)] * n + [(1, 8)]
        self.x0_rigid = np.array([0.1] * n + [-0.1] * n + [3.0])
        self.enable_shell = params.get('enable_shell', False)
        if self.enable_shell:
            if params.get('shell_params'):
                sp = params['shell_params']
                self.x0_shell = np.array([sp.thickness_le, sp.thickness_te, sp.mu0,
                                          sp.mu_inf, sp.lambda_, sp.power_index, sp.tau_y])
            else:
                self.x0_shell = np.array([0.02, 0.01, 1000, 0.001, 0.1, 0.8, 10])
            self.bounds_shell = [(0.005, 0.1), (0.0, 0.05), (100, 10000),
                                 (0.0001, 0.01), (0.01, 1.0), (0.3, 1.0), (0, 100)]
            self.bounds = self.bounds_rigid + self.bounds_shell
            self.x0 = np.hstack([self.x0_rigid, self.x0_shell])
        else:
            self.bounds = self.bounds_rigid
            self.x0 = self.x0_rigid

        self.surrogate_X = []
        self.surrogate_y = []
        self.surrogate_model = None
        self.min_samples_for_surrogate = 20
        self.max_surrogate_samples = 150
        self.best_x = None
        self.best_obj = np.inf
        self.best_history = []

    # -- 回调 ------------------------------------------------------------
    def set_best_callback(self, cb):
        self.best_history_callback = cb

    def reset_surrogate(self):
        self.surrogate_X = []
        self.surrogate_y = []
        self.surrogate_model = None

    def _true_eval(self, x):
        return evaluate_design_with_shell(x, self.params)

    @staticmethod
    def _in_bounds(x, bounds):
        return all(b[0] <= xi <= b[1] for xi, b in zip(x, bounds))

    def _clip(self, x, bounds):
        return np.array([np.clip(xi, b[0], b[1]) for xi, b in zip(x, bounds)])

    def evaluate(self, x):
        """带代理修正的单点评估: 先真值, 同时喂代理档案。"""
        obj = self._true_eval(x)
        self._archive(np.asarray(x, dtype=float), obj)
        if np.isfinite(obj) and (self.best_obj is None or obj < self.best_obj):
            self.best_obj = obj
            self.best_x = np.asarray(x, dtype=float).copy()
            if self.best_history_callback:
                self.best_history_callback(-obj, self.best_x)
        return obj

    def _archive(self, x, obj):
        if not np.isfinite(obj):
            return
        self.surrogate_X.append(x.copy())
        self.surrogate_y.append(obj)
        if len(self.surrogate_X) > self.max_surrogate_samples:
            self.surrogate_X.pop(0)
            self.surrogate_y.pop(0)
        if len(self.surrogate_X) >= self.min_samples_for_surrogate and \
           len(self.surrogate_X) % 10 == 0:
            self._update_surrogate()

    def _update_surrogate(self):
        # 仅使用当前设计维度的样本 (刚体/壳层两阶段维度不同, 混用会让 RBF 失效)
        dim = len(self.bounds)
        X = [x for x in self.surrogate_X if len(x) == dim]
        y = [v for x, v in zip(self.surrogate_X, self.surrogate_y) if len(x) == dim]
        if len(X) < self.min_samples_for_surrogate:
            self.surrogate_model = None
            return
        self.surrogate_model = _fit_rbf(X[-self.max_surrogate_samples:],
                                        y[-self.max_surrogate_samples:])

    def _surrogate_best(self, bounds, n_samples=400, rng=None):
        """代理全局极小值粗搜索 (供 DE 引导)。"""
        if self.surrogate_model is None:
            return None
        rng = rng or np.random.default_rng()
        lo = np.array([b[0] for b in bounds])
        hi = np.array([b[1] for b in bounds])
        cand = lo + (hi - lo) * rng.random((n_samples, len(bounds)))
        try:
            pred = self.surrogate_model(cand)
        except Exception:
            return None
        pred = np.where(np.isfinite(pred), pred, np.inf)
        return cand[int(np.argmin(pred))]

    # -- 断点 ------------------------------------------------------------
    def save_checkpoint(self, filepath):
        data = {
            'surrogate_X': np.array(self.surrogate_X) if self.surrogate_X
            else np.empty((0, len(self.bounds))),
            'surrogate_y': np.array(self.surrogate_y),
            'best_x': self.best_x if self.best_x is not None else np.empty(0),
            'best_obj': self.best_obj,
            'best_history': np.array(self.best_history) if self.best_history
            else np.empty((0,)),
            'bounds_rigid': np.array(self.bounds_rigid),
            'bounds_shell': np.array(self.bounds_shell)
            if self.enable_shell else np.empty((0, 2)),
            'x0_rigid': self.x0_rigid,
            'x0_shell': self.x0_shell if self.enable_shell else np.empty(0),
        }
        tmp = filepath + ".tmp"
        with open(tmp, "wb") as f:
            np.savez_compressed(f, **data)
        os.replace(tmp, filepath)

    def load_checkpoint(self, filepath):
        data = np.load(filepath, allow_pickle=True)
        self.surrogate_X = [x for x in data['surrogate_X']] \
            if data['surrogate_X'].size else []
        self.surrogate_y = [float(v) for v in data['surrogate_y']] \
            if data['surrogate_y'].size else []
        self.best_x = data['best_x'] if data['best_x'].size else None
        self.best_obj = float(data['best_obj'])
        self.best_history = [float(v) for v in data['best_history']] \
            if data['best_history'].size else []
        self.bounds_rigid = [tuple(map(float, b)) for b in data['bounds_rigid']]
        if data['bounds_shell'].size:
            self.enable_shell = True
            self.bounds_shell = [tuple(map(float, b)) for b in data['bounds_shell']]
            self.bounds = self.bounds_rigid + self.bounds_shell
            self.x0_shell = data['x0_shell']
            self.x0 = np.hstack([self.x0_rigid, self.x0_shell])
        else:
            self.bounds = self.bounds_rigid
            self.x0 = self.x0_rigid
        self._update_surrogate()

    # -- 并行 DE ----------------------------------------------------------
    def _parallel_objectives(self, population, progress_cb=None):
        def eval_one(x, p=None):
            # p 由 ParallelEvaluator 按设备池派发 (含 device 覆盖), 必须透传
            return evaluate_design_with_shell(x, p if p is not None else self.params)

        # 集群模式: torchrun 启动时自动切换跨节点并行
        if torch.distributed.is_available() and \
           torch.distributed.is_initialized():
            from . import distributed as dd
            objs = dd.distributed_eval_population(np.asarray(population, dtype=float),
                                                  eval_one)
            for x, o in zip(population, objs):
                self._archive(np.asarray(x, dtype=float), o)
            return objs

        objs = self.evaluator.map(eval_one, list(population), self.params)
        for i, (x, o) in enumerate(zip(population, objs)):
            self._archive(np.asarray(x, dtype=float), o)
            if progress_cb:
                progress_cb(i + 1, len(population))
        return np.asarray(objs)

    def _de_optimize(self, bounds, max_gen, popsize, tag):
        """核心 DE 循环 (并行批评估 + 代理引导)。"""
        rng = np.random.default_rng()
        dim = len(bounds)
        lo = np.array([b[0] for b in bounds])
        hi = np.array([b[1] for b in bounds])
        popsize = max(2 * (dim + 1), int(popsize))

        pop = lo + (hi - lo) * rng.random((popsize, dim))
        fit = np.full(popsize, np.inf)
        # 种子: 现有最优 / x0 / 代理极值
        if self.best_x is not None and len(self.best_x) == dim:
            pop[0] = self._clip(self.best_x, bounds)
        elif self.x0 is not None and len(self.x0) == dim:
            pop[0] = self._clip(self.x0, bounds)
        sb = self._surrogate_best(bounds, rng=rng)
        if sb is not None:
            pop[1] = self._clip(sb, bounds)

        F_lo, F_hi = 0.4, 0.9
        stall = 0
        for gen in range(max_gen):
            if stop_optimization.is_set():
                raise StopOptimizationException("用户中止")
            F = F_lo + (F_hi - F_lo) * rng.random()
            CR = 0.9 if dim >= 10 else 0.7
            best_idx = int(np.argmin(fit)) if np.isfinite(fit).any() else \
                int(rng.integers(popsize))
            sb = self._surrogate_best(bounds, n_samples=200, rng=rng)

            # 变异: current-to-best/1
            idxs = np.arange(popsize)
            mutants = np.empty_like(pop)
            for i in range(popsize):
                r = rng.choice(idxs[idxs != i], 3, replace=False)
                mutated = pop[i] + F * (pop[best_idx] - pop[i]) + \
                    F * (pop[r[0]] - pop[r[1]])
                if sb is not None and rng.random() < 0.1:
                    mutated = mutated + 0.1 * F * (sb - pop[i])
                cross = rng.random(dim) < CR
                jr = rng.integers(dim)
                cross[jr] = True
                mutants[i] = np.where(cross, mutated, pop[i])
            mutants = self._clip(mutants, bounds)

            trial_objs = self._parallel_objectives(
                mutants, progress_cb=lambda done, total:
                self.callback((gen + done / total) / max_gen * 100,
                              "[%s] 代 %d/%d 评估 %d/%d" % (tag, gen + 1, max_gen,
                                                            done, total))
                if self.callback else None)

            improved = trial_objs < fit
            pop[improved] = mutants[improved]
            fit[improved] = trial_objs[improved]

            gen_best = int(np.argmin(fit))
            if np.isfinite(fit[gen_best]) and fit[gen_best] < self.best_obj:
                self.best_obj = float(fit[gen_best])
                self.best_x = pop[gen_best].copy()
                self.best_history.append(self.best_obj)
                if self.best_history_callback:
                    self.best_history_callback(-self.best_obj, self.best_x)
                stall = 0
            else:
                stall += 1

            self.log("[%s] 代 %d/%d best L/D=%.3f (全局 %.3f, 设备: %s)"
                     % (tag, gen + 1, max_gen, -fit[gen_best], -self.best_obj,
                        self.evaluator.describe()))
            if self.params.get('checkpoint_every_gen', True) and \
               (gen + 1) % max(1, self.params.get('checkpoint_freq', 5)) == 0:
                self.save_checkpoint(os.path.join(self.checkpoint_dir, "latest.npz"))
            if stall >= 30:
                self.log("连续 30 代无改进, 触发种群重启注入")
                n_re = max(2, popsize // 4)
                pop[gen_best] = pop[gen_best]  # 保最优
                rest = np.setdiff1d(np.arange(popsize), [gen_best])
                refill = rest[rng.permutation(len(rest))][:n_re]
                pop[refill] = lo + (hi - lo) * rng.random((len(refill), dim))
                fit[refill] = np.inf
                stall = 0
        return pop[int(np.argmin(fit))], float(np.min(fit))

    # -- 主入口 ------------------------------------------------------------
    def optimize(self):
        try:
            max_iter_gen = int(self.params.get('max_generations', 50))
            popsize = int(self.params.get('popsize', 20))

            if self.enable_shell:
                # 阶段一: 固定壳层, 优化刚体外形
                fixed_shell = self.x0_shell.copy()
                if self.best_x is not None and len(self.best_x) >= N_RIGID + N_SHELL:
                    fixed_shell = self.best_x[N_RIGID:].copy()

                def rigid_eval(x):
                    return evaluate_design_with_shell(
                        np.hstack([x, fixed_shell]), self.params)

                # 并行 DE 内部直接用 _parallel_objectives, 此处替换参数维度
                saved_enable = self.params.get('enable_shell', False)
                self.params['enable_shell'] = False
                try:
                    best_x_rigid, _ = self._de_optimize(
                        self.bounds_rigid, max_iter_gen, popsize, "刚体")
                finally:
                    self.params['enable_shell'] = saved_enable
                best_x = np.hstack([best_x_rigid, fixed_shell])

                # 阶段二: L-BFGS-B 壳层精修 (固定刚体)
                self.log("进入壳层参数精修 (L-BFGS-B)...")
                try:
                    from scipy.optimize import minimize

                    def shell_eval(xs):
                        if stop_optimization.is_set():
                            raise StopOptimizationException("用户中止")
                        return evaluate_design_with_shell(
                            np.hstack([best_x_rigid, xs]), self.params)

                    res = minimize(shell_eval, fixed_shell,
                                   bounds=self.bounds_shell, method="L-BFGS-B",
                                   options={"maxiter": 40})
                    if np.isfinite(res.fun) and res.fun < self.best_obj:
                        best_x = np.hstack([best_x_rigid, res.x])
                        self.best_obj = float(res.fun)
                        self.best_x = best_x
                except StopOptimizationException:
                    raise
                except Exception as e:
                    self.log("壳层精修失败 (保留刚体最优): %s" % e)
                    best_x = np.hstack([best_x_rigid, fixed_shell])
                self.best_x = best_x
            else:
                self._de_optimize(
                    self.bounds_rigid, max_iter_gen, popsize, "外形")
        except StopOptimizationException:
            self.log("优化已被用户中止, 返回当前最优")
        free_cuda_cache()
        return self.best_x, self.best_obj


# ---------------------------------------------------------------------------
# 设计空间扫描 (GUI 灵敏度分析用, 也可 CLI 调用)
# ---------------------------------------------------------------------------
def scan_geometry_sweep(params, n_samples=30):
    """一维扫描翼型厚度参数, 返回 (扫描数组, 升阻比数组)。"""
    rng = np.random.default_rng(42)
    bounds = [(0.05, 0.2)] * 5 + [(-0.2, -0.05)] * 5 + [(1, 8)]
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    base = np.array(params.get('x0', [0.1] * 10 + [3.0]), dtype=float)
    span_vals = np.linspace(1.0, 8.0, n_samples)
    ld_vals = np.empty(n_samples)
    evaluator = ParallelEvaluator(params.get('devices'))
    xs = []
    for sv in span_vals:
        x = base.copy()
        x[10] = sv
        xs.append(np.clip(x, lo, hi))

    def eval_one(x, p):
        obj = evaluate_design_with_shell(x, p)
        return -obj if np.isfinite(obj) else 0.0

    results = evaluator.map(eval_one, xs, params)
    ld_vals = np.asarray(results)
    return span_vals, ld_vals
