# -*- coding: utf-8 -*-
"""核心模块冒烟测试: 网格/求解器/优化器/几何。Windows/Linux 通用, 无 GPU 也可运行。"""
import os
import sys
import tempfile
import unittest

import numpy as np

# 允许直接从项目根目录运行测试
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestGrid(unittest.TestCase):
    """网格生成单元测试。"""

    def test_cst_airfoil(self):
        from hsflow.grid import CSTAirfoil
        cst = CSTAirfoil(n_coeff=5, n_pts=50)
        x, yu, yl = cst.get_airfoil([0.05, 0.1, -0.02, 0.0, 0.0],
                                     [-0.05, -0.1, 0.02, 0.0, 0.0], scale=1.0)
        self.assertEqual(len(x), 50)
        self.assertEqual(x[0], 0.0)
        self.assertEqual(x[-1], 1.0)
        self.assertTrue(np.all(yu >= 0))
        self.assertTrue(np.all(yl <= 0))

    def test_add_lerx(self):
        from hsflow.grid import add_lerx_to_airfoil
        x = np.array([0.0, 0.1, 0.2, 0.3])
        y = np.zeros_like(x)
        lerx = [0.05, 0.2, 1.0]
        y_out = add_lerx_to_airfoil(x, y, lerx, ref_length=1.0)
        self.assertTrue(np.any(y_out < 0))  # LERX 应产生负偏移

    def test_elliptic_grid(self):
        from hsflow.grid import EllipticGrid
        x_wall = np.linspace(0, 1, 40)
        y_wall = np.sin(np.linspace(0, 2 * np.pi, 40)) * 0.05
        grid = EllipticGrid(20, 40, x_wall, y_wall)
        X, Y = grid.generate(max_iter=200, verbose=False)
        self.assertEqual(X.shape, (20, 40))
        self.assertGreaterEqual(grid.quality_metrics["min_volume"], 0)
        self.assertLess(grid.quality_metrics["max_angle_deviation"], 45.0)


class TestGas(unittest.TestCase):
    """气体热力学单元测试。"""

    def test_atmosphere(self):
        from hsflow.gas import atmosphere
        P, T, rho = atmosphere(30000.0)
        self.assertGreater(P, 0)
        self.assertGreater(T, 0)
        self.assertGreater(rho, 0)
        # 标量输入
        P2, T2, rho2 = atmosphere(0.0)
        self.assertIsInstance(P2, float)

    def test_viscosity(self):
        from hsflow.gas import viscosity
        v = viscosity(300.0)
        self.assertGreater(v, 0)
        self.assertLess(v, 0.01)

    def test_real_gas_cp(self):
        import torch
        from hsflow.gas import real_gas_cp_torch, real_gas_cv_torch
        T = torch.tensor([300.0, 1000.0, 5000.0])
        cp = real_gas_cp_torch(T)
        cv = real_gas_cv_torch(T)
        self.assertEqual(cp.shape, (3,))
        self.assertTrue(torch.all(cp > 0))
        self.assertTrue(torch.all(cv > 0))

    def test_T_from_e_inverse(self):
        import torch
        from hsflow.gas import real_gas_e_torch, real_gas_T_from_e_torch
        T_true = torch.tensor([300.0, 1000.0, 3000.0])
        e = real_gas_e_torch(T_true)
        T_calc = real_gas_T_from_e_torch(e)
        self.assertTrue(torch.allclose(T_calc, T_true, atol=1.0))


class TestSolver(unittest.TestCase):
    """CFD 求解器单元测试。"""

    def test_solver_init(self):
        from hsflow.grid import EllipticGrid
        from hsflow.solver import MultiPhysicsSolver
        x_wall = np.linspace(0, 1, 30)
        y_wall = np.sin(np.linspace(0, 2 * np.pi, 30)) * 0.05
        grid = EllipticGrid(12, 30, x_wall, y_wall)
        grid.generate(max_iter=100, verbose=False)
        solver = MultiPhysicsSolver(
            grid, Mach=4.0, altitude=30000.0, alpha=3.0,
            use_real_gas=False, use_thermal=False, device="cpu")
        self.assertEqual(solver.n_i, 12)
        self.assertEqual(solver.Mach, 4.0)

    def test_solver_forward(self):
        from hsflow.grid import EllipticGrid
        from hsflow.solver import MultiPhysicsSolver
        x_wall = np.linspace(0, 1, 30)
        y_wall = np.sin(np.linspace(0, 2 * np.pi, 30)) * 0.05
        grid = EllipticGrid(12, 30, x_wall, y_wall)
        grid.generate(max_iter=100, verbose=False)
        solver = MultiPhysicsSolver(
            grid, Mach=4.0, altitude=30000.0, alpha=3.0,
            use_real_gas=False, use_thermal=False, device="cpu")
        solver.solve(max_iter=50, report_freq=10, callback=None)
        cl, cd = solver.get_forces()
        self.assertTrue(np.isfinite(cl))
        self.assertTrue(np.isfinite(cd))
        self.assertGreater(cd, 0)  # 阻力应为正

    def test_solver_thermal(self):
        from hsflow.grid import EllipticGrid
        from hsflow.solver import MultiPhysicsSolver
        x_wall = np.linspace(0, 1, 25)
        y_wall = np.sin(np.linspace(0, 2 * np.pi, 25)) * 0.05
        grid = EllipticGrid(10, 25, x_wall, y_wall)
        grid.generate(max_iter=80, verbose=False)
        solver = MultiPhysicsSolver(
            grid, Mach=6.0, altitude=30000.0, alpha=3.0,
            use_real_gas=False, use_thermal=True, device="cpu",
            thermal_bc_type="isothermal", wall_temperature=800.0)
        solver.solve(max_iter=30, report_freq=10)
        q = solver.compute_heat_flux()
        self.assertEqual(q.shape[0], 24)


class TestGeometry(unittest.TestCase):
    """三维几何与 STL 导出单元测试。"""

    def test_build_vehicle(self):
        from hsflow.geometry import build_3d_vehicle
        opt_vars = [0.1] * 10 + [3.0]
        params = {"ref_length": 1.0, "sweep_deg": 45.0, "dihedral_deg": 0.0}
        lerx = [0.05, 0.2, 3.0, 45.0, 0.0]
        verts, faces = build_3d_vehicle(opt_vars, params, lerx, resolution="coarse")
        self.assertTrue(len(verts) > 0)
        self.assertTrue(len(faces) > 0)
        self.assertEqual(verts.shape[1], 3)
        self.assertEqual(faces.shape[1], 3)

    def test_export_binary_stl(self):
        from hsflow.geometry import build_3d_vehicle, export_stl
        import tempfile
        opt_vars = [0.1] * 10 + [3.0]
        params = {"ref_length": 1.0, "sweep_deg": 45.0}
        lerx = [0.05, 0.2, 3.0, 45.0, 0.0]
        verts, faces = build_3d_vehicle(opt_vars, params, lerx)
        with tempfile.NamedTemporaryFile(suffix=".stl", delete=False) as f:
            path = f.name
        try:
            export_stl(verts, faces, path, binary=True)
            self.assertTrue(os.path.exists(path))
            # 二进制 STL 头部 80 字节 + 4 字节计数器 + 每个面 50 字节
            size = os.path.getsize(path)
            expected_min = 84 + len(faces) * 50
            self.assertGreaterEqual(size, expected_min)
        finally:
            os.unlink(path)


class TestOptimizer(unittest.TestCase):
    """优化器单元测试。"""

    def test_evaluator_map_single_device(self):
        from hsflow.optimizer import ParallelEvaluator
        ev = ParallelEvaluator(devices=["cpu"])
        results = ev.map(lambda x, p: x[0] * 2, [[1], [2], [3]], {})
        self.assertEqual(results, [2, 4, 6])

    def test_optimizer_init(self):
        from hsflow.optimizer import HypersonicOptimizer
        params = {"device": "cpu", "checkpoint_dir": tempfile.gettempdir()}
        opt = HypersonicOptimizer(params)
        self.assertEqual(opt.bounds_rigid,
                         [(0.05, 0.2)] * 5 + [(-0.2, -0.05)] * 5 + [(1, 8)])
        self.assertIsNotNone(opt.x0_rigid)

    def test_checkpoint_roundtrip(self):
        from hsflow.optimizer import HypersonicOptimizer
        import tempfile
        params = {"device": "cpu", "checkpoint_dir": tempfile.gettempdir()}
        opt = HypersonicOptimizer(params)
        opt.best_x = np.array([0.1] * 10 + [3.0])
        opt.best_obj = -5.0
        opt.best_history = [-3.0, -4.0, -5.0]
        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
            path = f.name
        try:
            opt.save_checkpoint(path)
            opt2 = HypersonicOptimizer(params)
            opt2.load_checkpoint(path)
            np.testing.assert_array_almost_equal(opt2.best_x, opt.best_x)
            self.assertAlmostEqual(opt2.best_obj, opt.best_obj)
            self.assertEqual(opt2.best_history, opt.best_history)
        finally:
            os.unlink(path)


class TestRender(unittest.TestCase):
    """渲染模块单元测试。"""

    def test_colormap(self):
        from hsflow.render import colormap
        field = np.random.rand(32, 32)
        rgb = colormap(field, name="jet")
        self.assertEqual(rgb.shape, (32, 32, 3))
        self.assertTrue(rgb.dtype == np.uint8)

    def test_render_stl_cpu(self):
        from hsflow.render import render_stl_cpu
        from hsflow.geometry import build_3d_vehicle
        opt_vars = [0.1] * 10 + [3.0]
        params = {"ref_length": 1.0, "sweep_deg": 45.0}
        lerx = [0.05, 0.2, 3.0, 45.0, 0.0]
        verts, faces = build_3d_vehicle(opt_vars, params, lerx, resolution="coarse")
        img = render_stl_cpu(verts, faces, width=128, height=96)
        self.assertEqual(img.shape, (96, 128, 3))


class TestCLI(unittest.TestCase):
    """CLI 模块导入测试。"""

    def test_cli_import(self):
        import hsflow.cli_main as cli
        self.assertTrue(hasattr(cli, "main"))
        self.assertTrue(hasattr(cli, "cmd_probe"))

    def test_gui_import(self):
        import hsflow.gui_main as gui
        self.assertTrue(hasattr(gui, "main"))


if __name__ == "__main__":
    unittest.main()
