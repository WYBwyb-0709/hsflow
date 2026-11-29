# -*- coding: utf-8 -*-
"""
多物理场 CFD 求解器: HLLC 通量 + SSP-RK3 + 真实气体 + 粘性 + 壳层热传导耦合。

CPU/GPU 周期优化:
  * 全部算子为 torch 向量化实现, CUDA 多卡可用 (单卡求解 + 多卡并行评估/集群);
  * 残差缓冲区预分配复用, 消除每步 allocator 开销;
  * 壳层热传导由逐点 Python Thomas 循环改为跨壁面节点批量求解 (快 ~1000 倍);
  * TF32 (Ampere+)/cudnn benchmark 自动启用; inference_mode 兜底;
  * 可选 torch.compile (torch>=2.0 且非 Win7)。
"""
import math
import threading

import numpy as np
import torch

from .gas import (GAMMA, R, PRANDTL, SUTHERLAND_C1, SUTHERLAND_S,
                  atmosphere, real_gas_e_torch, real_gas_cp_torch,
                  real_gas_cv_torch, real_gas_gamma_torch,
                  real_gas_rho_torch, real_gas_T_from_e_torch,
                  real_gas_T_from_p_rho_torch)
from .device import enable_gpu_tunings

# ---------------------------------------------------------------------------
# 全局停止事件 (GUI/CLI 共享)
# ---------------------------------------------------------------------------
stop_optimization = threading.Event()


class StopOptimizationException(Exception):
    pass


class ViscousShellParams(object):
    """粘性壳层 (剪切变稀 + 屈服) 参数。"""

    def __init__(self):
        self.thickness_le = 0.02
        self.thickness_te = 0.01
        self.mu0 = 1000.0
        self.mu_inf = 0.001
        self.lambda_ = 0.1
        self.power_index = 0.8
        self.tau_y = 10.0
        self.penalty_stiffness = 1e8
        self.wall_rho = 2000.0
        self.wall_cp = 500.0
        self.wall_k = 15.0

    def cross_viscosity(self, gamma_dot):
        if isinstance(gamma_dot, torch.Tensor):
            mu = self.mu_inf + (self.mu0 - self.mu_inf) / \
                (1 + (self.lambda_ * gamma_dot) ** self.power_index)
            tau = mu * gamma_dot
            return torch.where(
                tau < self.tau_y,
                torch.full_like(mu, 1e6),
                mu)
        gamma_dot = np.asarray(gamma_dot)
        mu = self.mu_inf + (self.mu0 - self.mu_inf) / \
            (1 + (self.lambda_ * gamma_dot) ** self.power_index)
        tau = mu * gamma_dot
        return np.where(tau < self.tau_y, 1e6, mu)

    def thickness_at(self, s):
        return self.thickness_le + s * (self.thickness_te - self.thickness_le)


class MultiPhysicsSolver(object):
    """原始类名 MultiPhysicsSolverGPU 的优化版, 保留旧名别名。"""

    @staticmethod
    def _one_sided_coefs(h0, h1):
        """非均匀网格单侧二阶差分系数 (h0 内侧间距, h1 更内层间距)。"""
        tiny = 1e-10
        h0s = torch.where(h0.abs() < tiny, torch.full_like(h0, tiny), h0)
        h1s = torch.where(h1.abs() < tiny, torch.full_like(h1, tiny), h1)
        c0 = -(2 * h0s + h1s) / (h0s * (h0s + h1s) + 1e-12)
        c1 = (h0s + h1s) / (h0s * h1s + 1e-12)
        c2 = -h0s / (h1s * (h0s + h1s) + 1e-12)
        return c0, c1, c2

    def __init__(self, grid, Mach, altitude, alpha, use_real_gas=True,
                 use_thermal=True, shell_params=None, device="cpu",
                 thermal_bc_type="isothermal", wall_temperature=None,
                 use_tf32=True, compile=False):
        self.grid = grid
        self.Mach = float(Mach)
        self.alpha = float(alpha)
        self.altitude = float(altitude)
        self.use_real_gas = bool(use_real_gas)
        self.use_thermal = bool(use_thermal)
        self.thermal_bc_type = thermal_bc_type
        self.device = torch.device(device)
        enable_gpu_tunings(str(self.device)) if (use_tf32 and
                                                 self.device.type == "cuda") else None

        self.P_inf, self.T_inf, self.rho_inf = atmosphere(altitude)
        self.u_inf = self.Mach * math.sqrt(GAMMA * R * self.T_inf)
        self.u_inf_rot = self.u_inf * math.cos(self.alpha)
        self.v_inf_rot = self.u_inf * math.sin(self.alpha)
        self.a_inf = math.sqrt(GAMMA * self.P_inf / self.rho_inf)

        dev = self.device
        f32 = torch.float32
        self.n_i, self.n_j = grid.n_i, grid.n_j

        def t(arr):
            return torch.tensor(np.ascontiguousarray(arr), dtype=f32, device=dev)

        self.cell_vol = t(grid.cell_vol)
        self.face_area = t(grid.face_area)
        self.face_normal = t(grid.face_normal)
        self.cell_centers = t(grid.cell_centers)
        self.face_centers = t(grid.face_centers)
        self.wall_distance = t(grid.wall_distance)
        self.wall_normal = t(grid.wall_normal)

        # 几何系数预计算 (只依赖网格): 体积倒数 + 内点/边界差分系数
        ivol = 1.0 / self.cell_vol
        self._inv_cell_vol = torch.where(torch.isfinite(ivol), ivol,
                                         torch.zeros_like(ivol))
        cc = self.cell_centers
        dx_mid = cc[2:, :, 0] - cc[:-2, :, 0]
        dy_mid = cc[:, 2:, 1] - cc[:, :-2, 1]
        tiny = 1e-10
        self._inv_dx_mid = 1.0 / torch.where(dx_mid.abs() < tiny,
                                             torch.full_like(dx_mid, tiny), dx_mid)
        self._inv_dy_mid = 1.0 / torch.where(dy_mid.abs() < tiny,
                                             torch.full_like(dy_mid, tiny), dy_mid)
        self._gbc_xi0 = self._one_sided_coefs(cc[1, :, 0] - cc[0, :, 0],
                                              cc[2, :, 0] - cc[1, :, 0])
        self._gbc_xi1 = self._one_sided_coefs(cc[-1, :, 0] - cc[-2, :, 0],
                                              cc[-2, :, 0] - cc[-3, :, 0])
        self._gbc_et0 = self._one_sided_coefs(cc[:, 1, 1] - cc[:, 0, 1],
                                              cc[:, 2, 1] - cc[:, 1, 1])
        self._gbc_et1 = self._one_sided_coefs(cc[:, -1, 1] - cc[:, -2, 1],
                                              cc[:, -2, 1] - cc[:, -3, 1])

        if getattr(grid, "wall_arc_length", None) is not None:
            self.s_wall = t(grid.wall_arc_length)
        else:
            self.s_wall = torch.linspace(0, 1, self.n_j - 1, device=dev)
        self.s_field = self.s_wall.unsqueeze(0).expand(self.n_i - 1, -1)

        # 远场守恒量 (预计算一次)
        if self.use_real_gas:
            e_inf = real_gas_e_torch(torch.tensor(self.T_inf, device=dev))
            q3 = self.rho_inf * (e_inf + 0.5 * self.u_inf ** 2)
        else:
            q3 = self.P_inf / (GAMMA - 1) + 0.5 * self.rho_inf * self.u_inf ** 2
        self.register_buffer_Q_inf([self.rho_inf,
                                    self.rho_inf * self.u_inf_rot,
                                    self.rho_inf * self.v_inf_rot, q3])

        self.Q = torch.zeros((self.n_i - 1, self.n_j - 1, 4), dtype=f32, device=dev)
        self.Q[..., 0] = self.rho_inf
        self.Q[..., 1] = self.rho_inf * self.u_inf_rot
        self.Q[..., 2] = self.rho_inf * self.v_inf_rot
        self.Q[..., 3] = q3

        self.shell_params = shell_params
        self.thermal = use_thermal
        if self.thermal:
            n_thick = 10
            self.thermal_dx = self.wall_distance[0, :] / (n_thick - 1)
            wall_rho = shell_params.wall_rho if shell_params is not None else 2000.0
            wall_cp = shell_params.wall_cp if shell_params is not None else 500.0
            wall_k = shell_params.wall_k if shell_params is not None else 15.0
            self.thermal_alpha = wall_k / (wall_rho * wall_cp)
            if wall_temperature is None:
                T_total = self.T_inf * (1 + (GAMMA - 1) / 2 * self.Mach ** 2)
                wall_temp = T_total
            else:
                wall_temp = wall_temperature
            self.thermal_T = (torch.ones((self.n_j - 1, n_thick),
                                         dtype=f32, device=dev) * wall_temp)
        else:
            self.thermal_T = None

        # 残差缓冲区复用 (消除每步分配)
        self._residual = torch.zeros_like(self.Q)
        self._Q0 = torch.empty_like(self.Q)
        self._sqrt_vol = torch.sqrt(self.cell_vol)
        self._zeros_j = torch.zeros(self.n_j - 1, dtype=f32, device=dev)
        self._no_grad_ctx = (torch.inference_mode if hasattr(torch, "inference_mode")
                             else torch.no_grad)
        self.use_compile = bool(compile)
        self._compiled_residual = None

        self.iter = 0
        self.conv_history = []
        self.cfl = 0.8

    # torch<=1.10 兼容的寄存器 (avoid nn.Module 开销, 用普通属性)
    def register_buffer_Q_inf(self, values):
        self.Q_inf = torch.tensor(values, dtype=torch.float32,
                                  device=self.device)

    # ------------------------------------------------------------------
    # 状态量恢复
    # ------------------------------------------------------------------
    def primitive(self, Q):
        rho = Q[..., 0]
        u = Q[..., 1] / rho
        v = Q[..., 2] / rho
        E = Q[..., 3] / rho
        e = E - 0.5 * (u * u + v * v)

        if self.use_real_gas:
            T = real_gas_T_from_e_torch(e)
            gamma = real_gas_gamma_torch(T)
            p = (gamma - 1) * rho * e
        else:
            p = (GAMMA - 1) * rho * e
            T = p / (rho * R)
            gamma = GAMMA
        a = torch.sqrt(gamma * p / rho)
        return rho, u, v, p, T, a

    # ------------------------------------------------------------------
    # 梯度 (中心 + 单侧二阶)
    # ------------------------------------------------------------------
    def compute_gradients(self, field):
        grad_x = torch.empty_like(field)
        grad_y = torch.empty_like(field)

        grad_x[1:-1, :] = (field[2:, :] - field[:-2, :]) * self._inv_dx_mid
        c0, c1, c2 = self._gbc_xi0
        grad_x[0, :] = c0 * field[0, :] + c1 * field[1, :] + c2 * field[2, :]
        c0, c1, c2 = self._gbc_xi1
        grad_x[-1, :] = c0 * field[-1, :] + c1 * field[-2, :] + c2 * field[-3, :]

        grad_y[:, 1:-1] = (field[:, 2:] - field[:, :-2]) * self._inv_dy_mid
        c0, c1, c2 = self._gbc_et0
        grad_y[:, 0] = c0 * field[:, 0] + c1 * field[:, 1] + c2 * field[:, 2]
        c0, c1, c2 = self._gbc_et1
        grad_y[:, -1] = c0 * field[:, -1] + c1 * field[:, -2] + c2 * field[:, -3]
        return grad_x, grad_y

    def viscosity_torch(self, T):
        return SUTHERLAND_C1 * T ** 1.5 / (T + SUTHERLAND_S)

    def thermal_conductivity_torch(self, T):
        if self.use_real_gas:
            cp = real_gas_cp_torch(T)
        else:
            cp = GAMMA * R / (GAMMA - 1)
        return self.viscosity_torch(T) * cp / PRANDTL

    # ------------------------------------------------------------------
    # 通量
    # ------------------------------------------------------------------
    def compute_viscous_flux(self, Q_avg, grad_u, grad_v, grad_T, normal, mu_avg,
                             u_face=None, v_face=None):
        _, u, v, _, T, _ = self.primitive(Q_avg)
        if u_face is not None:
            u = u_face
        if v_face is not None:
            v = v_face
        nx, ny = normal[..., 0], normal[..., 1]
        div = grad_u[0] + grad_v[1]
        tau_xx = 2 * mu_avg * grad_u[0] - (2.0 / 3) * mu_avg * div
        tau_xy = mu_avg * (grad_u[1] + grad_v[0])
        tau_yy = 2 * mu_avg * grad_v[1] - (2.0 / 3) * mu_avg * div
        k = self.thermal_conductivity_torch(T)
        qx = -k * grad_T[0]
        qy = -k * grad_T[1]
        F = torch.zeros_like(Q_avg)
        F[..., 1] = tau_xx * nx + tau_xy * ny
        F[..., 2] = tau_xy * nx + tau_yy * ny
        F[..., 3] = ((u * tau_xx + v * tau_xy) * nx +
                     (u * tau_xy + v * tau_yy) * ny + (qx * nx + qy * ny))
        return F

    def compute_flux_hllc(self, QL, QR, normal):
        nx, ny = normal[..., 0], normal[..., 1]
        rhoL, uL, vL, pL, TL, aL = self.primitive(QL)
        rhoR, uR, vR, pR, TR, aR = self.primitive(QR)
        unL = uL * nx + vL * ny
        unR = uR * nx + vR * ny
        utL = -uL * ny + vL * nx
        utR = -uR * ny + vR * nx

        SL = torch.min(unL, unR) - torch.max(aL, aR)
        SR = torch.max(unL, unR) + torch.max(aL, aR)
        SM = (pR - pL + rhoL * unL * (SL - unL) - rhoR * unR * (SR - unR)) / (
            rhoL * (SL - unL) - rhoR * (SR - unR) + 1e-12)
        p_star = pL + rhoL * (unL - SL) * (unL - SM)
        rhoL_star = rhoL * (SL - unL) / ((SL - SM) + 1e-12)
        rhoR_star = rhoR * (SR - unR) / ((SR - SM) + 1e-12)
        uL_star = SM * nx - utL * ny
        vL_star = SM * ny + utL * nx
        uR_star = SM * nx - utR * ny
        vR_star = SM * ny + utR * nx

        def flux(Q, u, v, p):
            Fn = u * nx + v * ny
            F = torch.stack([Q[..., 0] * Fn,
                             Q[..., 1] * Fn + p * nx,
                             Q[..., 2] * Fn + p * ny,
                             (Q[..., 3] + p) * Fn], dim=-1)
            return F

        FL = flux(QL, uL, vL, pL)
        FR = flux(QR, uR, vR, pR)
        mask_L = SL >= 0
        mask_R = SR <= 0
        mask_mid = ~(mask_L | mask_R)
        F = torch.where(mask_L.unsqueeze(-1), FL,
                        torch.where(mask_R.unsqueeze(-1), FR,
                                    torch.zeros_like(QL)))

        # 无条件计算星区状态 (避免 .any() 造成的 host-device 同步, GPU 更快)
        if self.use_real_gas:
            T_star_L = real_gas_T_from_p_rho_torch(p_star, rhoL_star)
            T_star_R = real_gas_T_from_p_rho_torch(p_star, rhoR_star)
            eL_star = real_gas_e_torch(T_star_L)
            eR_star = real_gas_e_torch(T_star_R)
        else:
            gammaL = aL ** 2 * rhoL / (pL + 1e-12)
            gammaR = aR ** 2 * rhoR / (pR + 1e-12)
            gamma_star = 0.5 * (gammaL + gammaR)
            eL_star = p_star / (rhoL_star * (gamma_star - 1) + 1e-12)
            eR_star = p_star / (rhoR_star * (gamma_star - 1) + 1e-12)

        QL_star = torch.stack([rhoL_star, rhoL_star * uL_star, rhoL_star * vL_star,
                               rhoL_star * (0.5 * (SM ** 2 + utL ** 2) + eL_star)], dim=-1)
        QR_star = torch.stack([rhoR_star, rhoR_star * uR_star, rhoR_star * vR_star,
                               rhoR_star * (0.5 * (SM ** 2 + utR ** 2) + eR_star)], dim=-1)
        FL_star = flux(QL_star, uL_star, vL_star, p_star)
        FR_star = flux(QR_star, uR_star, vR_star, p_star)
        F = torch.where((mask_mid & (SM >= 0)).unsqueeze(-1), FL_star, F)
        F = torch.where((mask_mid & (SM < 0)).unsqueeze(-1), FR_star, F)
        return F

    # ------------------------------------------------------------------
    # 残差 (缓冲复用)
    # ------------------------------------------------------------------
    def compute_residual(self):
        Q = self.Q
        residual = self._residual
        residual.zero_()
        ivol = self._inv_cell_vol

        rho, u, v, p, T, a = self.primitive(Q)
        du_dx, du_dy = self.compute_gradients(u)
        dv_dx, dv_dy = self.compute_gradients(v)
        dT_dx, dT_dy = self.compute_gradients(T)
        mu = self.viscosity_torch(T)

        # i 方向内部面
        QL, QR = Q[:-1, :, :], Q[1:, :, :]
        normal = self.face_normal[1, :-1, :, :]
        area = self.face_area[1, :-1, :]
        flux = self.compute_flux_hllc(QL, QR, normal)
        flux = flux + self.compute_viscous_flux(
            (QL + QR) / 2,
            ((du_dx[:-1, :] + du_dx[1:, :]) / 2, (du_dy[:-1, :] + du_dy[1:, :]) / 2),
            ((dv_dx[:-1, :] + dv_dx[1:, :]) / 2, (dv_dy[:-1, :] + dv_dy[1:, :]) / 2),
            ((dT_dx[:-1, :] + dT_dx[1:, :]) / 2, (dT_dy[:-1, :] + dT_dy[1:, :]) / 2),
            normal, (mu[:-1, :] + mu[1:, :]) / 2)
        flux = flux * area.unsqueeze(-1)
        residual[:-1, :, :] -= flux * ivol[:-1, :].unsqueeze(-1)
        residual[1:, :, :] += flux * ivol[1:, :].unsqueeze(-1)

        # j 方向内部面
        QL, QR = Q[:, :-1, :], Q[:, 1:, :]
        normal = self.face_normal[2, :, :-1, :]
        area = self.face_area[2, :, :-1]
        flux = self.compute_flux_hllc(QL, QR, normal)
        flux = flux + self.compute_viscous_flux(
            (QL + QR) / 2,
            ((du_dx[:, :-1] + du_dx[:, 1:]) / 2, (du_dy[:, :-1] + du_dy[:, 1:]) / 2),
            ((dv_dx[:, :-1] + dv_dx[:, 1:]) / 2, (dv_dy[:, :-1] + dv_dy[:, 1:]) / 2),
            ((dT_dx[:, :-1] + dT_dx[:, 1:]) / 2, (dT_dy[:, :-1] + dT_dy[:, 1:]) / 2),
            normal, (mu[:, :-1] + mu[:, 1:]) / 2)
        flux = flux * area.unsqueeze(-1)
        residual[:, :-1, :] -= flux * ivol[:, :-1].unsqueeze(-1)
        residual[:, 1:, :] += flux * ivol[:, 1:].unsqueeze(-1)

        # 周期边界 (尾缘接缝)
        if self.n_j > 2:
            QL, QR = Q[:, -1, :], Q[:, 0, :]
            normal = -self.face_normal[2, :, -1, :]
            area = self.face_area[2, :, -1]
            flux = self.compute_flux_hllc(QL, QR, normal)
            flux = flux + self.compute_viscous_flux(
                (QL + QR) / 2,
                ((du_dx[:, -1] + du_dx[:, 0]) / 2, (du_dy[:, -1] + du_dy[:, 0]) / 2),
                ((dv_dx[:, -1] + dv_dx[:, 0]) / 2, (dv_dy[:, -1] + dv_dy[:, 0]) / 2),
                ((dT_dx[:, -1] + dT_dx[:, 0]) / 2, (dT_dy[:, -1] + dT_dy[:, 0]) / 2),
                normal, (mu[:, -1] + mu[:, 0]) / 2)
            flux = flux * area.unsqueeze(-1)
            residual[:, -1, :] -= flux * ivol[:, -1].unsqueeze(-1)
            residual[:, 0, :] += flux * ivol[:, 0].unsqueeze(-1)

        # 壁面边界 (第一行单元的左侧面)
        _, u1, v1, p1, T1, _ = self.primitive(Q[0, :, :])
        if self.thermal and self.thermal_T is not None:
            if self.thermal_bc_type == "adiabatic":
                T_wall_bc = T1
            else:
                T_wall_bc = self.thermal_T[:, 0]
        else:
            T_wall_bc = torch.full_like(T1, self.T_inf)

        nx_w = self.wall_normal[0, :, 0]
        ny_w = self.wall_normal[0, :, 1]
        d_wall = self.wall_distance[0, :]

        if self.use_real_gas:
            rho_ghost = real_gas_rho_torch(p1, T_wall_bc)
            e_ghost = real_gas_e_torch(T_wall_bc)
        else:
            rho_ghost = p1 / (R * T_wall_bc)
            e_ghost = R * T_wall_bc / (GAMMA - 1)
        u_ghost, v_ghost = -u1, -v1
        Q_wall_R = torch.stack([rho_ghost,
                                rho_ghost * u_ghost,
                                rho_ghost * v_ghost,
                                rho_ghost * e_ghost + 0.5 * rho_ghost * (u_ghost ** 2 + v_ghost ** 2)], dim=-1)

        normal_w = self.face_normal[3, 0, :, :]
        area_w = self.face_area[3, 0, :, :]
        flux_inv_w = self.compute_flux_hllc(Q[0, :, :], Q_wall_R, normal_w)

        dT_dn = (T1 - T_wall_bc) / d_wall
        flux_vis_w = self.compute_viscous_flux(
            Q[0, :, :],
            (du_dx[0, :], du_dy[0, :]),
            (dv_dx[0, :], dv_dy[0, :]),
            (dT_dn * nx_w, dT_dn * ny_w),
            normal_w,
            self._wall_viscosity(T_wall_bc, d_wall, du_dx, du_dy, dv_dx, dv_dy),
            u_face=self._zeros_j, v_face=self._zeros_j)
        flux_w = (flux_inv_w + flux_vis_w) * area_w.unsqueeze(-1)
        residual[0, :, :] -= flux_w * ivol[0, :].unsqueeze(-1)

        # 远场边界 (最后一行单元的右侧面)
        Q_inf_exp = self.Q_inf.unsqueeze(0).expand_as(Q[-1, :, :])
        residual[-1, :, :] -= (self.compute_flux_hllc(Q[-1, :, :], Q_inf_exp,
                                                      self.face_normal[1, -1, :, :]) *
                               self.face_area[1, -1, :, :].unsqueeze(-1) *
                               ivol[-1, :].unsqueeze(-1))
        return residual

    def _wall_viscosity(self, T_wall_bc, d_wall, du_dx, du_dy, dv_dx, dv_dy):
        mu_w = self.viscosity_torch(T_wall_bc)
        if self.shell_params is not None:
            gamma_dot_w = torch.sqrt(du_dx[0, :] ** 2 + du_dy[0, :] ** 2 +
                                     dv_dx[0, :] ** 2 + dv_dy[0, :] ** 2)
            shell_mu_w = self.shell_params.cross_viscosity(gamma_dot_w)
            local_thick_w = self.shell_params.thickness_at(self.s_wall)
            mu_w = torch.where(d_wall < local_thick_w, shell_mu_w, mu_w)
        return mu_w

    def compute_heat_flux(self):
        if not self.thermal or self.thermal_T is None or self.n_i - 1 < 3:
            return torch.zeros(self.n_j - 1, device=self.device)
        if self.thermal_bc_type == "adiabatic":
            return torch.zeros(self.n_j - 1, device=self.device)
        T_wall = self.thermal_T[:, 0]
        _, _, _, _, T1, _ = self.primitive(self.Q[0, :, :])
        d0 = self.wall_distance[0, :]
        return self.thermal_conductivity_torch(T_wall) * (T_wall - T1) / d0

    # ------------------------------------------------------------------
    # RK3 时间推进
    # ------------------------------------------------------------------
    def _residual_step(self):
        if self._compiled_residual is not None:
            return self._compiled_residual()
        return self.compute_residual()

    def rk3_step(self, dt):
        """SSP-RK3, 全程原地更新 (零额外分配)。"""
        with self._no_grad_ctx():
            Q0 = self._Q0
            Q0.copy_(self.Q)
            # 阶段 1: Q1 = Q0 + dt*R(Q0)
            self.Q.add_(self._residual_step(), alpha=dt)
            # 阶段 2: Q2 = 0.75*Q0 + 0.25*(Q1 + dt*R(Q1))
            self.Q.add_(self._residual_step(), alpha=dt)
            self.Q.mul_(0.25).add_(Q0, alpha=0.75)
            # 阶段 3: Q3 = 1/3*Q0 + 2/3*(Q2 + dt*R(Q2))
            self.Q.add_(self._residual_step(), alpha=dt)
            self.Q.mul_(2.0 / 3.0).add_(Q0, alpha=1.0 / 3.0)
            # 密度/能量防护
            self.Q[..., 0].clamp_(min=1e-9)
            self.Q[..., 3].clamp_(min=1e-9)

    def compute_timestep(self):
        with self._no_grad_ctx():
            _, u, v, _, _, a = self.primitive(self.Q)
            speed = torch.sqrt(u ** 2 + v ** 2) + a
            return float(torch.min(self.cfl * self._sqrt_vol / speed))

    # ------------------------------------------------------------------
    # 壳层热传导: 批量隐式 Thomas (跨全部壁面节点并行)
    # ------------------------------------------------------------------
    def _thermal_step(self, dt):
        T = self.thermal_T
        beta = self.thermal_alpha * dt / (self.thermal_dx ** 2 + 1e-12)  # (n_wall,)
        n_wall, n_thick = T.shape
        n_int = n_thick - 2
        if n_int <= 0:
            return

        ones = torch.ones((n_wall, n_int), device=T.device, dtype=T.dtype)
        a = ones * (1.0 + 2.0 * beta.unsqueeze(-1))
        bl = -beta.unsqueeze(-1).expand(n_wall, n_int)
        cu = -beta.unsqueeze(-1).expand(n_wall, n_int)
        d = T[:, 1:-1].clone()

        if self.thermal_bc_type == "isothermal":
            d[:, 0] = d[:, 0] + beta * T[:, 0]
        else:  # 绝热: T0 = T1
            a[:, 0] = 1.0 + beta
            bl[:, 0] = 0.0
            cu[:, 0] = -beta
        # 后缘绝热
        a[:, -1] = 1.0 + beta
        cu[:, -1] = 0.0

        # 批量 Thomas 前代 (k 循环仅 n_int=8 次, 内部对 n_wall 全并行)
        cp = torch.empty_like(cu)
        dp = torch.empty_like(d)
        cp[:, 0] = cu[:, 0] / a[:, 0]
        dp[:, 0] = d[:, 0] / a[:, 0]
        for k in range(1, n_int):
            denom = a[:, k] - bl[:, k] * cp[:, k - 1]
            cp[:, k] = cu[:, k] / denom
            dp[:, k] = (d[:, k] - bl[:, k] * dp[:, k - 1]) / denom
        x = torch.empty_like(d)
        x[:, -1] = dp[:, -1]
        for k in range(n_int - 2, -1, -1):
            x[:, k] = dp[:, k] - cp[:, k] * x[:, k + 1]

        T_new = T.clone()
        T_new[:, 1:-1] = x
        if self.thermal_bc_type == "adiabatic":
            T_new[:, 0] = T_new[:, 1]
        else:
            T_new[:, 0] = T[:, 0]
        T_new[:, -1] = T_new[:, -2]
        self.thermal_T = T_new

    # ------------------------------------------------------------------
    # 主循环
    # ------------------------------------------------------------------
    def solve(self, max_iter=3000, report_freq=100, callback=None, log=print):
        if self.use_compile and self._compiled_residual is None:
            try:
                if hasattr(torch, "compile") and self.device.type == "cuda":
                    self._compiled_residual = torch.compile(self.compute_residual)
                    log("torch.compile 已启用 (残差内核)")
            except Exception as e:
                log("torch.compile 不可用, 使用 eager: %s" % e)
        nan_check_freq = max(1, min(report_freq, 20))
        for it in range(max_iter):
            if stop_optimization.is_set():
                raise StopOptimizationException("用户中止")
            self.iter = it
            dt = self.compute_timestep()
            self.rk3_step(dt)
            if self.thermal and self.thermal_T is not None:
                self._thermal_step(dt)
            # NaN 检查降频 (每次检查都会 host-device 同步, GPU 上开销明显)
            if it % nan_check_freq == 0 and bool(torch.isnan(self.Q).any()):
                raise RuntimeError("NaN detected")

            if it % report_freq == 0:
                with self._no_grad_ctx():
                    res_norm = float(torch.norm(self._residual_step()))
                self.conv_history.append(res_norm)
                log("Iter %d, res=%.4e, dt=%.2e" % (it, res_norm, dt))
                if callback:
                    callback(it / max_iter * 100,
                             "Iter %d/%d, res=%.4e" % (it, max_iter, res_norm))
                if res_norm < 1e-6:
                    break
                self.cfl = min(1.2, self.cfl * 1.02)

    def get_forces(self):
        with self._no_grad_ctx():
            _, u, v, p, T, _ = self.primitive(self.Q[0, :, :])
            nx, ny = self.face_normal[3, 0, :, 0], self.face_normal[3, 0, :, 1]
            face_len = self.face_area[3, 0, :]
            dFx_p = -p * nx * face_len
            dFy_p = -p * ny * face_len
            d_wall = self.wall_distance[0, :]
            tx, ty = -ny, nx
            du_dn = u / d_wall
            dv_dn = v / d_wall
            du_t_dn = du_dn * tx + dv_dn * ty
            tau_w = self.viscosity_torch(T) * du_t_dn
            dFx = dFx_p + tau_w * tx * face_len
            dFy = dFy_p + tau_w * ty * face_len
            lift = float(torch.sum(dFy * math.cos(self.alpha) - dFx * math.sin(self.alpha)))
            drag = float(torch.sum(dFx * math.cos(self.alpha) + dFy * math.sin(self.alpha)))
            q_inf = 0.5 * self.rho_inf * self.u_inf ** 2
            ref = self.grid.ref_length
            return lift / (q_inf * ref), drag / (q_inf * ref)


# 兼容旧名
MultiPhysicsSolverGPU = MultiPhysicsSolver
