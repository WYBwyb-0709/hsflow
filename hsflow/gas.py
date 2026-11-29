# -*- coding: utf-8 -*-
"""
气体热力学: 标准大气 + Sutherland 粘性 + 多项式真实气体模型。
numpy 与 torch 双实现, 数值行为与原版保持一致。
"""
import numpy as np
import torch

GAMMA = 1.4
R = 287.05
PRANDTL = 0.72
SUTHERLAND_C1 = 1.458e-6
SUTHERLAND_S = 110.4

# 真实气体 cp(T) 多项式系数 (逐段理想气体的工程近似)
RG_A0 = 1000.0
RG_A1 = 0.2
RG_A2 = -5e-5
RG_A3 = 1e-8

T_MIN, T_MAX = 100.0, 5000.0


# ---------------------------------------------------------------------------
# 标准大气 (支持标量与 numpy 数组)
# ---------------------------------------------------------------------------
def atmosphere(H):
    H = np.asarray(H, dtype=np.float64)
    scalar = H.ndim == 0
    H = np.atleast_1d(H)
    T = np.empty_like(H)
    P = np.empty_like(H)
    trop = H <= 11000.0
    T_trop = 288.15 - 0.0065 * H[trop]
    T[trop] = T_trop
    P[trop] = 101325.0 * (T_trop / 288.15) ** (9.80665 / (R * 0.0065))
    T[~trop] = 216.65
    P[~trop] = 22632.0 * np.exp(-9.80665 * (H[~trop] - 11000.0) / (R * 216.65))
    rho = P / (R * T)
    if scalar:
        return float(P[0]), float(T[0]), float(rho[0])
    return P, T, rho


def viscosity(T):
    return SUTHERLAND_C1 * T ** 1.5 / (T + SUTHERLAND_S)


def thermal_conductivity(T, use_real_gas=False):
    cp = real_gas_cp(T) if use_real_gas else GAMMA * R / (GAMMA - 1)
    return viscosity(T) * cp / PRANDTL


# ---------------------------------------------------------------------------
# 真实气体 (numpy 版)
# ---------------------------------------------------------------------------
def real_gas_cp(T):
    return RG_A0 + RG_A1 * T + RG_A2 * T ** 2 + RG_A3 * T ** 3


def real_gas_cv(T):
    return real_gas_cp(T) - R


def real_gas_e(T):
    return RG_A0 * T + RG_A1 / 2 * T ** 2 + RG_A2 / 3 * T ** 3 + RG_A3 / 4 * T ** 4


def real_gas_gamma(T):
    return real_gas_cp(T) / real_gas_cv(T)


# ---------------------------------------------------------------------------
# 真实气体 (torch 版, 可在 GPU 上全张量运算)
# ---------------------------------------------------------------------------
def real_gas_cp_torch(T):
    return RG_A0 + RG_A1 * T + RG_A2 * T ** 2 + RG_A3 * T ** 3


def real_gas_cv_torch(T):
    return real_gas_cp_torch(T) - R


def real_gas_e_torch(T):
    return RG_A0 * T + RG_A1 / 2 * T ** 2 + RG_A2 / 3 * T ** 3 + RG_A3 / 4 * T ** 4


def real_gas_gamma_torch(T):
    return real_gas_cp_torch(T) / real_gas_cv_torch(T)


def real_gas_rho_torch(p, T):
    e = real_gas_e_torch(T)
    gamma = real_gas_gamma_torch(T)
    return p / ((gamma - 1) * e + 1e-12)


def _clamp_T(t, like):
    return torch.clamp(t, T_MIN, T_MAX)


def real_gas_T_from_e_torch(e, max_iter=120, tol=1e-8):
    """由内能解温度: 阻尼 Newton + 二分兜底 (向量化)。

    收敛判断每 10 次迭代才做一次 host 同步, GPU 上避免逐迭代 stall。
    """
    T = _clamp_T(e / (GAMMA * R / (GAMMA - 1)), e)
    best_T = T.clone()
    best_res = torch.full_like(e, float("inf"))
    chk = 10 if e.device.type == "cuda" else 1  # CPU 同步免费, GPU 降频
    for k in range(max_iter):
        cv = real_gas_cv_torch(T)
        residual = real_gas_e_torch(T) - e
        abs_res = torch.abs(residual)
        mask = abs_res < best_res
        best_res = torch.where(mask, abs_res, best_res)
        best_T = torch.where(mask, T, best_T)
        if k % chk == 0 and float(best_res.max()) < tol:
            break
        T_new = _clamp_T(T - 0.5 * residual / (cv + 1e-12), e)
        # 逐元素阻尼: 若步后误差变大则取半步 (避免全局同步)
        step_err = torch.abs(real_gas_e_torch(T_new) - e)
        T = torch.where(step_err > abs_res, 0.5 * (T + T_new), T_new)
    if float(torch.abs(real_gas_e_torch(best_T) - e).max()) > 1e-6:
        T_low = torch.full_like(e, T_MIN)
        T_high = torch.full_like(e, T_MAX)
        for _ in range(60):  # 2^-60*(4000K) 已远低于容差
            T_mid = 0.5 * (T_low + T_high)
            over = real_gas_e_torch(T_mid) > e
            T_high = torch.where(over, T_mid, T_high)
            T_low = torch.where(over, T_low, T_mid)
        T = torch.where(best_res < 1e-4, best_T, 0.5 * (T_low + T_high))
    else:
        T = best_T
    return T


def real_gas_T_from_p_rho_torch(p, rho, max_iter=150, tol=1e-8):
    """由 (p, rho) 解温度: f(T)=(gamma-1)*rho*e(T)-p=0, Newton+二分兜底。"""
    T = _clamp_T(p / (rho * R), p)
    best_T = T.clone()
    best_res = torch.full_like(p, float("inf"))
    chk = 10 if p.device.type == "cuda" else 1  # CPU 同步免费, GPU 降频
    for k in range(max_iter):
        cp = real_gas_cp_torch(T)
        cv = real_gas_cv_torch(T)
        gamma = cp / cv
        e = real_gas_e_torch(T)
        f = (gamma - 1) * rho * e - p
        abs_f = torch.abs(f)
        mask = abs_f < best_res
        best_res = torch.where(mask, abs_f, best_res)
        best_T = torch.where(mask, T, best_T)
        if k % chk == 0 and float(best_res.max()) < tol:
            break
        cp_dT = RG_A1 + 2 * RG_A2 * T + 3 * RG_A3 * T ** 2
        dgamma_dT = -R * cp_dT / (cv ** 2)
        df_dT = rho * ((gamma - 1) * cv + e * dgamma_dT)
        T_new = _clamp_T(T - 0.5 * f / (df_dT + 1e-12), p)
        # 逐元素阻尼 (无全局同步)
        step_err = torch.abs(real_gas_e_torch(T_new) - e)
        T = torch.where(step_err > abs_f, 0.5 * (T + T_new), T_new)
    # 绝大多数元素已收敛: 只有未收敛的少数点才走二分兜底
    if not bool((best_res >= 1e-4).any()):
        return best_T
    T_low = torch.full_like(p, T_MIN)
    T_high = torch.full_like(p, T_MAX)
    for _ in range(60):
        T_mid = 0.5 * (T_low + T_high)
        f_mid = (real_gas_gamma_torch(T_mid) - 1) * rho * real_gas_e_torch(T_mid) - p
        over = f_mid > 0
        T_high = torch.where(over, T_mid, T_high)
        T_low = torch.where(over, T_low, T_mid)
    return torch.where(best_res < 1e-4, best_T, 0.5 * (T_low + T_high))
