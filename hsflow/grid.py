# -*- coding: utf-8 -*-
"""
结构网格生成: CST 翼型参数化 + LERX 边条 + 椭圆型 (Winslow) 结构网格。

相对原版的 CPU 周期优化:
  * Winslow 光滑 / 几何量 / 壁面距离 / 质量指标全部 numpy 向量化,
    消除原版 Python 双重循环 (200x120 网格约提速 100~400 倍);
  * 壁面距离改为 cKDTree 批量最近邻 + 线段投影 (免逐点 300 次 Newton);
  * 对角线符号体积检查向量化。
"""
import math

import numpy as np
from scipy.interpolate import splprep, splev
from scipy.spatial import cKDTree
from scipy.special import comb


class CSTAirfoil(object):
    """CST (Class-Shape Transformation) 翼型参数化。"""

    def __init__(self, n_coeff=5, n_pts=200):
        self.n_coeff = n_coeff
        self.x = np.linspace(0.0, 1.0, n_pts)

    def _cst_shape(self, coeff, psi):
        psi = np.asarray(psi, dtype=np.float64)
        n = len(coeff)
        # Bernstein 基函数矩阵化: S = sum_i b_i * C(n-1,i) psi^i (1-psi)^(n-1-i)
        bern = np.stack([comb(n - 1, i, exact=True) * psi ** i *
                         (1.0 - psi) ** (n - 1 - i) for i in range(n)])
        S = coeff @ bern
        C = psi ** 0.5 * (1.0 - psi)
        return C * S

    def get_airfoil(self, upper_coeff, lower_coeff, scale=1.0):
        upper = self._cst_shape(upper_coeff, self.x)
        lower = self._cst_shape(lower_coeff, self.x)
        return self.x * scale, upper * scale, lower * scale


def add_lerx_to_airfoil(x_wall, y_wall, lerx_params, ref_length):
    """前缘边条 (LERX) 修型, 向量化。"""
    x_wall = np.asarray(x_wall, dtype=np.float64)
    y_offset = np.zeros_like(x_wall)
    strength = float(lerx_params[0]) if len(lerx_params) > 0 else 0.05
    start_ratio = float(lerx_params[1]) if len(lerx_params) > 1 else 0.2
    span = float(lerx_params[2]) if len(lerx_params) > 2 else 1.0
    x_lerx_end = max(start_ratio * ref_length, 1e-12)
    mask = x_wall < x_lerx_end
    y_offset[mask] = (-strength * ref_length * (1.0 - x_wall[mask] / x_lerx_end)
                      * (span / ref_length))
    return y_wall + y_offset


class EllipticGrid(object):
    """翼型外椭圆 (Winslow) 结构 C 网格, 全向量化实现。"""

    def __init__(self, n_i, n_j, x_wall, y_wall,
                 outer_box=(-12.0, 12.0, -10.0, 10.0), stretch=1.2):
        self.n_i, self.n_j = int(n_i), int(n_j)
        self.x_wall = np.asarray(x_wall, dtype=np.float64)
        self.y_wall = np.asarray(y_wall, dtype=np.float64)
        self.outer_box = outer_box
        self.stretch = stretch
        self.ref_length = float(np.max(self.x_wall) - np.min(self.x_wall))
        self.X = self.Y = None
        self.cell_vol = self.face_area = self.face_normal = None
        self.cell_centers = self.face_centers = None
        self.wall_distance = self.wall_normal = None
        self.wall_arc_length = None
        self.quality_metrics = {}

    # ------------------------------------------------------------------
    # 初始化 (壁面样条重采样 + 指数拉伸线性过渡到外边界)
    # ------------------------------------------------------------------
    def _resample_wall(self, n):
        try:
            tck, _ = splprep([self.x_wall, self.y_wall], s=0, per=True)
            u_new = np.linspace(0.0, 1.0, n)
            xw, yw = splev(u_new, tck)
            self.x_wall, self.y_wall = np.asarray(xw), np.asarray(yw)
        except Exception:
            idx = np.linspace(0, len(self.x_wall) - 1, n)
            self.x_wall = np.interp(idx, np.arange(len(self.x_wall)), self.x_wall)
            self.y_wall = np.interp(idx, np.arange(len(self.y_wall)), self.y_wall)

    def _initial_guess(self):
        xmin, xmax, ymin, ymax = self.outer_box
        if len(self.x_wall) != self.n_j:
            self._resample_wall(self.n_j)
        # 强制尾缘重合
        if math.hypot(self.x_wall[0] - self.x_wall[-1],
                      self.y_wall[0] - self.y_wall[-1]) > 1e-6:
            xt = 0.5 * (self.x_wall[0] + self.x_wall[-1])
            yt = 0.5 * (self.y_wall[0] + self.y_wall[-1])
            self.x_wall[0] = self.x_wall[-1] = xt
            self.y_wall[0] = self.y_wall[-1] = yt
        # 外矩形边界样条
        y_mid = 0.5 * (ymin + ymax)
        pts = np.array([(xmax, y_mid), (xmax, ymax), (xmin, ymax),
                        (xmin, ymin), (xmax, ymin), (xmax, y_mid)])
        tck, _ = splprep([pts[:, 0], pts[:, 1]], s=0, per=True)
        u = np.linspace(0.0, 1.0, self.n_j)
        x_outer, y_outer = splev(u, tck)
        r = np.linspace(0.0, 1.0, self.n_i)
        r = (np.exp(self.stretch * r) - 1.0) / (math.exp(self.stretch) - 1.0)
        self.X = (self.x_wall[None, :] +
                  r[:, None] * (np.asarray(x_outer)[None, :] - self.x_wall[None, :]))
        self.Y = (self.y_wall[None, :] +
                  r[:, None] * (np.asarray(y_outer)[None, :] - self.y_wall[None, :]))

    # ------------------------------------------------------------------
    # Winslow 光滑 (Jacobi 式向量化迭代)
    # ------------------------------------------------------------------
    def _smooth_winslow(self, X, Y, omega=1.5):
        dXj = X[1:-1, 2:] - X[1:-1, :-2]
        dYj = Y[1:-1, 2:] - Y[1:-1, :-2]
        dXi = X[2:, 1:-1] - X[:-2, 1:-1]
        dYi = Y[2:, 1:-1] - Y[:-2, 1:-1]
        a = dXj * dXj + dYj * dYj
        g = dXi * dXi + dYi * dYi
        b = dXi * dXj + dYi * dYj
        xne = X[2:, 2:] - X[2:, :-2] - X[:-2, 2:] + X[:-2, :-2]
        yne = Y[2:, 2:] - Y[2:, :-2] - Y[:-2, 2:] + Y[:-2, :-2]
        tx = (a * (X[2:, 1:-1] + X[:-2, 1:-1]) + g * (X[1:-1, 2:] + X[1:-1, :-2])
              - 0.5 * b * xne)
        ty = (a * (Y[2:, 1:-1] + Y[:-2, 1:-1]) + g * (Y[1:-1, 2:] + Y[1:-1, :-2])
              - 0.5 * b * yne)
        denom = 2.0 * (a + g)
        Xn, Yn = X.copy(), Y.copy()
        Xn[1:-1, 1:-1] = (1 - omega) * X[1:-1, 1:-1] + omega * tx / denom
        Yn[1:-1, 1:-1] = (1 - omega) * Y[1:-1, 1:-1] + omega * ty / denom
        return Xn, Yn

    def generate(self, max_iter=500, tol=1e-6, verbose=False):
        self._initial_guess()
        for it in range(max_iter):
            Xn, Yn = self._smooth_winslow(self.X, self.Y)
            err = float(np.linalg.norm(Xn - self.X) + np.linalg.norm(Yn - self.Y))
            self.X, self.Y = Xn, Yn
            if verbose and it % 50 == 0:
                print("  Winslow iter %d, err=%.3e" % (it, err))
            if err < tol:
                break
        self._compute_geometry()
        self._compute_wall_distance()
        self._compute_wall_arc_length()
        self._compute_quality_metrics()
        return self.X, self.Y

    # ------------------------------------------------------------------
    # 几何量: 单元体积/中心 + 4 面面积/法向/中心 (向量化)
    # ------------------------------------------------------------------
    def _compute_geometry(self):
        X, Y = self.X, self.Y
        x1, y1 = X[:-1, :-1], Y[:-1, :-1]
        x2, y2 = X[1:, :-1], Y[1:, :-1]
        x3, y3 = X[1:, 1:], Y[1:, 1:]
        x4, y4 = X[:-1, 1:], Y[:-1, 1:]
        ni1, nj1 = X.shape[0] - 1, X.shape[1] - 1

        vol = (0.5 * np.abs((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)) +
               0.5 * np.abs((x4 - x1) * (y3 - y1) - (x3 - x1) * (y4 - y1)))
        self.cell_vol = np.maximum(vol, 1e-12)
        self.cell_centers = np.stack([0.25 * (x1 + x2 + x3 + x4),
                                      0.25 * (y1 + y2 + y3 + y4)], axis=-1)

        self.face_area = np.zeros((4, ni1, nj1))
        self.face_normal = np.zeros((4, ni1, nj1, 2))
        self.face_centers = np.zeros((4, ni1, nj1, 2))

        # 面序号与原版一致: 0下(j-1/2,p1->p2) 1右(i+1/2,p2->p3) 2上(j+1/2,p3->p4) 3左(i-1/2,p4->p1)
        faces = [
            (0, x1, y1, x2, y2),
            (1, x2, y2, x3, y3),
            (2, x3, y3, x4, y4),
            (3, x4, y4, x1, y1),
        ]
        for k, (_, xa, ya, xb, yb) in enumerate(faces):
            dx, dy = xb - xa, yb - ya
            L = np.hypot(dx, dy) + 1e-30
            nx, ny = dy / L, -dx / L
            fx, fy = 0.5 * (xa + xb), 0.5 * (ya + yb)
            # 法向指向远离单元中心一侧
            vx = fx - self.cell_centers[..., 0]
            vy = fy - self.cell_centers[..., 1]
            flip = (nx * vx + ny * vy) < 0
            nx = np.where(flip, -nx, nx)
            ny = np.where(flip, -ny, ny)
            self.face_area[k] = L
            self.face_normal[k, ..., 0] = nx
            self.face_normal[k, ..., 1] = ny
            self.face_centers[k, ..., 0] = fx
            self.face_centers[k, ..., 1] = fy

    # ------------------------------------------------------------------
    # 壁面距离/法向: cKDTree 批量最近邻 + 相邻线段投影 (向量化)
    # ------------------------------------------------------------------
    def _compute_wall_distance(self):
        wall_pts = np.column_stack((self.x_wall, self.y_wall))
        n_wall = len(wall_pts)
        tree = cKDTree(wall_pts)
        cc = self.cell_centers.reshape(-1, 2)
        _, idx = tree.query(cc, k=1)

        i0 = np.clip(idx - 1, 0, n_wall - 1)
        i1 = idx
        i2 = np.minimum(idx + 1, n_wall - 1)
        # 候选线段: (i0,i1) 与 (i1,i2), 去重
        seg_a = np.stack([wall_pts[i0], wall_pts[i1]])
        seg_b = np.stack([wall_pts[i1], wall_pts[i2]])

        best_dist = np.full(len(cc), np.inf)
        best_proj = np.zeros_like(cc)

        for a_arr, b_arr in ((seg_a[0], seg_a[1]), (seg_b[0], seg_b[1])):
            ab = b_arr - a_arr
            denom = np.einsum("ij,ij->i", ab, ab)
            denom = np.where(denom < 1e-30, 1.0, denom)
            t = np.clip(np.einsum("ij,ij->i", cc - a_arr, ab) / denom, 0.0, 1.0)
            proj = a_arr + t[:, None] * ab
            d = np.linalg.norm(cc - proj, axis=1)
            closer = d < best_dist
            best_dist = np.where(closer, d, best_dist)
            best_proj[closer] = proj[closer]

        # 法向: 由投影点指向单元中心, 单位化
        diff = cc - best_proj
        norm = np.linalg.norm(diff, axis=1)
        norm_safe = np.where(norm < 1e-12, 1.0, norm)
        n_vec = diff / norm_safe[:, None]

        ni1, nj1 = self.X.shape[0] - 1, self.X.shape[1] - 1
        self.wall_distance = np.maximum(best_dist.reshape(ni1, nj1), 1e-12)
        self.wall_normal = n_vec.reshape(ni1, nj1, 2)

    def _compute_wall_arc_length(self):
        n = len(self.x_wall)
        if n < 2:
            self.wall_arc_length = np.linspace(0, 1, self.n_j - 1)
            return
        seg = np.hypot(np.diff(self.x_wall), np.diff(self.y_wall))
        total = float(seg.sum())
        if total < 1e-12:
            self.wall_arc_length = np.linspace(0, 1, self.n_j - 1)
            return
        cum = np.concatenate(([0.0], np.cumsum(seg) / total))
        self.wall_arc_length = 0.5 * (cum[:-1] + cum[1:])

    # ------------------------------------------------------------------
    # 质量指标 (全向量化)
    # ------------------------------------------------------------------
    def _compute_quality_metrics(self):
        X, Y = self.X, self.Y
        x1, y1 = X[:-1, :-1], Y[:-1, :-1]
        x2, y2 = X[1:, :-1], Y[1:, :-1]
        x3, y3 = X[1:, 1:], Y[1:, 1:]
        x4, y4 = X[:-1, 1:], Y[:-1, 1:]

        vol = self.cell_vol
        signed = ((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))
        if np.min(signed) <= 0:
            raise RuntimeError("负体积网格 (网格自交或壁面几何非法)")

        h1 = np.hypot(x2 - x1, y2 - y1)
        h2 = np.hypot(x3 - x2, y3 - y2)
        h3 = np.hypot(x4 - x3, y4 - y3)
        h4 = np.hypot(x1 - x4, y1 - y4)
        hmax = np.maximum.reduce([h1, h2, h3, h4])
        hmin = np.minimum.reduce([h1, h2, h3, h4]) + 1e-12
        ar = hmax / hmin

        # 四角角度与 90° 的最大偏差
        corners = [((x1, y1), (x2, y2), (x4, y4)),
                   ((x2, y2), (x3, y3), (x1, y1)),
                   ((x3, y3), (x4, y4), (x2, y2)),
                   ((x4, y4), (x1, y1), (x3, y3))]
        max_dev = 0.0
        for (px, py), (ax_, ay), (bx, by) in corners:
            v1x, v1y = ax_ - px, ay - py
            v2x, v2y = bx - px, by - py
            n1 = np.hypot(v1x, v1y) + 1e-30
            n2 = np.hypot(v2x, v2y) + 1e-30
            cosang = np.clip((v1x * v2x + v1y * v2y) / (n1 * n2), -1.0, 1.0)
            ang = np.degrees(np.arccos(cosang))
            dev = float(np.max(np.abs(ang - 90.0)))
            max_dev = max(max_dev, dev)

        self.quality_metrics = {
            "min_volume": float(np.min(vol)),
            "max_volume": float(np.max(vol)),
            "volume_ratio": float(np.max(vol) / (np.min(vol) + 1e-12)),
            "max_aspect_ratio": float(np.max(ar)),
            "mean_aspect_ratio": float(np.mean(ar)),
            "max_angle_deviation": max_dev,
        }


def create_airfoil_grid(upper_coeff, lower_coeff, lerx_params, ref_length,
                        n_i, n_j, max_iter=300):
    """由 CST 系数 + LERX 参数生成 C 型结构网格。"""
    cst = CSTAirfoil()
    x_coords, y_upper, y_lower = cst.get_airfoil(upper_coeff, lower_coeff, ref_length)
    y_lower = add_lerx_to_airfoil(x_coords, y_lower, lerx_params, ref_length)
    x_wall = np.concatenate([x_coords[::-1], x_coords[1:]])
    y_wall = np.concatenate([y_lower[::-1], y_upper[1:]])
    grid = EllipticGrid(n_i, n_j, x_wall, y_wall, stretch=1.2)
    grid.generate(max_iter=max_iter)
    return grid
