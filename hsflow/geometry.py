# -*- coding: utf-8 -*-
"""
三维乘波体建模与 STL 导出。

优化点:
  * 截面放样全向量化 (原版 Python 逐顶点循环);
  * 默认二进制 STL (体积小 ~80%, 写盘快一个量级), 可选 ASCII。
"""
import struct

import numpy as np

from .grid import CSTAirfoil, add_lerx_to_airfoil

_RES_MAP = {"coarse": (30, 10), "medium": (60, 20), "fine": (100, 30),
            "ultra": (160, 40)}


def build_3d_vehicle(opt_vars, params, lerx_params, resolution="medium"):
    """由 CST 系数 + 展长放样三维机体。返回 (vertices, faces)。"""
    n = 5
    upper = np.asarray(opt_vars[:n], dtype=np.float64)
    lower = np.asarray(opt_vars[n:2 * n], dtype=np.float64)
    span = float(opt_vars[10])
    sweep = np.radians(float(params.get("sweep_deg", 45.0)))
    dihedral = np.radians(float(params.get("dihedral_deg", 0.0)))
    ref_length = float(params["ref_length"])
    n_chord, n_span = _RES_MAP.get(resolution, _RES_MAP["medium"])

    cst = CSTAirfoil(n_coeff=n, n_pts=n_chord)
    x_norm = np.linspace(0.0, 1.0, n_chord)
    y_upper_norm = cst._cst_shape(upper, x_norm)
    y_lower_norm = cst._cst_shape(lower, x_norm)

    half_span = span * 0.5
    y_span = np.linspace(0.0, half_span, n_span)
    chord_scale = 1.0 - (y_span / max(half_span, 1e-12)) * 0.3
    local_chord = ref_length * chord_scale
    x_off = y_span * np.tan(sweep)
    dy = y_span * np.tan(dihedral)

    # (n_span, n_chord) 截面坐标
    x_local = x_norm[None, :] * local_chord[:, None] + x_off[:, None]
    y_lower = add_lerx_to_airfoil(x_local, y_lower_norm[None, :] * local_chord[:, None],
                                  list(lerx_params) + [0, 0], ref_length) + dy[:, None]
    y_upper = y_upper_norm[None, :] * local_chord[:, None] + dy[:, None]

    contour_x = np.concatenate([x_local[:, ::-1], x_local[:, 1:]], axis=1)
    contour_y = np.concatenate([y_lower[:, ::-1], y_upper[:, 1:]], axis=1)
    n_cont = contour_x.shape[1]

    vertices = np.empty((n_span, n_cont, 3))
    vertices[:, :, 0] = contour_x
    vertices[:, :, 1] = contour_y
    vertices[:, :, 2] = y_span[:, None]
    flat = vertices.reshape(-1, 3)

    faces = []
    idx = np.arange(n_cont)
    for i in range(n_span - 1):
        base_prev, base_curr = i * n_cont, (i + 1) * n_cont
        tri = np.empty(((n_cont - 1) * 2 + 2, 3), dtype=np.int64)
        tri[0::2, 0] = base_prev + idx[:-1]
        tri[0::2, 1] = base_prev + idx[1:]
        tri[0::2, 2] = base_curr + idx[1:]
        tri[1::2, 0] = base_prev + idx[:-1]
        tri[1::2, 1] = base_curr + idx[1:]
        tri[1::2, 2] = base_curr + idx[:-1]
        # 截面闭合 (尾缘)
        m = (n_cont - 1) * 2
        tri[m, 0], tri[m, 1], tri[m, 2] = base_prev + n_cont - 1, base_prev, base_curr
        tri[m + 1, 0], tri[m + 1, 1], tri[m + 1, 2] = \
            base_prev + n_cont - 1, base_curr, base_curr + n_cont - 1
        faces.append(tri)

    faces = np.concatenate(faces, axis=0)

    # 根截面 / 翼尖封口
    root_center = flat[:n_cont].mean(axis=0)
    tip_center = flat[(n_span - 1) * n_cont:(n_span) * n_cont].mean(axis=0)
    center_idx = len(flat)
    flat = np.vstack([flat, root_center, tip_center])
    root_c_idx, tip_c_idx = center_idx, center_idx + 1

    cap = np.empty(((n_cont - 1) * 2, 3), dtype=np.int64)
    cap[:n_cont - 1, 0] = idx[:-1]
    cap[:n_cont - 1, 1] = idx[1:]
    cap[:n_cont - 1, 2] = root_c_idx
    cap[n_cont - 1:, 0] = (n_span - 1) * n_cont + idx[1:]
    cap[n_cont - 1:, 1] = (n_span - 1) * n_cont + idx[:-1]
    cap[n_cont - 1:, 2] = tip_c_idx
    faces = np.vstack([faces, cap])
    return flat, faces


def _face_normals(vertices, faces):
    v0, v1, v2 = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    n = np.cross(v1 - v0, v2 - v0)
    norm = np.linalg.norm(n, axis=1)
    n = n / np.maximum(norm[:, None], 1e-12)
    n[norm < 1e-12] = (0.0, 0.0, 1.0)
    return n


def export_stl(vertices, faces, filename, binary=True):
    """导出 STL。binary=True 时写二进制格式 (默认, 快且小)。"""
    signed_vol = np.einsum("ij,ij->i", vertices[faces[:, 0]],
                           np.cross(vertices[faces[:, 1]], vertices[faces[:, 2]])).sum() / 6.0
    flip = signed_vol < 0
    faces_out = faces[:, ::-1] if flip else faces
    normals = _face_normals(vertices, faces_out)

    if binary:
        tris = np.zeros(len(faces_out), dtype=[("n", "<f4", 3),
                                               ("v", "<f4", (3, 3)),
                                               ("attr", "<u2")])
        tris["n"] = normals.astype("<f4")
        tris["v"] = vertices[faces_out].astype("<f4")
        header = b"binary STL by hsflow" + b" " * (80 - 21)
        with open(filename, "wb") as f:
            f.write(header)
            f.write(struct.pack("<I", len(faces_out)))
            f.write(tris.tobytes())
    else:
        with open(filename, "w", encoding="utf-8") as f:
            f.write("solid hypersonic_vehicle\n")
            for k in range(len(faces_out)):
                nrm = normals[k]
                f.write("  facet normal %.6f %.6f %.6f\n" % (nrm[0], nrm[1], nrm[2]))
                f.write("    outer loop\n")
                for vi in faces_out[k]:
                    v = vertices[vi]
                    f.write("      vertex %.6f %.6f %.6f\n" % (v[0], v[1], v[2]))
                f.write("    endloop\n  endfacet\n")
            f.write("endsolid hypersonic_vehicle\n")
    return flip


def export_advanced_stl(opt_vars, params, filename="output.stl",
                        resolution="medium", binary=True):
    """兼容原接口: 由优化变量直接导出 STL。"""
    span = opt_vars[10]
    lerx_params = [params.get("lerx_strength", 0.05),
                   params.get("lerx_start", 0.2), span,
                   params.get("sweep_deg", 45.0), params.get("dihedral_deg", 0.0)]
    vertices, faces = build_3d_vehicle(opt_vars, params, lerx_params, resolution)
    return export_stl(vertices, faces, filename, binary=binary)
