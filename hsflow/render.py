# -*- coding: utf-8 -*-
"""
OpenGL 加速渲染: 流场伪彩 + STL 三维预览 (离屏渲染, 与 GUI 无缝集成)。

策略:
  * moderngl 可用 → GPU 光栅化 (GLSL 着色器), Win/Linux 通用 (WGL/GLX/EGL);
  * 不可用 → 纯 numpy 软光栅回退 (无 GPU 也保持功能完整);
  * probe_opengl() 供设备面板显示 GL 版本/渲染器信息。
"""
import math

import numpy as np

_GL_CTX = None
_GL_INFO = None


# ---------------------------------------------------------------------------
# 上下文与探测
# ---------------------------------------------------------------------------
def _get_ctx():
    global _GL_CTX
    if _GL_CTX is not None:
        return _GL_CTX
    import moderngl
    try:
        _GL_CTX = moderngl.create_standalone_context()
    except Exception:
        _GL_CTX = False  # 标记不可用, 避免反复尝试
    return _GL_CTX


def probe_opengl(force=False):
    """返回 {'available', 'version', 'renderer', 'error'}。"""
    global _GL_INFO
    if _GL_INFO is not None and not force:
        return _GL_INFO
    try:
        ctx = _get_ctx()
        if ctx is False:
            _GL_INFO = {"available": False,
                        "error": "无法创建 OpenGL 上下文 (驱动或远程会话限制)"}
        else:
            _GL_INFO = {"available": True,
                        "version": ctx.info.get("GL_VERSION", "?"),
                        "renderer": ctx.info.get("GL_RENDERER", "?")}
    except Exception as e:
        _GL_INFO = {"available": False, "error": str(e)}
    return _GL_INFO


# ---------------------------------------------------------------------------
# 色表
# ---------------------------------------------------------------------------
def _colormap_lut(name="jet", n=256):
    x = np.linspace(0.0, 1.0, n)
    if name == "jet":
        r = np.clip(1.5 - np.abs(4 * x - 3), 0, 1)
        g = np.clip(1.5 - np.abs(4 * x - 2), 0, 1)
        b = np.clip(1.5 - np.abs(4 * x - 1), 0, 1)
    elif name == "viridis":
        # 拟合多项式 (足够显示用)
        r = np.clip(0.28 + 2.2 * x - 3.2 * x ** 2 + 1.7 * x ** 3, 0, 1)
        g = np.clip(0.0 + 2.8 * x - 2.9 * x ** 2 + 1.1 * x ** 3, 0, 1)
        b = np.clip(0.33 + 1.1 * x - 2.9 * x ** 2 + 3.5 * x ** 3, 0, 1)
    else:  # grayscale
        r = g = b = x
    return (np.stack([r, g, b], axis=1) * 255).astype(np.uint8)


_LUTS = {}


def colormap(field, name="jet", vmin=None, vmax=None):
    """标量场 → (H,W,3) uint8 RGB。"""
    field = np.asarray(field, dtype=np.float32)
    finite = np.isfinite(field)
    if not finite.any():
        return np.zeros(field.shape + (3,), dtype=np.uint8)
    if vmin is None:
        vmin = float(field[finite].min())
    if vmax is None:
        vmax = float(field[finite].max())
    lut = _LUTS.setdefault(name, _colormap_lut(name))
    t = np.clip((field - vmin) / max(vmax - vmin, 1e-12), 0.0, 1.0)
    idx = (t * (len(lut) - 1)).astype(np.int32)
    rgb = lut[idx]
    rgb[~finite] = (32, 32, 32)
    return rgb.astype(np.uint8)


# ---------------------------------------------------------------------------
# 2D 流场渲染 (GL 纹理光栅化, 失败回退 CPU)
# ---------------------------------------------------------------------------
_FIELD_VS = """
#version 120
attribute vec2 in_pos;
varying vec2 v_uv;
void main() {
    v_uv = in_pos * 0.5 + 0.5;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

_FIELD_FS = """
#version 120
uniform sampler2D tex;
varying vec2 v_uv;
void main() { gl_FragColor = texture2D(tex, v_uv); }
"""


def render_field_rgb(field_rgb, width=None, height=None):
    """输入已伪彩的 (H,W,3) uint8, 经 GPU 光栅化放大输出。
    GL 不可用或尺寸未变时直接返回输入 (零拷贝路径)。"""
    h, w = field_rgb.shape[:2]
    if width is None and height is None:
        return field_rgb
    ctx = _get_ctx()
    if ctx is False:
        # CPU 回退: 最近邻放大
        sy = int(height / h) if height else 1
        sx = int(width / w) if width else 1
        return np.repeat(np.repeat(field_rgb, max(sy, 1), axis=0),
                         max(sx, 1), axis=1)
    try:
        width = int(width or w)
        height = int(height or h)
        fbo = ctx.simple_framebuffer((width, height))
        fbo.use()
        tex = ctx.texture((w, h), 3, field_rgb.tobytes())
        tex.filter = (ctx.LINEAR, ctx.LINEAR)
        prog = ctx.program(vertex_shader=_FIELD_VS, fragment_shader=_FIELD_FS)
        vbo = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1],
                                  dtype=np.float32).tobytes())
        vao = ctx.simple_vertex_array(prog, vbo, "in_pos")
        vao.render(ctx.TRIANGLE_STRIP)
        data = fbo.read(components=3)
        img = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3)
        img = np.flipud(img).copy()
        tex.release()
        vbo.release()
        vao.release()
        fbo.release()
        return img
    except Exception:
        return field_rgb


# ---------------------------------------------------------------------------
# 3D STL 预览
# ---------------------------------------------------------------------------
_STL_VS = """
#version 120
uniform mat4 mvp;
attribute vec3 in_pos;
attribute vec3 in_normal;
varying vec3 v_normal;
varying vec3 v_pos;
void main() {
    v_normal = in_normal;
    v_pos = in_pos;
    gl_Position = mvp * vec4(in_pos, 1.0);
}
"""

_STL_FS = """
#version 120
varying vec3 v_normal;
varying vec3 v_pos;
uniform vec3 light_dir;
void main() {
    vec3 n = normalize(v_normal);
    vec3 l = normalize(light_dir);
    float diff = max(dot(n, l), 0.0);
    float ambient = 0.25;
    vec3 base = vec3(0.35, 0.55, 0.85);
    vec3 color = base * (ambient + 0.85 * diff);
    // 边缘光增强轮廓
    vec3 view = normalize(vec3(0.0, 0.0, 3.0) - v_pos);
    float rim = pow(1.0 - max(dot(n, view), 0.0), 2.0);
    color += rim * 0.25;
    gl_FragColor = vec4(color, 1.0);
}
"""


def _norm_model(vertices):
    vmin, vmax = vertices.min(axis=0), vertices.max(axis=0)
    center = (vmin + vmax) / 2
    scale = 2.0 / max(float(np.max(vmax - vmin)), 1e-9)
    return (vertices - center) * scale


def _look_at(eye, target, up):
    f = target - eye
    f = f / np.linalg.norm(f)
    s = np.cross(f, up)
    s = s / (np.linalg.norm(s) + 1e-12)
    u = np.cross(s, f)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2] = s, u, -f
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def _perspective(fovy, aspect, near, far):
    f = 1.0 / math.tan(math.radians(fovy) / 2)
    m = np.zeros((4, 4))
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = 2 * far * near / (near - far)
    m[3, 2] = -1
    return m


def _orbit_transform(vertices, azimuth_deg, elevation_deg, aspect):
    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    eye = np.array([3.0 * math.cos(el) * math.sin(az),
                    3.0 * math.sin(el), 3.0 * math.cos(el) * math.cos(az)])
    view = _look_at(eye, np.zeros(3), np.array([0.0, 1.0, 0.0]))
    proj = _perspective(45.0, max(aspect, 0.1), 0.1, 100.0)
    v_h = np.hstack([vertices, np.ones((len(vertices), 1))])
    return v_h @ (proj @ view).T


def render_stl_gl(vertices, faces, width=640, height=480,
                  azimuth=30.0, elevation=25.0):
    """GPU Phong 着色渲染, 返回 (H,W,3) uint8。失败返回 None。"""
    ctx = _get_ctx()
    if ctx is False:
        return None
    try:
        verts = _norm_model(np.asarray(vertices, dtype=np.float32))
        f = np.asarray(faces, dtype=np.int32)
        normals = _face_normals(verts, f).astype(np.float32)
        tri_pos = verts[f]            # (F,3,3)
        tri_nrm = normals             # (F,3) 平面法向

        mvp = _orbit_transform(verts, azimuth, elevation, width / height)
        # 顶点级变换在 CPU 上做 (顶点数少), 片元光照走 GLSL
        tri_pos_h = np.concatenate([tri_pos, np.ones((len(f), 3, 1),
                                                     dtype=np.float32)], axis=-1)
        clip = tri_pos_h @ mvp.T.astype(np.float32)
        w = clip[..., 3:4]
        ndc = (clip[..., :3] / np.maximum(w, 1e-6)).astype(np.float32)

        fbo = ctx.simple_framebuffer((int(width), int(height)))
        fbo.use()
        fbo.clear(0.06, 0.07, 0.10)

        prog = ctx.program(vertex_shader=_STL_VS, fragment_shader=_STL_FS)
        # 把已变换的 NDC 顶点当作 in_pos 传入, mvp=identity
        ident = np.eye(4, dtype=np.float32)
        prog["mvp"].write(ident.T.tobytes())
        prog["light_dir"].write(np.array([0.5, 0.8, 0.6], dtype=np.float32).tobytes())

        pos_buf = ctx.buffer(ndc.astype(np.float32).tobytes())
        nrm_rep = np.repeat(tri_nrm, 3, axis=0).astype(np.float32)
        nrm_buf = ctx.buffer(nrm_rep.tobytes())
        vao = ctx.simple_vertex_array(prog, pos_buf, "in_pos",
                                      nrm_buf, "in_normal")
        vao.render()
        img = np.frombuffer(fbo.read(components=3), dtype=np.uint8)\
                .reshape(height, width, 3)
        img = np.flipud(img).copy()
        pos_buf.release()
        nrm_buf.release()
        vao.release()
        fbo.release()
        return img
    except Exception:
        return None


def _face_normals(vertices, faces):
    v0, v1, v2 = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    n = np.cross(v1 - v0, v2 - v0)
    norm = np.linalg.norm(n, axis=1)
    out = n / np.maximum(norm[:, None], 1e-12)
    return out


def render_stl_cpu(vertices, faces, width=640, height=480,
                   azimuth=30.0, elevation=25.0):
    """numpy 软光栅回退: z-buffer + Lambert。"""
    verts = _norm_model(np.asarray(vertices, dtype=np.float64))
    f = np.asarray(faces, dtype=np.int64)
    clip = _orbit_transform(verts, azimuth, elevation, width / height)
    w = clip[:, 3:4]
    ndc = clip[:, :3] / np.maximum(w, 1e-6)
    # 视口变换
    sx = (ndc[:, 0] * 0.5 + 0.5) * (width - 1)
    sy = (1.0 - (ndc[:, 1] * 0.5 + 0.5)) * (height - 1)
    sz = ndc[:, 2]
    P = np.stack([sx, sy, sz], axis=1)

    normals = _face_normals(verts, f)
    az, el = math.radians(azimuth), math.radians(elevation)
    light = np.array([math.cos(el) * math.sin(az), math.sin(el),
                      math.cos(el) * math.cos(az)])
    light = light / np.linalg.norm(light)
    lam = np.abs(normals @ light)  # 双面光照

    img = np.full((height, width, 3), 18, dtype=np.uint8)
    zbuf = np.full((height, width), np.inf)
    base = np.array([0.35, 0.55, 0.85])

    for k in range(len(f)):
        p0, p1, p2 = P[f[k, 0]], P[f[k, 1]], P[f[k, 2]]
        minx = max(int(min(p0[0], p1[0], p2[0])), 0)
        maxx = min(int(max(p0[0], p1[0], p2[0])) + 1, width - 1)
        miny = max(int(min(p0[1], p1[1], p2[1])), 0)
        maxy = min(int(max(p0[1], p1[1], p2[1])) + 1, height - 1)
        if minx > maxx or miny > maxy:
            continue
        xs = np.arange(minx, maxx + 1)
        ys = np.arange(miny, maxy + 1)
        gx, gy = np.meshgrid(xs, ys)
        d = ((p1[0] - p0[0]) * (p2[1] - p0[1]) -
             (p2[0] - p0[0]) * (p1[1] - p0[1]))
        if abs(d) < 1e-9:
            continue
        w0 = ((p1[0] - gx) * (p2[1] - gy) - (p2[0] - gx) * (p1[1] - gy)) / d
        w1 = ((p2[0] - gx) * (p0[1] - gy) - (p0[0] - gx) * (p2[1] - gy)) / d
        w2 = 1.0 - w0 - w1
        inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        if not inside.any():
            continue
        z = w0 * p0[2] + w1 * p1[2] + w2 * p2[2]
        sub_z = zbuf[miny:maxy + 1, minx:maxx + 1]
        upd = inside & (z < sub_z)
        if not upd.any():
            continue
        sub_z[upd] = z[upd]
        c = np.clip(base * (0.25 + 0.85 * lam[k]) * 255, 0, 255).astype(np.uint8)
        img[miny:maxy + 1, minx:maxx + 1][upd] = c
    return img


def render_stl(vertices, faces, width=640, height=480,
               azimuth=30.0, elevation=25.0):
    """自动选择 GL → CPU 回退。"""
    img = render_stl_gl(vertices, faces, width, height, azimuth, elevation)
    if img is None:
        img = render_stl_cpu(vertices, faces, width, height, azimuth, elevation)
    return img
