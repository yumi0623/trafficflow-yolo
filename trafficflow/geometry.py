"""平面几何工具：直线、有符号距离、线段交点、单应性变换."""

from __future__ import annotations

import math
from typing import Sequence, Tuple

import numpy as np

Point = Tuple[float, float]


def signed_distance(p: Sequence[float], a: Sequence[float], b: Sequence[float]) -> float:
    """点 p 到有向直线 AB 的有符号距离（像素）.

    以 A->B 为方向，p 在直线右侧（图像坐标系下即下方）为正，左侧（上方）为负。
    """
    ax, ay = float(a[0]), float(a[1])
    bx, by = float(b[0]), float(b[1])
    px, py = float(p[0]), float(p[1])
    dx, dy = bx - ax, by - ay
    length = math.hypot(dx, dy)
    if length < 1e-9:
        return 0.0
    return (dx * (py - ay) - dy * (px - ax)) / length


def projection_t(p: Sequence[float], a: Sequence[float], b: Sequence[float]) -> float:
    """点 p 在直线 AB 上的投影参数 t（0 在 A，1 在 B，可超出 [0,1]）."""
    ax, ay = float(a[0]), float(a[1])
    bx, by = float(b[0]), float(b[1])
    px, py = float(p[0]), float(p[1])
    dx, dy = bx - ax, by - ay
    denom = dx * dx + dy * dy
    if denom < 1e-9:
        return 0.0
    return ((px - ax) * dx + (py - ay) * dy) / denom


def point_on_line(a: Sequence[float], b: Sequence[float], t: float) -> Point:
    """直线上参数 t 对应的点."""
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def line_length(a: Sequence[float], b: Sequence[float]) -> float:
    return math.hypot(float(b[0]) - float(a[0]), float(b[1]) - float(a[1]))


def segment_intersection(
    p0: Sequence[float],
    p1: Sequence[float],
    a: Sequence[float],
    b: Sequence[float],
) -> Tuple[Point, float, float] | None:
    """求线段 p0-p1 与直线段 a-b 的交点.

    返回 (交点坐标, 沿 p0->p1 的参数 u, 沿 a->b 的参数 t)；不相交返回 None。
    """
    x1, y1 = float(p0[0]), float(p0[1])
    x2, y2 = float(p1[0]), float(p1[1])
    x3, y3 = float(a[0]), float(a[1])
    x4, y4 = float(b[0]), float(b[1])
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-9:
        return None
    u = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
    t = ((x1 - x3) * (y1 - y2) - (y1 - y3) * (x1 - x2)) / denom
    if 0.0 <= u <= 1.0 and 0.0 <= t <= 1.0:
        ix = x1 + u * (x2 - x1)
        iy = y1 + u * (y2 - y1)
        return (ix, iy), u, t
    return None


def compute_homography(
    src_points: Sequence[Sequence[float]], dst_points: Sequence[Sequence[float]]
) -> np.ndarray:
    """由 4 组对应点计算 3x3 单应性矩阵（src -> dst）."""
    src = np.asarray(src_points, dtype=np.float64).reshape(4, 2)
    dst = np.asarray(dst_points, dtype=np.float64).reshape(4, 2)
    H, _ = _solve_homography(src, dst)
    return H


def _solve_homography(src: np.ndarray, dst: np.ndarray) -> Tuple[np.ndarray, bool]:
    """用 DLT + SVD 求解单应性矩阵，不依赖 OpenCV."""
    A = []
    for (x, y), (u, v) in zip(src, dst):
        A.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        A.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    A = np.asarray(A, dtype=np.float64)
    _, _, vt = np.linalg.svd(A)
    H = vt[-1].reshape(3, 3)
    if abs(H[2, 2]) > 1e-12:
        H = H / H[2, 2]
    return H, True


def apply_homography(H: np.ndarray, point: Sequence[float]) -> Point:
    """用单应性矩阵变换点."""
    vec = H @ np.array([float(point[0]), float(point[1]), 1.0], dtype=np.float64)
    w = vec[2]
    if abs(w) < 1e-12:
        w = 1e-12
    return (float(vec[0] / w), float(vec[1] / w))


def polygon_contains(point: Sequence[float], polygon: Sequence[Sequence[float]]) -> bool:
    """射线法判断点是否在多边形内."""
    x, y = float(point[0]), float(point[1])
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        xi, yi = float(polygon[i][0]), float(polygon[i][1])
        xj, yj = float(polygon[j][0]), float(polygon[j][1])
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi):
            inside = not inside
        j = i
    return inside
