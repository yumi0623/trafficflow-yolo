"""车速估计模块.

支持两种标定方式：
1. homography：给定图像平面上的 4 个地面点及其真实世界坐标（米），
   通过单应性矩阵将车辆接地点映射到俯视平面后计算位移与速度；
2. linear：给定计数线处的像素-米比例尺，按像素位移线性换算速度。
两者均使用时间窗口中位数平滑，抑制检测框抖动带来的速度噪声。
"""

from __future__ import annotations

import math
import statistics
from collections import defaultdict, deque

import numpy as np

from .config import SpeedConfig
from .geometry import apply_homography, compute_homography


class BaseSpeedEstimator:
    def __init__(self, cfg: SpeedConfig, fps: float) -> None:
        self.cfg = cfg
        self.fps = fps if fps and fps > 0 else 25.0
        self._history: dict[int, deque[tuple[int, float, float]]] = defaultdict(
            lambda: deque(maxlen=max(8, int(cfg.smooth_window) * 2 + 2))
        )
        self._speeds: dict[int, deque[float]] = defaultdict(
            lambda: deque(maxlen=max(1, int(cfg.smooth_window)))
        )
        self._last: dict[int, float] = {}

    def _to_world(self, anchor: tuple[float, float]) -> tuple[float, float] | None:
        raise NotImplementedError

    def update(self, track_id: int, anchor: tuple[float, float], frame_idx: int) -> float | None:
        world = self._to_world(anchor)
        if world is None or not all(math.isfinite(v) for v in world):
            return self._last.get(track_id)
        hist = self._history[track_id]
        # 轨迹中断后重新关联时，丢弃旧位置，避免用跨越缺帧的位移算出异常高速
        if hist and frame_idx - hist[-1][0] > 2:
            hist.clear()
            self._speeds[track_id].clear()
            self._last.pop(track_id, None)
        hist.append((frame_idx, world[0], world[1]))
        if len(hist) < max(2, int(self.cfg.min_track_frames)):
            return None

        # 使用窗口内首尾样本计算位移，降低单帧抖动影响
        f0, x0, y0 = hist[0]
        f1, x1, y1 = hist[-1]
        dt_frames = f1 - f0
        if dt_frames <= 0:
            return self._last.get(track_id)
        dist = math.hypot(x1 - x0, y1 - y0)
        speed_kmh = dist / (dt_frames / self.fps) * 3.6
        if not math.isfinite(speed_kmh) or speed_kmh > self.cfg.max_speed_kmh:
            return self._last.get(track_id)
        self._speeds[track_id].append(speed_kmh)
        smoothed = float(statistics.median(self._speeds[track_id]))
        self._last[track_id] = smoothed
        return smoothed

    def get(self, track_id: int) -> float | None:
        return self._last.get(track_id)

    def reset(self) -> None:
        self._history.clear()
        self._speeds.clear()
        self._last.clear()


class HomographySpeedEstimator(BaseSpeedEstimator):
    """基于单应性矩阵的地面平面速度估计."""

    def __init__(self, cfg: SpeedConfig, fps: float) -> None:
        super().__init__(cfg, fps)
        if len(cfg.src_points) < 4 or len(cfg.dst_points) < 4:
            raise ValueError("homography 模式需要 4 组对应点")
        self.H = compute_homography(cfg.src_points[:4], cfg.dst_points[:4])

    def _to_world(self, anchor: tuple[float, float]) -> tuple[float, float] | None:
        try:
            wx, wy = apply_homography(self.H, anchor)
        except Exception:
            return None
        if abs(wx) > 1e5 or abs(wy) > 1e5:
            return None
        return (wx, wy)


class LinearSpeedEstimator(BaseSpeedEstimator):
    """基于像素比例尺的线性速度估计."""

    def __init__(self, cfg: SpeedConfig, fps: float) -> None:
        super().__init__(cfg, fps)
        if cfg.meters_per_pixel <= 0:
            raise ValueError("meters_per_pixel 必须大于 0")
        self.scale = float(cfg.meters_per_pixel)

    def _to_world(self, anchor: tuple[float, float]) -> tuple[float, float] | None:
        return (float(anchor[0]) * self.scale, float(anchor[1]) * self.scale)


def build_speed_estimator(cfg: SpeedConfig, fps: float) -> BaseSpeedEstimator | None:
    """根据配置创建速度估计器，配置无效时返回 None."""
    if not cfg.enabled:
        return None
    try:
        if cfg.mode == "homography" and len(cfg.src_points) >= 4 and len(cfg.dst_points) >= 4:
            return HomographySpeedEstimator(cfg, fps)
        if cfg.meters_per_pixel > 0:
            return LinearSpeedEstimator(cfg, fps)
    except Exception:
        return None
    return None
