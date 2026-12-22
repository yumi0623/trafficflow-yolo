"""稀疏光流运动校验.

在检测框内部提取角点，用 Lucas-Kanade 光流跟踪到下一帧，取角点位移的中位数
作为该目标的图像运动矢量。相比稠密光流，计算量小一个数量级，适合逐帧实时运行。
"""

from __future__ import annotations

from typing import Iterable

import cv2
import numpy as np

from .counter import Detection


class SparseFlowEstimator:
    def __init__(self, max_corners: int = 40, min_points: int = 4) -> None:
        self.max_corners = max_corners
        self.min_points = min_points
        self.prev_gray: np.ndarray | None = None

    def reset(self) -> None:
        self.prev_gray = None

    def update(self, gray: np.ndarray, detections: Iterable[Detection]) -> dict[int, float]:
        """返回 {track_id: 竖直方向位移中位数（像素/帧，向下为正）}."""
        if self.prev_gray is None or self.prev_gray.shape != gray.shape:
            self.prev_gray = gray
            return {}
        flows: dict[int, float] = {}
        h_img, w_img = gray.shape[:2]
        for det in detections:
            if det.track_id is None:
                continue
            x1, y1, x2, y2 = det.box
            w, h = x2 - x1, y2 - y1
            if w < 8 or h < 8:
                continue
            ix1 = max(0, int(x1 + w * 0.18))
            iy1 = max(0, int(y1 + h * 0.18))
            ix2 = min(w_img, int(x2 - w * 0.18))
            iy2 = min(h_img, int(y2 - h * 0.18))
            if ix2 - ix1 < 4 or iy2 - iy1 < 4:
                continue
            patch = self.prev_gray[iy1:iy2, ix1:ix2]
            pts = cv2.goodFeaturesToTrack(
                patch, maxCorners=self.max_corners, qualityLevel=0.01, minDistance=3, blockSize=3
            )
            if pts is None or len(pts) < self.min_points:
                continue
            pts_abs = pts.reshape(-1, 2) + np.array([[ix1, iy1]], dtype=np.float32)
            nxt, status, _err = cv2.calcOpticalFlowPyrLK(
                self.prev_gray, gray, pts_abs.reshape(-1, 1, 2).astype(np.float32), None,
                winSize=(15, 15), maxLevel=2,
            )
            if nxt is None or status is None:
                continue
            good = status.reshape(-1) == 1
            if int(good.sum()) < self.min_points:
                continue
            dy = nxt.reshape(-1, 2)[good, 1] - pts_abs[good, 1]
            dx = nxt.reshape(-1, 2)[good, 0] - pts_abs[good, 0]
            # 仅保留有实际位移的角点，避免背景静止点主导
            mag = np.hypot(dx, dy)
            moving = mag > 0.3
            if int(moving.sum()) >= self.min_points:
                flows[int(det.track_id)] = float(np.median(dy[moving]))
            else:
                flows[int(det.track_id)] = float(np.median(dy))
        self.prev_gray = gray
        return flows
