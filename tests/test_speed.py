"""车速估计与几何工具单元测试."""

from __future__ import annotations

import numpy as np
import pytest

from trafficflow.config import SpeedConfig
from trafficflow.geometry import (
    apply_homography,
    compute_homography,
    projection_t,
    segment_intersection,
    signed_distance,
)
from trafficflow.speed import HomographySpeedEstimator, LinearSpeedEstimator


def test_geometry_signed_distance_and_intersection():
    a, b = (0, 100), (200, 100)
    assert signed_distance((50, 120), a, b) == pytest.approx(20)
    assert signed_distance((50, 80), a, b) == pytest.approx(-20)
    inter = segment_intersection((50, 80), (50, 130), a, b)
    assert inter is not None
    (ix, iy), _u, t = inter
    assert (ix, iy) == pytest.approx((50, 100))
    assert t == pytest.approx(0.25)
    assert projection_t((100, 0), a, b) == pytest.approx(0.5)
    assert segment_intersection((250, 80), (250, 130), a, b) is None


def test_homography_roundtrip():
    src = [[0, 0], [100, 0], [100, 100], [0, 100]]
    dst = [[0, 0], [10, 0], [10, 10], [0, 10]]
    H = compute_homography(src, dst)
    assert apply_homography(H, (50, 50)) == pytest.approx((5, 5), abs=1e-6)
    assert apply_homography(H, (100, 0)) == pytest.approx((10, 0), abs=1e-6)


def test_homography_speed_estimator():
    cfg = SpeedConfig(
        enabled=True,
        mode="homography",
        src_points=[[0, 0], [100, 0], [100, 100], [0, 100]],
        dst_points=[[0, 0], [10, 0], [10, 10], [0, 10]],
        smooth_window=1,
        min_track_frames=2,
        max_speed_kmh=200,
    )
    est = HomographySpeedEstimator(cfg, fps=10.0)
    speed = None
    # 每帧上移 10 像素 = 1 米，10fps -> 10 m/s = 36 km/h
    for i in range(6):
        speed = est.update(1, (50.0, 90.0 - i * 10.0), i)
    assert speed == pytest.approx(36.0, abs=1.5)


def test_linear_speed_estimator():
    cfg = SpeedConfig(
        enabled=True,
        mode="linear",
        meters_per_pixel=0.05,
        smooth_window=1,
        min_track_frames=2,
        max_speed_kmh=200,
    )
    est = LinearSpeedEstimator(cfg, fps=10.0)
    speed = None
    for i in range(6):
        speed = est.update(2, (100.0, 500.0 - i * 10.0), i)
    # 10px/帧 × 0.05m/px = 0.5m/帧，10fps -> 5m/s = 18km/h
    assert speed == pytest.approx(18.0, abs=1.0)


def test_speed_resets_after_track_gap():
    cfg = SpeedConfig(
        enabled=True,
        mode="linear",
        meters_per_pixel=0.05,
        smooth_window=1,
        min_track_frames=2,
        max_speed_kmh=200,
    )
    est = LinearSpeedEstimator(cfg, fps=10.0)
    for i in range(4):
        est.update(3, (100.0, 500.0 - i * 10.0), i)
    assert est.get(3) is not None
    # 中断 6 帧后重新出现，旧历史被清空，不应基于跨缺帧位移计算速度
    sp = est.update(3, (100.0, 300.0), 10)
    assert sp is None
    assert est.get(3) is None


def test_speed_rejects_unrealistic_jump():
    cfg = SpeedConfig(
        enabled=True,
        mode="linear",
        meters_per_pixel=0.05,
        smooth_window=1,
        min_track_frames=2,
        max_speed_kmh=80,
    )
    est = LinearSpeedEstimator(cfg, fps=10.0)
    sp = None
    # 每帧跳变 100 像素 -> 5m/0.1s = 180 km/h，超过上限应被忽略
    for i in range(4):
        sp = est.update(4, (100.0, 500.0 - i * 100.0), i)
    assert sp is None
