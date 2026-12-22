"""越线计数器单元测试."""

from __future__ import annotations

import pytest

from trafficflow.config import LineConfig
from trafficflow.counter import Detection, LineCounter, summarize_events


def det(tid: int, x: float, y: float, cls: str = "car", cls_id: int = 2, conf: float = 0.9) -> Detection:
    return Detection(
        track_id=tid,
        cls_id=cls_id,
        cls_name=cls,
        conf=conf,
        box=(x - 15, y - 30, x + 15, y),
        anchor=(x, y),
    )


def make_line(**kwargs) -> LineConfig:
    base = dict(
        name="main",
        start=[0.0, 100.0],
        end=[200.0, 100.0],
        lanes=2,
        hysteresis_px=6.0,
        confirm_frames=2,
        min_track_age=3,
        dedup_frames=8,
        dedup_dist_px=20.0,
        motion_window=10,
        min_slope=0.5,
        min_r2=0.3,
        use_flow_check=False,
        min_flow_px=0.4,
        flow_window=3,
    )
    base.update(kwargs)
    return LineConfig(**base)


def test_forward_crossing_counts_once():
    counter = LineCounter([make_line()], fps=10.0)
    events = []
    for i in range(12):
        y = 60 + i * 8  # 60 -> 148，自上向下穿越 y=100
        events += counter.update(i, i / 10.0, [det(1, 150, y)])
    assert len(events) == 1
    ev = events[0]
    assert ev.direction == "forward"
    assert ev.direction_label == "驶近"
    assert ev.lane == 2  # x=150 / 200 = 0.75 -> 第 2 车道
    assert counter.total == 1
    assert ev.x == pytest.approx(150, abs=20)


def test_reverse_crossing_direction_and_lane():
    counter = LineCounter([make_line()], fps=10.0)
    events = []
    for i in range(12):
        y = 148 - i * 8  # 自下向上
        events += counter.update(i, i / 10.0, [det(7, 50, y)])
    assert len(events) == 1
    ev = events[0]
    assert ev.direction == "reverse"
    assert ev.direction_label == "驶离"
    assert ev.lane == 1


def test_hysteresis_rejects_jitter_around_line():
    counter = LineCounter([make_line(hysteresis_px=10.0, min_slope=0.0, min_r2=0.0)], fps=10.0)
    events = []
    for i in range(30):
        # 在 y=100 附近 ±8px 抖动，始终未越出迟滞带
        y = 100 + (8 if i % 2 == 0 else -8)
        events += counter.update(i, i / 10.0, [det(1, 80, y)])
    assert events == []


def test_confirm_frames_requires_consecutive_frames():
    counter = LineCounter([make_line(confirm_frames=2, min_slope=0.0, min_r2=0.0)], fps=10.0)
    events = []
    # 先稳定在上方
    for i in range(5):
        events += counter.update(i, i / 10.0, [det(1, 80, 70)])
    # 越线 1 帧后立即返回
    events += counter.update(5, 0.5, [det(1, 80, 130)])
    events += counter.update(6, 0.6, [det(1, 80, 70)])
    assert events == []
    # 连续两帧位于下方 -> 计数
    events += counter.update(7, 0.7, [det(1, 80, 130)])
    events += counter.update(8, 0.8, [det(1, 80, 135)])
    assert len(events) == 1


def test_min_track_age_filters_new_track():
    counter = LineCounter([make_line(min_track_age=6, confirm_frames=1, min_slope=0.0, min_r2=0.0)], fps=10.0)
    events = []
    events += counter.update(0, 0.0, [det(1, 80, 70)])
    events += counter.update(1, 0.1, [det(1, 80, 130)])
    events += counter.update(2, 0.2, [det(1, 80, 135)])
    assert events == []  # 轨迹年龄不足


def test_dedup_suppresses_id_switch_duplicate():
    counter = LineCounter([make_line(dedup_frames=8, dedup_dist_px=25.0, min_slope=0.0, min_r2=0.0)], fps=10.0)
    events = []
    # 轨迹 1 越线（需要 2 帧确认）
    for i in range(8):
        events += counter.update(i, i / 10.0, [det(1, 100, 60 + i * 10)])
    assert len(events) == 1
    # 轨迹 2 在 2 帧后、同一位置越线 -> 视为 ID 切换重复
    for j, i in enumerate(range(7, 15)):
        events += counter.update(i, i / 10.0, [det(2, 104, 60 + j * 10)])
    assert len(events) == 1


def test_track_counted_only_once_even_if_oscillating():
    counter = LineCounter([make_line(confirm_frames=1, min_slope=0.0, min_r2=0.0, dedup_frames=0)], fps=10.0)
    events = []
    ys = [60, 130, 60, 130, 60]
    for i, y in enumerate(ys):
        events += counter.update(i, i / 10.0, [det(1, 80, y)])
    assert len(events) == 1


def test_motion_consistency_rejects_flat_noise():
    counter = LineCounter(
        [make_line(confirm_frames=1, hysteresis_px=5.0, motion_window=10, min_slope=1.0, min_r2=0.5)], fps=10.0
    )
    events = []
    # 在两侧来回跳变但整体斜率接近 0
    for i in range(24):
        y = 100 + (12 if i % 2 == 0 else -12)
        events += counter.update(i, i / 10.0, [det(1, 80, y)])
    assert events == []


def test_flow_direction_check():
    counter = LineCounter(
        [make_line(confirm_frames=1, min_slope=0.0, min_r2=0.0, use_flow_check=True, min_flow_px=0.4)], fps=10.0
    )
    events = []
    # 几何上自上向下穿越（forward），但光流显示目标实际向上运动 -> 应否决
    for i in range(5):
        y = 60 + i * 15
        events += counter.update(i, i / 10.0, [det(1, 80, y)], flows={1: [-3.0, -2.5, -2.0]})
    assert events == []

    # 光流方向与越线方向一致 -> 通过
    counter2 = LineCounter(
        [make_line(confirm_frames=1, min_slope=0.0, min_r2=0.0, use_flow_check=True, min_flow_px=0.4)], fps=10.0
    )
    events2 = []
    for i in range(5):
        y = 60 + i * 15
        events2 += counter2.update(i, i / 10.0, [det(1, 80, y)], flows={1: [2.0, 2.6, 3.1]})
    assert len(events2) == 1


def test_flow_missing_does_not_block_count():
    counter = LineCounter(
        [make_line(confirm_frames=1, min_slope=0.0, min_r2=0.0, use_flow_check=True)], fps=10.0
    )
    events = []
    for i in range(5):
        events += counter.update(i, i / 10.0, [det(1, 80, 60 + i * 15)], flows={})
    assert len(events) == 1


def test_legal_direction_flags_wrong_way():
    line = make_line(legal_direction="reverse", confirm_frames=1, min_slope=0.0, min_r2=0.0)
    counter = LineCounter([line], fps=10.0)
    for i in range(5):
        counter.update(i, i / 10.0, [det(1, 80, 60 + i * 15)])
    assert counter.total == 1
    assert counter.events[0].is_wrong_way is True
    summary = summarize_events(counter.events)
    assert summary["total"] == 0
    assert summary["wrong_way"] == 1
    assert summary["all_events"] == 1


def test_lane_bounds():
    line = make_line(lanes=3, lane_bounds=[0.2, 0.7])
    counter = LineCounter([line], fps=10.0)
    events = []
    for i in range(6):
        events += counter.update(i, i / 10.0, [det(1, 190, 60 + i * 12)])  # t=0.95 -> 第 3 车道
    assert len(events) == 1 and events[0].lane == 3
