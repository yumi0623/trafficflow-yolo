"""流量分析与拥堵评估单元测试."""

from __future__ import annotations

from trafficflow.analytics import FlowAnalytics
from trafficflow.config import AnalyticsConfig
from trafficflow.counter import CrossEvent


def make_event(eid, frame, time_s, cls_name="car", direction="reverse", lane=1, speed=30.0):
    return CrossEvent(
        event_id=eid,
        track_id=eid,
        cls_id=2,
        cls_name=cls_name,
        conf=0.9,
        line="main",
        direction=direction,
        direction_label="驶离" if direction == "reverse" else "驶近",
        lane=lane,
        frame=frame,
        time_s=time_s,
        x=500.0,
        y=580.0,
        speed_kmh=speed,
    )


def test_flow_analytics_summary():
    cfg = AnalyticsConfig(bin_sec=1.0, capacity=10, free_flow_speed_kmh=50.0)
    an = FlowAnalytics(cfg, fps=10.0)
    # 30 帧 = 3 秒
    for i in range(30):
        an.update_frame(i, 8, [20.0, 40.0])

    events = [
        make_event(1, 5, 0.5, "car", "reverse", 1, 20.0),
        make_event(2, 12, 1.2, "car", "reverse", 1, 30.0),
        make_event(3, 14, 1.4, "truck", "reverse", 2, 40.0),
        make_event(4, 25, 2.5, "car", "forward", 2, 50.0),
    ]
    summary = an.finalize(
        events,
        frames_processed=30,
        elapsed_s=3.0,
        video_info={"width": 640, "height": 360, "fps": 10.0},
        model_info={"model": "test.pt"},
    )
    c = summary["counts"]
    assert c["total"] == 4
    assert c["forward"] == 1 and c["reverse"] == 3
    assert c["by_class"] == {"car": 3, "truck": 1}
    assert c["by_lane"] == {"车道1": 2, "车道2": 2}
    assert c["by_direction"] == {"驶离": 3, "驶近": 1}

    flow = summary["flow"]
    assert [x["count"] for x in flow["series"]] == [1, 2, 1]
    assert flow["peak_per_min"] == 120.0
    assert flow["series"][-1]["cumulative"] == 4

    sp = summary["speed"]
    assert sp["samples"] == 4
    assert sp["mean_kmh"] == 35.0
    assert sp["median_kmh"] == 35.0
    assert sp["source"] == "events"

    scene = summary["scene"]
    assert scene["avg_active"] == 8.0
    assert scene["max_active"] == 8
    assert scene["density_score"] == 0.8
    assert scene["speed_score"] == 0.3  # 1 - 35/50
    assert scene["congestion_index"] == 0.55
    assert scene["congestion_level"] == "缓行"
    assert summary["processing"]["avg_fps"] == 10.0


def test_congestion_levels():
    cfg = AnalyticsConfig(bin_sec=1.0, capacity=20, free_flow_speed_kmh=50.0)
    # 畅通：车辆少、速度高
    an = FlowAnalytics(cfg, fps=10.0)
    for i in range(10):
        an.update_frame(i, 2, [48.0])
    s1 = an.finalize([make_event(1, 1, 0.1, speed=48.0)], 10, 1.0, {}, {})
    assert s1["scene"]["congestion_level"] == "畅通"

    # 拥堵：车辆多、速度低
    an2 = FlowAnalytics(cfg, fps=10.0)
    for i in range(10):
        an2.update_frame(i, 18, [8.0])
    s2 = an2.finalize([make_event(1, 1, 0.1, speed=8.0)], 10, 1.0, {}, {})
    assert s2["scene"]["congestion_level"] == "拥堵"
