"""交通流量统计与拥堵评估."""

from __future__ import annotations

import math
import statistics
from typing import Any, Sequence

from .config import AnalyticsConfig
from .counter import CrossEvent


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    data = sorted(values)
    if len(data) == 1:
        return float(data[0])
    pos = (len(data) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(data[lo])
    return float(data[lo] + (data[hi] - data[lo]) * (pos - lo))


class FlowAnalytics:
    """逐帧采集场景车辆数与车速，最终汇总流量、分布与拥堵指数."""

    def __init__(self, cfg: AnalyticsConfig, fps: float) -> None:
        self.cfg = cfg
        self.fps = fps if fps and fps > 0 else 25.0
        self.active_counts: list[int] = []
        self.frame_speeds: list[float] = []
        self._speed_accum: list[float] = []

    def update_frame(self, frame_idx: int, active_count: int, speeds: Sequence[float]) -> None:
        self.active_counts.append(int(active_count))
        for s in speeds:
            if s is not None and math.isfinite(s) and s >= 0:
                self._speed_accum.append(float(s))
        # 每秒对帧内速度采样一次，避免逐帧数据量过大
        if frame_idx % max(1, int(round(self.fps))) == 0 and self._speed_accum:
            self.frame_speeds.append(statistics.mean(self._speed_accum))
            self._speed_accum = []

    def finalize(
        self,
        events: Sequence[CrossEvent],
        frames_processed: int,
        elapsed_s: float,
        video_info: dict[str, Any],
        model_info: dict[str, Any],
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        duration = frames_processed / self.fps if self.fps else 0.0
        bin_sec = max(0.1, float(self.cfg.bin_sec))
        n_bins = max(1, int(math.ceil(duration / bin_sec)))
        bin_counts = [0] * n_bins
        for e in events:
            idx = min(n_bins - 1, max(0, int(e.time_s / bin_sec)))
            bin_counts[idx] += 1
        flow_series = [
            {
                "t_start": round(i * bin_sec, 2),
                "t_end": round(min((i + 1) * bin_sec, duration), 2),
                "count": bin_counts[i],
                "cumulative": int(sum(bin_counts[: i + 1])),
            }
            for i in range(n_bins)
        ]
        peak_per_min = round(max(bin_counts) * 60.0 / bin_sec, 1) if bin_counts else 0.0

        # 分类、方向、车道统计
        by_class: dict[str, int] = {}
        by_direction: dict[str, int] = {}
        by_lane: dict[str, int] = {}
        forward = reverse = 0
        for e in events:
            by_class[e.cls_name] = by_class.get(e.cls_name, 0) + 1
            by_direction[e.direction_label] = by_direction.get(e.direction_label, 0) + 1
            lane_key = f"车道{e.lane}"
            by_lane[lane_key] = by_lane.get(lane_key, 0) + 1
            if e.direction == "forward":
                forward += 1
            else:
                reverse += 1

        # 速度统计：优先使用越线事件的车速
        event_speeds = [float(e.speed_kmh) for e in events if e.speed_kmh is not None]
        speed_source = "events" if event_speeds else "frames"
        speeds = event_speeds if event_speeds else list(self.frame_speeds)
        speed_stats: dict[str, Any] = {
            "source": speed_source,
            "samples": len(speeds),
            "mean_kmh": round(statistics.mean(speeds), 1) if speeds else 0.0,
            "median_kmh": round(statistics.median(speeds), 1) if speeds else 0.0,
            "p90_kmh": round(_percentile(speeds, 0.9), 1) if speeds else 0.0,
            "max_kmh": round(max(speeds), 1) if speeds else 0.0,
        }
        hist = self._speed_histogram(speeds)
        speed_stats["histogram"] = hist

        # 场景与拥堵指数
        avg_active = statistics.mean(self.active_counts) if self.active_counts else 0.0
        max_active = max(self.active_counts) if self.active_counts else 0
        capacity = max(1, int(self.cfg.capacity))
        density_score = min(1.0, avg_active / capacity)
        mean_speed = speed_stats["mean_kmh"]
        free_flow = max(1.0, float(self.cfg.free_flow_speed_kmh))
        speed_score = min(1.0, max(0.0, 1.0 - mean_speed / free_flow)) if mean_speed > 0 else 0.0
        congestion = 0.5 * density_score + 0.5 * speed_score
        if congestion < 0.3:
            level = "畅通"
        elif congestion < 0.6:
            level = "缓行"
        else:
            level = "拥堵"

        # 每秒平均在场车辆数
        per_sec: list[dict[str, float]] = []
        fps_i = max(1, int(round(self.fps)))
        for i in range(0, len(self.active_counts), fps_i):
            chunk = self.active_counts[i : i + fps_i]
            per_sec.append(
                {"t": round(i / self.fps, 2), "active": round(statistics.mean(chunk), 2)}
            )

        summary: dict[str, Any] = {
            "video": video_info,
            "model": model_info,
            "processing": {
                "frames_processed": frames_processed,
                "elapsed_s": round(elapsed_s, 2),
                "avg_fps": round(frames_processed / elapsed_s, 2) if elapsed_s > 0 else 0.0,
            },
            "counts": {
                "total": len(events),
                "forward": forward,
                "reverse": reverse,
                "by_direction": by_direction,
                "by_class": by_class,
                "by_lane": by_lane,
            },
            "speed": speed_stats,
            "flow": {
                "bin_sec": bin_sec,
                "series": flow_series,
                "peak_per_min": peak_per_min,
            },
            "scene": {
                "avg_active": round(avg_active, 2),
                "max_active": int(max_active),
                "capacity": capacity,
                "density_score": round(density_score, 3),
                "speed_score": round(speed_score, 3),
                "congestion_index": round(congestion, 3),
                "congestion_level": level,
                "free_flow_speed_kmh": free_flow,
                "active_per_sec": per_sec,
            },
        }
        if extra:
            summary.update(extra)
        return summary

    def _speed_histogram(self, speeds: Sequence[float]) -> dict[str, Any]:
        bin_width = 10.0
        max_edge = 120.0
        if speeds:
            top = math.ceil(max(speeds) / bin_width) * bin_width
            max_edge = max(120.0, min(top, 240.0))
        n = int(max_edge / bin_width)
        counts = [0] * n
        for s in speeds:
            idx = min(n - 1, max(0, int(s // bin_width)))
            counts[idx] += 1
        edges = [i * bin_width for i in range(n + 1)]
        return {"bin_width": bin_width, "edges": edges, "counts": counts}
