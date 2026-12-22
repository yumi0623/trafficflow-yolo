"""多目标越线计数器.

在原始“前后帧异侧即计数”的基础上增加了三项稳健性设计：
1. 迟滞带（hysteresis）：目标必须真正越过计数线两侧的缓冲区才被确认换侧；
2. 连续确认（confirm_frames）：需连续若干帧位于新一侧才判定越线；
3. 事件去重（dedup）：抑制跟踪 ID 切换导致的同一车辆重复计数。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Iterable, Sequence

from .config import LineConfig
from .geometry import line_length, projection_t, segment_intersection, signed_distance


@dataclass
class Detection:
    """单帧中的一个车辆检测/跟踪结果."""

    track_id: int | None
    cls_id: int
    cls_name: str
    conf: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2
    anchor: tuple[float, float]  # 车辆接地点：检测框底边中点

    @property
    def width(self) -> float:
        return self.box[2] - self.box[0]

    @property
    def height(self) -> float:
        return self.box[3] - self.box[1]


@dataclass
class CrossEvent:
    """一次越线事件."""

    event_id: int
    track_id: int
    cls_id: int
    cls_name: str
    conf: float
    line: str
    direction: str  # forward / reverse
    direction_label: str
    lane: int  # 从 1 开始
    frame: int
    time_s: float
    x: float
    y: float
    speed_kmh: float | None = None
    is_wrong_way: bool = False

    def to_row(self) -> dict:
        return {
            "event_id": self.event_id,
            "track_id": self.track_id,
            "class": self.cls_name,
            "line": self.line,
            "direction": self.direction,
            "direction_label": self.direction_label,
            "lane": self.lane,
            "frame": self.frame,
            "time_s": round(self.time_s, 3),
            "x": round(self.x, 1),
            "y": round(self.y, 1),
            "speed_kmh": None if self.speed_kmh is None else round(self.speed_kmh, 1),
            "is_wrong_way": int(self.is_wrong_way),
        }


@dataclass
class _TrackState:
    first_frame: int
    last_seen: int
    age: int = 0
    confirmed_side: int = 0  # +1: 直线右侧/下方, -1: 左侧/上方, 0: 未确认
    last_pos: tuple[float, float] = (0.0, 0.0)
    pending_side: int = 0
    pending_count: int = 0
    counted: bool = False
    history: deque = field(default_factory=lambda: deque(maxlen=24))


@dataclass
class _RecentEvent:
    frame: int
    t: float
    direction: str
    track_id: int


def summarize_events(events: Sequence[CrossEvent]) -> dict:
    """汇总有效事件（排除异常方向）的分类/方向/车道计数."""
    valid = [e for e in events if not e.is_wrong_way]
    by_class: dict[str, int] = {}
    by_direction: dict[str, int] = {}
    by_lane: dict[str, int] = {}
    forward = reverse = 0
    for e in valid:
        by_class[e.cls_name] = by_class.get(e.cls_name, 0) + 1
        by_direction[e.direction_label] = by_direction.get(e.direction_label, 0) + 1
        lane_key = f"车道{e.lane}"
        by_lane[lane_key] = by_lane.get(lane_key, 0) + 1
        if e.direction == "forward":
            forward += 1
        else:
            reverse += 1
    return {
        "total": len(valid),
        "forward": forward,
        "reverse": reverse,
        "by_class": by_class,
        "by_direction": by_direction,
        "by_lane": by_lane,
        "wrong_way": len(events) - len(valid),
        "all_events": len(events),
    }


def lane_index(t: float, line: LineConfig) -> int:
    """根据沿计数线的归一化位置 t 计算车道编号（从 1 开始）."""
    bounds = line.lane_bounds
    if bounds:
        edges = [0.0] + [float(b) for b in bounds] + [1.0]
        for i in range(len(edges) - 1):
            if edges[i] <= t < edges[i + 1]:
                return i + 1
        return len(edges) - 1 if t >= edges[-1] else 1
    lanes = max(1, int(line.lanes))
    idx = int(t * lanes)
    return min(max(idx, 0), lanes - 1) + 1


class LineCounter:
    """支持双向、分车道、分类别统计的虚拟线计数器."""

    def __init__(
        self,
        lines: Sequence[LineConfig],
        fps: float,
        max_missing_frames: int = 120,
    ) -> None:
        self.lines: list[LineConfig] = list(lines)
        self.fps = fps if fps and fps > 0 else 25.0
        self.max_missing_frames = max_missing_frames
        self._states: dict[tuple[str, int], _TrackState] = {}
        self._recent: dict[str, deque[_RecentEvent]] = {
            ln.name: deque(maxlen=64) for ln in self.lines
        }
        self.events: list[CrossEvent] = []
        self._next_event_id = 1

    # ------------------------------------------------------------------ 统计接口
    @property
    def total(self) -> int:
        return len(self.events)

    def counts_by(self, key: str) -> dict[str, int]:
        result: dict[str, int] = {}
        for e in self.events:
            if key == "class":
                k = e.cls_name
            elif key == "direction":
                k = e.direction
            elif key == "direction_label":
                k = e.direction_label
            elif key == "lane":
                k = f"车道{e.lane}"
            else:
                k = str(getattr(e, key, ""))
            result[k] = result.get(k, 0) + 1
        return result

    # ------------------------------------------------------------------ 核心更新
    def update(
        self,
        frame_idx: int,
        time_s: float,
        detections: Iterable[Detection],
        speeds: dict[int, float] | None = None,
        flows: dict[int, list[float]] | None = None,
    ) -> list[CrossEvent]:
        """处理当前帧所有检测，返回本帧新产生的越线事件.

        flows 为可选的 {track_id: 最近若干帧框内竖直光流位移列表}，用于方向校验。
        """
        new_events: list[CrossEvent] = []
        seen: set[tuple[str, int]] = set()
        det_list = [d for d in detections if d.track_id is not None]
        speeds = speeds or {}
        flows = flows or {}

        for det in det_list:
            tid = int(det.track_id)
            for line in self.lines:
                key = (line.name, tid)
                seen.add(key)
                st = self._states.get(key)
                if st is None:
                    st = _TrackState(first_frame=frame_idx, last_seen=frame_idx)
                    self._states[key] = st
                st.last_seen = frame_idx
                st.age += 1

                dist = signed_distance(det.anchor, line.start, line.end)
                st.history.append((frame_idx, dist))
                h = max(0.0, float(line.hysteresis_px))
                if dist > h:
                    cand = 1
                elif dist < -h:
                    cand = -1
                else:
                    cand = 0

                # 尚未确定初始侧
                if st.confirmed_side == 0:
                    if cand != 0:
                        st.confirmed_side = cand
                        st.last_pos = det.anchor
                    continue

                # 位于迟滞带内：不更新确认位置，重置待确认计数
                if cand == 0:
                    st.pending_side = 0
                    st.pending_count = 0
                    continue

                # 仍在原侧：刷新确认位置
                if cand == st.confirmed_side:
                    st.last_pos = det.anchor
                    st.pending_side = 0
                    st.pending_count = 0
                    continue

                # 候选进入另一侧
                if cand == st.pending_side:
                    st.pending_count += 1
                else:
                    st.pending_side = cand
                    st.pending_count = 1

                confirm = max(1, int(line.confirm_frames))
                if st.pending_count < confirm:
                    continue

                # 换侧确认：判定越线
                p0, p1 = st.last_pos, det.anchor
                inter = segment_intersection(p0, p1, line.start, line.end)
                direction = "forward" if st.confirmed_side < 0 else "reverse"
                if (
                    inter is not None
                    and not st.counted
                    and st.age >= line.min_track_age
                    and self._motion_ok(st, direction, line, frame_idx)
                    and self._flow_ok(direction, line, flows, tid)
                ):
                    (ix, iy), _u, t = inter
                    label = (
                        line.forward_label if direction == "forward" else line.reverse_label
                    )
                    if not self._is_duplicate(line, frame_idx, t, direction):
                        legal = str(line.legal_direction or "both").lower()
                        wrong_way = legal in ("forward", "reverse") and direction != legal
                        ev = CrossEvent(
                            event_id=self._next_event_id,
                            track_id=tid,
                            cls_id=det.cls_id,
                            cls_name=det.cls_name,
                            conf=float(det.conf),
                            line=line.name,
                            direction=direction,
                            direction_label=label,
                            lane=lane_index(t, line),
                            frame=frame_idx,
                            time_s=time_s,
                            x=ix,
                            y=iy,
                            speed_kmh=speeds.get(tid),
                            is_wrong_way=wrong_way,
                        )
                        self._next_event_id += 1
                        self.events.append(ev)
                        new_events.append(ev)
                        self._recent[line.name].append(
                            _RecentEvent(frame_idx, t, direction, tid)
                        )
                    st.counted = True

                # 无论是否计数，状态切换到新侧
                st.confirmed_side = cand
                st.last_pos = det.anchor
                st.pending_side = 0
                st.pending_count = 0

        # 清理长时间消失的轨迹状态
        if frame_idx % 30 == 0:
            stale = [
                k for k, v in self._states.items() if frame_idx - v.last_seen > self.max_missing_frames
            ]
            for k in stale:
                del self._states[k]
        return new_events

    def _is_duplicate(self, line: LineConfig, frame_idx: int, t: float, direction: str) -> bool:
        """检测是否为跟踪 ID 切换造成的重复事件（忽略类别，类别可能在切换时抖动）."""
        recent = self._recent.get(line.name)
        if not recent:
            return False
        length = line_length(line.start, line.end)
        for r in recent:
            if r.direction != direction:
                continue
            if frame_idx - r.frame > line.dedup_frames:
                continue
            if abs(r.t - t) * length <= line.dedup_dist_px:
                return True
        return False

    def _motion_ok(self, st: _TrackState, direction: str, line: LineConfig, frame_idx: int) -> bool:
        """运动一致性校验：最近窗口内有符号距离应呈与越线方向一致的线性趋势.

        真实车辆匀速穿过计数线时，接地点到直线的距离近似线性变化且斜率较大；
        跟踪 ID 跳变或检测框抖动则表现为斜率小、拟合优度低，借此抑制误计数。
        """
        window = max(3, int(line.motion_window))
        samples = [(f, d) for f, d in st.history if frame_idx - f <= window]
        if len(samples) < 3:
            return True
        n = len(samples)
        mean_f = sum(f for f, _ in samples) / n
        mean_d = sum(d for _, d in samples) / n
        sxx = sum((f - mean_f) ** 2 for f, _ in samples)
        if sxx <= 1e-9:
            return False
        sxy = sum((f - mean_f) * (d - mean_d) for f, d in samples)
        syy = sum((d - mean_d) ** 2 for _, d in samples)
        slope = sxy / sxx
        if direction == "forward":
            if slope < line.min_slope:
                return False
        else:
            if slope > -line.min_slope:
                return False
        if syy <= 1e-9:
            return False
        ss_res = sum((d - (mean_d + slope * (f - mean_f))) ** 2 for f, d in samples)
        r2 = 1.0 - ss_res / syy
        return r2 >= line.min_r2

    def _flow_ok(
        self, direction: str, line: LineConfig, flows: dict[int, list[float]], tid: int
    ) -> bool:
        """光流方向校验：框内像素运动方向应与越线方向一致.

        若该目标缺少光流观测（如目标过小、纹理不足），则不做否决，避免漏计。
        """
        if not line.use_flow_check:
            return True
        vals = flows.get(tid)
        if not vals:
            return True
        recent = vals[-max(1, int(line.flow_window)):]
        ordered = sorted(recent)
        median_dy = ordered[len(ordered) // 2]
        if direction == "forward":
            return median_dy >= line.min_flow_px
        return median_dy <= -line.min_flow_px
