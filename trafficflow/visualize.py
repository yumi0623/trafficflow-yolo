"""视频帧可视化渲染：检测框、轨迹、计数线、HUD 面板.

为了兼顾画面质量与速度：几何图形（线、框、轨迹、半透明面板）用 OpenCV 绘制，
文字（含中文）用 Pillow 一次性绘制在 RGB 图像上，避免整帧 RGBA 合成带来的开销。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import LineConfig
from .counter import Detection
from .geometry import line_length, point_on_line
from .labels import bgr, class_cn, class_color_rgb
from .utils import find_font


@dataclass
class RenderState:
    frame_idx: int
    time_s: float
    detections: list[Detection] = field(default_factory=list)
    speeds: dict[int, float] = field(default_factory=dict)
    trails: dict[int, deque] = field(default_factory=dict)
    counts: dict[str, Any] = field(default_factory=dict)
    active_count: int = 0
    process_fps: float = 0.0
    avg_speed: float | None = None
    recent_events: list[Any] = field(default_factory=list)
    line: LineConfig | None = None
    progress: float = 0.0
    total_frames: int = 0


def _blend_rect(img: np.ndarray, rect: tuple[int, int, int, int], color_bgr: tuple[int, int, int], alpha: float,
                radius: int = 0) -> None:
    """在图像上绘制半透明圆角/直角矩形（仅混合局部 ROI，速度快）."""
    x1, y1, x2, y2 = rect
    h, w = img.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    overlay = roi.copy()
    if radius > 0:
        cv2.rectangle(overlay, (radius, 0), (x2 - x1 - radius, y2 - y1), color_bgr, -1)
        cv2.rectangle(overlay, (0, radius), (x2 - x1, y2 - y1 - radius), color_bgr, -1)
        for cx, cy in (
            (radius, radius),
            (x2 - x1 - radius, radius),
            (radius, y2 - y1 - radius),
            (x2 - x1 - radius, y2 - y1 - radius),
        ):
            cv2.circle(overlay, (cx, cy), radius, color_bgr, -1)
    else:
        overlay[:] = color_bgr
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0, roi)


class Renderer:
    """将分析状态绘制到视频帧上（支持中文）."""

    def __init__(self, draw_trails: bool = True, draw_speed: bool = True, show_hud: bool = True) -> None:
        self.draw_trails = draw_trails
        self.draw_speed = draw_speed
        self.show_hud = show_hud
        self.font_path = find_font()
        self.has_cn = self.font_path is not None
        self._font_cache: dict[int, ImageFont.ImageFont] = {}

    def _font(self, size: int) -> ImageFont.ImageFont:
        size = max(8, int(size))
        if size in self._font_cache:
            return self._font_cache[size]
        if self.font_path:
            try:
                f = ImageFont.truetype(self.font_path, size=size)
            except Exception:
                f = ImageFont.load_default()
        else:
            f = ImageFont.load_default()
        self._font_cache[size] = f
        return f

    def _t(self, cn: str, en: str) -> str:
        return cn if self.has_cn else en

    # ------------------------------------------------------------------ 主入口
    def draw(self, frame: np.ndarray, state: RenderState) -> np.ndarray:
        img = frame.copy()
        h, w = img.shape[:2]
        s = h / 720.0

        if state.line is not None:
            self._draw_line(img, state.line, s)

        if self.draw_trails:
            for det in state.detections:
                if det.track_id is None:
                    continue
                trail = state.trails.get(det.track_id)
                if not trail or len(trail) < 2:
                    continue
                pts = np.array([[int(p[0]), int(p[1])] for p in trail], dtype=np.int32)
                color = bgr(class_color_rgb(det.cls_name))
                cv2.polylines(img, [pts], False, color, max(1, int(2 * s)), cv2.LINE_AA)

        for det in state.detections:
            self._draw_box(img, det, s)

        # 越线闪光与 "+1"
        for ev in state.recent_events:
            age = state.frame_idx - ev.frame
            if 0 <= age <= 10:
                radius = int((8 + age * 2.4) * s)
                cv2.circle(img, (int(ev.x), int(ev.y)), radius, (0, 215, 255), max(2, int(2 * s)), cv2.LINE_AA)
                txt_pos = (int(ev.x) - int(10 * s), int(ev.y - (44 + age * 2.0) * s))
                color = (255, 255, 255) if ev.direction == "forward" else (60, 146, 251)
                cv2.putText(img, "+1", txt_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.75 * s, (15, 23, 42),
                            max(3, int(5 * s)), cv2.LINE_AA)
                cv2.putText(img, "+1", txt_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.75 * s, color,
                            max(1, int(2 * s)), cv2.LINE_AA)

        if self.show_hud:
            self._draw_hud_bg(img, state, w, h, s)

        if state.total_frames > 0:
            bar_h = max(3, int(4 * s))
            y0 = h - bar_h
            cv2.rectangle(img, (0, y0), (w, h), (42, 23, 15), -1)
            fill_w = int(w * min(1.0, max(0.0, state.progress)))
            cv2.rectangle(img, (0, y0), (fill_w, h), (238, 211, 34), -1)

        # 文字层
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil)
        for det in state.detections:
            self._draw_box_label(draw, det, state, s)
        if self.show_hud:
            self._draw_hud_text(draw, state, s)
        return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

    # ------------------------------------------------------------------ 计数线
    def _draw_line(self, img: np.ndarray, line: LineConfig, s: float) -> None:
        a = (int(line.start[0]), int(line.start[1]))
        b = (int(line.end[0]), int(line.end[1]))
        cv2.line(img, a, b, (42, 23, 15), max(4, int(7 * s)), cv2.LINE_AA)
        cv2.line(img, a, b, (0, 229, 255), max(2, int(4 * s)), cv2.LINE_AA)

        length = line_length(line.start, line.end)
        lanes = max(1, int(line.lanes))
        bounds = line.lane_bounds
        if bounds:
            ts = [0.0] + [float(v) for v in bounds] + [1.0]
        else:
            ts = [i / lanes for i in range(lanes + 1)]
        dx, dy = (line.end[0] - line.start[0]) / (length or 1), (line.end[1] - line.start[1]) / (length or 1)
        nx, ny = -dy, dx
        for t in ts:
            px, py = point_on_line(line.start, line.end, t)
            tick = 12 * s
            p1 = (int(px - nx * tick), int(py - ny * tick))
            p2 = (int(px + nx * tick), int(py + ny * tick))
            cv2.line(img, p1, p2, (42, 23, 15), max(3, int(6 * s)), cv2.LINE_AA)
            cv2.line(img, p1, p2, (255, 255, 255), max(1, int(2 * s)), cv2.LINE_AA)
        for p in (a, b):
            cv2.circle(img, p, int(6 * s), (42, 23, 15), -1, cv2.LINE_AA)
            cv2.circle(img, p, int(4 * s), (0, 229, 255), -1, cv2.LINE_AA)
        cx, cy = point_on_line(line.start, line.end, 0.5)
        arrow_len = 34 * s
        tip = (int(cx + nx * arrow_len), int(cy + ny * arrow_len))
        cv2.arrowedLine(img, (int(cx), int(cy)), tip, (0, 229, 255), max(2, int(3 * s)),
                        cv2.LINE_AA, tipLength=0.35)

    # ------------------------------------------------------------------ 检测框
    def _draw_box(self, img: np.ndarray, det: Detection, s: float) -> None:
        x1, y1, x2, y2 = [int(v) for v in det.box]
        color = bgr(class_color_rgb(det.cls_name))
        thickness = max(2, int(2 * s))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
        cl = max(6, int(10 * s))
        t2 = thickness + 1
        for p1, p2 in (
            ((x1, y1), (x1 + cl, y1)), ((x1, y1), (x1, y1 + cl)),
            ((x2, y1), (x2 - cl, y1)), ((x2, y1), (x2, y1 + cl)),
            ((x1, y2), (x1 + cl, y2)), ((x1, y2), (x1, y2 - cl)),
            ((x2, y2), (x2 - cl, y2)), ((x2, y2), (x2, y2 - cl)),
        ):
            cv2.line(img, p1, p2, color, t2, cv2.LINE_AA)

    def _box_label_text(self, det: Detection, state: RenderState, s: float) -> str:
        tid = f"#{det.track_id}" if det.track_id is not None else ""
        # 远处小目标只显示编号，避免画面中央标签过度拥挤
        if det.height < 26 * s:
            return tid or ""
        name = class_cn(det.cls_name) if self.has_cn else det.cls_name
        parts = [tid, name]
        if self.draw_speed and det.track_id is not None and det.track_id in state.speeds:
            parts.append(f"{state.speeds[det.track_id]:.0f}km/h")
        return " ".join(p for p in parts if p)

    def _draw_box_label(self, draw: ImageDraw.ImageDraw, det: Detection, state: RenderState, s: float) -> None:
        x1, y1 = int(det.box[0]), int(det.box[1])
        text = self._box_label_text(det, state, s)
        if not text:
            return
        font = self._font(max(10, int(13 * s)))
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        pad = max(2, int(4 * s))
        lx1 = max(0, x1)
        ly2 = max(th + pad * 2, y1 - 1)
        ly1 = ly2 - th - pad * 2
        color = class_color_rgb(det.cls_name)
        draw.rectangle([lx1, ly1, lx1 + tw + pad * 2, ly2], fill=color)
        draw.text((lx1 + pad, ly1 + pad - bbox[1]), text, font=font, fill=(10, 18, 32))

    # ------------------------------------------------------------------ HUD
    def _hud_geometry(self, s: float) -> dict[str, Any]:
        px, py = int(16 * s), int(16 * s)
        pw, ph = int(340 * s), int(226 * s)
        fy = py + 116 * s
        return {"px": px, "py": py, "pw": pw, "ph": ph, "fy": fy}

    def _draw_hud_bg(self, img: np.ndarray, state: RenderState, w: int, h: int, s: float) -> None:
        g = self._hud_geometry(s)
        px, py, pw, ph, fy = g["px"], g["py"], g["pw"], g["ph"], g["fy"]
        _blend_rect(img, (px, py, px + pw, py + ph), (30, 16, 10), 0.80, radius=int(14 * s))
        cv2.rectangle(img, (px, py), (px + pw, py + ph), (248, 189, 56), max(1, int(1.2 * s)), cv2.LINE_AA)
        _blend_rect(img, (px + int(16 * s), int(fy), px + int(162 * s), int(fy + 30 * s)), (178, 145, 8), 0.45, radius=int(8 * s))
        _blend_rect(img, (px + int(172 * s), int(fy), px + int(318 * s), int(fy + 30 * s)), (18, 52, 154), 0.45, radius=int(8 * s))

    def _draw_hud_text(self, draw: ImageDraw.ImageDraw, state: RenderState, s: float) -> None:
        g = self._hud_geometry(s)
        px, py, pw, fy = g["px"], g["py"], g["pw"], g["fy"]
        counts = state.counts or {}
        total = counts.get("total", 0)
        fwd = counts.get("forward", 0)
        rev = counts.get("reverse", 0)
        by_class: dict[str, int] = counts.get("by_class", {})

        draw.ellipse([px + 16 * s, py + 17 * s, px + 26 * s, py + 27 * s], fill=(34, 211, 238))
        draw.text((px + 34 * s, py + 11 * s), "TrafficFlow-YOLO",
                  font=self._font(18 * s), fill=(241, 245, 249))
        sub = self._t("实时交通流量监测", "Traffic Flow Monitor")
        sub_font = self._font(12 * s)
        sub_w = draw.textbbox((0, 0), sub, font=sub_font)[2]
        title_end = px + 34 * s + draw.textbbox((0, 0), "TrafficFlow-YOLO", font=self._font(18 * s))[2]
        sub_x = px + pw - 14 * s - sub_w
        if sub_x > title_end + 8 * s:
            draw.text((sub_x, py + 15 * s), sub, font=sub_font, fill=(148, 163, 184))

        draw.text((px + 18 * s, py + 46 * s), self._t("总计数", "TOTAL"), font=self._font(13 * s),
                  fill=(148, 163, 184))
        draw.text((px + 16 * s, py + 56 * s), f"{total}", font=self._font(42 * s), fill=(34, 211, 238))
        draw.text((px + 26 * s + len(str(total)) * 24 * s, py + 78 * s), self._t("辆", "veh"),
                  font=self._font(14 * s), fill=(148, 163, 184))

        fwd_label = counts.get("forward_label", self._t("正向", "Forward"))
        rev_label = counts.get("reverse_label", self._t("反向", "Reverse"))
        draw.text((px + 26 * s, fy + 6 * s), f"↓ {fwd_label}  {fwd}", font=self._font(15 * s),
                  fill=(103, 232, 249))
        draw.text((px + 182 * s, fy + 6 * s), f"↑ {rev_label}  {rev}", font=self._font(15 * s),
                  fill=(253, 186, 116))

        cy = fy + 40 * s
        parts = []
        for name in ("car", "truck", "bus", "motorcycle"):
            if by_class.get(name, 0) > 0 or name == "car":
                cn = class_cn(name) if self.has_cn else name
                parts.append(f"{cn} {by_class.get(name, 0)}")
        draw.text((px + 18 * s, cy), "  ".join(parts), font=self._font(14 * s), fill=(226, 232, 240))

        sy = cy + 26 * s
        avg_speed_txt = "--" if state.avg_speed is None else f"{state.avg_speed:.1f}"
        line1 = (
            f"{self._t('当前车辆', 'Active')} {state.active_count}   "
            f"{self._t('平均车速', 'Avg speed')} {avg_speed_txt} km/h"
        )
        draw.text((px + 18 * s, sy), line1, font=self._font(13 * s), fill=(203, 213, 225))
        line2 = (
            f"{self._t('处理速度', 'Speed')} {state.process_fps:.1f} FPS   "
            f"{self._t('时间', 'Time')} {state.time_s:.1f}s"
        )
        draw.text((px + 18 * s, sy + 20 * s), line2, font=self._font(13 * s), fill=(148, 163, 184))
        wrong = int(counts.get("wrong_way", 0) or 0)
        if wrong > 0:
            draw.text((px + 228 * s, sy + 20 * s), f"{self._t('异常', 'Anom')} {wrong}",
                      font=self._font(13 * s), fill=(248, 113, 113))
