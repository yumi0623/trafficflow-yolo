"""视频分析流水线：检测 -> 跟踪 -> 越线计数 -> 车速估计 -> 流量分析 -> 渲染输出."""

from __future__ import annotations

import csv
import subprocess
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from .analytics import FlowAnalytics
from .charts import generate_all_charts
from .config import AnalysisConfig
from .counter import CrossEvent, Detection, LineCounter, summarize_events
from .geometry import signed_distance
from .motion import SparseFlowEstimator
from .speed import build_speed_estimator
from .utils import ensure_dir, resolve_path, save_json, to_jsonable
from .visualize import Renderer, RenderState


class H264Writer:
    """优先使用 ffmpeg 写入浏览器可播放的 H.264 MP4，失败时回退 OpenCV."""

    def __init__(self, path: str | Path, width: int, height: int, fps: float, crf: int = 23) -> None:
        self.path = str(path)
        self.proc: subprocess.Popen | None = None
        self.cv_writer: cv2.VideoWriter | None = None
        self.width, self.height, self.fps = width, height, fps
        try:
            import imageio_ffmpeg

            exe = imageio_ffmpeg.get_ffmpeg_exe()
            cmd = [
                exe, "-y", "-loglevel", "error",
                "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
                "-s", f"{width}x{height}", "-r", f"{fps:.3f}", "-i", "-",
                "-an", "-vcodec", "libx264", "-preset", "veryfast", "-crf", str(crf),
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", self.path,
            ]
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                         stderr=subprocess.DEVNULL)
        except Exception:
            self.proc = None
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self.cv_writer = cv2.VideoWriter(self.path, fourcc, fps, (width, height))

    def write(self, frame: np.ndarray) -> None:
        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            frame = cv2.resize(frame, (self.width, self.height))
        if self.proc is not None and self.proc.stdin is not None:
            try:
                self.proc.stdin.write(frame.tobytes())
                return
            except Exception:
                pass
        if self.cv_writer is not None:
            self.cv_writer.write(frame)

    def close(self) -> None:
        if self.proc is not None:
            try:
                if self.proc.stdin:
                    self.proc.stdin.close()
                self.proc.wait(timeout=90)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None
        if self.cv_writer is not None:
            self.cv_writer.release()
            self.cv_writer = None


@dataclass
class PipelineResult:
    summary: dict[str, Any]
    events: list[CrossEvent]
    output_dir: str
    video_path: str | None = None
    charts: dict[str, str] = field(default_factory=dict)
    elapsed_s: float = 0.0


def resolve_device(device: str | int | None) -> str:
    try:
        import torch

        if device in (None, "", "auto"):
            return "0" if torch.cuda.is_available() else "cpu"
        if str(device) != "cpu" and not torch.cuda.is_available():
            return "cpu"
    except Exception:
        return "cpu"
    return str(device)


def _probe_video(cap: cv2.VideoCapture) -> dict[str, Any]:
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 0 or fps > 240:
        fps = 25.0
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    return {
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "frames": frames,
        "duration_s": round(frames / fps, 2) if frames > 0 else 0.0,
    }


class VideoPipeline:
    """可复用的视频分析流水线."""

    def __init__(
        self,
        cfg: AnalysisConfig,
        progress_cb: Callable[[dict[str, Any]], None] | None = None,
        frame_cb: Callable[[bytes, dict[str, Any]], None] | None = None,
        stop_event: threading.Event | None = None,
    ) -> None:
        self.cfg = cfg
        self.progress_cb = progress_cb
        self.frame_cb = frame_cb
        self.stop_event = stop_event

    def run(
        self,
        source: str | int,
        output_dir: str | Path,
        save_video: bool | None = None,
        make_charts: bool = True,
        video_name: str = "annotated.mp4",
    ) -> PipelineResult:
        from ultralytics import YOLO

        cfg = self.cfg
        out_dir = ensure_dir(output_dir)
        if isinstance(source, str) and source.isdigit():
            source = int(source)
        if isinstance(source, str):
            source = str(resolve_path(source))
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"无法打开视频源: {source}")

        info = _probe_video(cap)
        width, height, fps, total_frames = info["width"], info["height"], info["fps"], info["frames"]
        if width <= 0 or height <= 0:
            cap.release()
            raise RuntimeError("无法读取视频尺寸")

        # 可选缩放（同时缩放标定坐标）
        scale = 1.0
        if cfg.resize_width and width > cfg.resize_width:
            scale = cfg.resize_width / float(width)
            width = int(round(width * scale))
            height = int(round(height * scale))
            cfg.line.start = [cfg.line.start[0] * scale, cfg.line.start[1] * scale]
            cfg.line.end = [cfg.line.end[0] * scale, cfg.line.end[1] * scale]
            if cfg.speed.src_points:
                cfg.speed.src_points = [[p[0] * scale, p[1] * scale] for p in cfg.speed.src_points]

        device = resolve_device(cfg.device)
        model_path = cfg.resolved_model()
        model = YOLO(model_path)
        model_name = Path(model_path).name
        names: dict[int, str] = dict(model.names)

        counter = LineCounter([cfg.line], fps)
        speed_estimator = build_speed_estimator(cfg.speed, fps)
        analytics = FlowAnalytics(cfg.analytics, fps)
        renderer = Renderer(cfg.render.draw_trails, cfg.render.draw_speed, cfg.render.show_hud)
        flow_estimator = SparseFlowEstimator() if cfg.line.use_flow_check else None
        flow_hist: dict[int, deque] = defaultdict(
            lambda: deque(maxlen=max(3, int(cfg.line.flow_window)))
        )

        do_video = cfg.render.draw_video if save_video is None else bool(save_video)
        video_path: str | None = None
        writer: H264Writer | None = None
        if do_video:
            video_path = str(Path(out_dir) / video_name)
            writer = H264Writer(video_path, width, height, fps)

        trails: dict[int, deque] = defaultdict(lambda: deque(maxlen=18))
        processed = 0
        t0 = time.time()
        warmup_s = 0.0
        steady_frames = 0
        last_progress = 0.0
        stopped = False

        while True:
            if self.stop_event is not None and self.stop_event.is_set():
                stopped = True
                break
            ok, frame = cap.read()
            if not ok:
                break
            if scale != 1.0:
                frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)
            frame_idx = processed
            time_s = frame_idx / fps

            results = model.track(
                frame,
                persist=True,
                tracker=cfg.tracker,
                conf=cfg.conf,
                iou=cfg.iou,
                classes=cfg.classes,
                imgsz=cfg.imgsz,
                device=device,
                verbose=False,
            )
            res = results[0]
            dets: list[Detection] = []
            boxes = res.boxes
            if boxes is not None and boxes.id is not None:
                try:
                    ids = boxes.id.int().cpu().tolist()
                    clss = boxes.cls.int().cpu().tolist()
                    confs = boxes.conf.cpu().tolist()
                    xyxy = boxes.xyxy.cpu().numpy()
                    for tid, cid, cf, box in zip(ids, clss, confs, xyxy):
                        x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
                        anchor = ((x1 + x2) / 2.0, y2)
                        dets.append(
                            Detection(
                                track_id=int(tid),
                                cls_id=int(cid),
                                cls_name=names.get(int(cid), str(cid)),
                                conf=float(cf),
                                box=(x1, y1, x2, y2),
                                anchor=anchor,
                            )
                        )
                except Exception:
                    dets = []

            speeds: dict[int, float] = {}
            for det in dets:
                if det.track_id is None:
                    continue
                trails[det.track_id].append(det.anchor)
                # 目标被画面下边缘截断时接地点不随车辆移动，跳过测速以免速度被低估
                if speed_estimator is not None and det.anchor[1] < height - 2:
                    sp = speed_estimator.update(det.track_id, det.anchor, frame_idx)
                    if sp is not None:
                        speeds[det.track_id] = sp

            # 稀疏光流方向校验所需的框内运动矢量
            flow_map: dict[int, list[float]] = {}
            if flow_estimator is not None:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                # 仅对计数线附近的目标计算光流，降低耗时
                near_dets = [
                    d for d in dets
                    if abs(signed_distance(d.anchor, cfg.line.start, cfg.line.end)) <= 80.0
                ]
                dy_map = flow_estimator.update(gray, near_dets)
                for tid, dy in dy_map.items():
                    flow_hist[tid].append(dy)
                flow_map = {
                    d.track_id: list(flow_hist[d.track_id])
                    for d in dets
                    if d.track_id is not None and d.track_id in flow_hist
                }

            new_events = counter.update(frame_idx, time_s, dets, speeds, flow_map)
            active_speeds = [speeds[d.track_id] for d in dets if d.track_id in speeds]
            analytics.update_frame(frame_idx, len(dets), active_speeds)

            # 首帧包含 CUDA 初始化等一次性开销，不计入稳态处理速度
            if processed == 0:
                warmup_s = time.time() - t0
                t0 = time.time()
                steady_frames = 0
            else:
                steady_frames += 1
            elapsed = max(1e-6, time.time() - t0)
            proc_fps = (steady_frames / elapsed) if steady_frames > 0 else 0.0
            summary_counts = summarize_events(counter.events)
            counts_view = {
                **summary_counts,
                "forward_label": cfg.line.forward_label,
                "reverse_label": cfg.line.reverse_label,
            }
            avg_speed = float(np.mean(active_speeds)) if active_speeds else None
            progress = (processed / total_frames) if total_frames > 0 else 0.0

            state = RenderState(
                frame_idx=frame_idx,
                time_s=time_s,
                detections=dets,
                speeds=speeds,
                trails=trails,
                counts=counts_view,
                active_count=len(dets),
                process_fps=proc_fps,
                avg_speed=avg_speed,
                recent_events=counter.events[-12:],
                line=cfg.line,
                progress=progress,
                total_frames=total_frames,
            )
            annotated = renderer.draw(frame, state) if (writer is not None or self.frame_cb) else frame
            if writer is not None:
                writer.write(annotated)

            info_payload = {
                "frame": processed,
                "total_frames": total_frames,
                "progress": min(1.0, progress),
                "fps": round(proc_fps, 1),
                "elapsed_s": round(elapsed, 2),
                "counts": counts_view,
                "active": len(dets),
                "avg_speed": None if avg_speed is None else round(avg_speed, 1),
                "new_events": len(new_events),
            }
            if self.frame_cb is not None:
                small = annotated
                if annotated.shape[1] > 960:
                    r = 960.0 / annotated.shape[1]
                    small = cv2.resize(annotated, (960, int(annotated.shape[0] * r)))
                ok_jpg, buf = cv2.imencode(
                    ".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), int(cfg.render.jpeg_quality)]
                )
                if ok_jpg:
                    self.frame_cb(buf.tobytes(), info_payload)
            if self.progress_cb is not None:
                now = time.time()
                if now - last_progress >= 0.1 or processed == 0:
                    self.progress_cb(info_payload)
                    last_progress = now

            processed += 1
            if cfg.max_frames and processed >= cfg.max_frames:
                break

        cap.release()
        if writer is not None:
            writer.close()
        elapsed_total = max(1e-6, time.time() - t0)

        video_info = {
            **info,
            "width": width,
            "height": height,
            "processed_frames": processed,
        }
        model_info = {
            "model": model_name,
            "tracker": cfg.tracker,
            "conf": cfg.conf,
            "iou": cfg.iou,
            "imgsz": cfg.imgsz,
            "device": device,
            "classes": [names.get(c, str(c)) for c in cfg.classes],
        }
        valid_events = [e for e in counter.events if not e.is_wrong_way]
        wrong_way_events = [e for e in counter.events if e.is_wrong_way]
        summary = analytics.finalize(
            valid_events,
            processed,
            elapsed_total,
            video_info,
            model_info,
            extra={
                "line": to_jsonable(cfg.line),
                "speed_config": to_jsonable(cfg.speed),
                "output": {"video": video_path},
                "stopped_early": stopped,
            },
        )
        summary["processing"]["total_elapsed_s"] = round(elapsed_total + warmup_s, 2)
        summary["processing"]["warmup_s"] = round(warmup_s, 2)
        summary["counts"]["wrong_way"] = len(wrong_way_events)
        summary["counts"]["all_events"] = len(counter.events)
        summary["wrong_way_events"] = [e.to_row() for e in wrong_way_events]

        # 事件明细
        rows = [e.to_row() for e in counter.events]
        events_csv = Path(out_dir) / "events.csv"
        fieldnames = [
            "event_id", "track_id", "class", "line", "direction", "direction_label",
            "lane", "frame", "time_s", "x", "y", "speed_kmh", "is_wrong_way",
        ]
        with open(events_csv, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for row in rows:
                w.writerow(row)
        summary["output"]["events_csv"] = str(events_csv)

        charts: dict[str, str] = {}
        if make_charts:
            try:
                charts = generate_all_charts(summary, out_dir)
            except Exception as exc:  # 图表失败不影响主流程
                summary["chart_error"] = str(exc)
                charts = {}
        summary["output"]["charts"] = charts

        summary_path = Path(out_dir) / "summary.json"
        summary["output"]["summary_json"] = str(summary_path)
        save_json(summary, summary_path)

        final_info = {
            "frame": processed,
            "total_frames": total_frames,
            "progress": 1.0 if not stopped else (processed / total_frames if total_frames else 0.0),
            "fps": round(steady_frames / max(elapsed_total, 1e-6), 1),
            "elapsed_s": round(elapsed_total + warmup_s, 2),
            "counts": {
                **summarize_events(counter.events),
                "forward_label": cfg.line.forward_label,
                "reverse_label": cfg.line.reverse_label,
            },
            "active": 0,
            "avg_speed": summary["speed"]["mean_kmh"],
            "new_events": 0,
        }
        if self.progress_cb is not None:
            self.progress_cb(final_info)

        return PipelineResult(
            summary=summary,
            events=counter.events,
            output_dir=str(out_dir),
            video_path=video_path,
            charts=charts,
            elapsed_s=elapsed_total,
        )
