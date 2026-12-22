"""TrafficFlow-YOLO Web 可视化平台（Flask）.

启动方式:
    python app.py                # 默认 http://127.0.0.1:7860
    python cli.py web --port 7860
"""

from __future__ import annotations

import csv
import math
import shutil
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Any

import cv2
import yaml
from flask import Flask, Response, abort, jsonify, render_template, request, send_file

from trafficflow import PROJECT_ROOT, __version__
from trafficflow.config import (
    AnalysisConfig,
    AnalyticsConfig,
    LineConfig,
    RenderConfig,
    SpeedConfig,
)
from trafficflow.pipeline import VideoPipeline, resolve_device
from trafficflow.utils import ensure_dir, to_jsonable

OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "web"
DEMO_VIDEO = PROJECT_ROOT / "demo" / "input" / "las_vegas_traffic.mp4"
DEMO_CONFIG = PROJECT_ROOT / "configs" / "las_vegas.yaml"
ALLOWED_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
CHART_NAMES = {
    "flow": "chart_flow.png",
    "class": "chart_class.png",
    "lane": "chart_lane.png",
    "speed": "chart_speed.png",
}
MODELS = {
    "yolo11n": "models/yolo11n.pt",
    "yolo11s": "models/yolo11s.pt",
}
TRACKERS = {"botsort.yaml", "bytetrack.yaml"}

JOBS: dict[str, "Job"] = {}
JOBS_LOCK = threading.Lock()


class Job:
    def __init__(self, job_id: str, video_path: Path, meta: dict[str, Any]) -> None:
        self.id = job_id
        self.dir = ensure_dir(OUTPUT_ROOT / job_id)
        self.video_path = video_path
        self.meta = meta
        self.state = "uploaded"  # uploaded / running / done / error / stopped
        self.progress = 0.0
        self.info: dict[str, Any] = {}
        self.latest_jpeg: bytes | None = None
        self.summary: dict[str, Any] | None = None
        self.error: str | None = None
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.started_at: float | None = None
        self.finished_at: float | None = None
        self.config_dict: dict[str, Any] | None = None


def _probe_video(path: Path) -> dict[str, Any] | None:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 0 or fps > 240:
        fps = 25.0
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    ok, frame = cap.read()
    cap.release()
    if not ok or width <= 0 or height <= 0:
        return None
    return {
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "frames": frames,
        "duration_s": round(frames / fps, 2) if frames > 0 else 0.0,
        "frame": frame,
    }


def _create_job(video_path: Path, meta: dict[str, Any], frame) -> Job:
    job_id = uuid.uuid4().hex[:10]
    job = Job(job_id, video_path, meta)
    cv2.imwrite(str(job.dir / "frame.jpg"), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    with JOBS_LOCK:
        JOBS[job_id] = job
    return job


def _job_payload(job: Job) -> dict[str, Any]:
    return {
        "job_id": job.id,
        "meta": job.meta,
        "frame_url": f"/api/job/{job.id}/frame",
    }


def _demo_defaults() -> dict[str, Any]:
    cfg = AnalysisConfig.from_yaml(DEMO_CONFIG)
    return {
        "line": {"start": cfg.line.start, "end": cfg.line.end},
        "lanes": cfg.line.lanes,
        "legal_direction": cfg.line.legal_direction,
        "conf": cfg.conf,
        "model": "yolo11s",
        "imgsz": cfg.imgsz,
        "tracker": cfg.tracker,
        "speed": {
            "enabled": cfg.speed.enabled,
            "mode": cfg.speed.mode,
            "src_points": cfg.speed.src_points,
            "dst_points": cfg.speed.dst_points,
            "road_width_m": 18.0,
        },
    }


def _default_line(meta: dict[str, Any]) -> dict[str, Any]:
    w, h = meta["width"], meta["height"]
    y = round(h * 0.72)
    return {
        "line": {"start": [round(w * 0.25), y], "end": [round(w * 0.78), y]},
        "lanes": 5,
        "legal_direction": "both",
        "conf": 0.25,
        "model": "yolo11s",
        "imgsz": 960,
        "tracker": "botsort.yaml",
        "speed": {"enabled": True, "mode": "linear", "road_width_m": 18.0},
    }


def _build_config(data: dict[str, Any], meta: dict[str, Any]) -> AnalysisConfig:
    w, h = float(meta["width"]), float(meta["height"])

    def clamp_point(p: Any, default: tuple[float, float]) -> list[float]:
        try:
            x = min(max(float(p[0]), 0.0), w - 1.0)
            y = min(max(float(p[1]), 0.0), h - 1.0)
            return [round(x, 1), round(y, 1)]
        except Exception:
            return [round(default[0], 1), round(default[1], 1)]

    line_in = data.get("line") or {}
    start = clamp_point(line_in.get("start"), (w * 0.25, h * 0.72))
    end = clamp_point(line_in.get("end"), (w * 0.78, h * 0.72))
    if math.hypot(end[0] - start[0], end[1] - start[1]) < 20:
        start = [round(w * 0.25), round(h * 0.72)]
        end = [round(w * 0.78), round(h * 0.72)]
    lanes = min(12, max(1, int(data.get("lanes", 5))))
    legal = str(data.get("legal_direction", "both")).lower()
    if legal not in ("both", "forward", "reverse"):
        legal = "both"
    conf = min(0.9, max(0.05, float(data.get("conf", 0.25))))
    model_key = str(data.get("model", "yolo11s"))
    model_path = MODELS.get(model_key, MODELS["yolo11s"])
    default_imgsz = 640 if model_key == "yolo11n" else 1280
    imgsz = int(data.get("imgsz") or default_imgsz)
    if imgsz not in (640, 960, 1280):
        imgsz = default_imgsz
    tracker = str(data.get("tracker", "botsort.yaml"))
    if tracker not in TRACKERS:
        tracker = "botsort.yaml"

    speed_in = data.get("speed") or {}
    speed_enabled = bool(speed_in.get("enabled", True))
    if speed_enabled and speed_in.get("mode") == "homography" and speed_in.get("src_points"):
        speed_cfg = SpeedConfig(
            enabled=True,
            mode="homography",
            src_points=speed_in["src_points"],
            dst_points=speed_in.get("dst_points") or [],
            smooth_window=5,
            max_speed_kmh=80,
            min_track_frames=3,
        )
    else:
        line_len = max(1.0, math.hypot(end[0] - start[0], end[1] - start[1]))
        road_width = min(60.0, max(4.0, float(speed_in.get("road_width_m", 18.0))))
        speed_cfg = SpeedConfig(
            enabled=speed_enabled,
            mode="linear",
            meters_per_pixel=road_width / line_len,
            smooth_window=5,
            max_speed_kmh=80,
            min_track_frames=3,
        )

    cfg = AnalysisConfig(
        model=model_path,
        tracker=tracker,
        conf=conf,
        iou=0.7,
        imgsz=imgsz,
        device="auto",
        classes=[2, 3, 5, 7],
        line=LineConfig(
            name="main",
            start=start,
            end=end,
            lanes=lanes,
            forward_label="驶近",
            reverse_label="驶离",
            legal_direction=legal,
            hysteresis_px=10,
            confirm_frames=2,
            min_track_age=5,
            dedup_frames=10,
            dedup_dist_px=26,
            motion_window=12,
            min_slope=1.0,
            min_r2=0.5,
            use_flow_check=True,
            min_flow_px=0.4,
            flow_window=3,
        ),
        speed=speed_cfg,
        analytics=AnalyticsConfig(bin_sec=1.0, capacity=30, free_flow_speed_kmh=50.0),
        render=RenderConfig(
            draw_video=True,
            draw_trails=True,
            draw_speed=True,
            show_hud=True,
            jpeg_quality=80,
        ),
    )
    return cfg


def _run_job(job: Job, cfg: AnalysisConfig) -> None:
    def on_progress(info: dict[str, Any]) -> None:
        job.progress = float(info.get("progress", 0.0))
        job.info = info

    def on_frame(jpeg: bytes, info: dict[str, Any]) -> None:
        job.latest_jpeg = jpeg
        job.progress = float(info.get("progress", 0.0))
        job.info = info

    try:
        pipeline = VideoPipeline(
            cfg,
            progress_cb=on_progress,
            frame_cb=on_frame,
            stop_event=job.stop_event,
        )
        result = pipeline.run(job.video_path, job.dir, save_video=True, make_charts=True)
        job.summary = result.summary
        job.state = "stopped" if result.summary.get("stopped_early") else "done"
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        job.error = f"{type(exc).__name__}: {exc}"
        job.state = "error"
    finally:
        job.finished_at = time.time()


def create_app() -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 300 * 1024 * 1024
    app.config["JSON_AS_ASCII"] = False
    ensure_dir(OUTPUT_ROOT)

    def get_job(job_id: str) -> Job:
        job = JOBS.get(job_id)
        if job is None:
            abort(404, description="任务不存在")
        return job

    # ------------------------------------------------------------------ 页面
    @app.route("/")
    def index():
        return render_template("index.html", version=__version__)

    @app.route("/api/health")
    def health():
        import torch

        cuda = torch.cuda.is_available()
        return jsonify(
            {
                "status": "ok",
                "version": __version__,
                "cuda": cuda,
                "device": resolve_device("auto"),
                "gpu": torch.cuda.get_device_name(0) if cuda else None,
            }
        )

    # ------------------------------------------------------------------ 视频上传 / 示例
    @app.route("/api/upload", methods=["POST"])
    def upload():
        if "video" not in request.files:
            return jsonify({"error": "未收到视频文件"}), 400
        file = request.files["video"]
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in ALLOWED_EXTS:
            return jsonify({"error": f"不支持的视频格式 {suffix}，请上传 mp4/avi/mov/mkv/webm"}), 400
        tmp_id = uuid.uuid4().hex[:10]
        tmp_dir = ensure_dir(OUTPUT_ROOT / "_tmp" / tmp_id)
        tmp_path = tmp_dir / f"input{suffix}"
        file.save(str(tmp_path))
        probed = _probe_video(tmp_path)
        if probed is None:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            return jsonify({"error": "无法解析该视频文件，请更换视频重试"}), 400
        frame = probed.pop("frame")
        job = _create_job(tmp_path, probed, frame)
        # 移动到任务目录
        final_path = job.dir / tmp_path.name
        shutil.move(str(tmp_path), str(final_path))
        shutil.rmtree(tmp_dir, ignore_errors=True)
        job.video_path = final_path
        payload = _job_payload(job)
        payload["filename"] = file.filename
        payload["defaults"] = _default_line(probed)
        return jsonify(payload)

    @app.route("/api/demo", methods=["POST"])
    def demo():
        if not DEMO_VIDEO.exists():
            return jsonify({"error": "示例视频不存在"}), 404
        tmp_id = uuid.uuid4().hex[:10]
        tmp_path = OUTPUT_ROOT / "_tmp" / tmp_id / "las_vegas_traffic.mp4"
        ensure_dir(tmp_path.parent)
        shutil.copy2(DEMO_VIDEO, tmp_path)
        probed = _probe_video(tmp_path)
        if probed is None:
            return jsonify({"error": "示例视频解析失败"}), 500
        frame = probed.pop("frame")
        job = _create_job(tmp_path, probed, frame)
        final_path = job.dir / "las_vegas_traffic.mp4"
        shutil.move(str(tmp_path), str(final_path))
        shutil.rmtree(tmp_path.parent, ignore_errors=True)
        job.video_path = final_path
        payload = _job_payload(job)
        payload["filename"] = "las_vegas_traffic.mp4"
        payload["defaults"] = _demo_defaults()
        payload["is_demo"] = True
        return jsonify(payload)

    # ------------------------------------------------------------------ 任务控制
    @app.route("/api/job/<job_id>/start", methods=["POST"])
    def start(job_id: str):
        job = get_job(job_id)
        with JOBS_LOCK:
            if job.state == "running":
                return jsonify({"error": "该任务正在运行中"}), 409
            # 允许对同一视频调整参数后重新分析
            job.stop_event.clear()
            job.state = "running"
            job.progress = 0.0
            job.info = {}
            job.latest_jpeg = None
            job.summary = None
            job.error = None
            job.started_at = time.time()
            job.finished_at = None
            data = request.get_json(force=True, silent=True) or {}
            cfg = _build_config(data, job.meta)
            job.config_dict = cfg.to_dict()
            job.thread = threading.Thread(target=_run_job, args=(job, cfg), daemon=True)
            job.thread.start()
        return jsonify({"ok": True, "job_id": job_id, "config": to_jsonable(job.config_dict)})

    @app.route("/api/job/<job_id>/stop", methods=["POST"])
    def stop(job_id: str):
        job = get_job(job_id)
        if job.state == "running":
            job.stop_event.set()
        return jsonify({"ok": True})

    @app.route("/api/job/<job_id>/status")
    def status(job_id: str):
        job = get_job(job_id)
        return jsonify(
            {
                "job_id": job.id,
                "state": job.state,
                "progress": round(job.progress, 4),
                "info": job.info,
                "error": job.error,
                "meta": job.meta,
            }
        )

    # ------------------------------------------------------------------ 媒体资源
    @app.route("/api/job/<job_id>/frame")
    def first_frame(job_id: str):
        job = get_job(job_id)
        path = job.dir / "frame.jpg"
        if not path.exists():
            abort(404)
        return send_file(path, mimetype="image/jpeg")

    @app.route("/api/job/<job_id>/live")
    def live(job_id: str):
        job = get_job(job_id)

        def gen():
            boundary = b"--frame\r\n"
            idle = 0
            while True:
                jpg = job.latest_jpeg
                if jpg:
                    yield (
                        boundary
                        + b"Content-Type: image/jpeg\r\nContent-Length: "
                        + str(len(jpg)).encode()
                        + b"\r\n\r\n"
                        + jpg
                        + b"\r\n"
                    )
                    idle = 0
                else:
                    idle += 1
                if job.state in ("done", "error", "stopped"):
                    if jpg:
                        yield (
                            boundary
                            + b"Content-Type: image/jpeg\r\nContent-Length: "
                            + str(len(jpg)).encode()
                            + b"\r\n\r\n"
                            + jpg
                            + b"\r\n"
                        )
                    break
                if idle > 250:
                    break
                time.sleep(0.04)

        return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.route("/api/job/<job_id>/video")
    def video(job_id: str):
        job = get_job(job_id)
        path = job.dir / "annotated.mp4"
        if not path.exists():
            abort(404)
        return send_file(path, mimetype="video/mp4", conditional=True)

    @app.route("/api/job/<job_id>/events.csv")
    def events_csv(job_id: str):
        job = get_job(job_id)
        path = job.dir / "events.csv"
        if not path.exists():
            abort(404)
        return send_file(path, mimetype="text/csv", as_attachment=True, download_name="events.csv")

    @app.route("/api/job/<job_id>/summary.json")
    def summary_json(job_id: str):
        job = get_job(job_id)
        path = job.dir / "summary.json"
        if not path.exists():
            abort(404)
        return send_file(path, mimetype="application/json", as_attachment=True, download_name="summary.json")

    @app.route("/api/job/<job_id>/charts/<name>")
    def chart(job_id: str, name: str):
        job = get_job(job_id)
        filename = CHART_NAMES.get(name)
        if not filename:
            abort(404)
        path = job.dir / filename
        if not path.exists():
            abort(404)
        return send_file(path, mimetype="image/png")

    @app.route("/api/job/<job_id>/result")
    def result(job_id: str):
        job = get_job(job_id)
        if job.state not in ("done", "stopped"):
            return jsonify({"error": "任务尚未完成", "state": job.state}), 409
        summary = job.summary
        if summary is None:
            path = job.dir / "summary.json"
            if path.exists():
                import json

                summary = json.loads(path.read_text(encoding="utf-8"))
        events: list[dict[str, Any]] = []
        csv_path = job.dir / "events.csv"
        if csv_path.exists():
            with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
                events = list(csv.DictReader(f))
        return jsonify(
            {
                "job_id": job.id,
                "state": job.state,
                "summary": summary,
                "events": events[:1000],
                "video_url": f"/api/job/{job.id}/video",
                "csv_url": f"/api/job/{job.id}/events.csv",
                "summary_url": f"/api/job/{job.id}/summary.json",
                "charts": {k: f"/api/job/{job.id}/charts/{k}" for k in CHART_NAMES},
            }
        )

    @app.errorhandler(404)
    def not_found(err):
        if request.path.startswith("/api/"):
            return jsonify({"error": getattr(err, "description", "not found")}), 404
        return err

    @app.errorhandler(413)
    def too_large(_err):
        return jsonify({"error": "视频文件过大（上限 300MB）"}), 413

    return app


app = create_app()


if __name__ == "__main__":
    print(f"TrafficFlow-YOLO Web 控制台: http://127.0.0.1:7860")
    app.run(host="127.0.0.1", port=7860, debug=False, threaded=True, use_reloader=False)
