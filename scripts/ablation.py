"""计数稳健性消融实验与参数灵敏度分析.

只运行一次 YOLO11s + BoT-SORT 跟踪并缓存检测结果与框内稀疏光流，
随后离线切换计数器各模块开关，统计越线事件数量变化。

用法：python scripts/ablation.py
输出：outputs/experiments/ablation.json
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict, deque
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from trafficflow.config import AnalysisConfig  # noqa: E402
from trafficflow.counter import Detection, LineCounter  # noqa: E402
from trafficflow.geometry import signed_distance  # noqa: E402
from trafficflow.motion import SparseFlowEstimator  # noqa: E402

VIDEO = PROJECT_ROOT / "demo" / "input" / "las_vegas_traffic.mp4"
OUT_DIR = PROJECT_ROOT / "outputs" / "experiments"
NAMES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def collect() -> tuple[list[list[Detection]], list[dict[int, list[float]]], float]:
    from ultralytics import YOLO

    cfg = AnalysisConfig.from_yaml(PROJECT_ROOT / "configs" / "las_vegas.yaml")
    model = YOLO(str(PROJECT_ROOT / "models" / "yolo11s.pt"))
    cap = cv2.VideoCapture(str(VIDEO))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames_dets: list[list[Detection]] = []
    frames_flows: list[dict[int, list[float]]] = []
    estimator = SparseFlowEstimator()
    hist: dict[int, deque] = defaultdict(lambda: deque(maxlen=3))
    t0 = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = model.track(
            frame, persist=True, tracker="botsort.yaml", conf=0.25, iou=0.7,
            classes=[2, 3, 5, 7], imgsz=1280, device="0", verbose=False,
        )[0]
        dets: list[Detection] = []
        if res.boxes is not None and res.boxes.id is not None:
            for tid, cid, cf, box in zip(
                res.boxes.id.int().cpu().tolist(),
                res.boxes.cls.int().cpu().tolist(),
                res.boxes.conf.cpu().tolist(),
                res.boxes.xyxy.cpu().numpy(),
            ):
                x1, y1, x2, y2 = map(float, box)
                dets.append(
                    Detection(int(tid), int(cid), NAMES.get(int(cid), str(int(cid))), float(cf),
                              (x1, y1, x2, y2), ((x1 + x2) / 2, y2))
                )
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        near = [d for d in dets if abs(signed_distance(d.anchor, cfg.line.start, cfg.line.end)) <= 80.0]
        flows = estimator.update(gray, near)
        for tid, dy in flows.items():
            hist[tid].append(dy)
        frames_dets.append(dets)
        frames_flows.append({d.track_id: list(hist[d.track_id]) for d in dets if d.track_id in hist})
    cap.release()
    print(f"跟踪与光流采集完成: {len(frames_dets)} 帧, 耗时 {time.time() - t0:.1f}s")
    return frames_dets, frames_flows, fps


def evaluate(frames_dets, frames_flows, fps, *, hyst, cf, age, motion, flow, dedup_f, dedup_d):
    cfg = AnalysisConfig.from_yaml(PROJECT_ROOT / "configs" / "las_vegas.yaml")
    line = cfg.line
    line.hysteresis_px = hyst
    line.confirm_frames = cf
    line.min_track_age = age
    line.motion_window = 12
    line.min_slope = 1.0 if motion else 0.0
    line.min_r2 = 0.5 if motion else 0.0
    line.use_flow_check = flow
    line.dedup_frames = dedup_f
    line.dedup_dist_px = dedup_d
    line.legal_direction = "both"  # 消融时统计双向，便于观察错误方向事件
    counter = LineCounter([line], fps=fps)
    for fi, dets in enumerate(frames_dets):
        counter.update(fi, fi / fps, dets, {}, frames_flows[fi])
    fwd = sum(1 for e in counter.events if e.direction == "forward")
    rev = sum(1 for e in counter.events if e.direction == "reverse")
    return {"total": counter.total, "forward": fwd, "reverse": rev}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache = OUT_DIR / "ablation_cache.pkl"
    if cache.exists():
        import pickle

        with open(cache, "rb") as f:
            frames_dets, frames_flows, fps = pickle.load(f)
        print("已加载缓存:", cache)
    else:
        frames_dets, frames_flows, fps = collect()
        import pickle

        with open(cache, "wb") as f:
            pickle.dump((frames_dets, frames_flows, fps), f)

    variants = [
        ("① 基线：前后帧异侧即计数", dict(hyst=0, cf=1, age=1, motion=False, flow=False, dedup_f=0, dedup_d=0)),
        ("② + 迟滞带 (10px)", dict(hyst=10, cf=1, age=1, motion=False, flow=False, dedup_f=0, dedup_d=0)),
        ("③ + 连续确认 (2帧)", dict(hyst=10, cf=2, age=1, motion=False, flow=False, dedup_f=0, dedup_d=0)),
        ("④ + 最短轨迹年龄 (5帧)", dict(hyst=10, cf=2, age=5, motion=False, flow=False, dedup_f=0, dedup_d=0)),
        ("⑤ + 运动回归一致性", dict(hyst=10, cf=2, age=5, motion=True, flow=False, dedup_f=0, dedup_d=0)),
        ("⑥ + 光流方向校验", dict(hyst=10, cf=2, age=5, motion=True, flow=True, dedup_f=0, dedup_d=0)),
        ("⑦ + 事件去重（完整配置）", dict(hyst=10, cf=2, age=5, motion=True, flow=True, dedup_f=10, dedup_d=26)),
    ]
    results = []
    print("\n### 消融实验（yolo11s@1280 + BoT-SORT，计数线 y=580，双向统计）")
    print("| 配置 | 总事件 | 正向(向下) | 反向(向上) |")
    print("|---|---|---|---|")
    for name, kw in variants:
        r = evaluate(frames_dets, frames_flows, fps, **kw)
        r["name"] = name
        results.append(r)
        print(f"| {name} | {r['total']} | {r['forward']} | {r['reverse']} |")

    sensitivity = []
    print("\n### 参数灵敏度（完整模块，仅改变迟滞/确认/最短年龄）")
    print("| 参数组合 | 总事件 | 正向 | 反向 |")
    print("|---|---|---|---|")
    for label, hyst, cf, age in [("严格 (h=12, confirm=3, age=6)", 12, 3, 6),
                                 ("主配置 (h=10, confirm=2, age=5)", 10, 2, 5),
                                 ("宽松 (h=8, confirm=1, age=3)", 8, 1, 3)]:
        r = evaluate(frames_dets, frames_flows, fps, hyst=hyst, cf=cf, age=age, motion=True, flow=True, dedup_f=10, dedup_d=26)
        r["name"] = label
        sensitivity.append(r)
        print(f"| {label} | {r['total']} | {r['forward']} | {r['reverse']} |")

    out = {"ablation": results, "sensitivity": sensitivity, "fps": fps}
    (OUT_DIR / "ablation.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nSaved:", OUT_DIR / "ablation.json")


if __name__ == "__main__":
    main()
