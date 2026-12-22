"""人工复核辅助：为每个越线事件生成车辆局部截图拼图.

用法：python scripts/verify_events.py --output outputs/final_demo --config configs/las_vegas.yaml
输出：<output>/events_sheet.jpg，每个格子包含越线帧的车辆检测框、计数线与事件编号。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from trafficflow.config import AnalysisConfig  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, help="分析输出目录")
    parser.add_argument("--config", default="configs/las_vegas.yaml")
    parser.add_argument("--source", default="demo/input/las_vegas_traffic.mp4")
    parser.add_argument("--cols", type=int, default=5)
    args = parser.parse_args()

    out_dir = Path(args.output)
    cfg = AnalysisConfig.from_yaml(PROJECT_ROOT / args.config)
    events = list(csv.DictReader(open(out_dir / "events.csv", encoding="utf-8-sig", newline="")))
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    video_path = PROJECT_ROOT / args.source
    line = cfg.line

    # 重新跟踪以获取每个事件帧对应 track 的检测框
    from ultralytics import YOLO

    model = YOLO(cfg.resolved_model())
    cap = cv2.VideoCapture(str(video_path))
    need = {}
    for e in events:
        need.setdefault(int(e["frame"]), []).append(e)
    max_frame = max(need) if need else 0
    frames_raw = {}
    boxes = {}
    fi = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if fi in need:
            frames_raw[fi] = frame.copy()
            res = model.track(
                frame, persist=True, tracker=cfg.tracker, conf=cfg.conf, iou=cfg.iou,
                classes=cfg.classes, imgsz=cfg.imgsz, device=cfg.device, verbose=False,
            )[0]
            frame_boxes = {}
            if res.boxes is not None and res.boxes.id is not None:
                for tid, box in zip(res.boxes.id.int().cpu().tolist(), res.boxes.xyxy.cpu().numpy()):
                    frame_boxes[int(tid)] = [float(v) for v in box]
            boxes[fi] = frame_boxes
        fi += 1
        if fi > max_frame:
            break
    cap.release()

    TW, TH = 250, 180
    tiles = []
    for e in events:
        f = int(e["frame"])
        cx, cy = int(float(e["x"])), int(float(e["y"]))
        img = frames_raw[f]
        x0 = max(0, min(img.shape[1] - TW, cx - TW // 2))
        y0 = max(0, min(img.shape[0] - TH, cy - 100))
        crop = img[y0:y0 + TH, x0:x0 + TW].copy()
        box = boxes.get(f, {}).get(int(e["track_id"]))
        if box is not None:
            cv2.rectangle(crop, (int(box[0]) - x0, int(box[1]) - y0), (int(box[2]) - x0, int(box[3]) - y0),
                          (0, 255, 255), 2)
        cv2.line(crop, (0, cy - y0), (TW, cy - y0), (0, 255, 255), 1)
        cv2.rectangle(crop, (0, 0), (TW, 22), (0, 0, 0), -1)
        txt = f"#{e['event_id']} f{f} {'FWD' if e['direction'] == 'forward' else 'rev'} {e['class']} L{e['lane']}"
        cv2.putText(crop, txt, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        tiles.append(crop)

    cols = args.cols
    rows = (len(tiles) + cols - 1) // cols
    sheet = np.zeros((rows * TH, cols * TW, 3), dtype=np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet[r * TH:(r + 1) * TH, c * TW:(c + 1) * TW] = t
    out_path = out_dir / "events_sheet.jpg"
    cv2.imwrite(str(out_path), sheet)
    print(f"共 {len(events)} 个事件，拼图已保存: {out_path}")
    print("人工复核汇总: 总事件", summary["counts"]["all_events"], "有效", summary["counts"]["total"],
          "异常方向", summary["counts"].get("wrong_way", 0))


if __name__ == "__main__":
    main()
