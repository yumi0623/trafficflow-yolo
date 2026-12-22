"""批量对比实验脚本：模型/输入尺寸、置信度阈值、跟踪器、完整流水线性能.

结果保存到 outputs/experiments/results.json，并打印 Markdown 表格，便于复现实验报告中的数据。
用法：python scripts/run_experiments.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VIDEO = PROJECT_ROOT / "demo" / "input" / "las_vegas_traffic.mp4"
CONFIG = PROJECT_ROOT / "configs" / "las_vegas.yaml"
OUT_ROOT = PROJECT_ROOT / "outputs" / "experiments"
RESULTS_JSON = OUT_ROOT / "results.json"


def run_once(name: str, model: str, imgsz: int, conf: float = 0.25, tracker: str = "botsort.yaml",
             with_video: bool = False) -> dict:
    out_dir = OUT_ROOT / name
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, str(PROJECT_ROOT / "cli.py"), "analyze",
        "--source", str(VIDEO),
        "--config", str(CONFIG),
        "--output", str(out_dir),
        "--model", model,
        "--conf", str(conf),
        "--tracker", tracker,
    ]
    # 通过临时配置覆盖 imgsz 等参数
    import yaml

    cfg_data = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    cfg_data["imgsz"] = imgsz
    tmp_cfg = out_dir / "config_used.yaml"
    tmp_cfg.write_text(yaml.safe_dump(cfg_data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    cmd[cmd.index("--config") + 1] = str(tmp_cfg)
    if not with_video:
        cmd += ["--no-video", "--no-charts"]
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace")
    wall = time.time() - t0
    summary_path = out_dir / "summary.json"
    if proc.returncode != 0 or not summary_path.exists():
        print(f"[FAIL] {name}: {proc.stderr[-500:]}")
        return {"name": name, "error": proc.stderr[-500:]}
    s = json.loads(summary_path.read_text(encoding="utf-8"))
    c = s["counts"]
    sp = s["speed"]
    sc = s["scene"]
    pr = s["processing"]
    model_path = PROJECT_ROOT / "models" / f"{model.replace('.pt', '')}.pt"
    if not model_path.exists():
        model_path = PROJECT_ROOT / model
    row = {
        "name": name,
        "model": model,
        "imgsz": imgsz,
        "conf": conf,
        "tracker": tracker,
        "with_video": with_video,
        "model_size_mb": round(model_path.stat().st_size / 1024 / 1024, 1) if model_path.exists() else None,
        "total": c["total"],
        "forward": c["forward"],
        "reverse": c["reverse"],
        "wrong_way": c.get("wrong_way", 0),
        "by_class": c["by_class"],
        "by_lane": c["by_lane"],
        "avg_active": sc["avg_active"],
        "max_active": sc["max_active"],
        "speed_mean": sp["mean_kmh"],
        "speed_median": sp["median_kmh"],
        "speed_p90": sp["p90_kmh"],
        "speed_samples": sp["samples"],
        "peak_per_min": s["flow"]["peak_per_min"],
        "congestion_index": sc["congestion_index"],
        "congestion_level": sc["congestion_level"],
        "avg_fps": pr["avg_fps"],
        "elapsed_s": pr["elapsed_s"],
        "total_elapsed_s": pr.get("total_elapsed_s", pr["elapsed_s"]),
        "wall_s": round(wall, 1),
    }
    print(f"[OK] {name}: total={row['total']} wrong={row['wrong_way']} avg_active={row['avg_active']} "
          f"fps={row['avg_fps']} speed_mean={row['speed_mean']} wall={row['wall_s']}s")
    return row


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    results: dict = {"model_grid": [], "conf_ablation": [], "tracker_compare": [], "pipeline_perf": []}

    # 1. 模型 × 输入尺寸
    for model, tag in [("models/yolo11n.pt", "yolo11n"), ("models/yolo11s.pt", "yolo11s")]:
        for imgsz in (640, 960, 1280):
            results["model_grid"].append(
                run_once(f"grid_{tag}_{imgsz}", model, imgsz, with_video=False)
            )

    # 2. 置信度阈值消融（yolo11s @1280）
    for conf in (0.15, 0.20, 0.25, 0.30, 0.35, 0.45):
        results["conf_ablation"].append(
            run_once(f"conf_{conf:.2f}", "models/yolo11s.pt", 1280, conf=conf, with_video=False)
        )

    # 3. 跟踪器对比
    results["tracker_compare"].append(
        run_once("tracker_botsort", "models/yolo11s.pt", 1280, tracker="botsort.yaml", with_video=False)
    )
    results["tracker_compare"].append(
        run_once("tracker_bytetrack", "models/yolo11s.pt", 1280, tracker="bytetrack.yaml", with_video=False)
    )

    # 4. 完整流水线（含渲染与 H.264 编码）
    results["pipeline_perf"].append(
        run_once("perf_yolo11n_640_video", "models/yolo11n.pt", 640, with_video=True)
    )
    results["pipeline_perf"].append(
        run_once("perf_yolo11s_1280_video", "models/yolo11s.pt", 1280, with_video=True)
    )

    RESULTS_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nSaved:", RESULTS_JSON)

    print("\n### 模型 × 输入尺寸")
    print("| 模型 | 输入 | 模型大小(MB) | 有效计数 | 异常 | 平均在场 | 平均车速 | 稳态FPS |")
    print("|---|---|---|---|---|---|---|---|")
    for r in results["model_grid"]:
        if "error" in r:
            continue
        print(f"| {r['model']} | {r['imgsz']} | {r['model_size_mb']} | {r['total']} | {r['wrong_way']} | "
              f"{r['avg_active']} | {r['speed_mean']} | {r['avg_fps']} |")

    print("\n### 置信度阈值消融")
    print("| conf | 有效计数 | 异常 | 平均在场 | 平均车速 | 稳态FPS |")
    print("|---|---|---|---|---|---|")
    for r in results["conf_ablation"]:
        if "error" in r:
            continue
        print(f"| {r['conf']} | {r['total']} | {r['wrong_way']} | {r['avg_active']} | {r['speed_mean']} | {r['avg_fps']} |")

    print("\n### 跟踪器对比")
    print("| 跟踪器 | 有效计数 | 异常 | 平均在场 | 平均车速 | 稳态FPS |")
    print("|---|---|---|---|---|---|")
    for r in results["tracker_compare"]:
        if "error" in r:
            continue
        print(f"| {r['tracker']} | {r['total']} | {r['wrong_way']} | {r['avg_active']} | {r['speed_mean']} | {r['avg_fps']} |")

    print("\n### 完整流水线")
    print("| 配置 | 有效计数 | 平均在场 | 稳态FPS | 处理耗时(s) | 总耗时(s) |")
    print("|---|---|---|---|---|---|")
    for r in results["pipeline_perf"]:
        if "error" in r:
            continue
        print(f"| {r['name']} | {r['total']} | {r['avg_active']} | {r['avg_fps']} | {r['elapsed_s']} | {r['total_elapsed_s']} |")


if __name__ == "__main__":
    main()
