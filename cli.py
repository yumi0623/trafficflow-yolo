"""TrafficFlow-YOLO 命令行入口.

用法示例:
    python cli.py info
    python cli.py analyze --source demo/input/las_vegas_traffic.mp4 --config configs/las_vegas.yaml --output outputs/demo
    python cli.py analyze --source 0 --config configs/las_vegas.yaml --output outputs/camera
    python cli.py web --port 7860
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from trafficflow import PROJECT_ROOT, __version__
from trafficflow.config import AnalysisConfig, LineConfig
from trafficflow.pipeline import VideoPipeline, resolve_device
from trafficflow.utils import setup_console


def _parse_points(text: str) -> list[float]:
    parts = [p.strip() for p in text.replace("，", ",").split(",")]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("坐标格式应为 x,y")
    return [float(parts[0]), float(parts[1])]


def cmd_info(_args: argparse.Namespace) -> int:
    import cv2
    import torch

    try:
        import ultralytics

        ul_ver = ultralytics.__version__
    except Exception:
        ul_ver = "未安装"
    cuda_ok = torch.cuda.is_available()
    print(f"TrafficFlow-YOLO v{__version__}")
    print(f"Python      : {sys.version.split()[0]}")
    print(f"PyTorch     : {torch.__version__} (CUDA available: {cuda_ok})")
    if cuda_ok:
        print(f"GPU         : {torch.cuda.get_device_name(0)}")
    print(f"Ultralytics : {ul_ver}")
    print(f"OpenCV      : {cv2.__version__}")
    print(f"运行设备    : {resolve_device('auto')}")
    print(f"项目根目录  : {PROJECT_ROOT}")
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    cfg = AnalysisConfig.from_yaml(args.config) if args.config else AnalysisConfig()
    if args.model:
        cfg.model = args.model
    if args.conf is not None:
        cfg.conf = args.conf
    if args.tracker:
        cfg.tracker = args.tracker
    if args.device is not None:
        cfg.device = args.device
    if args.max_frames is not None:
        cfg.max_frames = args.max_frames
    if args.line:
        cfg.line = LineConfig(
            start=_parse_points(args.line[0]),
            end=_parse_points(args.line[1]),
            lanes=args.lanes or cfg.line.lanes,
            forward_label=cfg.line.forward_label,
            reverse_label=cfg.line.reverse_label,
        )
    elif args.lanes:
        cfg.line.lanes = args.lanes
    if args.no_speed:
        cfg.speed.enabled = False
    if args.no_video:
        cfg.render.draw_video = False

    output_dir = Path(args.output) if args.output else PROJECT_ROOT / "outputs" / time.strftime("run_%Y%m%d_%H%M%S")
    print(f"[配置] 模型={cfg.model} 跟踪器={cfg.tracker} conf={cfg.conf} 车道数={cfg.line.lanes}")
    print(f"[配置] 计数线 A={cfg.line.start} B={cfg.line.end} 车速估计={'开启' if cfg.speed.enabled else '关闭'}")
    print(f"[输入] {args.source}")
    print(f"[输出] {output_dir}")

    last_print = [0.0]

    def on_progress(info: dict) -> None:
        now = time.time()
        if now - last_print[0] >= 1.0 or info["progress"] >= 1.0:
            last_print[0] = now
            c = info["counts"]
            print(
                f"  进度 {info['progress'] * 100:5.1f}% | 帧 {info['frame']}/{info['total_frames']} | "
                f"FPS {info['fps']:.1f} | 计数 {c['total']} (正向 {c['forward']} / 反向 {c['reverse']})"
            )

    pipeline = VideoPipeline(cfg, progress_cb=on_progress)
    result = pipeline.run(
        args.source,
        output_dir,
        save_video=not args.no_video,
        make_charts=not args.no_charts,
    )
    s = result.summary
    c = s["counts"]
    sp = s["speed"]
    sc = s["scene"]
    print("\n========== 分析完成 ==========")
    print(f"总过车数     : {c['total']} 辆（有效方向），异常方向 {c.get('wrong_way', 0)} 起")
    print(f"方向分布     : {c['by_direction']}")
    print(f"车型分布     : {c['by_class']}")
    print(f"车道分布     : {c['by_lane']}")
    print(f"车速统计     : 均值 {sp['mean_kmh']} km/h, 中位数 {sp['median_kmh']} km/h, P90 {sp['p90_kmh']} km/h")
    print(f"峰值流量     : {s['flow']['peak_per_min']} 辆/分钟（按 {s['flow']['bin_sec']}s 时间窗折算）")
    print(f"平均在场车辆 : {sc['avg_active']} 辆，最大 {sc['max_active']} 辆")
    print(f"拥堵指数     : {sc['congestion_index']}（{sc['congestion_level']}）")
    print(f"处理速度     : {s['processing']['avg_fps']} FPS，耗时 {s['processing']['elapsed_s']} 秒")
    print(f"标注视频     : {result.video_path}")
    print(f"事件明细     : {s['output']['events_csv']}")
    print(f"汇总结果     : {s['output']['summary_json']}")
    if result.charts:
        print(f"图表         : {', '.join(result.charts.values())}")
    return 0


def cmd_web(args: argparse.Namespace) -> int:
    from app import create_app

    app = create_app()
    print(f"TrafficFlow-YOLO Web 控制台: http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False, threaded=True, use_reloader=False)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="trafficflow-yolo", description="基于 YOLO11 的车辆计数与交通流量分析系统")
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="查看运行环境信息")
    p_info.set_defaults(func=cmd_info)

    p_an = sub.add_parser("analyze", help="分析视频或摄像头")
    p_an.add_argument("--source", required=True, help="视频路径或摄像头编号（如 0）")
    p_an.add_argument("--config", default="configs/las_vegas.yaml", help="YAML 配置文件")
    p_an.add_argument("--output", default="", help="输出目录")
    p_an.add_argument("--model", default="", help="覆盖模型路径")
    p_an.add_argument("--conf", type=float, default=None, help="覆盖置信度阈值")
    p_an.add_argument("--tracker", default="", help="覆盖跟踪器（bytetrack.yaml / botsort.yaml）")
    p_an.add_argument("--device", default=None, help="覆盖设备（0 / cpu）")
    p_an.add_argument("--lanes", type=int, default=0, help="覆盖车道数量")
    p_an.add_argument("--line", nargs=2, metavar=("A", "B"), help="覆盖计数线端点，如 --line 440,560 980,560")
    p_an.add_argument("--max-frames", type=int, default=None, help="最多处理帧数")
    p_an.add_argument("--no-speed", action="store_true", help="关闭车速估计")
    p_an.add_argument("--no-video", action="store_true", help="不输出标注视频")
    p_an.add_argument("--no-charts", action="store_true", help="不生成图表")
    p_an.set_defaults(func=cmd_analyze)

    p_web = sub.add_parser("web", help="启动 Web 可视化平台")
    p_web.add_argument("--host", default="127.0.0.1")
    p_web.add_argument("--port", type=int, default=7860)
    p_web.set_defaults(func=cmd_web)
    return parser


def main(argv: list[str] | None = None) -> int:
    setup_console()
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
