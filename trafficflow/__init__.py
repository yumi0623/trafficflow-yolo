"""TrafficFlow-YOLO: 基于 YOLO11 的车辆计数与交通流量分析系统."""

import os
from pathlib import Path

__version__ = "1.0.0"

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 将 Ultralytics 的配置目录固定到项目内，避免写入用户目录失败
_CONFIG_DIR = PROJECT_ROOT / ".ultralytics"
try:
    _CONFIG_DIR.mkdir(exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(_CONFIG_DIR))
except OSError:
    pass
