"""系统配置定义与加载."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from .utils import resolve_path


@dataclass
class LineConfig:
    """虚拟计数线配置."""

    name: str = "main"
    start: list[float] = field(default_factory=lambda: [420.0, 560.0])
    end: list[float] = field(default_factory=lambda: [900.0, 560.0])
    lanes: int = 5
    lane_bounds: list[float] | None = None
    forward_label: str = "驶近"
    reverse_label: str = "驶离"
    # 合法行驶方向：both 双向计数；forward/reverse 表示仅统计该方向，反方向记为异常（逆行）
    legal_direction: str = "both"
    # 稳健计数参数
    hysteresis_px: float = 10.0
    confirm_frames: int = 2
    min_track_age: int = 5
    dedup_frames: int = 10
    dedup_dist_px: float = 28.0
    # 运动一致性校验：对最近若干帧的有符号距离做线性回归，过滤 ID 跳变/抖动
    motion_window: int = 12
    min_slope: float = 1.0
    min_r2: float = 0.5
    # 光流方向校验：要求检测框内像素运动方向与越线方向一致
    use_flow_check: bool = True
    min_flow_px: float = 0.4
    flow_window: int = 3


@dataclass
class SpeedConfig:
    """车速估计配置."""

    enabled: bool = True
    mode: str = "homography"  # homography | linear
    src_points: list[list[float]] = field(default_factory=list)
    dst_points: list[list[float]] = field(default_factory=list)
    meters_per_pixel: float = 0.04
    smooth_window: int = 5
    max_speed_kmh: float = 160.0
    min_track_frames: int = 3


@dataclass
class AnalyticsConfig:
    """流量分析配置."""

    bin_sec: float = 1.0
    capacity: int = 35
    free_flow_speed_kmh: float = 50.0


@dataclass
class RenderConfig:
    """可视化渲染配置."""

    draw_video: bool = True
    draw_trails: bool = True
    draw_speed: bool = True
    show_hud: bool = True
    jpeg_quality: int = 82


@dataclass
class AnalysisConfig:
    """完整分析配置."""

    model: str = "models/yolo11n.pt"
    tracker: str = "bytetrack.yaml"
    conf: float = 0.25
    iou: float = 0.7
    imgsz: int = 640
    device: str = "0"
    classes: list[int] = field(default_factory=lambda: [2, 3, 5, 7])
    output_fps: float = 0.0
    resize_width: int = 0
    max_frames: int = 0
    line: LineConfig = field(default_factory=LineConfig)
    speed: SpeedConfig = field(default_factory=SpeedConfig)
    analytics: AnalyticsConfig = field(default_factory=AnalyticsConfig)
    render: RenderConfig = field(default_factory=RenderConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "AnalysisConfig":
        data = dict(data or {})
        cfg = cls()
        nested = {
            "line": LineConfig,
            "speed": SpeedConfig,
            "analytics": AnalyticsConfig,
            "render": RenderConfig,
        }
        for key, sub_cls in nested.items():
            sub_data = data.pop(key, None)
            if sub_data:
                valid = {f.name for f in fields(sub_cls)}
                obj = sub_cls(**{k: v for k, v in sub_data.items() if k in valid})
                setattr(cfg, key, obj)
        valid_top = {f.name for f in fields(cls)} - set(nested)
        for k, v in data.items():
            if k in valid_top:
                setattr(cfg, k, v)
        return cfg

    @classmethod
    def from_yaml(cls, path: str | Path) -> "AnalysisConfig":
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return cls.from_dict(data)

    def resolved_model(self) -> str:
        """解析模型路径：若为本地相对路径则转换为绝对路径，否则原样返回（交由 Ultralytics 下载）."""
        p = resolve_path(self.model)
        return str(p) if p.exists() else self.model


def save_yaml(data: dict[str, Any], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)
