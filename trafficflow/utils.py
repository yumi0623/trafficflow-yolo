"""通用工具函数：字体查找、路径处理、JSON 序列化等."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

from . import PROJECT_ROOT

_FONT_CANDIDATES = [
    # Windows
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\simsun.ttc",
    # macOS
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    # Linux
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]

_cached_font_path: str | None = None
_font_searched = False


def find_font() -> str | None:
    """返回可用的中文字体路径，找不到时回退到任意可用字体."""
    global _cached_font_path, _font_searched
    if _font_searched:
        return _cached_font_path
    _font_searched = True
    for p in _FONT_CANDIDATES:
        if os.path.exists(p):
            _cached_font_path = p
            return p
    # 尝试通过 matplotlib 查找
    try:
        from matplotlib import font_manager

        for f in font_manager.fontManager.ttflist:
            name = f.name.lower()
            if any(k in name for k in ("yahei", "simhei", "noto sans cjk", "pingfang", "wenquanyi")):
                _cached_font_path = f.fname
                return f.fname
    except Exception:
        pass
    return None


def resolve_path(path: str | os.PathLike) -> Path:
    """相对路径优先按当前目录解析，其次按项目根目录解析."""
    p = Path(path)
    if p.is_absolute():
        return p
    if p.exists():
        return p.resolve()
    return (PROJECT_ROOT / p).resolve()


def ensure_dir(path: str | os.PathLike) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def to_jsonable(obj: Any) -> Any:
    """递归转换为可 JSON 序列化的对象."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "to_dict"):
        return to_jsonable(obj.to_dict())
    try:
        import dataclasses

        if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
            return to_jsonable(dataclasses.asdict(obj))
    except Exception:
        pass
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    try:
        import numpy as np

        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except Exception:
        pass
    return str(obj)


def save_json(data: Any, path: str | os.PathLike) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(data), f, ensure_ascii=False, indent=2)
    return p


def load_json(path: str | os.PathLike) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def log(msg: str) -> None:
    print(msg, flush=True)


def setup_console() -> None:
    """Windows 控制台下尽量保证 UTF-8 输出."""
    try:
        if sys.stdout and hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        if sys.stderr and hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
