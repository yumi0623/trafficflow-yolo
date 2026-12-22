"""类别与颜色映射."""

CLASS_CN = {
    "car": "轿车",
    "truck": "卡车",
    "bus": "公交车",
    "motorcycle": "摩托车",
    "bicycle": "自行车",
    "person": "行人",
}

# RGB 颜色
CLASS_COLORS_RGB = {
    "car": (34, 211, 238),
    "truck": (245, 158, 11),
    "bus": (167, 139, 250),
    "motorcycle": (244, 114, 182),
    "bicycle": (74, 222, 128),
}
DEFAULT_COLOR_RGB = (148, 163, 184)


def class_cn(name: str) -> str:
    return CLASS_CN.get(name, name)


def class_color_rgb(name: str) -> tuple[int, int, int]:
    return CLASS_COLORS_RGB.get(name, DEFAULT_COLOR_RGB)


def bgr(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    return (rgb[2], rgb[1], rgb[0])
