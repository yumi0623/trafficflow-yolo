"""实验/演示图表生成（matplotlib）."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from .labels import class_cn, class_color_rgb
from .utils import ensure_dir, find_font

_STYLE_READY = False


def _setup_style() -> None:
    global _STYLE_READY
    if _STYLE_READY:
        return
    font_path = find_font()
    if font_path:
        try:
            font_manager.fontManager.addfont(font_path)
            prop = font_manager.FontProperties(fname=font_path)
            plt.rcParams["font.sans-serif"] = [prop.get_name(), "DejaVu Sans"]
        except Exception:
            pass
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "white"
    plt.rcParams["axes.edgecolor"] = "#cbd5e1"
    plt.rcParams["axes.labelcolor"] = "#334155"
    plt.rcParams["xtick.color"] = "#475569"
    plt.rcParams["ytick.color"] = "#475569"
    plt.rcParams["text.color"] = "#0f172a"
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.color"] = "#e2e8f0"
    plt.rcParams["grid.linewidth"] = 0.8
    _STYLE_READY = True


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_flow(summary: dict[str, Any], path: str | Path) -> Path:
    """流量时序图：柱状为每个时间窗的过车数，折线为累计计数."""
    _setup_style()
    series = summary["flow"]["series"]
    labels = [f"{s['t_start']:.0f}-{s['t_end']:.0f}s" for s in series]
    counts = [s["count"] for s in series]
    cumulative = [s["cumulative"] for s in series]
    fig, ax1 = plt.subplots(figsize=(7.2, 3.6))
    bars = ax1.bar(labels, counts, color="#38bdf8", width=0.62, label="时间窗过车数")
    ax1.set_xlabel("时间窗口")
    ax1.set_ylabel("过车数（辆）")
    ax1.set_ylim(0, max(1, max(counts) * 1.35 if counts else 1))
    for b, c in zip(bars, counts):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.05, str(c),
                 ha="center", va="bottom", fontsize=9, color="#0369a1")
    ax2 = ax1.twinx()
    ax2.plot(labels, cumulative, color="#f97316", marker="o", linewidth=2, label="累计计数")
    ax2.set_ylabel("累计过车数（辆）")
    ax2.set_ylim(0, max(1, cumulative[-1] * 1.2 if cumulative else 1))
    ax2.grid(False)
    ax1.set_title("交通流量时序变化", fontsize=12, pad=10)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=False, fontsize=9)
    fig.tight_layout()
    return _save(fig, Path(path))


def plot_class_distribution(summary: dict[str, Any], path: str | Path) -> Path:
    _setup_style()
    by_class = summary["counts"]["by_class"]
    names = list(by_class.keys())
    values = [by_class[n] for n in names]
    colors = ["#%02x%02x%02x" % class_color_rgb(n) for n in names]
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    if names:
        y = list(range(len(names)))
        bars = ax.barh(y, values, color=colors, height=0.55)
        ax.set_yticks(y)
        ax.set_yticklabels([class_cn(n) for n in names])
        ax.invert_yaxis()
        for b, v in zip(bars, values):
            ax.text(b.get_width() + max(values) * 0.02, b.get_y() + b.get_height() / 2,
                    str(v), va="center", fontsize=9)
        ax.set_xlim(0, max(values) * 1.25 if values else 1)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("计数（辆）")
    else:
        ax.text(0.5, 0.5, "无越线事件", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("车型分布", fontsize=12, pad=10)
    fig.tight_layout()
    return _save(fig, Path(path))


def plot_lane_distribution(summary: dict[str, Any], path: str | Path) -> Path:
    _setup_style()
    by_lane = summary["counts"]["by_lane"]
    lanes = sorted(by_lane.keys(), key=lambda k: int("".join(ch for ch in k if ch.isdigit()) or 0))
    values = [by_lane[k] for k in lanes]
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    if lanes:
        bars = ax.bar(lanes, values, color="#818cf8", width=0.55)
        for b, v in zip(bars, values):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.05, str(v),
                    ha="center", va="bottom", fontsize=9)
        ax.set_ylim(0, max(values) * 1.25 if values else 1)
        ax.set_ylabel("计数（辆）")
        ax.grid(axis="x", visible=False)
    else:
        ax.text(0.5, 0.5, "无越线事件", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("分车道流量分布", fontsize=12, pad=10)
    fig.tight_layout()
    return _save(fig, Path(path))


def plot_speed_histogram(summary: dict[str, Any], path: str | Path) -> Path:
    _setup_style()
    hist = summary["speed"].get("histogram", {})
    edges = hist.get("edges", [])
    counts = hist.get("counts", [])
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    if edges and counts and sum(counts) > 0:
        centers = [edges[i] + (edges[i + 1] - edges[i]) / 2 for i in range(len(counts))]
        width = (edges[1] - edges[0]) * 0.8 if len(edges) > 1 else 8
        bars = ax.bar(centers, counts, width=width, color="#34d399", edgecolor="white")
        for b, c in zip(bars, counts):
            if c > 0:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + max(counts) * 0.02,
                        str(c), ha="center", va="bottom", fontsize=8)
        ax.set_xlim(0, max(edges[-1], 60))
        ax.set_ylim(0, max(counts) * 1.25)
        ax.set_xlabel("车速区间（km/h）")
        ax.set_ylabel("车辆数（辆）")
        ax.grid(axis="x", visible=False)
    else:
        ax.text(0.5, 0.5, "无有效车速数据", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("越线车辆车速分布", fontsize=12, pad=10)
    fig.tight_layout()
    return _save(fig, Path(path))


def generate_all_charts(summary: dict[str, Any], out_dir: str | Path) -> dict[str, str]:
    out = ensure_dir(out_dir)
    paths = {
        "flow": plot_flow(summary, out / "chart_flow.png"),
        "class": plot_class_distribution(summary, out / "chart_class.png"),
        "lane": plot_lane_distribution(summary, out / "chart_lane.png"),
        "speed": plot_speed_histogram(summary, out / "chart_speed.png"),
    }
    return {k: str(v) for k, v in paths.items()}
