"""Figure assembly for papers/presentations: image grids, confusion matrices, bar/line charts, video export.

All text inside figures is in English (no Korean fonts in the default WSL environment, and figures go straight into the paper).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from ..constants import ACTION_COLORS, ACTION_NAMES, STATE_COLORS, STATE_NAMES
from .style import pil_font, use_project_font

plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "savefig.dpi": 200, "figure.dpi": 100, "savefig.bbox": "tight"})
use_project_font()


def save_fig(fig, path: str | Path, formats=("png", "pdf")) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        fig.savefig(path.with_suffix(f".{ext}"))
    plt.close(fig)


def legend_handles(kind: str):
    names, colors = (STATE_NAMES, STATE_COLORS) if kind == "state" else (ACTION_NAMES, ACTION_COLORS)
    return [Patch(facecolor=colors[i], edgecolor="none", label=names[i]) for i in range(4)]


def image_grid(images: list, titles: list[str], ncols: int = 4, path=None, legends: dict[int, str] | None = None,
               cell: float = 3.4, suptitle: str | None = None, formats=("png", "pdf")):
    """Lay out a list of images in a grid. legends: {cell index: "state" | "action"}."""
    n = len(images)
    nrows = int(np.ceil(n / ncols))
    h, w = images[0].shape[:2]
    fig, axes = plt.subplots(nrows, ncols, figsize=(cell * ncols, cell * h / w * nrows + 0.35 * nrows + (0.3 if suptitle else 0)))
    axes = np.atleast_1d(axes).reshape(-1)
    for i, ax in enumerate(axes):
        ax.axis("off")
        if i >= n:
            continue
        ax.imshow(images[i])
        ax.set_title(titles[i])
        if legends and i in legends:
            ax.legend(handles=legend_handles(legends[i]), loc="lower center", ncol=4, fontsize=6.5, frameon=True,
                      framealpha=0.85, handlelength=1.0, columnspacing=0.8, borderpad=0.3, bbox_to_anchor=(0.5, -0.02))
    if suptitle:
        fig.suptitle(suptitle, fontsize=12, y=0.995)
    top = 1.0 - (0.42 / fig.get_figheight() if suptitle else 0.0)   # leave top margin so the suptitle does not overlap the first-row titles
    fig.tight_layout(pad=0.4, rect=(0, 0, 1, top))
    if path is not None:
        save_fig(fig, path, formats)
    return fig


def confusion_figure(mat, names=STATE_NAMES, path=None, title: str = "Scene-State Confusion Matrix"):
    """Rows = GT, columns = prediction. Shows both row-normalized ratios and element counts."""
    m = np.asarray(mat, dtype=np.float64)
    norm = m / np.maximum(m.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=30, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground truth")
    ax.set_title(title)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{norm[i, j]:.2f}\n({int(m[i, j]):,})", ha="center", va="center", fontsize=7,
                    color="white" if norm[i, j] > 0.55 else "black")
    fig.colorbar(im, fraction=0.046, pad=0.04)
    if path is not None:
        save_fig(fig, path)
    return fig


def bar_groups(table: dict[str, dict[str, float]], metrics: list[str], path=None, title: str = "", lower_better=(), ncols: int | None = None,
               errors: dict[str, dict[str, float]] | None = None):
    """Per-method metric bar chart. table[method][metric] = value."""
    methods = list(table)
    ncols = ncols or len(metrics)
    nrows = int(np.ceil(len(metrics) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.1 * ncols, 2.9 * nrows))
    axes = np.atleast_1d(axes).reshape(-1)
    cmap = matplotlib.colormaps["tab10"]
    for ax, m in zip(axes, metrics):
        vals = [table[k].get(m, np.nan) for k in methods]
        err = [errors[k].get(m, 0.0) for k in methods] if errors else None
        ax.bar(range(len(methods)), vals, yerr=err, color=[cmap(i % 10) for i in range(len(methods))], capsize=2)
        ax.set_xticks(range(len(methods)), methods, rotation=40, ha="right", fontsize=8)
        ax.set_title(f"{m} {'↓' if m in lower_better else '↑'}")
        ax.grid(axis="y", alpha=0.3)
    for ax in axes[len(metrics):]:
        ax.axis("off")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    if path is not None:
        save_fig(fig, path)
    return fig


def line_plot(x, series: dict[str, list[float]], xlabel: str, ylabel: str, path=None, title: str = "", logx: bool = False):
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    for name, y in series.items():
        ax.plot(x, y, marker="o", label=name)
    if logx:
        ax.set_xscale("symlog", linthresh=0.5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    if path is not None:
        save_fig(fig, path)
    return fig


def label_image(img: np.ndarray, text: str, height: int = 26) -> np.ndarray:
    """Attach a title strip above an image (for video/animation frames)."""
    import cv2

    bar = np.full((height, img.shape[1], 3), 255, dtype=np.uint8)
    font = pil_font(int(height * 0.58))
    if font is not None:
        from PIL import Image, ImageDraw

        strip = Image.fromarray(bar)
        ImageDraw.Draw(strip).text((6, height // 2), text, font=font, fill=(20, 20, 20), anchor="lm")
        return np.concatenate([np.asarray(strip), img], 0)
    cv2.putText(bar, text, (6, height - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
    return np.concatenate([bar, img], 0)


def hstack(images: list[np.ndarray], pad: int = 4) -> np.ndarray:
    h = max(i.shape[0] for i in images)
    out = []
    for k, im in enumerate(images):
        if im.shape[0] < h:
            im = np.concatenate([im, np.full((h - im.shape[0], im.shape[1], 3), 255, np.uint8)], 0)
        out.append(im)
        if k < len(images) - 1:
            out.append(np.full((h, pad, 3), 255, np.uint8))
    return np.concatenate(out, 1)


def write_video(frames: list[np.ndarray], path: str | Path, fps: int = 15) -> None:
    """Write an H.264 mp4 (imageio-ffmpeg). Width and height are rounded to even values."""
    import imageio.v2 as imageio

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    h2, w2 = h - h % 2, w - w % 2
    with imageio.get_writer(str(path), fps=fps, codec="libx264", quality=8, macro_block_size=1) as wr:
        for f in frames:
            wr.append_data(np.ascontiguousarray(f[:h2, :w2]))
