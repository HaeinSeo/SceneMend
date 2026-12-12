"""Analysis plots for the paper: Pareto (RSR–URR), heatmaps, radar, evidence accumulation curves, distribution histograms.

All functions only draw; they take run results (CSV rows or values recorded from the stream) as input.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .figures import save_fig

PALETTE = {"no_update": "#9e9e9e", "full_update": "#d62728", "fusion": "#1f77b4", "threshold": "#ff7f0e", "diagnosis": "#8c564b",
           "gated": "#17becf", "scenemend": "#2ca02c"}


def pareto_plot(points: dict[str, tuple[float, float]], curves: dict[str, list[tuple[float, float, str]]], path=None,
                title: str = "Repair success vs. unnecessary revision", xlabel: str = "URR (unnecessary revision rate, lower is better)",
                ylabel: str = "RSR (repair success rate, higher is better)", xlog: bool = True):
    """points: {name: (URR, RSR)}, curves: {name: [(URR, RSR, marker text)]} — the ideal position is top-left."""
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    cm = matplotlib.colormaps["tab10"]
    if xlog:
        ax.set_xscale("log")
    ax.set_ylim(-0.03, 1.05)
    # Method names go in the legend, not next to the points: the points cluster in the top-right and inline labels would overlap.
    for name, (x, y) in points.items():
        key = next((k for k in PALETTE if name.lower().replace(" ", "_").endswith(k) or k in name.lower().replace(" ", "_")), None)
        star = "scenemend" in name.lower()
        ax.scatter([max(x, 1e-3)], [y], s=170 if star else 60, marker="*" if star else "o", color=PALETTE.get(key, "k"), zorder=5, edgecolor="k", lw=0.5, label=name)
    for i, (name, pts) in enumerate(curves.items()):
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "-", color=cm(i + 3), alpha=0.8, lw=1.4, label=name, marker=".", ms=6, zorder=3)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7.5, loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    fig.tight_layout()

    # Sweep-value markers: alternate above/below per curve, and skip any that would be close to existing text or method points
    fig.canvas.draw()
    to_px = ax.transData.transform
    taken = [to_px((max(x, 1e-3), y)) for x, y in points.values()]
    for i, pts in enumerate(curves.values()):
        dy = 9 if i % 2 == 0 else -13
        ends_first = sorted(range(len(pts)), key=lambda j: min(j, len(pts) - 1 - j))
        for j in ends_first:
            x, y, t = pts[j]
            pos = to_px((x, y)) + np.array([0.0, dy * fig.dpi / 72])
            if not t or any(np.hypot(*(pos - q)) < 0.22 * fig.dpi for q in taken):
                continue
            taken.append(pos)
            ax.annotate(t, (x, y), fontsize=6.5, xytext=(0, dy), textcoords="offset points", ha="center", color=cm(i + 3))
    if path is not None:
        save_fig(fig, path)
    return fig


def heatmap(matrix: np.ndarray, rows: list[str], cols: list[str], path=None, title: str = "", cmap: str = "RdYlGn", vmin=0.0, vmax=1.0, fmt: str = "{:.2f}"):
    m = np.asarray(matrix, dtype=np.float64)
    fig, ax = plt.subplots(figsize=(1.05 * len(cols) + 2.6, 0.42 * len(rows) + 1.2))
    im = ax.imshow(np.ma.masked_invalid(m), cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(cols)), cols, rotation=25, ha="right", fontsize=8)
    ax.set_yticks(range(len(rows)), rows, fontsize=8)
    for i in range(len(rows)):
        for j in range(len(cols)):
            if np.isfinite(m[i, j]):
                ax.text(j, i, fmt.format(m[i, j]), ha="center", va="center", fontsize=7.5)
    ax.set_title(title)
    fig.colorbar(im, fraction=0.03, pad=0.02)
    if path is not None:
        save_fig(fig, path)
    return fig


def radar(table: dict[str, dict[str, float]], axes: list[str], path=None, title: str = ""):
    """table[method][axis] is a 'higher is better' value normalized to 0~1."""
    ang = np.linspace(0, 2 * np.pi, len(axes), endpoint=False).tolist()
    fig = plt.figure(figsize=(5.0, 4.6))
    ax = fig.add_subplot(111, polar=True)
    for name, vals in table.items():
        v = [vals.get(a, 0.0) for a in axes]
        key = next((k for k in PALETTE if k in name.lower().replace(" ", "_")), None)
        ax.plot(ang + ang[:1], v + v[:1], label=name, color=PALETTE.get(key), lw=2.2 if "scenemend" in name.lower() else 1.2)
        ax.fill(ang + ang[:1], v + v[:1], alpha=0.12 if "scenemend" in name.lower() else 0.03, color=PALETTE.get(key))
    ax.set_xticks(ang, axes, fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_yticklabels([])
    ax.set_title(title, pad=18)
    ax.legend(fontsize=6.5, loc="upper right", bbox_to_anchor=(1.38, 1.1))
    if path is not None:
        save_fig(fig, path)
    return fig


def evidence_curves(t, series: dict[str, tuple[list, list]], theta: float, path=None, title: str = "Evidence accumulation over the revisit stream"):
    """series[group] = (mean E_violate, mean E_agree). The threshold θ_E is drawn as a dashed line."""
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.1), sharex=True)
    for name, (ev, ea) in series.items():
        axes[0].plot(t, ev, marker=".", label=name)
        axes[1].plot(t, ea, marker=".", label=name)
    axes[0].axhline(theta, color="k", ls="--", lw=1)
    axes[0].text(t[0], theta * 1.03, r"$\theta_E$", fontsize=9)
    axes[0].set_title(r"Violation evidence $E_{violate}$")
    axes[1].set_title(r"Agreement evidence $E_{agree}$")
    for ax in axes:
        ax.set_xlabel("revisit frame t")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    if path is not None:
        save_fig(fig, path)
    return fig


def histogram_pair(a, b, labels=("truly corrupted", "valid"), path=None, xlabel: str = "", title: str = "", bins: int = 25):
    fig, ax = plt.subplots(figsize=(4.6, 3.1))
    rng = (0.0, 1.0)
    ax.hist(np.asarray(b), bins=bins, range=rng, density=True, alpha=0.6, label=f"{labels[1]} (n={len(b):,})", color="#1f77b4")
    ax.hist(np.asarray(a), bins=bins, range=rng, density=True, alpha=0.6, label=f"{labels[0]} (n={len(a):,})", color="#d62728")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("density")
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    if path is not None:
        save_fig(fig, path)
    return fig


def grouped_bars(groups: list[str], series: dict[str, list[float]], ylabel: str, path=None, title: str = ""):
    fig, ax = plt.subplots(figsize=(1.1 * len(groups) + 2.5, 3.2))
    w = 0.8 / len(series)
    cm = matplotlib.colormaps["tab10"]
    for i, (name, vals) in enumerate(series.items()):
        ax.bar(np.arange(len(groups)) + i * w - 0.4 + w / 2, vals, w, label=name, color=cm(i))
    ax.set_xticks(range(len(groups)), groups, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7, ncol=min(len(series), 3))
    if path is not None:
        save_fig(fig, path)
    return fig
