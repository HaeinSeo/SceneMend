"""Additional plots for an existing 17_counterfactual_risk.py run."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import csv

p = argparse.ArgumentParser()
p.add_argument("run", type=Path)
args = p.parse_args()
with (args.run / "per_scene.csv").open(encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))
rows = [r for r in rows if float(r["coverage"]) == .1]
kinds = sorted({r["kind"] for r in rows})
scenes = sorted({r["scene"] for r in rows})
methods = ("learned", "residual")

def average(kind, method, metric, scene=None):
    values = [float(r[metric]) for r in rows if r["kind"] == kind and r["method"] == method
              and (scene is None or r["scene"] == scene)]
    return np.mean(values) if values else np.nan

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for j, (metric, label) in enumerate((("gain_mm", "Mean gain (mm)"), ("harmful_fraction", "Harmful revision fraction"))):
    positions = np.arange(len(kinds))
    for i, method in enumerate(methods):
        axes[j].bar(positions + (i - .5) * .35, [average(k, method, metric) for k in kinds], .35, label=method)
    axes[j].set_xticks(positions, kinds, rotation=15)
    axes[j].legend()
    axes[j].set(xlabel="Corruption", ylabel=label, title="10% revision coverage")
    axes[j].axhline(0, color="grey", lw=.5)
fig.tight_layout(); fig.savefig(args.run / "corruption_comparison.png", dpi=220); plt.close(fig)

matrix = np.array([[average(k, "learned", "gain_mm", s) - average(k, "residual", "gain_mm", s)
                    for k in kinds] for s in scenes])
fig, ax = plt.subplots(figsize=(7, 4))
limit = max(float(np.nanmax(np.abs(matrix))), 1e-6)
im = ax.imshow(matrix, cmap="RdBu", vmin=-limit, vmax=limit)
ax.set_xticks(range(len(kinds)), kinds, rotation=15)
ax.set_yticks(range(len(scenes)), scenes)
for i in range(len(scenes)):
    for j in range(len(kinds)):
        ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center")
ax.set_title("Learned minus residual gain (mm), averaged over severity")
fig.colorbar(im, ax=ax); fig.tight_layout(); fig.savefig(args.run / "scene_corruption_heatmap.png", dpi=220); plt.close(fig)
