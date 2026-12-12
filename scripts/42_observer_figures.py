from __future__ import annotations

import csv
import dataclasses

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from scenemend.utils.config import REPO_ROOT, load_config
from scenemend.visualization.figures import image_grid, save_fig

OUT = REPO_ROOT / "outputs" / "observer_factorization_20261120"
FIG = OUT / "figures"
METHODS = [("scenemend", "SceneMend (default)", "#d62728"), ("register_relaxed", "+ single-frame registration", "#ff7f0e"),
           ("iter_align", "+ iterated degeneracy-aware alignment", "#1f77b4"), ("factorized", "+ observer–scene factorization", "#2ca02c"),
           ("oracle_clean_obs", "oracle (clean observations)", "#7f7f7f")]
OBS = [("clean", "clean"), ("pose_12cm_2deg", "pose 12cm/2° (half)"), ("pose_all_6cm_1deg", "pose 6cm/1° (all)"), ("pose_20cm_4deg", "pose 20cm/4° (half)")]
ALL_MEM = ["none", "drift", "stale", "incorrect_depth", "drift_wide"]


def load(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            d = {}
            for k, v in r.items():
                try:
                    d[k] = float(v)
                except (TypeError, ValueError):
                    d[k] = v
            out.append(d)
    return out


def stat(rows, metric, obs, variant, mem):
    """Mean and std of the per-seed means."""
    per = []
    for s in sorted({r["seed"] for r in rows}):
        x = np.array([r[metric] for r in rows if r["observation"] == obs and r["variant"] == variant and r["seed"] == s and r["memory"] in mem
                      and isinstance(r.get(metric), float)], dtype=float)
        x = x[np.isfinite(x)]
        if len(x):
            per.append(x.mean())
    return (float(np.mean(per)), float(np.std(per))) if per else (np.nan, 0.0)


def bars(ax, rows, metric, mem, title, ylabel, scale=1.0):
    w = 0.8 / len(METHODS)
    for i, (v, lbl, c) in enumerate(METHODS):
        m = [stat(rows, metric, o, v, mem) for o, _ in OBS]
        ax.bar(np.arange(len(OBS)) + i * w - 0.4 + w / 2, [a * scale for a, _ in m], w, yerr=[b * scale for _, b in m], color=c, label=lbl, capsize=2)
    ax.set_xticks(range(len(OBS)), [l for _, l in OBS], fontsize=8)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.3)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    data = {ds: load(OUT / ds / "runs.csv") for ds in ("nrgbd", "7scenes")}

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.6))
    for ax, ds in zip(axes, data):
        bars(ax, data[ds], "URR", ALL_MEM, f"{ds}: unnecessary revision rate (lower is better)", "URR (%)", 100)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    save_fig(fig, FIG / "fig1_urr_by_condition")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    for ax, ds in zip(axes, data):
        for v, lbl, c in METHODS:
            xs = [stat(data[ds], "URR", o, v, ALL_MEM)[0] * 100 for o, _ in OBS]
            ys = [stat(data[ds], "RSR", o, v, ["drift", "stale", "incorrect_depth"])[0] for o, _ in OBS]
            ax.scatter(xs, ys, color=c, label=lbl, s=45, edgecolor="k", lw=0.4, zorder=3)
        for o, _ in OBS[1:]:
            a = (stat(data[ds], "URR", o, "scenemend", ALL_MEM)[0] * 100, stat(data[ds], "RSR", o, "scenemend", ["drift", "stale", "incorrect_depth"])[0])
            b = (stat(data[ds], "URR", o, "factorized", ALL_MEM)[0] * 100, stat(data[ds], "RSR", o, "factorized", ["drift", "stale", "incorrect_depth"])[0])
            ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", color="0.5", lw=0.8))
        ax.set_xscale("log")
        ax.set_xlabel("URR (%) — unnecessary revision, log scale")
        ax.set_ylabel("RSR — repair success")
        ax.set_title(f"{ds}: repair vs. preservation (one point per observation condition)")
        ax.grid(alpha=0.3, which="both")
    axes[1].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    save_fig(fig, FIG / "fig2_repair_preservation")

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.6))
    wide = METHODS[:3] + [("factorized_no_exclusion", "factorization w/o scene-error exclusion", "#9467bd")] + METHODS[3:]
    for ax, ds in zip(axes, data):
        w = 0.8 / len(wide)
        for i, (v, lbl, c) in enumerate(wide):
            m = [stat(data[ds], "RSR", o, v, ["drift_wide"]) for o, _ in OBS]
            ax.bar(np.arange(len(OBS)) + i * w - 0.4 + w / 2, [a for a, _ in m], w, yerr=[b for _, b in m], color=c, label=lbl, capsize=2)
        ax.set_xticks(range(len(OBS)), [l for _, l in OBS], fontsize=8)
        ax.set_title(f"{ds}: repair success on a wide memory error (radius 1.0 m)")
        ax.set_ylabel("RSR")
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=6.5)
    fig.tight_layout()
    save_fig(fig, FIG / "fig3_wide_error")

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4))
    for ax, key, unit in zip(axes, ("cm", "deg"), ("translation error (cm)", "rotation error (deg)")):
        x = np.arange(len(OBS) - 1)
        for j, (ds, hatch) in enumerate((("nrgbd", ""), ("7scenes", "//"))):
            inn = [np.nanmean([r[f"pose_err_in_{key}"] for r in data[ds] if r["observation"] == o and r["variant"] == "factorized"]) for o, _ in OBS[1:]]
            out = [np.nanmean([r[f"pose_err_out_{key}"] for r in data[ds] if r["observation"] == o and r["variant"] == "factorized"]) for o, _ in OBS[1:]]
            ax.bar(x + (j - 0.5) * 0.4 - 0.1, inn, 0.2, color="#d62728", hatch=hatch, label=f"{ds}: injected" if True else None)
            ax.bar(x + (j - 0.5) * 0.4 + 0.1, out, 0.2, color="#2ca02c", hatch=hatch, label=f"{ds}: after correction")
        ax.set_xticks(x, [l for _, l in OBS[1:]], fontsize=7.5)
        ax.set_ylabel(unit)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=6.5)
    fig.suptitle("Pose error of perturbed frames before / after the estimated observer correction", fontsize=10)
    fig.tight_layout()
    save_fig(fig, FIG / "fig4_pose_recovery")

    p40 = REPO_ROOT / "outputs" / "observer_falsification_20261120" / "runs.csv"
    if p40.exists():
        r40 = load(p40)
        m40 = [("fusion", "naive fusion", "#9467bd"), ("scenemend", "SceneMend (default)", "#d62728"), ("scenemend+register_relaxed", "+ single-frame registration", "#ff7f0e"),
               ("oracle_clean_obs", "oracle", "#7f7f7f")]
        groups = [("depth offset (half of frames)", ["clean", "depth_off_6cm", "depth_off_12cm"], ["0", "6 cm", "12 cm"]),
                  ("pose perturbation (half of frames)", ["clean", "pose_6cm_1deg", "pose_12cm_2deg"], ["0", "6cm/1°", "12cm/2°"]),
                  ("zero-mean depth noise (control)", ["clean", "noise_3cm"], ["0", "σ 3 cm"])]
        mem40 = ["none", "drift", "stale", "incorrect_depth"]
        fig, axes = plt.subplots(2, 3, figsize=(11.5, 5.6))
        for j, (title, conds, ticks) in enumerate(groups):
            for row, (metric, yl, sc) in enumerate((("URR", "URR (%)", 100), ("fscore@0.05", "F@5cm", 1))):
                ax = axes[row, j]
                for v, lbl, c in m40:
                    vals = [stat(r40, metric, o, v if o != "clean" or v != "oracle_clean_obs" else "scenemend", mem40) for o in conds]
                    ax.errorbar(range(len(conds)), [a * sc for a, _ in vals], yerr=[b * sc for _, b in vals], marker="o", color=c, label=lbl, capsize=2)
                ax.set_xticks(range(len(conds)), ticks)
                ax.set_ylabel(yl)
                ax.grid(alpha=0.3)
                if row == 0:
                    ax.set_title(title, fontsize=10)
        axes[0, 0].legend(fontsize=7)
        fig.suptitle("7-Scenes: selective repair under observation-side errors (3 scenes × 3 seeds)", fontsize=11)
        fig.tight_layout()
        save_fig(fig, FIG / "fig5_sweep_exp40")

    # ---- qualitative comparison: NRGBD breakfast_room, uncorrupted memory + pose perturbation 12 cm, 2 deg ------------------
    from importlib import import_module

    from scenemend.corruption.benchmark import load_scene, make_spec, run_stream, sample_seed
    from scenemend.corruption.ops import CorruptionSample
    from scenemend.models.diagnosis.observer_factorization import factorize
    from scenemend.models.memory.update import SceneUpdater
    from scenemend.visualization.panels import error_colors
    from scenemend.visualization.render import overview_camera, render_scene

    exp = import_module("41_observer_scene_factorization")
    cfg = load_config(None, [])
    cfg_rel = load_config(None, ["update.register_max_shift=0.25", "update.register_max_rot_deg=6.0"])
    dev = torch.device("cuda")
    spec = make_spec(cfg, "nrgbd", "breakfast_room")
    scene = load_scene(cfg, spec, dev)
    sample = CorruptionSample(scene.clean.clone(), scene.clean, torch.zeros(0, 3, device=dev), {"type": "none", "regions": []})
    frames, bad = exp.perturb(scene.revisit, exp.OBS["pose_12cm_2deg"], np.random.default_rng(sample_seed(spec.name, "pose_12cm_2deg", 0, 0, "obs")))
    sl = dataclasses.replace(scene, revisit=frames)
    res = factorize(sample.memory, [f.to_torch(dev) for f in frames], cfg, outer=2)
    Dn = res["D"].cpu().numpy().astype(np.float64)
    keep = ~res["abstain"].cpu().numpy()
    corr = [dataclasses.replace(f, T_wc=(Dn[i] @ f.T_wc.astype(np.float64)).astype(np.float32)) for i, f in enumerate(frames) if keep[i]]
    runs = [("Memory before update (correct)", None), ("SceneMend, perturbed observations", (sl, SceneUpdater(cfg, "scenemend", register=False))),
            ("+ single-frame registration", (sl, SceneUpdater(cfg_rel, "scenemend", register=True))),
            ("+ observer–scene factorization", (dataclasses.replace(scene, revisit=corr), SceneUpdater(cfg, "scenemend", register=False))),
            ("Oracle (clean observations)", (scene, SceneUpdater(cfg, "scenemend", register=False)))]
    T = overview_camera(scene.clean.xyz, np.stack([f.T_wc for f in scene.revisit]), 40, -25)
    ps = cfg.memory.voxel_size * 0.6
    imgs, titles = [], []
    for name, spec_run in runs:
        mem = scene.clean if spec_run is None else run_stream(cfg, spec_run[0], sample, spec_run[1], dev)[0]
        imgs.append(render_scene(mem.xyz, error_colors(mem.xyz, scene.ref.xyz, vmax=0.10), T, point_size=ps))
        titles.append(name)
    image_grid(imgs, titles, 5, FIG / "fig6_qualitative", cell=3.4,
               suptitle="NRGBD breakfast_room, memory initially correct, half of the revisit frames perturbed by 12 cm / 2° (colour: distance to reference, 0–10 cm)")
    print(f"[done] {FIG}")


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
