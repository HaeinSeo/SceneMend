from __future__ import annotations

import argparse
import csv
import dataclasses
import time
from collections import defaultdict

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scenemend.corruption.benchmark import evaluate_sample, load_scene, make_sample, make_spec, run_stream, sample_seed
from scenemend.corruption.observation import compensate_observer, perturb_frames
from scenemend.corruption.ops import CorruptionSample
from scenemend.geometry.voxel import region_ids
from scenemend.models.memory.update import SceneUpdater
from scenemend.models.repair.verification import apply_revision, block_energy, score_revision
from scenemend.utils.config import REPO_ROOT, load_config
from scenemend.utils.gpu import seed_everything
from scenemend.utils.io import save_csv
from scenemend.visualization.style import use_project_font

use_project_font()
NAMES = {"nrgbd": "NRGBD", "7scenes": "7-Scenes", "scannetpp": "ScanNet++", "ycb_multitrack": "YCBMultiTrack", "tum": "TUM", "bonn": "Bonn"}


def run(args) -> None:
    cfg = load_config(None, [])
    dev = torch.device("cuda")
    out = REPO_ROOT / args.out / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    ks = [None] + [float(k) for k in args.ks.split(",")]
    rows, consistency, t0 = [], [], time.time()
    for sc in args.scenes.split(","):
        spec = make_spec(cfg, args.dataset, sc, **({"stop": args.stop} if args.stop else {}))
        scene = load_scene(cfg, spec, dev)
        _, num, den = block_energy(scene.clean, region_ids(scene.clean.xyz, 0.25), [f.to_torch(dev) for f in scene.revisit], cfg, 0.25)
        consistency.append({"scene": spec.name, "dataset": args.dataset, "inconsistency": float(num.sum() / den.sum().clamp(min=1)), "n_obs": int(den.sum())})
        save_csv(consistency, out / "consistency.csv")
        for seed in [int(s) for s in args.seeds.split(",")]:
            seed_everything(seed)
            for mc in args.mem.split(","):
                if mc == "none":
                    sample = CorruptionSample(scene.clean.clone(), scene.clean, torch.zeros(0, 3, device=dev), {"type": "none", "regions": []})
                else:
                    sample = make_sample(cfg, scene, mc, 2, sample_seed(spec.name, mc, 2, seed, "test"))
                for oc in args.obs.split(","):
                    rng = np.random.default_rng(sample_seed(spec.name, oc, 0, seed, "obs"))
                    frames, _ = perturb_frames(scene.revisit, oc, rng)
                    fixed, _ = compensate_observer(sample.memory, frames, cfg, dev)
                    base = {"scene": spec.name, "dataset": args.dataset, "seed": seed, "memory": mc, "observation": oc}

                    def stream(method, fr):
                        return run_stream(cfg, dataclasses.replace(scene, revisit=fr), sample, SceneUpdater(cfg, method, register=False), dev)[0]

                    sm = stream("scenemend", fixed)
                    cand = stream("diagnosis", fixed[0::2])
                    scores = {"combined": score_revision(sample.memory, cand, [f.to_torch(dev) for f in fixed[1::2]], cfg),
                              "combined_same": score_revision(sample.memory, cand, [f.to_torch(dev) for f in fixed[0::2]], cfg)}
                    n0 = len(rows)
                    rows.append({**base, "variant": "scenemend", "k": -1, **evaluate_sample(cfg, scene, sample, sm)})
                    for tag, score in scores.items():
                        for k in ks:
                            final, _ = apply_revision(sample.memory, cand, score, adaptive_k=k, fallback=sm)
                            rows.append({**base, "variant": tag, "k": 0 if k is None else k, **evaluate_sample(cfg, scene, sample, final)})
                    line = " | ".join(f"k{r['k']:g} U {r['URR']:.3f} R {r['RSR']:.2f}" for r in rows[n0:] if r["variant"] != "combined_same")
                    print(f"{sc[-12:]:12s} s{seed} {mc:15s} {oc:15s} {line}", flush=True)
                save_csv(rows, out / "runs.csv")
    print(f"[done] {out} ({time.time() - t0:.0f}s)")


def plot(args) -> None:
    root = REPO_ROOT / args.out
    sets = [(k, root / k / "runs.csv") for k in NAMES if (root / k / "runs.csv").exists()]
    fig, axes = plt.subplots(1, len(sets), figsize=(3.1 * len(sets), 3.3), squeeze=False)
    for ax, (key, path) in zip(axes[0], sets):
        acc = defaultdict(lambda: ([], []))
        with open(path, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r["memory"] != "none":
                    acc[(r["variant"], float(r["k"]))][0].append(float(r["URR"]))
                    acc[(r["variant"], float(r["k"]))][1].append(float(r["RSR"]))
        pts = {k: (100 * np.mean(u), np.nanmean(r)) for k, (u, r) in acc.items()}
        ks = sorted(k for v, k in pts if v == "combined" and k > 0)
        for var, col, lab in (("combined_same", "#9467bd", "same-view verification"), ("combined", "#111111", "independent-view verification (ours)")):
            curve = np.array([pts[(var, 0.0)]] + [pts[(var, k)] for k in ks])
            ax.plot(curve[:, 0], curve[:, 1], "-", color=col, lw=1.2, zorder=1)
            ax.scatter(curve[1:, 0], curve[1:, 1], s=18, color=col, zorder=2, label=lab)
            ax.scatter(*curve[0], s=70, marker="*", color=col, zorder=3)
        ax.scatter([], [], s=70, marker="*", color="gray", label="fixed margin (k = 0)")
        if ("combined", args.mark) in pts:
            ax.scatter(*pts[("combined", args.mark)], s=95, facecolors="none", edgecolors="#d62728", lw=1.6, zorder=4, label=f"k = {args.mark:g}, chosen on dev scenes")
        ax.scatter(*pts[("scenemend", -1.0)], s=45, marker="s", color="#1f77b4", zorder=3, label="SceneMend")
        ax.set_title(NAMES[key], fontsize=10)
        ax.set_xlabel("Unnecessary revision rate (%)  ←", fontsize=8)
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=7)
    axes[0][0].set_ylabel("Repair success rate  ↑", fontsize=9)
    axes[0][-1].legend(fontsize=5.5, loc="lower right")
    fig.tight_layout()
    (REPO_ROOT / args.fig).mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(REPO_ROOT / args.fig / f"margin_sweep.{ext}", dpi=300, bbox_inches="tight")
    print(f"[done] {REPO_ROOT / args.fig / 'margin_sweep.png'}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="7scenes")
    p.add_argument("--scenes", default="pumpkin,redkitchen,stairs")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--mem", default="none,drift,stale,incorrect_depth,missing,spurious")
    p.add_argument("--obs", default="clean,pose_12cm_2deg,pose_20cm_4deg")
    p.add_argument("--ks", default="2,6,12")
    p.add_argument("--stop", type=int, default=0)
    p.add_argument("--out", default="outputs/verified_revision_v2_20261209/sweep")
    p.add_argument("--fig", default="outputs/verified_revision_v2_20261209/figures")
    p.add_argument("--plot", action="store_true", help="skip running and only plot from saved results")
    p.add_argument("--mark", type=float, default=6.0)
    args = p.parse_args()
    plot(args) if args.plot else run(args)


if __name__ == "__main__":
    main()
