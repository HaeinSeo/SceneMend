from __future__ import annotations

import argparse
import csv
import dataclasses
import json
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import torch

from scenemend.corruption.benchmark import load_scene, make_sample, make_spec, run_stream, sample_seed
from scenemend.corruption.observation import compensate_observer, perturb_frames
from scenemend.models.memory.update import SceneUpdater
from scenemend.models.repair.verification import ACCEPT, DEFER, REJECT, home_keys, verify_revision
from scenemend.utils.config import REPO_ROOT, load_config
from scenemend.utils.gpu import seed_everything
from scenemend.visualization.figures import write_video
from scenemend.visualization.panels import error_colors
from scenemend.visualization.render import orbit_cameras, overview_camera, render_scene

STYLE = {"scenemend": ("#1f77b4", "s", "SceneMend (evidence gating)"), "diagnosis": ("#7f7f7f", "v", "Diagnosis, immediate"),
         "propose_only": ("#ff7f0e", "^", "Proposal only (no verification)"), "cevr_same": ("#9467bd", "o", "Same-view verification"),
         "cevr": ("#d62728", "D", "CEVR (independent verification)"), "cevr_sm": ("#2ca02c", "P", "SceneMend, then verification"),
         "scenemend+cevr": ("#8c564b", "*", "SceneMend + CEVR, fixed margin"),
         "cevr_a": ("#e377c2", "X", "CEVR, scene-adaptive margin"),
         "scenemend+cevr_a": ("#000000", "*", "SceneMend + CEVR, scene-adaptive (ours)")}
DECISION_RGB = {ACCEPT: (0.17, 0.63, 0.17), REJECT: (0.84, 0.15, 0.16), DEFER: (1.0, 0.6, 0.0)}


def fnum(r, k):
    try:
        return float(r[k])
    except (KeyError, ValueError):
        return float("nan")


def save(fig, path):
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def frontier(rows, name, out):
    obs = list(dict.fromkeys(r["observation"] for r in rows))
    fig, axes = plt.subplots(1, len(obs), figsize=(4.3 * len(obs), 3.7), sharey=True, squeeze=False)
    for ax, oc in zip(axes[0], obs):
        for var, (c, mk, lab) in STYLE.items():
            cell = defaultdict(list)
            for r in rows:
                if r["observation"] == oc and r["variant"] == var and r["memory"] != "none":
                    cell[(r["scene"], r["seed"])].append((fnum(r, "URR"), fnum(r, "RSR")))
            if not cell:
                continue
            pts = np.array([np.nanmean(np.array(v), 0) for v in cell.values()])
            m, se = pts.mean(0), pts.std(0) / np.sqrt(len(pts))
            ax.errorbar(100 * m[0], m[1], xerr=100 * se[0], yerr=se[1], color=c, marker=mk, ms=7, capsize=2, label=lab, ls="none")
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(oc)
        ax.set_xlabel("Unnecessary revision rate (%)  ←")
        ax.grid(alpha=0.3, which="both")
    axes[0][0].set_ylabel("Repair success rate  ↑")
    axes[0][-1].legend(fontsize=6.5, loc="lower right")
    save(fig, out / f"frontier_{name}")


def verification_counts(rows, name, out):
    obs = list(dict.fromkeys(r["observation"] for r in rows))
    fig, ax = plt.subplots(figsize=(1.6 + 1.5 * len(obs), 3.4))
    w = 0.38
    for j, var in enumerate(("cevr_same", "cevr")):
        bottom = np.zeros(len(obs))
        for key, col in (("n_accept", DECISION_RGB[ACCEPT]), ("n_reject", DECISION_RGB[REJECT]), ("n_defer", DECISION_RGB[DEFER])):
            v = np.array([np.nanmean([fnum(r, key) for r in rows if r["observation"] == oc and r["variant"] == var] or [np.nan]) for oc in obs])
            ax.bar(np.arange(len(obs)) + (j - 0.5) * w, v, w, bottom=bottom, color=col, edgecolor="k", lw=0.4, hatch="//" if j == 0 else None,
                   label=f"{key[2:]} ({'same-view' if j == 0 else 'independent'})")
            bottom += np.nan_to_num(v)
    ax.set_xticks(np.arange(len(obs)))
    ax.set_xticklabels(obs, fontsize=8)
    ax.set_ylabel("Changed blocks per sample")
    ax.legend(fontsize=6)
    ax.grid(alpha=0.3, axis="y")
    save(fig, out / f"verification_{name}")


def label(img, text):
    fig = plt.figure(figsize=(img.shape[1] / 200, img.shape[0] / 200), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img)
    ax.axis("off")
    ax.text(0.02, 0.96, text, transform=ax.transAxes, fontsize=7, va="top", bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.5))
    fig.canvas.draw()
    out = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return out


def qualitative(args, out):
    cfg = load_config(None, [])
    dev = torch.device("cuda")
    seed_everything(args.seed)
    spec = make_spec(cfg, args.dataset, args.scene, **({"stop": args.stop} if args.stop else {}))
    scene = load_scene(cfg, spec, dev)
    sample = make_sample(cfg, scene, args.type, 2, sample_seed(spec.name, args.type, 2, args.seed, "test"))
    rng = np.random.default_rng(sample_seed(spec.name, args.obs, 0, args.seed, "obs"))
    frames, _ = perturb_frames(scene.revisit, args.obs, rng)
    fixed, _ = compensate_observer(sample.memory, frames, cfg, dev)
    prop, veri = fixed[0::2], fixed[1::2]
    cand = run_stream(cfg, dataclasses.replace(scene, revisit=prop), sample, SceneUpdater(cfg, "diagnosis", register=False), dev)[0]
    # blocks not accepted take the SceneMend result run on all frames (combined)
    sm = run_stream(cfg, dataclasses.replace(scene, revisit=fixed), sample, SceneUpdater(cfg, "scenemend", register=False), dev)[0]
    final, ver = verify_revision(sample.memory, cand, [f.to_torch(dev) for f in veri], cfg, cell=args.cell, margin=args.margin,
                                 adaptive_k=args.adaptive_k, fallback=sm)

    dec = torch.full((ver.keys.numel(),), -1, dtype=torch.long, device=dev)
    dec[ver.changed] = ver.decision[ver.changed]
    kc = home_keys(cand, sample.memory, args.cell)
    d_pt = dec[torch.searchsorted(ver.keys, kc).clamp(max=ver.keys.numel() - 1)].cpu().numpy()
    dec_rgb = np.full((len(cand), 3), 0.78, dtype=np.float32)
    for k, c in DECISION_RGB.items():
        dec_rgb[d_pt == k] = c

    ref = scene.ref.xyz
    poses = np.stack([f.T_wc for f in scene.revisit])
    cam = overview_camera(ref, poses)
    states = [("Corrupted memory", sample.memory, None), ("Unverified revision (proposal views only)", cand, None),
              ("Block decisions: accept / reject / defer", cand, dec_rgb), ("Verified revision (ours)", final, None), ("Reference geometry", scene.ref, None)]
    tag = f"{args.dataset}_{args.scene.split('/')[-1]}_{args.type}_{args.obs}_s{args.seed}"
    imgs = []
    for title, mem, col in states:
        rgb = error_colors(mem.xyz, ref) if col is None else col
        imgs.append(label(render_scene(mem.xyz, rgb, cam), title))
        mem.save_ply(out / f"{tag}_{title.split(' (')[0].split(':')[0].lower().replace(' ', '_')}.ply", colors=rgb)
    h = min(i.shape[0] for i in imgs)
    w = min(i.shape[1] for i in imgs)
    panel = np.concatenate([i[:h, :w] for i in imgs], 1)
    plt.imsave(out / f"{tag}_panels.png", panel)
    (out / f"{tag}_camera.json").write_text(json.dumps({"T_wc": np.asarray(cam).tolist(), "error_color_max_m": 0.10, "cell_m": args.cell, "margin": args.margin}, indent=1))
    if not args.no_video:
        vid = []
        for T in orbit_cameras(ref, poses, n=args.orbit_frames):
            row = [label(render_scene(m.xyz, error_colors(m.xyz, ref) if c is None else c, T, hw=(360, 480)), t.split(" (")[0])
                   for t, m, c in (states[1], states[2], states[3])]
            vid.append(np.concatenate(row, 1))
        write_video(vid, out / f"{tag}_orbit.mp4", fps=15)
    ch = ver.changed
    print(f"{tag}: changed {int(ch.sum())} accept {int((ch & (ver.decision == ACCEPT)).sum())} reject {int((ch & (ver.decision == REJECT)).sum())} defer {int((ch & (ver.decision == DEFER)).sum())}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="outputs/verified_revision_20261126")
    p.add_argument("--dataset", default="nrgbd")
    p.add_argument("--scene", default="breakfast_room")
    p.add_argument("--type", default="stale")
    p.add_argument("--obs", default="pose_12cm_2deg")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cell", type=float, default=0.25)
    p.add_argument("--margin", type=float, default=0.05)
    p.add_argument("--adaptive-k", type=float, default=None)
    p.add_argument("--stop", type=int, default=0)
    p.add_argument("--no-curves", action="store_true", help="skip the quantitative figures and build only the 3D panels")
    p.add_argument("--orbit-frames", type=int, default=60)
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--no-3d", action="store_true")
    args = p.parse_args()
    out = REPO_ROOT / args.runs / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for f in [] if args.no_curves else sorted((REPO_ROOT / args.runs).glob("*/runs.csv")):
        with open(f, encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        frontier(rows, f.parent.name, out)
        verification_counts(rows, f.parent.name, out)
    if not args.no_3d:
        qualitative(args, out)
    print(f"[done] {out}")


if __name__ == "__main__":
    main()
