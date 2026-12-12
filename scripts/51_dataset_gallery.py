from __future__ import annotations

import argparse

import cv2
import imageio.v2 as imageio
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scenemend.corruption.benchmark import load_scene, make_sample, make_spec, sample_seed
from scenemend.utils.config import REPO_ROOT, load_config
from scenemend.visualization.figures import hstack, label_image
from scenemend.visualization.panels import error_colors
from scenemend.visualization.render import orbit_cameras, overview_camera, render_scene

# (display name, dataset, scene, extra args)
SCENES = [
    ("NRGBD (synthetic indoor)", "nrgbd", "breakfast_room", {}),
    ("7-Scenes (Kinect, two sequences)", "7scenes", "redkitchen", {}),
    ("ScanNet++ (iPhone LiDAR)", "scannetpp", "036bce3393", {"stop": 900}),
    ("YCBMultiTrack (tabletop, sim)", "ycb_multitrack", "YCBMultiTrack-Sim/env0_019_pitcher_base", {}),
    ("TUM RGB-D (person in scene)", "tum", "rgbd_dataset_freiburg3_sitting_xyz", {}),
    ("Bonn RGB-D (moving object)", "bonn", "rgbd_bonn_placing_obstructing_box", {}),
]
HW = (360, 480)


def fit(img: np.ndarray) -> np.ndarray:
    return cv2.resize(img, (HW[1], HW[0]), interpolation=cv2.INTER_AREA)


def depth_image(depth: np.ndarray) -> np.ndarray:
    ok = np.isfinite(depth) & (depth > 0)
    hi = np.percentile(depth[ok], 98) if ok.any() else 1.0
    rgb = (plt.get_cmap("turbo")(np.clip(depth / hi, 0, 1))[..., :3] * 255).astype(np.uint8)
    rgb[~ok] = 255
    return fit(rgb)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="outputs/figures/datasets")
    p.add_argument("--orbit-frames", type=int, default=36)
    p.add_argument("--type", default="stale")
    args = p.parse_args()
    cfg = load_config(None, [])
    dev = torch.device("cuda")
    out = REPO_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    rows, orbits = [], []
    for title, ds, sc, kw in SCENES:
        scene = load_scene(cfg, make_spec(cfg, ds, sc, **kw), dev)
        # pick the frame with the largest depth variation to avoid frames showing only a wall
        frame = max(scene.revisit, key=lambda f: float(np.nanstd(np.where(f.depth > 0, f.depth, np.nan))))
        ref = scene.ref
        poses = np.stack([f.T_wc for f in scene.revisit])
        cam = overview_camera(ref.xyz, poses)
        sample = make_sample(cfg, scene, args.type, 2, sample_seed(scene.spec.name, args.type, 2, 0, "test"))
        cells = [fit(frame.rgb), depth_image(frame.depth), render_scene(ref.xyz, ref.rgb, cam, hw=HW),
                 render_scene(sample.memory.xyz, error_colors(sample.memory.xyz, ref.xyz), cam, hw=HW)]
        names = [title, "Sensor depth", f"Fused reference ({len(ref) / 1e3:.0f}k points)", f"Corrupted memory ({args.type})"]
        rows.append(hstack([label_image(c, n) for c, n in zip(cells, names)]))
        orbits.append([label_image(render_scene(ref.xyz, ref.rgb, T, hw=(240, 320)), title.split(" (")[0])
                       for T in orbit_cameras(ref.xyz, poses, n=args.orbit_frames)])
        print(f"{ds} {sc}: {len(ref)} points", flush=True)
        torch.cuda.empty_cache()

    w = min(r.shape[1] for r in rows)
    gallery = np.concatenate([r[:, :w] for r in rows], 0)
    plt.imsave(out / "dataset_gallery.png", gallery)
    fig = plt.figure(figsize=(gallery.shape[1] / 200, gallery.shape[0] / 200), dpi=200)
    fig.add_axes([0, 0, 1, 1]).imshow(gallery)
    plt.gca().axis("off")
    fig.savefig(out / "dataset_gallery.pdf")
    plt.close(fig)

    half = (len(orbits) + 1) // 2
    frames = [np.concatenate([hstack([o[t] for o in orbits[:half]]), hstack([o[t] for o in orbits[half:]])], 0)
              for t in range(args.orbit_frames)]
    imageio.mimsave(out / "dataset_orbit.gif", frames, duration=0.09, loop=0)
    print(f"[done] {out}")


if __name__ == "__main__":
    main()
