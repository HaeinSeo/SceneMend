from __future__ import annotations

import argparse
import json

import cv2
import numpy as np

from scenemend.corruption.benchmark import load_scene, make_spec, sample_seed
from scenemend.gaussian.model import save_gaussian_ply
from scenemend.gaussian.pipeline import build_original, corrupt_gaussians, split_revisit
from scenemend.utils.config import REPO_ROOT, load_config
from scenemend.utils.gpu import get_device, seed_everything

TYPES = "stale,missing,object_move,drift,spurious,incorrect_depth"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scenes", default="nrgbd:breakfast_room,nrgbd:green_room")
    p.add_argument("--types", default=TYPES)
    args = p.parse_args()
    cfg = load_config(None, [])
    seed_everything(cfg.seed)
    dev = get_device(cfg.device)
    cfg.memory.voxel_size = cfg.gaussian.voxel_size
    root = REPO_ROOT / cfg.output_root / "clsplats"
    for item in args.scenes.split(","):
        ds, sc = item.split(":")
        spec = make_spec(cfg, ds, sc, 60, 32)
        scene = load_scene(cfg, spec, dev)
        _, train, test = split_revisit(scene)
        original, info = build_original(cfg, scene, dev)
        f0 = train[0]
        H, W = f0.rgb.shape[:2]
        print(f"[scene] {spec.name}: {len(original):,} Gaussians (cache={info.get('from_cache', False)}), "
              f"train {len(train)} / test {len(test)} frames, {W}x{H}, K fx={f0.K[0, 0]:.2f} fy={f0.K[1, 1]:.2f} "
              f"cx={f0.K[0, 2]:.2f} cy={f0.K[1, 2]:.2f} (image centre {(W - 1) / 2:.1f}, {(H - 1) / 2:.1f})")
        cams = []
        for split, frames in (("train", train), ("test", test)):
            for f in frames:
                cams.append({"name": f"{split}_{f.index:05d}", "split": split, "index": int(f.index), "width": int(f.rgb.shape[1]),
                             "height": int(f.rgb.shape[0]), "K": np.asarray(f.K, dtype=np.float64).tolist(),
                             "T_wc": np.asarray(f.T_wc, dtype=np.float64).tolist(), "_rgb": f.rgb})
        for ct in args.types.split(","):
            sample = corrupt_gaussians(cfg, scene, original, ct, 2, sample_seed(spec.name, ct, 2, 0, "test"))
            out = root / f"{spec.name}_{ct}"
            (out / "images").mkdir(parents=True, exist_ok=True)
            save_gaussian_ply(sample.memory, out / "corrupted.ply")
            # For diagnosis (not a CL-Splats input): marks corrupted Gaussians. Same order as corrupted.ply.
            np.save(out / "gt_error.npy", sample.memory.gt_error.cpu().numpy())
            for c in cams:
                cv2.imwrite(str(out / "images" / f"{c['name']}.png"), cv2.cvtColor(c["_rgb"], cv2.COLOR_RGB2BGR))
            meta = {"scene": spec.name, "type": ct, "severity": 2, "n_gaussians": len(sample.memory),
                    "n_gt_error": int(sample.memory.gt_error.sum()), "n_missing": int(sample.missing_xyz.shape[0]),
                    "frames": [{k: v for k, v in c.items() if k != "_rgb"} for c in cams]}
            with open(out / "cameras.json", "w", encoding="utf-8") as fh:
                json.dump(meta, fh)
            print(f"  {ct:16s} -> {out}  N={meta['n_gaussians']:,} gt_error={meta['n_gt_error']:,} missing={meta['n_missing']:,}")


if __name__ == "__main__":
    main()
