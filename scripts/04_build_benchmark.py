from __future__ import annotations

import numpy as np

from scenemend.constants import CORRUPTION_LABELS
from scenemend.corruption.benchmark import load_scene, make_sample, make_spec, sample_grid, sample_seed, save_sample
from scenemend.utils.cli import base_parser, out_dir, setup
from scenemend.utils.config import REPO_ROOT
from scenemend.utils.io import save_csv
from scenemend.visualization.colors import highlight
from scenemend.visualization.figures import image_grid
from scenemend.visualization.render import overview_camera, render_scene


def main() -> None:
    p = base_parser(__doc__)
    p.add_argument("--dataset", default="7scenes")
    p.add_argument("--scene", default="pumpkin")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--seeds", default="0")
    p.add_argument("--n-map", type=int, default=60)
    p.add_argument("--n-rev", type=int, default=30)
    args = p.parse_args()
    cfg, dev, _ = setup(args, "build_benchmark")
    spec = make_spec(cfg, args.dataset, args.scene, args.n_map, args.n_rev)
    scene = load_scene(cfg, spec, dev)
    root = REPO_ROOT / cfg.output_root / "benchmark" / spec.name
    poses = np.stack([f.T_wc for f in scene.revisit])
    T_view = overview_camera(scene.clean.xyz, poses, 40, -25)
    rows, imgs, titles = [], [], []
    for ct, sv, sd in sample_grid(cfg, None, None, [int(s) for s in args.seeds.split(",")]):
        s = make_sample(cfg, scene, ct, sv, sample_seed(spec.name, ct, sv, sd, args.split))
        save_sample(s, root / f"{ct}_s{sv}_seed{sd}")
        rows.append({k: v for k, v in s.meta.items() if k != "regions"} | {"split": args.split, "n_regions": len(s.meta["regions"])})
        if sv == 2 and sd == 0:
            m = s.memory
            img = render_scene(m.xyz, highlight(m.rgb, m.gt_error), T_view, point_size=cfg.memory.voxel_size * 0.6)
            imgs.append(img)
            titles.append(f"{CORRUPTION_LABELS[ct]}\nerror {s.meta['n_error']:,} / missing {s.meta['n_missing']:,} pts")
    save_csv(rows, root / "samples.csv")
    imgs.insert(0, render_scene(scene.clean.xyz, scene.clean.rgb, T_view, point_size=cfg.memory.voxel_size * 0.6))
    titles.insert(0, "Original memory $M^*$")
    image_grid(imgs, titles, 4, out_dir(cfg, "figures", "benchmark") / f"{spec.name}_corruptions", cell=4.0,
               suptitle=f"Controlled scene corruptions ({spec.name}, severity 2; corrupted points in red)")
    print(f"[done] {spec.name}: {len(rows)} samples → {root}")


if __name__ == "__main__":
    main()
