from __future__ import annotations

import numpy as np
import torch

from scenemend.datasets import build_sequence
from scenemend.models.memory.point_memory import fuse_frames
from scenemend.utils.cli import base_parser, out_dir, setup
from scenemend.utils.gpu import StageTimer
from scenemend.utils.io import save_json
from scenemend.visualization.colors import depth_vis, scalar_colors
from scenemend.visualization.figures import hstack, image_grid, label_image, write_video
from scenemend.visualization.render import orbit_cameras, overview_camera, render_points, render_scene


def main() -> None:
    p = base_parser(__doc__)
    p.add_argument("--dataset", default="7scenes")
    p.add_argument("--sequence", default="chess/seq-01")
    p.add_argument("--num-frames", type=int, default=60)
    p.add_argument("--no-video", action="store_true")
    args = p.parse_args()
    name = f"{args.dataset}_{args.sequence.replace('/', '_')}"
    cfg, dev, run_dir = setup(args, f"recon_{name}")
    prof = StageTimer()

    seq = build_sequence(args.dataset, args.sequence, cfg.data_root, image_scale=cfg.data.image_scale, max_depth=cfg.data.max_depth)
    idx = np.linspace(0, len(seq) - 1, min(args.num_frames, len(seq))).astype(int)
    with prof.stage("load_frames"):
        frames = [f for f in (seq[int(i)] for i in idx) if np.isfinite(f.T_wc).all()]
    with prof.stage("fusion"):
        mem = fuse_frames(frames, cfg, dev)
    poses = np.stack([f.T_wc for f in frames])
    H, W = frames[0].hw
    fig_dir, pc_dir = out_dir(cfg, "figures", "recon"), out_dir(cfg, "pointclouds", name)
    mem.save_ply(pc_dir / "fused_rgbd.ply")

    # ---- 2D: RGB / Depth / validity mask ------------------------------------------------
    sel = [frames[i] for i in np.linspace(0, len(frames) - 1, 4).astype(int)]
    dmax = float(np.percentile(np.concatenate([f.depth[f.depth > 0] for f in sel]), 99))
    imgs = [f.rgb for f in sel] + [depth_vis(f.depth, 0.3, dmax) for f in sel] + [np.repeat(((f.depth > 0) * 255).astype(np.uint8)[..., None], 3, -1) for f in sel]
    titles = [f"RGB #{f.index}" for f in sel] + [f"Depth #{f.index}" for f in sel] + [f"Validity #{f.index}" for f in sel]
    image_grid(imgs, titles, 4, fig_dir / f"{name}_rgbd")

    # ---- 3D: overview renderings (color / confidence / observation count) + camera trajectory
    ps = cfg.memory.voxel_size * 0.6
    with prof.stage("render"):
        views = [overview_camera(mem.xyz, poses, 35, a) for a in (-30, 40)]
        kw = dict(point_size=ps, cameras=poses, cam_K=frames[0].K, cam_hw=(H, W))
        imgs = [render_scene(mem.xyz, mem.rgb, T, **kw) for T in views]
        imgs.append(render_scene(mem.xyz, scalar_colors(mem.conf, 0, 1, "viridis"), views[0], **kw))
        imgs.append(render_scene(mem.xyz, scalar_colors(torch.log1p(mem.obs_count), 0, float(torch.log1p(mem.obs_count).max()), "magma"), views[0], **kw))
    image_grid(imgs, ["Fused point cloud + camera frustums", "Second viewpoint", "Memory confidence", "Observation count (log)"], 2,
               fig_dir / f"{name}_pointcloud", cell=5.0)

    # ---- Reprojection at an input view: how well the memory reproduces the observation ----
    f = sel[1]
    rend = render_points(mem.xyz, mem.rgb, f.K, f.T_wc, (H, W), ps)
    image_grid([f.rgb, rend], ["Input RGB", "Point memory rendered at the same pose"], 2, fig_dir / f"{name}_reprojection", cell=4.5)

    if not args.no_video:
        with prof.stage("video"):
            vid = [render_scene(mem.xyz, mem.rgb, T, **kw) for T in orbit_cameras(mem.xyz, poses, 90, 35)]
            write_video(vid, out_dir(cfg, "videos") / f"{name}_orbit.mp4", fps=18)
            fly = [hstack([label_image(fr.rgb, f"RGB #{fr.index}"), label_image(render_points(mem.xyz, mem.rgb, fr.K, fr.T_wc, (H, W), ps), "Memory render (camera trajectory)")]) for fr in frames]
            write_video(fly, out_dir(cfg, "videos") / f"{name}_trajectory.mp4", fps=10)

    info = {"dataset": args.dataset, "sequence": args.sequence, "num_frames": len(frames), "num_points": len(mem),
            "voxel_size": cfg.memory.voxel_size, "resolution": [H, W], "meta": seq.meta, "stages": prof.summary()}
    save_json(info, out_dir(cfg, "metrics", "recon") / f"{name}.json")
    print(f"[done] {name}: {len(mem):,} points, fusion {prof.records['fusion']['time_s']:.1f}s, peak VRAM {prof.records['fusion']['peak_vram_mb']:.0f}MB")
    print(f"  PLY   : {pc_dir / 'fused_rgbd.ply'}\n  Figure: {fig_dir}/{name}_*.png")


if __name__ == "__main__":
    main()
