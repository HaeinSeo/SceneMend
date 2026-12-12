from __future__ import annotations

import numpy as np
import torch

from scenemend.datasets import build_sequence
from scenemend.evaluation.metrics import geometry_metrics
from scenemend.models.geometry.vggt_runner import align_to_gt, evaluate_vggt, run_vggt, to_frames
from scenemend.models.memory.point_memory import fuse_frames
from scenemend.utils.cli import base_parser, out_dir, setup
from scenemend.utils.io import save_json
from scenemend.visualization.colors import colorize, depth_vis
from scenemend.visualization.figures import image_grid, write_video
from scenemend.visualization.render import camera_geometry, default_intrinsics, orbit_cameras, overview_camera, render_points, render_scene


def main() -> None:
    p = base_parser(__doc__)
    p.add_argument("--dataset", default="7scenes")
    p.add_argument("--sequence", default="chess/seq-01")
    p.add_argument("--num-frames", type=int, default=16, help="number of input frames (evenly sampled from the sequence)")
    p.add_argument("--span", type=int, default=0, help="sample only from the first N frames (0 = all)")
    p.add_argument("--no-video", action="store_true")
    args = p.parse_args()
    name = f"{args.dataset}_{args.sequence.replace('/', '_')}"
    cfg, dev, _ = setup(args, f"vggt_{name}")

    seq = build_sequence(args.dataset, args.sequence, cfg.data_root, image_scale=cfg.data.image_scale, max_depth=cfg.data.max_depth)
    last = (min(args.span, len(seq)) if args.span else len(seq)) - 1
    frames = [seq[int(i)] for i in np.linspace(0, last, args.num_frames).astype(int)]
    frames = [f for f in frames if np.isfinite(f.T_wc).all()]
    res = run_vggt(cfg, frames, dev, key=name)
    has_gt = frames[0].depth is not None
    aligned = align_to_gt(res, frames) if has_gt else {"depth": res.depth, "T_wc": res.T_wc, "K": res.K, "scale": 1.0}
    metrics = {"dataset": args.dataset, "sequence": args.sequence, **res.stats}
    if has_gt:
        metrics.update(evaluate_vggt(res, frames, aligned))

    # ---- Point clouds: VGGT (estimated pose and K) vs GT RGB-D -----------------------
    vf = to_frames(frames, aligned, res, pose="vggt", intrinsics="vggt", conf_percentile=cfg.vggt.conf_percentile,
                   max_depth=cfg.data.max_depth if has_gt else 0.0)
    mem_v = fuse_frames(vf, cfg, dev)
    pc_dir, fig_dir = out_dir(cfg, "pointclouds", name), out_dir(cfg, "figures", "vggt")
    mem_v.save_ply(pc_dir / "vggt_pointmap.ply")
    H, W = frames[0].hw
    ps = cfg.memory.voxel_size * 0.6
    poses_v = aligned["T_wc"]
    if has_gt:
        mem_g = fuse_frames(frames, cfg, dev)
        g = geometry_metrics(mem_v.xyz, mem_g.xyz, cfg.eval.fscore_thresholds)
        metrics.update({f"pointcloud_{k}": v for k, v in g.items()})
        poses_g = np.stack([f.T_wc for f in frames])

    # ---- 2D figure: RGB / estimated depth / GT depth / error / confidence --------------
    ids = np.linspace(0, len(frames) - 1, min(4, len(frames))).astype(int)
    imgs, titles = [], []
    for i in ids:
        f = frames[i]
        dmax = float(np.percentile(aligned["depth"][i], 98))
        row = [f.rgb, depth_vis(aligned["depth"][i], 0.2, dmax)]
        ttl = [f"RGB #{f.index}", "VGGT depth (aligned)"]
        if has_gt:
            err = np.abs(aligned["depth"][i] - f.depth)
            row += [depth_vis(f.depth, 0.2, dmax), colorize(err, 0, 0.2, "inferno", invalid=~(f.depth > 0))]
            ttl += ["GT sensor depth", "|error| (0-0.2 m)"]
        row.append(colorize(np.log(res.conf[i]), cmap="viridis"))
        ttl.append("VGGT confidence (log)")
        imgs += row
        titles += ttl
    image_grid(imgs, titles, len(imgs) // len(ids), fig_dir / f"{name}_depth", cell=2.8)

    # ---- 3D figure: point map + camera trajectory/frustums ---------------------------
    T_view = overview_camera(mem_v.xyz, poses_v, 35, -30)
    imgs3 = [render_scene(mem_v.xyz, mem_v.rgb, T_view, point_size=ps, cameras=poses_v, cam_K=res.K[0], cam_hw=(H, W))]
    ttl3 = ["VGGT point map + estimated cameras"]
    if has_gt:
        imgs3.append(render_scene(mem_g.xyz, mem_g.rgb, T_view, point_size=ps, cameras=poses_g, cam_K=frames[0].K, cam_hw=(H, W)))
        ttl3.append("GT RGB-D fusion + GT cameras")
        # Trajectory comparison: GT (blue) vs VGGT (red)
        cg, _ = camera_geometry(poses_g, frames[0].K, (H, W))
        cv, _ = camera_geometry(poses_v, res.K[0], (H, W))
        xyz = np.concatenate([mem_g.xyz.cpu().numpy(), cg, cv])
        gray = mem_g.rgb.cpu().numpy().mean(-1, keepdims=True).repeat(3, -1) * 0.4 + 0.55
        rgb = np.concatenate([gray, np.tile([[0.1, 0.3, 0.9]], (len(cg), 1)), np.tile([[0.9, 0.15, 0.1]], (len(cv), 1))])
        size = torch.cat([torch.full((len(mem_g),), ps), torch.full((len(cg) + len(cv),), 0.005)]).cuda()
        imgs3.append(render_points(xyz, rgb, default_intrinsics((540, 720)), T_view, (540, 720), size))
        ttl3.append("Trajectory: GT (blue) vs VGGT (red)")
    image_grid(imgs3, ttl3, len(imgs3), fig_dir / f"{name}_pointmap", cell=4.6)

    if not args.no_video:
        vid = [render_scene(mem_v.xyz, mem_v.rgb, T, point_size=ps, cameras=poses_v, cam_K=res.K[0], cam_hw=(H, W))
               for T in orbit_cameras(mem_v.xyz, poses_v, 72, 35)]
        write_video(vid, out_dir(cfg, "videos") / f"{name}_vggt_orbit.mp4", fps=18)

    save_json(metrics, out_dir(cfg, "metrics", "vggt") / f"{name}.json")
    keys = ["num_frames", "peak_vram_mb", "time_per_frame_s", "depth_absrel", "depth_delta1", "depth_rmse_m",
            "ate_rmse_m_umeyama", "rot_err_deg_mean", "pointcloud_chamfer", "pointcloud_fscore@0.05"]
    print("[VGGT]", name, {k: round(float(metrics[k]), 4) for k in keys if k in metrics})


if __name__ == "__main__":
    main()
