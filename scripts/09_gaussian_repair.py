from __future__ import annotations

import numpy as np
import torch

from scenemend.corruption.benchmark import load_scene, make_spec, sample_seed
from scenemend.evaluation.experiments import summarize
from scenemend.gaussian.model import init_gaussians, render_gaussians, save_gaussian_ply
from scenemend.gaussian.pipeline import (GS_LABELS, GS_METHODS, build_original, corrupt_gaussians, evaluate_gs, frames_to_torch, run_gs_method,
                                         split_revisit)
from scenemend.utils.cli import base_parser, out_dir, setup
from scenemend.utils.gpu import free_gpu
from scenemend.utils.io import save_csv, save_json
from scenemend.visualization.colors import colorize, scalar_colors
from scenemend.visualization.figures import bar_groups, hstack, image_grid, label_image, write_video
from scenemend.visualization.panels import CHANGE_COLORS, classify_changes
from scenemend.visualization.render import default_intrinsics, orbit_cameras, overview_camera, render_points

GS_KEYS = ["psnr", "ssim", "lpips", "depth_l1", "RSR", "URR", "PE", "PE_color", "chamfer", "fscore@0.05", "opt_time_s", "peak_vram_mb", "render_ms", "n_gaussians",
           "n_trainable", "frac_touched", "frac_identical"]      # last three: ID-based revision extent (scenemend.gaussian.pipeline.touched_by_id, vs. corrupted 3DGS)


def _u8(x: torch.Tensor) -> np.ndarray:
    return (x.clamp(0, 1) * 255).byte().cpu().numpy()


def make_figures(cfg, name, scene, test, results: dict, sample, fig_dir, vid_dir, video: bool):
    """results: {method: Gaussian memory}. Builds comparison figures and videos from actual renderings."""
    dev = sample.memory.device
    order = ["original", "corrupted", "full", "selective", "scenemend"]
    # Evaluation view where the corrupted region is most visible: the frame with the largest Original-vs-Corrupted render difference
    diffs = []
    for f in test:
        fd = f.to_torch(dev)
        a = render_gaussians(results["original"], fd["K"], fd["T_wc"], fd["rgb"].shape[:2])[0]
        b = render_gaussians(results["corrupted"], fd["K"], fd["T_wc"], fd["rgb"].shape[:2])[0]
        diffs.append(float((a - b).abs().mean()))
    fd = test[int(np.argmax(diffs))].to_torch(dev)
    hw = fd["rgb"].shape[:2]
    imgs, titles = [_u8(fd["rgb"])], ["GT image (held-out view)"]
    err_rgb, err_d = [np.zeros_like(imgs[0])], [colorize(fd["depth"], cmap="turbo", invalid=~(fd["depth"] > 0))]
    for m in order:
        rgb, depth, alpha = render_gaussians(results[m], fd["K"], fd["T_wc"], hw)
        imgs.append(_u8(rgb))
        titles.append(GS_LABELS[m])
        err_rgb.append(colorize((rgb - fd["rgb"]).abs().mean(-1), 0, 0.3, "inferno"))
        err_d.append(colorize((depth - fd["depth"]).abs(), 0, 0.2, "inferno", invalid=~((fd["depth"] > 0) & (alpha > 0.5))))
    t2 = ["(RGB render error, 0-0.3)"] + [""] * 5
    t3 = ["GT depth"] + ["Depth render error (0-0.2 m)"] * 5
    image_grid(imgs + err_rgb + err_d, titles + t2 + t3, 6, fig_dir / f"{name}_renders", cell=2.9, suptitle=f"{name}: 3DGS rendering at a held-out view")

    # ---- Analysis figure: Gaussian centers, confidence, revised/preserved, novel view ----
    poses = np.stack([f.T_wc for f in scene.revisit])
    T_nv = torch.from_numpy(overview_camera(results["original"].xyz, poses, 38, -25, 1.6)).to(dev)
    hw2 = (480, 640)
    K2 = torch.from_numpy(default_intrinsics(hw2)).to(dev)
    cor, fin = results["corrupted"], results["scenemend"]
    lab, _ = classify_changes(cor, fin, cfg.eval.move_eps)
    white = (1.0, 1.0, 1.0)
    rg = lambda m, c=None: _u8(render_gaussians(m, K2, T_nv, hw2, white, c)[0])
    an = [
        rg(cor), rg(fin),
        render_points(fin.xyz, fin.rgb, K2.cpu().numpy(), T_nv.cpu().numpy(), hw2, 0.004),
        rg(fin, scalar_colors(fin.conf, 0, 1, "viridis")),
        rg(cor, np.where(cor.gt_error.cpu().numpy()[:, None], np.array([[0.95, 0.2, 0.25]]), 0.75).astype(np.float32)),
        rg(fin, CHANGE_COLORS[lab.cpu().numpy()]),
        rg(results["full"]), rg(results["original"]),
    ]
    at = ["Corrupted 3DGS (novel view)", "SceneMend + 3DGS (novel view)", "Gaussian centers (repaired)", "Gaussian confidence",
          "Corrupted Gaussians (GT, red)", "Preserved (gray) / refined (yellow) / inserted (purple)", "Full-Scene Update (novel view)", "Original 3DGS (novel view)"]
    image_grid(an, at, 4, fig_dir / f"{name}_analysis", cell=3.6, suptitle=f"{name}: Gaussian scene memory before / after repair")

    if video:
        frames = sorted(scene.revisit, key=lambda f: f.index)
        traj = []
        for f in frames:
            d = f.to_torch(dev)
            row = [label_image(_u8(d["rgb"]), f"GT #{f.index}")]
            for m in ("corrupted", "full", "scenemend"):
                row.append(label_image(_u8(render_gaussians(results[m], d["K"], d["T_wc"], d["rgb"].shape[:2])[0]), GS_LABELS[m]))
            traj.append(hstack(row))
        write_video(traj, vid_dir / f"{name}_gs_trajectory.mp4", fps=6)
        orbit = []
        for T in orbit_cameras(results["original"].xyz, poses, 60, 38, sweep_deg=140, dist_scale=1.6):
            Tt = torch.from_numpy(T).to(dev)
            orbit.append(hstack([label_image(_u8(render_gaussians(results[m], K2, Tt, hw2, white)[0]), t)
                                 for m, t in (("corrupted", "Before: corrupted 3DGS"), ("scenemend", "After: SceneMend + 3DGS"))]))
        write_video(orbit, vid_dir / f"{name}_gs_orbit.mp4", fps=16)


def main() -> None:
    p = base_parser(__doc__)
    p.add_argument("--scenes", default="nrgbd:breakfast_room,nrgbd:green_room,tum:rgbd_dataset_freiburg3_sitting_xyz",
                   help="list of dataset:scene (comma-separated)")
    p.add_argument("--types", default="drift,missing,stale,incorrect_depth,spurious,object_move")
    p.add_argument("--severity", type=int, default=2)
    p.add_argument("--n-map", type=int, default=60)
    p.add_argument("--n-rev", type=int, default=32)
    p.add_argument("--figure-types", default="stale,object_move,missing", help="corruption types to make figures/videos for (per scene)")
    p.add_argument("--figure-scenes", type=int, default=1, help="number of leading scenes to make figures for")
    p.add_argument("--no-video", action="store_true")
    args = p.parse_args()
    cfg, dev, _ = setup(args, "gaussian")
    cfg.memory.voxel_size = cfg.gaussian.voxel_size      # resolution for the 3DGS experiments
    # With --tag, outputs go to outputs/{metrics,figures}/gaussian_<tag>/, videos/<tag>/, gaussian_scenes/<tag>_* so the default run is not overwritten.
    sub = f"gaussian_{args.tag}" if args.tag else "gaussian"
    fig_dir, vid_dir, met_dir = out_dir(cfg, "figures", sub), out_dir(cfg, "videos", args.tag), out_dir(cfg, "metrics", sub)
    rows = []
    for si, item in enumerate(args.scenes.split(",")):
        ds, sc = item.split(":")
        spec = make_spec(cfg, ds, sc, args.n_map, args.n_rev)
        scene = load_scene(cfg, spec, dev)
        scene_train, train, test = split_revisit(scene)
        train_t = frames_to_torch(train)
        original, info0 = build_original(cfg, scene, dev)
        r0 = evaluate_gs(cfg, scene, None, original, test, dev)
        print(f"[scene] {spec.name}: {len(original):,} Gaussians, Original PSNR {r0['psnr']:.2f} SSIM {r0['ssim']:.3f} LPIPS {r0['lpips']:.3f}")
        # Point backend for Ablation F: splat the same point memory as-is without appearance optimization
        points0 = scene.clean.clone()
        points0.gs_quat[:] = 0
        init_gaussians(points0, cfg)
        rp = evaluate_gs(cfg, scene, None, points0, test, dev)
        for ct in args.types.split(","):
            seed = sample_seed(spec.name, ct, args.severity, 0, "test")
            sample = corrupt_gaussians(cfg, scene, original, ct, args.severity, seed)
            base = {"scene": spec.name, "dataset": ds, "type": ct, "severity": args.severity}
            rows.append({**base, "variant": "original", "label": GS_LABELS["original"], **r0, "n_gaussians": len(original)})
            results = {"original": original}
            for m in GS_METHODS:
                final, info = run_gs_method(cfg, scene_train, sample, m, train_t, dev)
                r = evaluate_gs(cfg, scene, sample, final, test, dev)
                rows.append({**base, "variant": m, "label": GS_LABELS[m], **r, **info, "n_gaussians": len(final)})
                results[m] = final
                print(f"  {ct:16s} {m:10s} PSNR {r['psnr']:.2f} SSIM {r['ssim']:.3f} LPIPS {r['lpips']:.3f} depthL1 {r['depth_l1'] * 100:.1f}cm "
                      f"RSR {r['RSR']:.2f} URR {r['URR']:.3f} PE {r['PE'] * 1000:.1f}mm  opt {info.get('opt_time_s', 0):.1f}s VRAM {info.get('peak_vram_mb', 0):.0f}MB"
                      f"  trainable {info.get('n_trainable', 0):,} touched(ID) {info.get('frac_touched', 0):.3f} identical {info.get('frac_identical', 1):.3f}")
            # Point backend (SceneMend structural update only, 0 optimization iterations)
            sample_p = corrupt_gaussians(cfg, scene, points0, ct, args.severity, seed)
            it = cfg.gaussian.repair_iters
            cfg.gaussian.repair_iters = 0
            final_p, info_p = run_gs_method(cfg, scene_train, sample_p, "scenemend", train_t, dev)
            cfg.gaussian.repair_iters = it
            r = evaluate_gs(cfg, scene, sample_p, final_p, test, dev)
            rows.append({**base, "variant": "scenemend_points", "label": "SceneMend + Point Cloud (no appearance opt.)", **r, **info_p, "n_gaussians": len(final_p)})
            rows.append({**base, "variant": "original_points", "label": "Original Point Cloud", **rp, "n_gaussians": len(points0)})
            name = f"{spec.name}_{ct}"
            if si < args.figure_scenes and ct in args.figure_types.split(","):
                make_figures(cfg, name, scene, test, results, sample, fig_dir, vid_dir, not args.no_video)
                for m, mem in results.items():
                    save_gaussian_ply(mem, out_dir(cfg, "gaussian_scenes", f"{args.tag}_{name}" if args.tag else name) / f"{m}.ply")
            del results
            free_gpu()
        save_csv(rows, met_dir / "gaussian_runs.csv")
    summary = summarize(rows, ("variant",), GS_KEYS)
    save_csv(summary, met_dir / "gaussian_summary.csv")
    save_csv(summarize(rows, ("variant", "type"), GS_KEYS), met_dir / "gaussian_by_type.csv")
    save_csv(summarize(rows, ("variant", "dataset"), GS_KEYS), met_dir / "gaussian_by_dataset.csv")
    save_json({"voxel_size": cfg.memory.voxel_size, "gaussian": cfg.gaussian, "scenes": args.scenes, "types": args.types}, met_dir / "gaussian_config.json")
    tab = {s["label"]: s for s in summary if s["variant"] in ("corrupted", "full", "selective", "scenemend", "original")}
    bar_groups(tab, ["psnr", "ssim", "lpips", "depth_l1", "RSR", "URR", "PE"], fig_dir / "gaussian_summary", "3DGS scene repair (held-out views)",
               lower_better=("lpips", "depth_l1", "URR", "PE"), ncols=4)
    print(f"\n{'variant':18s} {'PSNR':>6s} {'SSIM':>6s} {'LPIPS':>6s} {'dL1cm':>6s} {'RSR':>6s} {'URR':>6s} {'PEmm':>6s} {'opt s':>6s}")
    for s in summary:
        print(f"{s['variant']:18s} {s['psnr']:6.2f} {s['ssim']:6.3f} {s['lpips']:6.3f} {s['depth_l1'] * 100:6.2f} {s['RSR']:6.3f} {s['URR']:6.3f} {s['PE'] * 1000:6.2f} {s['opt_time_s']:6.1f}")


if __name__ == "__main__":
    main()
