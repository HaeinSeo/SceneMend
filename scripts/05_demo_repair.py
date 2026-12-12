from __future__ import annotations

import numpy as np
import torch

from scenemend.constants import STALE
from scenemend.corruption.benchmark import evaluate_sample, load_scene, make_sample, make_spec, run_stream, save_sample
from scenemend.evaluation.metrics import ConfusionMeter
from scenemend.models.memory.update import METHOD_LABELS, SceneUpdater
from scenemend.training.checkpoint import load_networks
from scenemend.utils.cli import base_parser, out_dir, setup
from scenemend.utils.io import save_json
from scenemend.visualization.colors import action_colors, highlight, state_colors
from scenemend.visualization.figures import confusion_figure, hstack, image_grid, label_image, legend_handles, write_video
from scenemend.visualization.panels import CHANGE_COLORS, classify_changes, diagnosis_panels, error_colors, state_map
from scenemend.visualization.render import orbit_cameras, overview_camera, render_scene


def main() -> None:
    p = base_parser(__doc__)
    p.add_argument("--dataset", default="7scenes")
    p.add_argument("--scene", default="chess")
    p.add_argument("--type", default="stale")
    p.add_argument("--severity", type=int, default=2)
    p.add_argument("--sample-seed", type=int, default=0)
    p.add_argument("--method", default="scenemend")
    p.add_argument("--learned", action="store_true", help="use the learned diagnosis/policy networks (requires checkpoints)")
    p.add_argument("--compare", default="no_update,full_update,fusion,threshold,diagnosis,scenemend")
    p.add_argument("--n-map", type=int, default=60)
    p.add_argument("--n-rev", type=int, default=30)
    p.add_argument("--stop", type=int, default=0, help="use only the first N frames of a single sequence (0 = all)")
    p.add_argument("--no-video", action="store_true")
    args = p.parse_args()
    cfg, dev, _ = setup(args, "demo")
    spec = make_spec(cfg, args.dataset, args.scene, args.n_map, args.n_rev, **({"stop": args.stop} if args.stop else {}))
    name = f"{spec.name}_{args.type}_s{args.severity}"
    scene = load_scene(cfg, spec, dev)
    sample = make_sample(cfg, scene, args.type, args.severity, args.sample_seed)
    fig_dir, pc_dir, vid_dir = out_dir(cfg, "figures", "demo"), out_dir(cfg, "pointclouds", name), out_dir(cfg, "videos")
    save_sample(sample, pc_dir)
    diag_net, pol_net = load_networks(cfg, dev) if args.learned else (None, None)

    cor, clean = sample.memory, sample.clean
    poses = np.stack([f.T_wc for f in scene.revisit])
    H, W = scene.revisit[0].hw
    ps = cfg.memory.voxel_size * 0.6
    T_view = overview_camera(clean.xyz, poses, 40, -25)
    kw = dict(point_size=ps)

    # ---- Run the stream (collect per-frame diagnosis results) --------------------------
    records, timeline = [], []
    meter, ameter = ConfusionMeter(), ConfusionMeter(names=["KEEP", "REFINE", "REPLACE", "INSERT"])

    def callback(t, mem, obs, ev, diag, plan, s_mem, s_obs):
        n_stale = int(((s_mem == STALE) & ev.in_view).sum())
        records.append((n_stale + 0.2 * int((s_obs == 1).sum()), t, obs, ev, diag, plan, s_mem, s_obs))
        if not args.no_video:
            rgb = (obs["rgb"].clamp(0, 1) * 255).byte().cpu().numpy()
            sm = state_map(ev, diag.state_mem, diag.state_obs)
            view = render_scene(mem.xyz, state_colors(mem.state), T_view, hw=(H, int(H * 4 / 3)), cameras=poses[: int(t)], cam_K=scene.revisit[0].K, cam_hw=(H, W), **kw)
            timeline.append(hstack([label_image(rgb, f"Observation I_t  (t={int(t)})"), label_image(sm, "Scene-state map"), label_image(view, "Memory (state colors) + cameras so far")]))

    final, info = run_stream(cfg, scene, sample, SceneUpdater(cfg, args.method, diag_net, pol_net), dev, meter, ameter, callback)
    result = {"name": name, "method": args.method, "learned": args.learned, **sample.meta, **evaluate_sample(cfg, scene, sample, final), **info,
              "state": meter.summary(), "action": ameter.summary()}
    save_json(result, out_dir(cfg, "metrics", "demo") / f"{name}.json")

    # ---- 2D panels: the frame where the most GT STALE/NEW points are visible -----------
    _, t, obs, ev, diag, plan, s_mem, s_obs = max(records, key=lambda r: r[0])
    imgs, titles, legends = diagnosis_panels(obs, ev, diag, plan, s_mem, s_obs)
    image_grid(imgs, titles, 5, fig_dir / f"{name}_2d", legends=legends, cell=3.0, suptitle=f"{name} — frame t={int(t)}")
    confusion_figure(meter.mat, path=fig_dir / f"{name}_confusion", title=f"Scene-state confusion ({name})")

    # ---- 3D panels -------------------------------------------------------------------
    lab, removed = classify_changes(cor, final, cfg.eval.move_eps)
    # The per-point state/action of the corrupted memory (STALE/REPLACE if it was ever so during the stream)
    # cannot be recovered from the final memory, so use the memory state from the snapshot
    # taken just before the update at the most informative frame.
    snap = SceneUpdater(cfg, args.method, diag_net, pol_net, keep_outputs=True)
    mem_s = cor.clone()
    out = None
    for tt, fd in [(i + 1.0, f.to_torch(dev)) for i, f in enumerate(scene.revisit[: int(t)])]:
        mem_pre = mem_s.clone()
        out = snap.step(mem_s, fd, tt)
    r3 = lambda m, c: render_scene(m.xyz, c, T_view, **kw)
    imgs3 = [
        r3(clean, clean.rgb),
        r3(cor, highlight(cor.rgb, cor.gt_error)),
        render_scene(out.xyz_before, state_colors(out.diag.state_mem), T_view, **kw),
        render_scene(out.xyz_before, action_colors(out.plan.action_mem), T_view, **kw),
        r3(final, final.rgb),
        r3(final, CHANGE_COLORS[lab.cpu().numpy()]),
        r3(cor, error_colors(cor.xyz, scene.ref.xyz)),
        r3(final, error_colors(final.xyz, scene.ref.xyz)),
    ]
    ttl3 = ["Original memory $M^*$", "Corrupted memory (GT error in red)", f"Diagnosed state (t={int(t)})", f"Repair action (t={int(t)})",
            "Repaired memory $M_t$", "Preserved (gray) / refined (yellow) / inserted (purple)", "Local geometry error: corrupted (0-10 cm)",
            "Local geometry error: repaired (0-10 cm)"]
    image_grid(imgs3, ttl3, 4, fig_dir / f"{name}_3d", legends={2: "state", 3: "action"}, cell=4.2,
               suptitle=f"{name}: RSR={result['RSR']:.2f}  URR={result['URR']:.3f}  PE={result['PE'] * 1000:.1f} mm")
    final.save_ply(pc_dir / "repaired.ply")
    final.save_ply(pc_dir / "repaired_change.ply", colors=CHANGE_COLORS[lab.cpu().numpy()])
    mem_pre.save_ply(pc_dir / "diagnosed_state.ply", colors=state_colors(out.diag.state_mem))
    mem_pre.save_ply(pc_dir / "diagnosed_action.ply", colors=action_colors(out.plan.action_mem))
    cor.save_ply(pc_dir / "corrupted_error.ply", colors=highlight(cor.rgb, cor.gt_error))

    # ---- Method comparison (local geometry error) ------------------------------------
    cmp_imgs, cmp_ttl, table = [], [], {}
    for m in [x for x in args.compare.split(",") if x]:
        fin, _ = (final, None) if m == args.method and not args.learned else run_stream(cfg, scene, sample, SceneUpdater(cfg, m), dev)
        r = evaluate_sample(cfg, scene, sample, fin)
        table[m] = r
        cmp_imgs.append(r3(fin, error_colors(fin.xyz, scene.ref.xyz)))
        cmp_ttl.append(f"{METHOD_LABELS[m]}\nRSR {r['RSR']:.2f} | URR {r['URR']:.2f} | PE {r['PE'] * 1000:.1f}mm")
    image_grid(cmp_imgs, cmp_ttl, 3, fig_dir / f"{name}_methods", cell=4.2, suptitle="Distance to reference geometry (blue 0 → red 10 cm)")
    save_json(table, out_dir(cfg, "metrics", "demo") / f"{name}_methods.json")

    if not args.no_video:
        write_video(timeline, vid_dir / f"{name}_timeline.mp4", fps=4)
        stages = []
        cams = orbit_cameras(clean.xyz, poses, 48, 40, sweep_deg=120)
        for title, m, c in [("1. Corrupted memory (errors in red)", cor, highlight(cor.rgb, cor.gt_error)),
                            ("2. Diagnosed scene state", mem_pre, state_colors(out.diag.state_mem)),
                            ("3. Repaired memory", final, final.rgb)]:
            stages += [label_image(render_scene(m.xyz, c, T, **kw), title) for T in cams]
        write_video(stages, vid_dir / f"{name}_stages.mp4", fps=16)

    print(f"[demo] {name} ({METHOD_LABELS[args.method]}): RSR={result['RSR']:.3f} URR={result['URR']:.3f} PE={result['PE'] * 1000:.2f}mm "
          f"F@5={result['fscore@0.05']:.3f} state Macro-F1={result['state']['macro_f1']:.3f} {info['time_per_frame_ms']:.0f}ms/frame")
    print(f"  Figure: {fig_dir}/{name}_*.png")


if __name__ == "__main__":
    main()
