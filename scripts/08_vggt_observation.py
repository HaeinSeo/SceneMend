from __future__ import annotations

import dataclasses

import numpy as np

from scenemend.corruption.benchmark import evaluate_sample, load_scene, make_sample, make_spec, run_stream, sample_seed
from scenemend.datasets import build_sequence
from scenemend.evaluation.experiments import summarize
from scenemend.evaluation.metrics import ConfusionMeter
from scenemend.models.geometry.vggt_runner import align_to_gt, depth_scale, evaluate_vggt, run_vggt, to_frames
from scenemend.models.memory.update import METHOD_LABELS, SceneUpdater
from scenemend.utils.cli import base_parser, out_dir, setup
from scenemend.utils.io import save_csv, save_json
from scenemend.visualization.figures import image_grid
from scenemend.visualization.panels import diagnosis_panels, error_colors
from scenemend.visualization.render import overview_camera, render_scene


def main() -> None:
    p = base_parser(__doc__)
    p.add_argument("--dataset", default="nrgbd")
    p.add_argument("--scene", default="breakfast_room")
    p.add_argument("--pose", default="gt", choices=["gt", "vggt"])
    p.add_argument("--anchors", type=int, default=4, help="number of mapping frames used for scale/coordinate alignment")
    p.add_argument("--tau-scale", type=float, default=2.0)
    p.add_argument("--types", default="stale,missing,object_move,drift,spurious")
    p.add_argument("--severity", type=int, default=2)
    p.add_argument("--methods", default="no_update,full_update,fusion,threshold,scenemend")
    p.add_argument("--n-map", type=int, default=60)
    p.add_argument("--n-rev", type=int, default=30)
    args = p.parse_args()
    cfg, dev, _ = setup(args, "vggt_observation")
    spec = make_spec(cfg, args.dataset, args.scene, args.n_map, args.n_rev)
    scene = load_scene(cfg, spec, dev)
    name = f"{spec.name}_pose-{args.pose}"

    # ---- VGGT inference: [anchors (mapping, depth used)] + [re-observation (RGB only)] ----
    seq_m = build_sequence(spec.dataset, spec.map_seq, cfg.data_root, image_scale=cfg.data.image_scale, max_depth=cfg.data.max_depth, **spec.seq_kwargs)
    a_idx = np.linspace(0, len(spec.map_idx) - 1, args.anchors).astype(int)
    anchors = [seq_m[spec.map_idx[i]] for i in a_idx]
    allf = anchors + scene.revisit
    res = run_vggt(cfg, allf, dev, key=f"obs_{spec.name}")
    A = len(anchors)
    scale = depth_scale(res, allf, ids=range(A))
    aligned = align_to_gt(res, allf, scale=scale, anchor=0)
    vggt_metrics = evaluate_vggt(res, allf, aligned)    # for reference: re-observation GT is used only for evaluation
    vf = to_frames(allf, aligned, res, pose=args.pose, intrinsics="gt", conf_percentile=cfg.vggt.conf_percentile, max_depth=cfg.data.max_depth)[A:]
    scene_v = dataclasses.replace(scene, revisit=vf)
    print(f"[VGGT] {res.stats['num_frames']} frames, peak VRAM {res.stats['peak_vram_mb']:.0f}MB, AbsRel {vggt_metrics['depth_absrel']:.3f}, "
          f"ATE {vggt_metrics['ate_rmse_m_anchor_aligned'] * 100:.1f}cm, scale {scale:.3f}")

    cfg_v = type(cfg)(cfg.to_dict())                     # thresholds for VGGT observations
    cfg_v.diagnosis.tau_valid_min = cfg.diagnosis.tau_valid_min * args.tau_scale
    cfg_v.diagnosis.tau_refine = cfg.diagnosis.tau_refine * args.tau_scale

    rows, panel = [], None
    methods = args.methods.split(",")
    for ct in args.types.split(","):
        sample = make_sample(cfg, scene, ct, args.severity, sample_seed(spec.name, ct, args.severity, 0, "test"))
        for source, sc, c in (("sensor_depth", scene, cfg), (f"vggt_depth+{args.pose}_pose", scene_v, cfg_v)):
            for m in methods:
                meter = ConfusionMeter()
                keep = []
                cb = (lambda t, mem, obs, ev, diag, plan, s_mem, s_obs: keep.append((int((s_mem == 3).sum()), obs, ev, diag, plan, s_mem, s_obs))) \
                    if (m == "scenemend" and source != "sensor_depth" and panel is None) else None
                final, info = run_stream(c, sc, sample, SceneUpdater(c, m), dev, state_meter=meter if m != "no_update" else None, callback=cb)
                r = evaluate_sample(cfg, scene, sample, final)
                rows.append({"scene": spec.name, "type": ct, "observation": source, "variant": f"{source}/{m}", "label": METHOD_LABELS[m], **r, **info,
                             "state_macro_f1": meter.summary()["macro_f1"] if meter.mat.sum() else float("nan")})
                if keep:
                    panel = (ct, max(keep, key=lambda k: k[0]), final, sample)
        last = rows[-len(methods):]
        print(f"  {ct:12s} VGGT observation: " + " | ".join(f"{r['variant'].split('/')[1][:9]} RSR {r['RSR']:.2f} URR {r['URR']:.2f}" for r in last))

    met = out_dir(cfg, "metrics", "vggt_observation")
    save_csv(rows, met / f"{name}.csv")
    summary = summarize(rows, ("variant",))
    save_csv(summary, met / f"{name}_summary.csv")
    save_json({"vggt": {**res.stats, **vggt_metrics}, "pose": args.pose, "anchors": args.anchors, "tau_scale": args.tau_scale}, met / f"{name}_vggt.json")

    if panel is not None:  # diagnosis/repair figure using VGGT depth as the observation
        ct, (_, obs, ev, diag, plan, s_mem, s_obs), final, sample = panel
        imgs, titles, legends = diagnosis_panels(obs, ev, diag, plan, s_mem, s_obs)
        titles[1] = "VGGT depth $D_t$ (RGB-only)"
        fig = out_dir(cfg, "figures", "vggt")
        image_grid(imgs, titles, 5, fig / f"{name}_{ct}_2d", legends=legends, cell=3.0, suptitle=f"{name}: diagnosis from VGGT geometry ({ct})")
        T = overview_camera(scene.clean.xyz, np.stack([f.T_wc for f in scene.revisit]), 40, -25)
        ps = cfg.memory.voxel_size * 0.6
        cor = sample.memory
        image_grid([render_scene(cor.xyz, error_colors(cor.xyz, scene.ref.xyz), T, point_size=ps), render_scene(final.xyz, error_colors(final.xyz, scene.ref.xyz), T, point_size=ps),
                    render_scene(final.xyz, final.rgb, T, point_size=ps)],
                   ["Corrupted memory: error to reference (0-10 cm)", "Repaired with VGGT observations", "Repaired memory (RGB)"], 3, fig / f"{name}_{ct}_3d", cell=4.4)

    print(f"\n{'observation / method':44s} {'CD(cm)':>7s} {'F@5':>6s} {'RSR':>6s} {'URR':>6s} {'PE(mm)':>7s} {'F1':>6s}")
    for s in summary:
        print(f"{s['variant']:44s} {s['chamfer'] * 100:7.2f} {s['fscore@0.05']:6.3f} {s['RSR']:6.3f} {s['URR']:6.3f} {s['PE'] * 1000:7.2f} {s['state_macro_f1']:6.3f}")


if __name__ == "__main__":
    main()
