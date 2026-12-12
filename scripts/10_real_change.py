from __future__ import annotations

import numpy as np
import torch

from scenemend.constants import STALE
from scenemend.corruption.ops import make_views, visibility_counts
from scenemend.datasets import build_sequence
from scenemend.evaluation.metrics import geometry_metrics, nn_dist
from scenemend.models.memory.point_memory import fuse_frames
from scenemend.models.memory.update import METHOD_LABELS, METHODS, SceneUpdater, finalize_memory
from scenemend.utils.cli import base_parser, out_dir, setup
from scenemend.utils.io import save_csv
from scenemend.visualization.colors import highlight, state_colors
from scenemend.visualization.figures import hstack, image_grid, label_image, write_video
from scenemend.visualization.panels import CHANGE_COLORS, classify_changes, diagnosis_panels, state_map
from scenemend.visualization.render import overview_camera, render_scene


def main() -> None:
    p = base_parser(__doc__)
    p.add_argument("--dataset", default="bonn")
    p.add_argument("--sequence", default="rgbd_bonn_removing_obstructing_box")
    p.add_argument("--before", default="0.0,0.15", help="pre-change range (fraction of the sequence)")
    p.add_argument("--after", default="0.85,1.0", help="post-change range (fraction of the sequence)")
    p.add_argument("--n-map", type=int, default=40)
    p.add_argument("--n-rev", type=int, default=40)
    p.add_argument("--min-views", type=int, default=3)
    p.add_argument("--no-video", action="store_true")
    args = p.parse_args()
    cfg, dev, _ = setup(args, "real_change")
    name = f"{args.dataset}_{args.sequence}"
    seq = build_sequence(args.dataset, args.sequence, cfg.data_root, image_scale=cfg.data.image_scale, max_depth=cfg.data.max_depth)
    n = len(seq)

    def pick(rng: str, k: int):
        a, b = (float(x) for x in rng.split(","))
        fr = [seq[int(i)] for i in np.linspace(a * (n - 1), b * (n - 1), k).astype(int)]
        return [f for f in fr if np.isfinite(f.T_wc).all()]

    before, after = pick(args.before, args.n_map), pick(args.after, args.n_rev)
    mem0 = fuse_frames(before, cfg, dev)
    ref_after = fuse_frames(after, cfg, dev)
    views = make_views(after, dev)
    seen, free, _ = visibility_counts(mem0.xyz, views)
    k = args.min_views
    S = (free >= k) & (seen == 0)
    V = (seen >= k) & (free == 0)
    d_new = torch.from_numpy(nn_dist(ref_after.xyz, mem0.xyz)).to(dev)
    N = ref_after.xyz[d_new > 0.05]
    print(f"[{name}] initial memory {len(mem0):,} points | S (stale geometry) {int(S.sum()):,} | V (valid) {int(V.sum()):,} | N (new geometry) {len(N):,}")

    poses = np.stack([f.T_wc for f in after])
    T_view = overview_camera(mem0.xyz, np.stack([f.T_wc for f in before + after]), 40, -25)
    ps = cfg.memory.voxel_size * 0.6
    H, W = after[0].hw
    rows, finals, timeline, best = [], {}, [], None
    for m in METHODS:
        mem = mem0.clone()
        up = SceneUpdater(cfg, m, keep_outputs=(m == "scenemend"))
        for t, f in enumerate(after):
            out = up.step(mem, f.to_torch(dev), float(t + 1))
            if m == "scenemend":
                n_st = int((out.diag.state_mem == STALE).sum())
                if best is None or n_st > best[0]:
                    best = (n_st, out)
                if not args.no_video:
                    rgb = (out.obs["rgb"] * 255).byte().cpu().numpy()
                    timeline.append(hstack([label_image(rgb, f"Observation (after change) t={t + 1}"),
                                            label_image(state_map(out.ev, out.diag.state_mem, out.diag.state_obs), "Scene-state map"),
                                            label_image(render_scene(mem.xyz, state_colors(mem.state), T_view, hw=(H, int(H * 4 / 3)), point_size=ps), "Memory (state colors)")]))
        fin = finalize_memory(mem)
        finals[m] = fin
        order = torch.argsort(fin.uid)
        pos = torch.searchsorted(fin.uid[order], mem0.uid).clamp(max=max(len(fin) - 1, 0))
        alive = fin.uid[order][pos] == mem0.uid
        disp = torch.where(alive, (fin.xyz[order][pos] - mem0.xyz).norm(dim=-1), torch.full_like(seen, cfg.eval.pe_cap))
        in_view = torch.from_numpy(nn_dist(fin.xyz, ref_after.xyz) < 0.5)   # evaluate geometry only near the post-change observed region
        g = geometry_metrics(fin.xyz[in_view.to(dev)], ref_after.xyz, cfg.eval.fscore_thresholds)
        rows.append({
            "sequence": args.sequence, "variant": m, "label": METHOD_LABELS[m],
            "stale_removal": float((~alive[S]).float().mean()) if S.any() else float("nan"),
            "new_coverage": float((torch.from_numpy(nn_dist(N, fin.xyz)) < 0.05).float().mean()) if len(N) else float("nan"),
            "unnecessary_revision": float((~alive[V] | (disp[V] > cfg.eval.move_eps)).float().mean()) if V.any() else float("nan"),
            "PE": float(disp[V].clamp(max=cfg.eval.pe_cap).mean()) if V.any() else float("nan"),
            "precision@0.05_vs_after": g["precision@0.05"], "recall@0.05_vs_after": g["recall@0.05"], "fscore@0.05_vs_after": g["fscore@0.05"],
            "n_points": len(fin), "n_S": int(S.sum()), "n_V": int(V.sum()), "n_N": int(len(N)),
        })
        r = rows[-1]
        print(f"  {m:12s} StaleRemoval {r['stale_removal']:.3f}  NewCoverage {r['new_coverage']:.3f}  UnnecessaryRev {r['unnecessary_revision']:.3f}  "
              f"PE {r['PE'] * 1000:.1f}mm  F@5(after) {r['fscore@0.05_vs_after']:.3f}")
    # ---- External reference E1: official Open3D TSDF fusion (pre- then post-change frames fused in order). No per-point IDs, so judged by nearest neighbor.
    # SceneMend values measured with the same judging method (E0) are recorded alongside to remove any advantage from the judging method.
    from scenemend.baselines.tsdf import evaluate_against_memory, tsdf_fuse

    def nn_row(variant, label, xyz_np, extra=None):
        near = nn_dist(xyz_np, ref_after.xyz) < 0.5
        g = geometry_metrics(xyz_np[near], ref_after.xyz, cfg.eval.fscore_thresholds)
        r = {"sequence": args.sequence, "variant": variant, "label": label,
             **evaluate_against_memory(xyz_np, mem0.xyz, S, V, N, cfg.memory.voxel_size, cfg.eval.move_eps, cfg.eval.pe_cap),
             "precision@0.05_vs_after": g["precision@0.05"], "recall@0.05_vs_after": g["recall@0.05"], "fscore@0.05_vs_after": g["fscore@0.05"],
             "n_points": len(xyz_np), "n_S": int(S.sum()), "n_V": int(V.sum()), "n_N": int(len(N)), **(extra or {})}
        rows.append(r)
        print(f"  {variant:12s} StaleRemoval {r['stale_removal']:.3f}  NewCoverage {r['new_coverage']:.3f}  UnnecessaryRev {r['unnecessary_revision']:.3f}  "
              f"PE {r['PE'] * 1000:.1f}mm  F@5(after) {r['fscore@0.05_vs_after']:.3f}  [NN-judged]")

    xyz_t, rgb_t, dt = tsdf_fuse(before + after, cfg.memory.voxel_size, cfg.data.max_depth)
    nn_row("tsdf_open3d", "E1 Open3D TSDF fusion (official library, NN-judged)", xyz_t, {"time_s": dt})
    nn_row("fusion_nn", "B2 Geometric Fusion (NN-judged)", finals["fusion"].xyz.cpu().numpy())
    nn_row("scenemend_nn", "B6 SceneMend (NN-judged)", finals["scenemend"].xyz.cpu().numpy())
    from scenemend.utils.io import write_ply
    write_ply(out_dir(cfg, "pointclouds", name) / "tsdf_open3d.ply", xyz_t, rgb_t)
    save_csv(rows, out_dir(cfg, "metrics", "real_change") / f"{name}.csv")

    # ---- Figures ---------------------------------------------------------------------
    fig = out_dir(cfg, "figures", "real_change")
    r3 = lambda mm, c: render_scene(mm.xyz, c, T_view, point_size=ps)
    fin = finals["scenemend"]
    lab, _ = classify_changes(mem0, fin, cfg.eval.move_eps)
    tab = {r["variant"]: r for r in rows}
    imgs = [r3(mem0, mem0.rgb), r3(mem0, highlight(mem0.rgb, S)), r3(ref_after, ref_after.rgb), r3(fin, fin.rgb), r3(fin, CHANGE_COLORS[lab.cpu().numpy()])]
    titles = ["Memory before change $M_{t-1}$", "Truly stale geometry S (red)", "Reference after change", "SceneMend updated memory $M_t$", "Preserved / refined / inserted"]
    for m in ("fusion", "threshold", "full_update"):
        imgs.append(r3(finals[m], finals[m].rgb))
        titles.append(f"{METHOD_LABELS[m]}\nstale removal {tab[m]['stale_removal']:.2f} | unnecessary {tab[m]['unnecessary_revision']:.2f}")
    image_grid(imgs, titles, 4, fig / f"{name}_3d", cell=4.2,
               suptitle=f"{name} (real change): SceneMend stale removal {tab['scenemend']['stale_removal']:.2f}, new coverage {tab['scenemend']['new_coverage']:.2f}, "
                        f"unnecessary revision {tab['scenemend']['unnecessary_revision']:.3f}")
    out = best[1]
    pi, pt, pl = diagnosis_panels(out.obs, out.ev, out.diag, out.plan)
    image_grid([before[len(before) // 2].rgb] + pi, ["RGB before change"] + pt, 5, fig / f"{name}_2d", legends={k + 1: v for k, v in pl.items()}, cell=3.0,
               suptitle=f"{name}: diagnosis on a real post-change observation")
    for m, mm in finals.items():
        mm.save_ply(out_dir(cfg, "pointclouds", name) / f"{m}.ply")
    mem0.save_ply(out_dir(cfg, "pointclouds", name) / "before.ply")
    if timeline:
        write_video(timeline, out_dir(cfg, "videos") / f"{name}_real_change.mp4", fps=5)


if __name__ == "__main__":
    main()
