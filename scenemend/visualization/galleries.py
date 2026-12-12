"""Gallery figures across multiple datasets. Only results from actually running corruption → diagnosis → repair per scene are used.

    datasets_grid      one row per dataset: corrupted memory / diagnosed state / repair result / change classification / geometric error after repair
    diagnosis_2d_grid  one row per dataset: RGB / Depth / geometric residual / state prediction / GT state / repair action
    vggt_gallery       one row per dataset: RGB / VGGT Depth / VGGT confidence / Point Map (including depth-free KITTI and DL3DV)
    gaussian_gallery   one row per scene: GT / corrupted 3DGS / Full-Scene Update / SceneMend+3DGS (held-out view)
"""
from __future__ import annotations

import numpy as np
import torch

from ..constants import CORRUPTION_LABELS, STALE
from ..corruption.benchmark import evaluate_sample, load_scene, make_sample, make_spec, run_stream, sample_seed, single_sequence_spec
from ..models.memory.update import SceneUpdater
from .colors import action_colors, colorize, depth_vis, highlight, state_colors
from .figures import image_grid
from .panels import CHANGE_COLORS, action_map, classify_changes, error_colors, residual_map, state_map
from .render import overview_camera, render_scene

# (dataset, scene, corruption type, scene setup kwargs) — scenes used in evaluation
GALLERY = [
    ("7scenes", "redkitchen", "object_move", {}),
    ("7scenes", "stairs", "incorrect_depth", {}),
    ("nrgbd", "green_room", "stale", {}),
    ("nrgbd", "staircase", "missing", {}),
    ("tum", "rgbd_dataset_freiburg3_sitting_xyz", "spurious", {}),
    ("scannetpp", "e01b287af5", "drift", {"stop": 900}),
    ("ycb_multitrack", "YCBMultiTrack-Sim/env0_019_pitcher_base", "object_move", {}),
]


def _spec(cfg, ds, sc, kw):
    return make_spec(cfg, ds, sc) if ds == "7scenes" else single_sequence_spec(ds, sc, cfg.data_root, 60, 30, **kw)


def run_gallery(cfg, dev, items=GALLERY) -> list[dict]:
    """Run SceneMend once per scene and collect the snapshots needed for the figures."""
    out = []
    for ds, sc, ct, kw in items:
        try:
            spec = _spec(cfg, ds, sc, kw)
            scene = load_scene(cfg, spec, dev)
        except Exception as exc:
            print(f"[skipped] {ds}/{sc}: {exc}")
            continue
        sample = make_sample(cfg, scene, ct, 2, sample_seed(spec.name, ct, 2, 0, "test"))
        best: dict = {"n": -1}

        def cb(t, mem, obs, ev, diag, plan, s_mem, s_obs):
            n = int(((s_mem == STALE) & ev.in_view).sum()) + int((s_obs == 1).sum()) // 5
            if n > best["n"]:
                dmax = float(obs["depth"][obs["depth"] > 0].quantile(0.99))
                best.update(n=n, t=int(t), xyz=mem.xyz.clone(), state=diag.state_mem.clone(), action=plan.action_mem.clone(),
                            rgb=(obs["rgb"] * 255).byte().cpu().numpy(), depth=depth_vis(obs["depth"], 0.3, dmax), res=residual_map(ev),
                            smap=state_map(ev, diag.state_mem, diag.state_obs), gmap=state_map(ev, s_mem, s_obs), amap=action_map(ev, plan.action_mem, plan.action_obs))

        final, _ = run_stream(cfg, scene, sample, SceneUpdater(cfg, "scenemend"), dev, callback=cb)
        r = evaluate_sample(cfg, scene, sample, final)
        lab, _ = classify_changes(sample.memory, final, cfg.eval.move_eps)
        out.append(dict(ds=ds, sc=sc, ct=ct, scene=scene, sample=sample, final=final, snap=best, metrics=r, change=lab,
                        T=overview_camera(scene.clean.xyz, np.stack([f.T_wc for f in scene.revisit]), 40, -25)))
        print(f"  {ds:14s} {ct:16s} RSR {r['RSR']:.2f} URR {r['URR']:.3f}")
    return out


def datasets_grid(cfg, runs, path):
    ps = cfg.memory.voxel_size * 0.6
    imgs, titles, legends = [], [], {}
    for k, g in enumerate(runs):
        cor, fin, s, T = g["sample"].memory, g["final"], g["snap"], g["T"]
        R = lambda xyz, c: render_scene(xyz, c, T, hw=(420, 560), point_size=ps)
        imgs += [R(cor.xyz, highlight(cor.rgb, cor.gt_error)), R(s["xyz"], state_colors(s["state"])), R(fin.xyz, fin.rgb),
                 R(fin.xyz, CHANGE_COLORS[g["change"].cpu().numpy()]), R(fin.xyz, error_colors(fin.xyz, g["scene"].ref.xyz))]
        m = g["metrics"]
        titles += [f"{g['ds']} — {CORRUPTION_LABELS[g['ct']]}", f"diagnosed state (t={s['t']})", f"repaired: RSR {m['RSR']:.2f}, URR {m['URR']:.3f}",
                   "preserved / refined / inserted", "error after repair (0-10 cm)"]
        if k == 0:
            legends[1] = "state"
    image_grid(imgs, titles, 5, path, legends=legends, cell=3.2, suptitle="SceneMend on seven scenes from five datasets (corrupted points in red in the first column)")


def diagnosis_2d_grid(cfg, runs, path):
    imgs, titles, legends = [], [], {}
    for k, g in enumerate(runs):
        s = g["snap"]
        imgs += [s["rgb"], s["depth"], s["res"], s["smap"], s["gmap"], s["amap"]]
        titles += [f"{g['ds']} ({CORRUPTION_LABELS[g['ct']]})", "depth $D_t$", "residual |r| (0-0.3 m)", "state prediction", "GT state", "repair action"]
        if k == 0:
            legends.update({3: "state", 5: "action"})
    image_grid(imgs, titles, 6, path, legends=legends, cell=2.6, suptitle="Per-frame diagnosis and repair decisions across datasets")


def vggt_gallery(cfg, dev, path):
    """VGGT (RGB-only) results, one row per dataset. Using the same frames as scripts/03 reuses the cache."""
    from ..datasets import DATASETS, build_sequence
    from ..models.geometry.vggt_runner import align_to_gt, run_vggt, to_frames
    from ..models.memory.point_memory import fuse_frames

    items = [("7scenes", "chess/seq-01", 16, 0), ("nrgbd", "breakfast_room", 16, 0), ("tum", "rgbd_dataset_freiburg3_sitting_xyz", 16, 0),
             ("kitti", "00", 12, 60), ("dl3dv", None, 12, 120)]
    imgs, titles = [], []
    for ds, sq, n, span in items:
        try:
            sq = sq or DATASETS[ds].list_sequences(cfg.data_root)[0]
            seq = build_sequence(ds, sq, cfg.data_root, image_scale=cfg.data.image_scale, max_depth=cfg.data.max_depth)
            last = (min(span, len(seq)) if span else len(seq)) - 1
            frames = [seq[int(i)] for i in np.linspace(0, last, n).astype(int)]
            res = run_vggt(cfg, frames, dev, key=f"{ds}_{sq.replace('/', '_')}")
        except Exception as exc:
            print(f"[skipped] VGGT {ds}: {exc}")
            continue
        has_gt = frames[0].depth is not None
        al = align_to_gt(res, frames) if has_gt else {"depth": res.depth, "T_wc": res.T_wc, "K": res.K, "scale": 1.0}
        mem = fuse_frames(to_frames(frames, al, res, pose="vggt", intrinsics="vggt", conf_percentile=cfg.vggt.conf_percentile), cfg, dev)
        i = len(frames) // 2
        H, W = frames[0].hw
        vs = cfg.memory.voxel_size if has_gt else float(np.median(res.depth[i])) * 0.01
        T = overview_camera(mem.xyz, al["T_wc"], 35, -30)
        pm = render_scene(mem.xyz, mem.rgb, T, hw=(H, W), point_size=vs * 0.6, cameras=al["T_wc"], cam_K=res.K[0], cam_hw=(H, W))
        imgs += [frames[i].rgb, depth_vis(al["depth"][i], None, float(np.percentile(al["depth"][i], 98))), colorize(np.log(res.conf[i]), cmap="viridis"), pm]
        titles += [f"{ds}: RGB input", "VGGT depth" + (" (metric-aligned)" if has_gt else " (up to scale)"), "VGGT confidence (log)", "VGGT point map + cameras"]
    if imgs:
        image_grid(imgs, titles, 4, path, cell=3.2, suptitle="VGGT geometry (RGB-only) on five datasets, including RGB-only KITTI and DL3DV")


def gaussian_gallery(cfg, dev, path, scenes=(("nrgbd", "breakfast_room", "object_move"), ("nrgbd", "green_room", "stale"), ("nrgbd", "staircase", "missing"),
                                              ("tum", "rgbd_dataset_freiburg3_sitting_xyz", "stale"))):
    from ..gaussian.model import render_gaussians
    from ..gaussian.pipeline import build_original, corrupt_gaussians, evaluate_gs, frames_to_torch, run_gs_method, split_revisit

    vs = cfg.memory.voxel_size
    cfg.memory.voxel_size = cfg.gaussian.voxel_size
    imgs, titles = [], []
    u8 = lambda x: (x.clamp(0, 1) * 255).byte().cpu().numpy()
    for ds, sc, ct in scenes:
        spec = make_spec(cfg, ds, sc, 60, 32)
        scene = load_scene(cfg, spec, dev)
        sc_tr, train, test = split_revisit(scene)
        original, _ = build_original(cfg, scene, dev, log=None)
        sample = corrupt_gaussians(cfg, scene, original, ct, 2, sample_seed(spec.name, ct, 2, 0, "test"))
        tf = frames_to_torch(train)
        res = {"corrupted": sample.memory}
        for m in ("full", "scenemend"):
            res[m], _ = run_gs_method(cfg, sc_tr, sample, m, tf, dev)
        # held-out view where the corruption is most visible
        diffs = []
        for f in test:
            d = f.to_torch(dev)
            a = render_gaussians(original, d["K"], d["T_wc"], d["rgb"].shape[:2])[0]
            b = render_gaussians(sample.memory, d["K"], d["T_wc"], d["rgb"].shape[:2])[0]
            diffs.append(float((a - b).abs().mean()))
        d = test[int(np.argmax(diffs))].to_torch(dev)
        imgs.append(u8(d["rgb"]))
        titles.append(f"{ds}/{sc[-18:]}: GT (held-out)")
        for m, lbl in (("corrupted", f"corrupted ({CORRUPTION_LABELS[ct]})"), ("full", "Full-Scene Update"), ("scenemend", "SceneMend + 3DGS")):
            r = evaluate_gs(cfg, scene, None, res[m], test, dev)
            imgs.append(u8(render_gaussians(res[m], d["K"], d["T_wc"], d["rgb"].shape[:2])[0]))
            titles.append(f"{lbl}\nPSNR {r['psnr']:.1f} dB")
        del res
        torch.cuda.empty_cache()
    cfg.memory.voxel_size = vs
    image_grid(imgs, titles, 4, path, cell=3.2, suptitle="3D Gaussian scene memory: before / after repair on four scenes (held-out views)")
