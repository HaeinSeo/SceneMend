from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch

from scenemend.constants import CORRUPTION_LABELS
from scenemend.corruption.benchmark import evaluate_sample, load_scene, make_sample, make_spec, run_stream, sample_seed, single_sequence_spec
from scenemend.evaluation.experiments import EXTRA_SCENES
from scenemend.models.memory.update import METHOD_LABELS, SceneUpdater
from scenemend.utils.cli import base_parser, out_dir, setup
from scenemend.visualization.colors import action_colors, highlight, scalar_colors, state_colors
from scenemend.visualization.figures import hstack, image_grid, label_image, write_video
from scenemend.visualization.panels import CHANGE_COLORS, classify_changes, error_colors, state_map
from scenemend.visualization.plots import evidence_curves, grouped_bars, heatmap, histogram_pair, pareto_plot, radar
from scenemend.visualization.render import overview_camera, render_scene

REPO = Path(__file__).resolve().parents[1]
B = REPO / "outputs" / "metrics" / "benchmark"


def rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            d = {}
            for k, v in r.items():
                try:
                    d[k] = float(v)
                except (TypeError, ValueError):
                    d[k] = v
            out.append(d)
    return out


# ------------------------------------------------------------------------------ CSV-based plots
def csv_figures(fig: Path) -> None:
    base = rows(B / "baselines_summary.csv")
    if not base:
        print("[skipped] baselines_summary.csv not found")
        return
    pts = {r["label"].split(" ", 1)[0] + " " + r["label"].split(" ", 1)[1].split(" (")[0]: (r["URR"], r["RSR"]) for r in base if r["variant"] != "no_update"}
    curves = {}
    th = rows(B / "ablation_threshold_summary.csv")
    if th:
        curves[r"evidence threshold $\theta_E$ sweep"] = [(max(r["URR"], 1e-3), r["RSR"], r["variant"].split("_")[1]) for r in th]
    pr = rows(B / "ablation_preservation_summary.csv")
    if pr:
        curves[r"preservation $\lambda_{pres}$ sweep"] = [(r["URR"], r["RSR"], r["variant"].split("_")[1]) for r in pr]
    pareto_plot(pts, curves, fig / "pareto_rsr_urr")

    bt = rows(B / "baselines_by_type.csv")
    if bt:
        methods = list(dict.fromkeys(r["variant"] for r in bt))
        types = [t for t in ("drift", "incorrect_depth", "missing", "stale", "spurious", "object_move", "occlusion") if any(r["type"] == t for r in bt)]
        get = lambda m, t, k: next((r[k] for r in bt if r["variant"] == m and r["type"] == t), np.nan)
        lab = [METHOD_LABELS[m] for m in methods]
        tl = [CORRUPTION_LABELS[t] for t in types]
        heatmap(np.array([[get(m, t, "RSR") for t in types] for m in methods]), lab, tl, fig / "heatmap_rsr", "Repair success rate (RSR) by corruption type")
        heatmap(np.array([[get(m, t, "URR") for t in types] for m in methods]), lab, tl, fig / "heatmap_urr", "Unnecessary revision rate (URR) by corruption type",
                cmap="RdYlGn_r")
        heatmap(np.array([[get(m, t, "region_fscore@0.05") for t in types] for m in methods]), lab, tl, fig / "heatmap_region_fscore",
                "F-score@5cm inside corrupted regions")
    cap = 0.10
    rad = {r["label"]: {"RSR": r["RSR"], "1-URR": 1 - r["URR"], "Preservation": 1 - r["PE"] / cap, "F@5cm": r["fscore@0.05"], "Region F@5cm": r["region_fscore@0.05"],
                        "F@2cm": r["fscore@0.02"]} for r in base if r["variant"] in ("full_update", "fusion", "threshold", "diagnosis", "scenemend")}
    radar(rad, ["RSR", "1-URR", "Preservation", "F@2cm", "F@5cm", "Region F@5cm"], fig / "radar_methods", "Method profile (all axes: higher is better)")
    bs = rows(B / "baselines_by_severity.csv")
    if bs:
        import matplotlib.pyplot as plt
        from scenemend.visualization.figures import save_fig

        f, axes = plt.subplots(1, 3, figsize=(10.5, 3.0))
        for m in ("fusion", "threshold", "diagnosis", "gated", "scenemend"):
            rs = sorted([r for r in bs if r["variant"] == m], key=lambda r: r["severity"])
            for ax, k, s in zip(axes, ("RSR", "URR", "region_fscore@0.05"), (1, 1, 1)):
                ax.plot([r["severity"] for r in rs], [r[k] * s for r in rs], marker="o", label=METHOD_LABELS[m])
        for ax, t in zip(axes, ("RSR ↑", "URR ↓", "Region F@5cm ↑")):
            ax.set_title(t)
            ax.set_xlabel("corruption severity")
            ax.set_xticks([1, 2, 3])
            ax.grid(alpha=0.3)
        axes[0].legend(fontsize=6.5)
        f.tight_layout()
        save_fig(f, fig / "severity_curves")
    co = rows(B / "ablation_coherence_summary.csv")
    if co:
        grouped_bars(["RSR", "1-URR", "Region F@5cm", "State Macro-F1"],
                     {r["label"]: [r["RSR"], 1 - r["URR"], r["region_fscore@0.05"], r["state_macro_f1"]] for r in co}, "score", fig / "ablation_coherence",
                     "Effect of coherent evidence")
    gt = rows(REPO / "outputs" / "metrics" / "gaussian" / "gaussian_by_type.csv")
    if gt:
        types = list(dict.fromkeys(r["type"] for r in gt))
        ser = {lbl: [next((r["psnr"] for r in gt if r["variant"] == v and r["type"] == t), np.nan) for t in types]
               for v, lbl in (("corrupted", "Corrupted"), ("selective", "Selective"), ("full", "Full-Scene"), ("scenemend", "SceneMend+3DGS"), ("original", "Original"))}
        grouped_bars([CORRUPTION_LABELS[t] for t in types], ser, "PSNR (dB)", fig / "gaussian_by_type", "3DGS novel-view PSNR by corruption type")
        ser = {lbl: [next((r["RSR"] for r in gt if r["variant"] == v and r["type"] == t), np.nan) for t in types]
               for v, lbl in (("full", "Full-Scene"), ("scenemend", "SceneMend+3DGS"))}
        grouped_bars([CORRUPTION_LABELS[t] for t in types], ser, "RSR", fig / "gaussian_rsr_by_type", "3DGS repair success by corruption type")


# ------------------------------------------------------------------------------ Model-output figures
def stream_with_records(cfg, scene, sample, dev, method="scenemend"):
    """Runs the stream while collecting per-frame evidence statistics and snapshots."""
    rec = {"t": [], "ev_cor": [], "ea_cor": [], "ev_val": [], "ea_val": [], "coh_bad": [], "coh_ok": [], "snaps": {}}
    T = len(scene.revisit)
    want = set(range(1, T + 1))

    def cb(t, mem, obs, ev, diag, plan, s_mem, s_obs):
        e = mem.gt_error
        seen = ev.has_obs
        rec["t"].append(int(t))
        for key, m in (("cor", e & seen), ("val", ~e & seen & mem.stable)):
            rec[f"ev_{key}"].append(float(mem.ev_violate[m].mean()) if m.any() else np.nan)
            rec[f"ea_{key}"].append(float(mem.ev_agree[m].mean()) if m.any() else np.nan)
        viol = (ev.minor | ev.see_through) & seen
        rec["coh_bad"].append(ev.coherence[viol & e].cpu().numpy())
        rec["coh_ok"].append(ev.coherence[viol & ~e].cpu().numpy())
        if int(t) in want:
            rec["snaps"][int(t)] = dict(xyz=mem.xyz.clone(), state=mem.state.clone(), action=plan.action_mem.clone(), ev=mem.ev_violate.clone(),
                                        coh=ev.coherence.clone(), conf=mem.conf.clone(), age=(t - mem.last_seen).clone(), rgb=(obs["rgb"] * 255).byte().cpu().numpy(),
                                        smap=state_map(ev, diag.state_mem, diag.state_obs), n_stale=int((diag.state_mem == 3).sum()),
                                        n_act=int((plan.action_mem > 0).sum()))

    final, info = run_stream(cfg, scene, sample, SceneUpdater(cfg, method), dev, callback=cb)
    return final, rec


def model_figures(cfg, dev, fig: Path, vid: Path, only: set) -> None:
    ps = cfg.memory.voxel_size * 0.6
    want = lambda k: not only or k in only

    if want("teaser") or want("evidence") or want("maps"):
        spec = make_spec(cfg, "7scenes", "redkitchen")
        scene = load_scene(cfg, spec, dev)
        poses = np.stack([f.T_wc for f in scene.revisit])
        T_view = overview_camera(scene.clean.xyz, poses, 40, -25)
        sample = make_sample(cfg, scene, "object_move", 2, sample_seed(spec.name, "object_move", 2, 0, "test"))
        final, rec = stream_with_records(cfg, scene, sample, dev)
        r = evaluate_sample(cfg, scene, sample, final)
        cor = sample.memory
        snap = max(rec["snaps"].values(), key=lambda s: s["n_stale"])
        act = max(rec["snaps"].values(), key=lambda s: s["n_act"])     # frame with the most repair actions executed
        lab, _ = classify_changes(cor, final, cfg.eval.move_eps)
        R = lambda xyz, c: render_scene(xyz, c, T_view, point_size=ps)
        if want("teaser"):
            image_grid([R(cor.xyz, highlight(cor.rgb, cor.gt_error)), R(snap["xyz"], state_colors(snap["state"])), R(act["xyz"], action_colors(act["action"])),
                        R(final.xyz, final.rgb), R(final.xyz, CHANGE_COLORS[lab.cpu().numpy()])],
                       ["(a) Stale memory $M_{t-1}$ (errors in red)", "(b) Diagnose: scene state", "(c) Decide: repair action", "(d) Repaired memory $M_t$",
                        "(e) Preserved / refined / inserted"], 5, fig / "teaser", legends={1: "state", 2: "action"}, cell=3.6,
                       suptitle=f"SceneMend on a real scan (7-Scenes redkitchen, object moved): RSR {r['RSR']:.2f}, URR {r['URR']:.3f}, PE {r['PE'] * 1000:.1f} mm")
        if want("evidence"):
            evidence_curves(rec["t"], {"corrupted points": (rec["ev_cor"], rec["ea_cor"]), "valid points": (rec["ev_val"], rec["ea_val"])},
                            cfg.repair.evidence_threshold, fig / "evidence_curves")
            bad, ok = np.concatenate(rec["coh_bad"]), np.concatenate(rec["coh_ok"])
            histogram_pair(bad, ok, ("violations on corrupted points", "violations on valid points"), fig / "coherence_hist",
                           "spatial coherence score c", "Coherence separates real errors from noise")
        if want("maps"):
            s = snap
            image_grid([R(s["xyz"], scalar_colors(s["ev"], 0, 2 * cfg.repair.evidence_threshold, "inferno")), R(s["xyz"], scalar_colors(s["coh"], 0, 1, "viridis")),
                        R(s["xyz"], scalar_colors(s["conf"], 0, 1, "viridis")), R(s["xyz"], scalar_colors(s["age"], 0, len(scene.revisit), "magma"))],
                       [r"Violation evidence $E_{violate}$", "Spatial coherence $c$", "Memory confidence", "Frames since last agreeing observation"], 4,
                       fig / "evidence_maps_3d", cell=4.0, suptitle="Per-point evidence stored in the persistent memory")

    if want("occlusion"):
        spec = make_spec(cfg, "7scenes", "redkitchen")
        scene = load_scene(cfg, spec, dev)
        poses = np.stack([f.T_wc for f in scene.revisit])
        T_view = overview_camera(scene.clean.xyz, poses, 40, -25)
        sample = make_sample(cfg, scene, "occlusion", 3, sample_seed(spec.name, "occlusion", 3, 0, "test"))
        occ = sample.occluder
        keys = {max(occ["t_start"], 1): "before occluder", occ["t_start"] + 2: "occluder inserted", (occ["t_start"] + occ["t_end"]) // 2 + 1: "occluder still present",
                occ["t_end"] + 2: "occluder gone", len(scene.revisit): "end of stream"}
        strip = {}

        def cb(t, mem, obs, ev, diag, plan, s_mem, s_obs):
            if int(t) in keys:
                strip[int(t)] = ((obs["rgb"] * 255).byte().cpu().numpy(), state_map(ev, diag.state_mem, diag.state_obs),
                                 render_scene(mem.xyz, state_colors(mem.state), T_view, hw=(480, 640), point_size=ps))

        run_stream(cfg, scene, sample, SceneUpdater(cfg, "scenemend"), dev, callback=cb)
        ts = sorted(strip)
        imgs = [strip[t][k] for k in range(3) for t in ts]
        titles = [f"t={t}: {keys[t]}" for t in ts] + ["Scene-state map"] * len(ts) + ["Memory (state colors)"] * len(ts)
        image_grid(imgs, titles, len(ts), fig / "occlusion_strip", legends={len(ts): "state"}, cell=2.9,
                   suptitle="Temporary occlusion: occluded memory stays UNCERTAIN (not STALE) and is kept; the occluder is removed after it disappears")

    if want("gallery"):
        items = [("7scenes", "pumpkin", "stale", {}), ("nrgbd", "green_room", "object_move", {}), ("tum", "rgbd_dataset_freiburg3_sitting_xyz", "missing", {}),
                 ("scannetpp", "e01b287af5", "drift", {"stop": 900}), ("ycb_multitrack", EXTRA_SCENES["ycb_multitrack"][0][0], "spurious", {})]
        top, bot, tt, tb = [], [], [], []
        for ds, sc, ct, kw in items:
            try:
                spec = make_spec(cfg, ds, sc) if ds == "7scenes" else single_sequence_spec(ds, sc, cfg.data_root, 60, 30, **kw)
                scene = load_scene(cfg, spec, dev)
            except Exception as exc:
                print(f"[skipped] {ds}/{sc}: {exc}")
                continue
            sample = make_sample(cfg, scene, ct, 2, sample_seed(spec.name, ct, 2, 0, "test"))
            final, _ = run_stream(cfg, scene, sample, SceneUpdater(cfg, "scenemend"), dev)
            r = evaluate_sample(cfg, scene, sample, final)
            Tv = overview_camera(scene.clean.xyz, np.stack([f.T_wc for f in scene.revisit]), 40, -25)
            top.append(render_scene(sample.memory.xyz, error_colors(sample.memory.xyz, scene.ref.xyz), Tv, point_size=ps))
            bot.append(render_scene(final.xyz, final.rgb, Tv, point_size=ps))
            tt.append(f"{ds}: {CORRUPTION_LABELS[ct]}\ncorrupted memory, error 0-10 cm")
            tb.append(f"repaired  RSR {r['RSR']:.2f} | URR {r['URR']:.3f} | PE {r['PE'] * 1000:.1f} mm")
        if top:
            image_grid(top + bot, tt + tb, len(top), fig / "gallery", cell=3.6, suptitle="SceneMend across datasets (controlled corruption, severity 2)")

    if want("failure"):
        runs = [r for r in rows(B / "baselines.csv") if r["variant"] == "scenemend" and np.isfinite(r["RSR"])]
        if runs:
            w = min(runs, key=lambda r: r["RSR"])
            sc = w["scene"].replace("7scenes_", "")
            spec = make_spec(cfg, "7scenes", sc)
            scene = load_scene(cfg, spec, dev)
            sample = make_sample(cfg, scene, w["type"], int(w["severity"]), sample_seed(spec.name, w["type"], int(w["severity"]), int(w["seed"]), "test"))
            final, _ = run_stream(cfg, scene, sample, SceneUpdater(cfg, "scenemend"), dev)
            now = evaluate_sample(cfg, scene, sample, final)
            Tv = overview_camera(scene.clean.xyz, np.stack([f.T_wc for f in scene.revisit]), 40, -25)
            cor = sample.memory
            image_grid([render_scene(cor.xyz, highlight(cor.rgb, cor.gt_error), Tv, point_size=ps), render_scene(cor.xyz, error_colors(cor.xyz, scene.ref.xyz), Tv, point_size=ps),
                        render_scene(final.xyz, error_colors(final.xyz, scene.ref.xyz), Tv, point_size=ps), render_scene(final.xyz, final.rgb, Tv, point_size=ps)],
                       ["Corrupted (errors in red)", "Error before (0-10 cm)", "Error after SceneMend", "Repaired memory"], 4, fig / "failure_case", cell=4.0,
                       suptitle=f"Hardest benchmark sample: {w['scene']} / {w['type']} / severity {int(w['severity'])} — RSR {now['RSR']:.2f} "
                                f"(errors observed too few times to pass the evidence gate)")

    if want("wipe"):
        from scenemend.gaussian.model import render_gaussians
        from scenemend.gaussian.pipeline import build_original, corrupt_gaussians, frames_to_torch, run_gs_method, split_revisit

        vs = cfg.memory.voxel_size
        cfg.memory.voxel_size = cfg.gaussian.voxel_size
        spec = make_spec(cfg, "nrgbd", "breakfast_room", 60, 32)
        scene = load_scene(cfg, spec, dev)
        sc_tr, train, test = split_revisit(scene)
        original, _ = build_original(cfg, scene, dev)
        for ct in ("stale", "object_move"):
            sample = corrupt_gaussians(cfg, scene, original, ct, 2, sample_seed(spec.name, ct, 2, 0, "test"))
            final, _ = run_gs_method(cfg, sc_tr, sample, "scenemend", frames_to_torch(train), dev)
            frames = []
            fl = sorted(scene.revisit, key=lambda f: f.index)
            for i, f in enumerate(fl * 2):
                d = f.to_torch(dev)
                hw = d["rgb"].shape[:2]
                a = (render_gaussians(sample.memory, d["K"], d["T_wc"], hw)[0] * 255).byte().cpu().numpy()
                b = (render_gaussians(final, d["K"], d["T_wc"], hw)[0] * 255).byte().cpu().numpy()
                x = int((0.5 + 0.45 * np.sin(2 * np.pi * i / len(fl))) * hw[1])
                img = np.concatenate([a[:, :x], b[:, x:]], 1)
                img[:, max(x - 1, 0): x + 1] = (255, 255, 0)
                frames.append(hstack([label_image(img, "Corrupted 3DGS  |  SceneMend + 3DGS  (wipe)"), label_image((d["rgb"] * 255).byte().cpu().numpy(), f"GT #{f.index}")]))
            write_video(frames, vid / f"{spec.name}_{ct}_gs_wipe.mp4", fps=8)
        cfg.memory.voxel_size = vs


def main() -> None:
    p = base_parser(__doc__)
    p.add_argument("--only", default="", help="comma-separated: csv,grid,diag2d,vggt,gsgallery,teaser,evidence,maps,occlusion,gallery,failure,wipe")
    args = p.parse_args()
    cfg, dev, _ = setup(args, "paper_figures")
    only = {x for x in args.only.split(",") if x}
    fig, vid = out_dir(cfg, "figures", "paper"), out_dir(cfg, "videos")
    if not only or "csv" in only:
        csv_figures(fig)
    # ---- Multi-dataset galleries (visualization/galleries.py)
    from scenemend.visualization import galleries as G

    if not only or only & {"grid", "diag2d"}:
        runs = G.run_gallery(cfg, dev)
        G.datasets_grid(cfg, runs, fig / "datasets_grid")
        G.diagnosis_2d_grid(cfg, runs, fig / "datasets_diagnosis_2d")
        del runs
    if not only or "vggt" in only:
        G.vggt_gallery(cfg, dev, fig / "vggt_gallery")
    if not only or "gsgallery" in only:
        G.gaussian_gallery(cfg, dev, fig / "gaussian_gallery")
    rest = only - {"csv", "grid", "diag2d", "vggt", "gsgallery"}
    if not only or rest:
        model_figures(cfg, dev, fig, vid, rest)
    print(f"[done] {fig}")


if __name__ == "__main__":
    main()
