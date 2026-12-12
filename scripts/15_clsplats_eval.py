from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from scenemend.corruption.benchmark import load_scene, make_spec, sample_seed
from scenemend.evaluation.experiments import summarize
from scenemend.evaluation.metrics import geometry_metrics, nn_dist
from scenemend.gaussian.pipeline import build_original, corrupt_gaussians, evaluate_gs, frames_to_torch, run_gs_method, split_revisit
from scenemend.models.memory.point_memory import PointMemory
from scenemend.utils.config import REPO_ROOT, load_config
from scenemend.utils.gpu import free_gpu, get_device, seed_everything
from scenemend.utils.io import save_csv

TYPES = "stale,object_move,missing,drift"
# The first 9 columns form the main comparison table; the rest are auxiliary
COLS = ["scene", "type", "variant", "psnr", "ssim", "lpips", "depth_l1", "chamfer", "fscore@0.05",
        "chamfer_vis", "fscore@0.05_vis", "error_removed", "missing_filled", "valid_disturbed",
        "opt_time_s", "total_time_s", "peak_vram_mb", "n_gaussians", "n_active", "iters"]
KEYS = COLS[3:-1]
SH_C0 = 0.28209479177387814
MIN_OPACITY = 0.05  # same as the default of prune_gaussians


def read_ply(path) -> dict[str, np.ndarray]:
    """Reads a binary little-endian 3DGS PLY with float-only properties."""
    with open(path, "rb") as f:
        names, n = [], 0
        while True:
            line = f.readline().decode("ascii").strip()
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            elif line.startswith("property"):
                assert line.split()[1] == "float", line
                names.append(line.split()[2])
            elif line == "end_header":
                break
        arr = np.frombuffer(f.read(), dtype=[(k, "<f4") for k in names], count=n)
    return {k: arr[k] for k in names}


def ply_to_memory(path, device) -> PointMemory:
    """3DGS PLY (SH degree 0) → PointMemory. Inverse of save_gaussian_ply."""
    v = read_ply(path)
    st = lambda keys: torch.from_numpy(np.stack([v[k] for k in keys], -1).astype(np.float32)).to(device)
    mem = PointMemory(len(v["x"]), device)
    mem.xyz = st("xyz")
    mem.rgb = (0.5 + SH_C0 * st(["f_dc_0", "f_dc_1", "f_dc_2"])).clamp(0, 1)
    mem.gs_scale = st(["scale_0", "scale_1", "scale_2"])
    mem.gs_quat = st(["rot_0", "rot_1", "rot_2", "rot_3"])
    mem.gs_opacity = st(["opacity"])[:, 0]
    return mem


def geometry(cfg, scene, sample, mem: PointMemory) -> dict:
    """Geometry metrics on Gaussian centers. Uses only NN distances (no Gaussian IDs), so it applies directly to external methods' outputs."""
    ref, cor = scene.ref.xyz, sample.memory
    g_all = geometry_metrics(mem.xyz, ref, cfg.eval.fscore_thresholds)
    G = mem.xyz[torch.sigmoid(mem.gs_opacity) >= MIN_OPACITY]
    g_vis = geometry_metrics(G, ref, cfg.eval.fscore_thresholds)
    err = cor.gt_error.cpu().numpy() & (nn_dist(cor.xyz, ref) > 0.05)
    valid = ~cor.gt_error.cpu().numpy()
    d_cor = nn_dist(cor.xyz, G)
    miss = sample.missing_xyz
    return {
        "chamfer": g_all["chamfer"], "fscore@0.05": g_all["fscore@0.05"],
        "chamfer_vis": g_vis["chamfer"], "fscore@0.05_vis": g_vis["fscore@0.05"],
        "error_removed": float((d_cor[err] > 1.5 * cfg.memory.voxel_size).mean()) if err.any() else float("nan"),
        "missing_filled": float((nn_dist(miss, G) < 0.05).mean()) if miss.shape[0] else float("nan"),
        "valid_disturbed": float((d_cor[valid] > 0.02).mean()) if valid.any() else float("nan"),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scenes", default="nrgbd:breakfast_room,nrgbd:green_room")
    p.add_argument("--types", default=TYPES)
    p.add_argument("--skip-own", action="store_true", help="do not run our methods (full, scenemend)")
    args = p.parse_args()
    cfg = load_config(None, [])
    seed_everything(cfg.seed)
    dev = get_device(cfg.device)
    cfg.memory.voxel_size = cfg.gaussian.voxel_size
    root = REPO_ROOT / cfg.output_root / "clsplats"
    met = REPO_ROOT / cfg.output_root / "metrics" / "external"
    rows = []
    for item in args.scenes.split(","):
        ds, sc = item.split(":")
        spec = make_spec(cfg, ds, sc, 60, 32)
        scene = load_scene(cfg, spec, dev)
        scene_train, train, test = split_revisit(scene)
        train_t = frames_to_torch(train)
        original, _ = build_original(cfg, scene, dev)
        for ct in args.types.split(","):
            sample = corrupt_gaussians(cfg, scene, original, ct, 2, sample_seed(spec.name, ct, 2, 0, "test"))
            d = root / f"{spec.name}_{ct}"
            # Verify the exported corrupted.ply matches the sample regenerated now (precondition for the comparison)
            cp = read_ply(d / "corrupted.ply")
            assert len(cp["x"]) == len(sample.memory), (len(cp["x"]), len(sample.memory))
            dx = float(np.abs(np.stack([cp["x"], cp["y"], cp["z"]], -1) - sample.memory.xyz.cpu().numpy()).max())
            assert dx < 1e-5, dx
            none = {"opt_time_s": 0.0, "total_time_s": 0.0, "peak_vram_mb": 0.0, "n_active": 0, "iters": 0}
            runs: list[tuple[str, PointMemory, dict]] = [("original", original, none), ("corrupted", sample.memory.clone(), none)]
            # CL-Splats outputs: smallest iteration count first
            plys = sorted(d.glob("clsplats_i*.ply"), key=lambda q: int(q.stem.split("_i")[1]))
            if not plys:
                print(f"  [missing] {d}/clsplats_i*.ply")
            for q in plys:
                with open(q.with_suffix(".json"), encoding="utf-8") as fh:
                    st = json.load(fh)
                assert st["n_gaussians_in"] == len(sample.memory), (st["n_gaussians_in"], len(sample.memory))
                runs.append((q.stem, ply_to_memory(q, dev), {"opt_time_s": st["opt_time_s"], "total_time_s": st["total_time_s"],
                                                           "peak_vram_mb": st["peak_vram_mb"], "n_active": st["n_active_start"], "iters": st["iters"]}))
            for m in () if args.skip_own else ("full", "scenemend"):
                final, info = run_gs_method(cfg, scene_train, sample, m, train_t, dev)
                runs.append((m, final, {"opt_time_s": info["opt_time_s"], "total_time_s": info["total_time_s"], "peak_vram_mb": info["peak_vram_mb"],
                                        "n_active": info["n_trainable"], "iters": cfg.gaussian.repair_iters}))
            for m, mem, info in runs:
                r = {**evaluate_gs(cfg, scene, None, mem, test, dev), **geometry(cfg, scene, sample, mem), **info, "n_gaussians": len(mem)}
                rows.append({"scene": spec.name, "type": ct, "variant": m, **{k: r[k] for k in COLS[3:]}})
                print(f"  {spec.name} {ct:12s} {m:15s} PSNR {r['psnr']:.2f} SSIM {r['ssim']:.3f} LPIPS {r['lpips']:.3f} dL1 {r['depth_l1'] * 100:.2f}cm "
                      f"CD {r['chamfer'] * 100:.2f}cm F@5 {r['fscore@0.05']:.3f} err_rm {r['error_removed']:.3f} miss_fill {r['missing_filled']:.3f} "
                      f"valid_dist {r['valid_disturbed']:.4f} t {info['total_time_s']:.1f}s VRAM {info['peak_vram_mb']:.0f}MB N {len(mem):,}")
            del runs
            free_gpu()
            save_csv(rows, met / "clsplats.csv")
    summary = summarize(rows, ("variant",), KEYS)
    save_csv(summary, met / "clsplats_summary.csv")
    print(f"\n{'variant':15s} {'n':>3s} {'PSNR':>6s} {'SSIM':>6s} {'LPIPS':>6s} {'dL1cm':>6s} {'CDcm':>6s} {'F@5':>6s} {'err_rm':>6s} {'m_fill':>6s} {'v_dist':>7s} {'tot s':>6s} {'VRAM':>6s}")
    for s in summary:
        print(f"{s['variant']:15s} {s['n']:3d} {s['psnr']:6.2f} {s['ssim']:6.3f} {s['lpips']:6.3f} {s['depth_l1'] * 100:6.2f} {s['chamfer'] * 100:6.2f} "
              f"{s['fscore@0.05']:6.3f} {s['error_removed']:6.3f} {s['missing_filled']:6.3f} {s['valid_disturbed']:7.4f} {s['total_time_s']:6.1f} {s['peak_vram_mb']:6.0f}")


if __name__ == "__main__":
    main()
