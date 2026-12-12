"""Controlled Scene-Corruption: apply controlled corruption to the clean memory M* to produce (corrupted memory, GT masks).

Corruption types and expected repair actions
--------------------------------------------
drift            rigidly translate/rotate a region          → displacement ≤ τ_refine: REFINE, above: REPLACE (+INSERT)
incorrect_depth  depth scale error along the first-observation ray → REFINE / REPLACE
missing          delete a region                            → INSERT
stale            leave a copy of a region in free space (ghost) → REPLACE (removal)
spurious         add noise blobs in free space              → REPLACE (removal)
object_move      move a region into free space (ghost + missing) → REPLACE + INSERT
occlusion        memory untouched; insert a temporary occluder into the revisit stream → KEEP (occluder removed after occlusion ends)

All corruptions are seed-determined and applied only to regions actually visible from the revisit views.
The GT error flag (gt_error) is defined as 'the post-corruption position deviates from the clean geometry by more than 1.5 voxels'
(points that merely slide along the surface are not geometrically wrong, so they are not counted as errors).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.spatial import cKDTree

from ..constants import CORRUPTION_ID, KEEP, REFINE, REPLACE
from ..geometry.camera import project, transform_points
from ..models.memory.point_memory import PointMemory


@dataclass
class CorruptionSample:
    memory: PointMemory                 # corrupted memory (includes gt_* fields)
    clean: PointMemory                  # original memory M*
    missing_xyz: torch.Tensor           # deleted GT geometry that must be re-inserted (K,3)
    meta: dict = field(default_factory=dict)
    occluder: dict | None = None        # temporary occluder (sphere) info


def make_views(frames, device, stride: int = 4) -> list[dict]:
    """Lightweight views for visibility tests (low-resolution depth + camera)."""
    views = []
    for f in frames:
        if f.depth is None or not np.isfinite(f.T_wc).all():
            continue
        K = f.K.copy()
        K[:2] /= stride
        views.append(
            {
                "depth": torch.from_numpy(f.depth[::stride, ::stride].copy()).to(device),
                "K": torch.from_numpy(K).to(device),
                "T_cw": torch.from_numpy(np.linalg.inv(f.T_wc)).float().to(device),
                "T_wc": torch.from_numpy(f.T_wc).float().to(device),
            }
        )
    return views


@torch.no_grad()
def visibility_counts(xyz: torch.Tensor, views: list[dict], tol: float = 0.06):
    """Count, for each point across the views, (times observed as surface, times seen-through, times occluded)."""
    n_seen = torch.zeros(xyz.shape[0], device=xyz.device)
    n_free = torch.zeros_like(n_seen)
    n_occ = torch.zeros_like(n_seen)
    for v in views:
        H, W = v["depth"].shape
        u, vv, z = project(xyz, v["T_cw"], v["K"])
        ui, vi = torch.round(u).long(), torch.round(vv).long()
        ok = (z > 0.1) & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
        d = v["depth"][vi.clamp(0, H - 1), ui.clamp(0, W - 1)]
        ok &= d > 0
        t = torch.clamp(0.03 * z, min=tol)
        n_seen += (ok & ((d - z).abs() <= t)).float()
        n_free += (ok & (d - z > t)).float()
        n_occ += (ok & (z - d > t)).float()
    return n_seen, n_free, n_occ


def _rand_unit(rng: np.random.Generator) -> np.ndarray:
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def _rotation(axis: np.ndarray, deg: float) -> np.ndarray:
    a = np.deg2rad(deg)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def _pick_regions(xyz: torch.Tensor, seen: torch.Tensor, n: int, radius: float, rng) -> list[torch.Tensor]:
    """Pick n non-overlapping spherical regions centered on points well seen from the revisit views."""
    cand = torch.nonzero(seen >= 3, as_tuple=False)[:, 0]
    if cand.numel() == 0:
        cand = torch.nonzero(seen >= 1, as_tuple=False)[:, 0]
    regions, centers = [], []
    tries = 0
    while len(regions) < n and tries < 200 and cand.numel():
        tries += 1
        c = xyz[cand[int(rng.integers(cand.numel()))]]
        if any((c - c2).norm() < 2.2 * radius for c2 in centers):
            continue
        mask = (xyz - c).norm(dim=-1) < radius
        # Most of the region must be visible in the revisit views for recoverability to be assessable.
        if mask.sum() < 200 or (seen[mask] >= 1).float().mean() < 0.6:
            continue
        regions.append(mask)
        centers.append(c)
    return regions


def _find_free_shift(pts: torch.Tensor, views, rng, mags=(0.3, 0.45, 0.6, 0.8)) -> tuple[torch.Tensor, float]:
    """Find a translation that moves a point cluster into 'observed free space' (for ghost placement)."""
    sub = pts[torch.randperm(pts.shape[0], device=pts.device)[:2000]]
    best, best_score = None, -1.0
    for _ in range(40):
        d = torch.tensor(_rand_unit(rng), dtype=torch.float32, device=pts.device)
        d[1] *= 0.3  # damp vertical motion (y is close to vertical in most datasets)
        d = d / d.norm()
        shift = d * float(rng.choice(mags))
        seen, free, _ = visibility_counts(sub + shift, views)
        score = float(((free >= 2) & (seen == 0)).float().mean())
        if score > best_score:
            best, best_score = shift, score
        if score > 0.85:
            break
    return best, best_score


@torch.no_grad()
def corrupt(clean: PointMemory, ctype: str, severity: int, seed: int, cfg, views: list[dict]) -> CorruptionSample:
    """Apply corruption of the given type and severity (1~3) to the clean memory."""
    assert ctype in CORRUPTION_ID and ctype != "none", ctype
    c = cfg.corruption
    s = severity - 1
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    dev = clean.xyz.device
    mem = clean.clone()
    mem.gt_xyz = mem.xyz.clone()
    mem.gt_error[:] = False
    mem.gt_type[:] = 0
    mem.gt_action[:] = KEEP
    radius = c.region_radius[s]
    n_regions = c.num_regions[s]
    tau_refine = cfg.diagnosis.tau_refine
    seen, _, _ = visibility_counts(clean.xyz, views)
    meta = {"type": ctype, "severity": severity, "seed": seed, "regions": []}
    missing = torch.zeros(0, 3, device=dev)
    occluder = None
    tid = CORRUPTION_ID[ctype]

    def add_region_meta(center, r, kind):
        meta["regions"].append({"center": [float(x) for x in center], "radius": float(r), "kind": kind})

    regions = [] if ctype in ("spurious", "occlusion") else _pick_regions(clean.xyz, seen, n_regions, radius, rng)
    ghosts: list[PointMemory] = []
    remove = torch.zeros(len(mem), dtype=torch.bool, device=dev)

    for mask in regions:
        pts = clean.xyz[mask]
        cen = pts.mean(0)
        add_region_meta(cen, radius, "region")
        if ctype == "drift":
            d = torch.tensor(_rand_unit(rng), dtype=torch.float32, device=dev)
            R = torch.tensor(_rotation(_rand_unit(rng), c.drift_rot_deg[s]), dtype=torch.float32, device=dev)
            mem.xyz[mask] = (pts - cen) @ R.T + cen + d * c.drift_shift[s]
            mem.normal[mask] = mem.normal[mask] @ R.T
        elif ctype == "incorrect_depth":
            sign = 1.0 if rng.random() < 0.5 else -1.0
            o = clean.origin[mask]
            mem.xyz[mask] = o + (pts - o) * (1.0 + sign * c.depth_scale_err[s])
        elif ctype == "missing":
            remove |= mask
        elif ctype in ("stale", "object_move"):
            shift, score = _find_free_shift(pts, views, rng)
            g = clean.select(mask)
            g.xyz = g.xyz + shift
            g.gt_xyz = g.xyz.clone()
            g.origin = g.origin + shift
            ghosts.append(g)
            add_region_meta(cen + shift, radius, "ghost")
            meta.setdefault("ghost_free_score", []).append(round(score, 3))
            if ctype == "object_move":
                remove |= mask

    if ctype in ("drift", "incorrect_depth"):
        changed = torch.zeros(len(mem), dtype=torch.bool, device=dev)
        for mask in regions:
            changed |= mask
        disp = (mem.xyz - mem.gt_xyz).norm(dim=-1)
        mem.gt_type[changed] = tid
        mem.gt_action[changed & (disp <= tau_refine)] = REFINE
        mem.gt_action[changed & (disp > tau_refine)] = REPLACE
        mem.gt_error = changed

    if ctype == "spurious":
        n_total = c.spurious_points[s]
        n_blobs = 2 * severity + 1
        vis_idx = torch.nonzero(seen >= 2, as_tuple=False)[:, 0]
        blobs = []
        for _ in range(n_blobs):
            v = views[int(rng.integers(len(views)))]
            target = clean.xyz[vis_idx[int(rng.integers(vis_idx.numel()))]]
            cam = v["T_wc"][:3, 3]
            cen = cam + (target - cam) * float(rng.uniform(0.35, 0.75))
            sigma = float(rng.uniform(0.04, 0.10))
            blobs.append(cen + torch.randn(n_total // n_blobs, 3, device=dev) * sigma)
            add_region_meta(cen, 3 * sigma, "ghost")
        xyz = torch.cat(blobs, 0)
        g = PointMemory(xyz.shape[0], dev)
        g.xyz = xyz
        g.gt_xyz = xyz.clone()
        g.rgb = (0.5 + 0.2 * torch.randn(xyz.shape[0], 3, device=dev)).clamp(0, 1)
        g.conf[:] = float(clean.conf.median())
        g.weight[:] = float(clean.weight.median())
        g.obs_count[:] = float(clean.obs_count.median())
        g.origin = xyz.clone()
        ghosts.append(g)

    if ctype == "occlusion":
        # During the middle interval of the revisit stream, place a spherical occluder between the camera and the scene.
        mid = views[len(views) // 2]
        cand = torch.nonzero(seen >= max(3, len(views) // 3), as_tuple=False)[:, 0]
        if cand.numel() == 0:
            cand = torch.nonzero(seen >= 1, as_tuple=False)[:, 0]
        target = clean.xyz[cand[int(rng.integers(cand.numel()))]]
        cam = mid["T_wc"][:3, 3]
        r_occ = [0.15, 0.22, 0.30][s]
        center = cam + (target - cam) * 0.5
        T = len(views)
        occluder = {
            "center": center,
            "radius": r_occ,
            "t_start": int(T * 0.2),
            "t_end": int(T * 0.6),
            "color": torch.tensor([0.85, 0.25, 0.2], device=dev),
        }
        add_region_meta(center, r_occ, "occluder")
        add_region_meta(target, r_occ * 1.5, "region")

    if remove.any():
        missing = clean.xyz[remove].clone()
        mem.keep_(~remove)
    for g in ghosts:
        g.gt_error[:] = True
        g.gt_type[:] = tid
        g.gt_action[:] = REPLACE
        g.ev_violate[:] = 0
        mem.extend(g)

    # Exclude points that are not geometrically wrong (within 1.5 voxels of the clean surface) from the error set
    if mem.gt_error.any():
        tree = cKDTree(clean.xyz.cpu().numpy())
        idx = torch.nonzero(mem.gt_error, as_tuple=False)[:, 0]
        d, _ = tree.query(mem.xyz[idx].cpu().numpy(), workers=-1)
        benign = torch.from_numpy(d).to(dev) <= 1.5 * cfg.memory.voxel_size
        if ctype in ("drift", "incorrect_depth"):
            mem.gt_error[idx[benign]] = False
            mem.gt_action[idx[benign]] = KEEP
    meta.update(
        n_points=len(mem),
        n_error=int(mem.gt_error.sum()),
        n_missing=int(missing.shape[0]),
        n_refine=int((mem.gt_action == REFINE).sum()),
        n_replace=int((mem.gt_action == REPLACE).sum()),
    )
    return CorruptionSample(mem, clean, missing, meta, occluder)


@torch.no_grad()
def apply_occluder(frame: dict, occ: dict) -> dict:
    """Composite a spherical occluder into a frame (RGB, Depth) via analytic ray-sphere intersection."""
    depth, K, T_wc = frame["depth"], frame["K"], frame["T_wc"]
    H, W = depth.shape
    from ..geometry.camera import invert_pose, pixel_grid

    c = transform_points(invert_pose(T_wc), occ["center"][None])[0]
    u, v = pixel_grid(H, W, depth.device)
    d = torch.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], torch.ones_like(u)], -1)
    dn = d / d.norm(dim=-1, keepdim=True)
    b = (dn * c).sum(-1)
    disc = b * b - (c * c).sum() + occ["radius"] ** 2
    tt = b - torch.sqrt(disc.clamp(min=0))
    z = tt * dn[..., 2]
    hit = (disc > 0) & (tt > 0.05) & ((depth <= 0) | (z < depth))
    out = dict(frame)
    out["depth"] = torch.where(hit, z, depth)
    n = (dn * tt[..., None] - c) / occ["radius"]
    shade = (-(n * dn).sum(-1)).clamp(0.15, 1.0)
    rgb = frame["rgb"].clone()
    rgb[hit] = (occ["color"][None] * shade[hit][:, None]).clamp(0, 1)
    out["rgb"] = rgb
    out["occluder_mask"] = hit
    return out
