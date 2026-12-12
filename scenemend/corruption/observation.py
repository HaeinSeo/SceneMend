"""Observation-side corruption (pose/depth) and observer correction. Kept separate from memory corruption (ops.py)."""
from __future__ import annotations

import dataclasses

import numpy as np

from ..models.diagnosis.observer_factorization import factorize

# name → (kind, translation/offset m, rotation deg, fraction of corrupted frames)
OBSERVATION_ERRORS = {
    "clean": None,
    "depth_off_12cm": ("depth", 0.12, 0.0, 0.5),
    "pose_12cm_2deg": ("pose", 0.12, 2.0, 0.5),
    "pose_all_6cm_1deg": ("pose", 0.06, 1.0, 1.0),
    "pose_20cm_4deg": ("pose", 0.20, 4.0, 0.5),
}


def _rotation(axis: np.ndarray, deg: float) -> np.ndarray:
    a = np.deg2rad(deg)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def perturb_frames(frames, name: str, rng: np.random.Generator):
    """Returns (list of corrupted frames, corrupted-flag array). The original frames are not modified."""
    spec = OBSERVATION_ERRORS[name]
    bad = np.zeros(len(frames), dtype=bool)
    if spec is None:
        return list(frames), bad
    kind, tr, rot, frac = spec
    bad[rng.permutation(len(frames))[: int(round(len(frames) * frac))]] = True
    out = list(frames)
    for i in np.nonzero(bad)[0]:
        f = frames[i]
        if kind == "depth":
            out[i] = dataclasses.replace(f, depth=np.where(f.depth > 0, f.depth + tr, 0).astype(np.float32))
        else:
            v, ax = rng.normal(size=3), rng.normal(size=3)
            D = np.eye(4)
            D[:3, :3] = _rotation(ax / np.linalg.norm(ax), rot)
            D[:3, 3] = v / np.linalg.norm(v) * tr
            out[i] = dataclasses.replace(f, T_wc=(f.T_wc.astype(np.float64) @ D).astype(np.float32))
    return out, bad


def compensate_observer(memory, frames, cfg, device, outer: int = 2):
    """Estimate and apply per-frame observer correction. Returns: (corrected frames, per-frame (pose covariance, center))."""
    res = factorize(memory, [f.to_torch(device) for f in frames], cfg, outer=outer)
    D = res["D"].cpu().numpy().astype(np.float64)
    keep = ~res["abstain"].cpu().numpy()
    fixed = [dataclasses.replace(f, T_wc=(D[i] @ f.T_wc.astype(np.float64)).astype(np.float32)) for i, f in enumerate(frames) if keep[i]]
    unc = [(res["pose_cov"][i], res["pose_center"][i]) for i in range(len(frames)) if keep[i]]
    return fixed, unc
