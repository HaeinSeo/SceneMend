"""Quantitative evaluation metrics.

Common conventions: world frame, distances in m, nearest-neighbor (Euclidean) correspondence.

Geometric reconstruction
    Accuracy     = mean_{p∈M} d(p, G)          (memory → reference geometry)
    Completeness = mean_{g∈G} d(g, M)          (reference geometry → memory)
    Chamfer      = (Accuracy + Completeness) / 2
    F-score@δ    = 2PR/(P+R),  P = |{p: d(p,G) < δ}|/|M|,  R = |{g: d(g,M) < δ}|/|G|
  The reference geometry G is the point cloud fused from all mapping + revisit frames with GT depth/pose.

Selective recovery (the presentation only names the metrics without formulas, so they are defined and fixed as below)
    Error element set E = (corrupted memory points) ∪ (deleted, now-missing GT points)
    Observable elements E_obs = elements actually verifiable from the revisit stream
        · corrupted point: in view, valid depth, and not occluded in at least one view
        · missing point: observed as surface in at least one view
    repaired(e):
        · corrupted point: removed from the final memory, or final position within δ_r of G
        · missing point: a point exists in the final memory within δ_r
      (corrupted points already within δ_r of G right after corruption are not 'errors' and are excluded from E)
    RSR = |{e ∈ E_obs : repaired(e)}| / |E_obs|                                   ↑
    Valid point set V = uncorrupted original memory points (tracked by uid)
    URR = |{p ∈ V : removed ∨ ‖x_t(p) − x_{t-1}(p)‖ > ε_move}| / |V|                ↓
    PE  = mean_{p∈V} min(‖x_t(p) − x_{t-1}(p)‖, d_cap),  removed points count as d_cap        ↓
  δ_r = eval.repair_dist, ε_move = eval.move_eps, d_cap = eval.pe_cap.

Scene-state diagnosis
    4-class confusion matrix over elements (memory points + observation points) → per-class Precision/Recall/F1, Macro-F1.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.spatial import cKDTree

from ..constants import STATE_NAMES


def _np(x) -> np.ndarray:
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def nn_dist(a, b) -> np.ndarray:
    """Nearest-neighbor distance from each point in a to b. inf if b is empty."""
    a, b = _np(a), _np(b)
    if len(a) == 0:
        return np.zeros(0, dtype=np.float32)
    if len(b) == 0:
        return np.full(len(a), np.inf, dtype=np.float32)
    d, _ = cKDTree(b).query(a, workers=-1)
    return d.astype(np.float32)


def geometry_metrics(pred_xyz, ref_xyz, thresholds=(0.02, 0.05), clip: float = 0.5) -> dict:
    """Chamfer / F-score. Distances are clipped at clip (m) before averaging so a few outliers do not dominate."""
    d_pr = nn_dist(pred_xyz, ref_xyz)
    d_rp = nn_dist(ref_xyz, pred_xyz)
    acc = float(np.minimum(d_pr, clip).mean()) if len(d_pr) else float("nan")
    comp = float(np.minimum(d_rp, clip).mean()) if len(d_rp) else float("nan")
    out = {"accuracy": acc, "completeness": comp, "chamfer": 0.5 * (acc + comp), "n_pred": int(len(d_pr)), "n_ref": int(len(d_rp))}
    for th in thresholds:
        p = float((d_pr < th).mean()) if len(d_pr) else 0.0
        r = float((d_rp < th).mean()) if len(d_rp) else 0.0
        out[f"precision@{th}"] = p
        out[f"recall@{th}"] = r
        out[f"fscore@{th}"] = 2 * p * r / (p + r) if p + r > 0 else 0.0
    return out


def region_mask(xyz, regions: list[dict], margin: float = 0.1) -> np.ndarray:
    xyz = _np(xyz)
    m = np.zeros(len(xyz), dtype=bool)
    for r in regions:
        m |= np.linalg.norm(xyz - np.asarray(r["center"], dtype=np.float32), axis=1) < r["radius"] + margin
    return m


def repair_metrics(sample, final_mem, ref_xyz, cfg, error_observable: torch.Tensor, missing_observable: torch.Tensor) -> dict:
    """RSR / URR / PE. sample: CorruptionSample, final_mem: memory after update (stable points)."""
    ecfg = cfg.eval
    cor = sample.memory
    uid0 = _np(cor.uid)
    xyz0 = _np(cor.xyz)
    err = _np(cor.gt_error)
    uid1 = _np(final_mem.uid)
    xyz1 = _np(final_mem.xyz)
    order = np.argsort(uid1)
    pos = np.searchsorted(uid1[order], uid0)
    pos_c = np.clip(pos, 0, max(len(uid1) - 1, 0))
    alive = (len(uid1) > 0) & (uid1[order][pos_c] == uid0) if len(uid1) else np.zeros(len(uid0), dtype=bool)
    cur = np.full_like(xyz0, np.nan)
    if len(uid1):
        cur[alive] = xyz1[order][pos_c[alive]]

    ref_tree = cKDTree(_np(ref_xyz))
    e_idx = np.nonzero(err)[0]
    d_init = ref_tree.query(xyz0[e_idx], workers=-1)[0] if len(e_idx) else np.zeros(0)
    truly_wrong = d_init > ecfg.repair_dist
    e_obs = _np(error_observable)[e_idx] if len(e_idx) else np.zeros(0, dtype=bool)
    removed = ~alive[e_idx]
    d_fin = np.full(len(e_idx), np.inf)
    if (~removed).any():
        d_fin[~removed] = ref_tree.query(cur[e_idx][~removed], workers=-1)[0]
    rep_e = removed | (d_fin <= ecfg.repair_dist)
    miss = _np(sample.missing_xyz)
    m_obs = _np(missing_observable) if len(miss) else np.zeros(0, dtype=bool)
    rep_m = nn_dist(miss, xyz1) <= ecfg.repair_dist if len(miss) else np.zeros(0, dtype=bool)

    den_obs = int((truly_wrong & e_obs).sum() + m_obs.sum())
    num_obs = int((rep_e & truly_wrong & e_obs).sum() + (rep_m & m_obs).sum())
    den_all = int(truly_wrong.sum() + len(miss))
    num_all = int((rep_e & truly_wrong).sum() + rep_m.sum())

    v_idx = np.nonzero(~err)[0]
    gone = ~alive[v_idx]
    disp = np.zeros(len(v_idx), dtype=np.float32)
    disp[~gone] = np.linalg.norm(cur[v_idx][~gone] - xyz0[v_idx][~gone], axis=1)
    modified = gone | (disp > ecfg.move_eps)
    pe = np.where(gone, ecfg.pe_cap, np.minimum(disp, ecfg.pe_cap))
    return {
        "RSR": num_obs / den_obs if den_obs else float("nan"),
        "RSR_all": num_all / den_all if den_all else float("nan"),
        "RSR_error_pts": float((rep_e & truly_wrong & e_obs).sum() / max((truly_wrong & e_obs).sum(), 1)) if (truly_wrong & e_obs).any() else float("nan"),
        "RSR_missing_pts": float((rep_m & m_obs).sum() / max(m_obs.sum(), 1)) if m_obs.any() else float("nan"),
        "URR": float(modified.mean()) if len(v_idx) else float("nan"),
        "URR_deleted": float(gone.mean()) if len(v_idx) else float("nan"),
        "PE": float(pe.mean()) if len(v_idx) else float("nan"),
        "n_error_obs": den_obs,
        "n_error_all": den_all,
        "n_valid": int(len(v_idx)),
    }


class ConfusionMeter:
    """4-state confusion matrix accumulator (rows = GT, columns = prediction)."""

    def __init__(self, n: int = 4, names=STATE_NAMES):
        self.n = n
        self.names = list(names)
        self.mat = np.zeros((n, n), dtype=np.int64)

    def update(self, gt: torch.Tensor, pred: torch.Tensor) -> None:
        idx = (gt.long() * self.n + pred.long()).reshape(-1)
        self.mat += torch.bincount(idx, minlength=self.n * self.n).reshape(self.n, self.n).cpu().numpy()

    def summary(self) -> dict:
        m = self.mat.astype(np.float64)
        tp = np.diag(m)
        prec = tp / np.maximum(m.sum(0), 1)
        rec = tp / np.maximum(m.sum(1), 1)
        f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
        present = m.sum(1) > 0
        out = {"macro_f1": float(f1[present].mean()) if present.any() else float("nan"), "accuracy": float(tp.sum() / max(m.sum(), 1))}
        for i, name in enumerate(self.names):
            out[f"precision_{name}"] = float(prec[i])
            out[f"recall_{name}"] = float(rec[i])
            out[f"f1_{name}"] = float(f1[i])
            out[f"support_{name}"] = int(m[i].sum())
        out["confusion"] = self.mat.tolist()
        return out
