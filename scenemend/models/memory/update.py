"""Preservation-Aware Scene Update (Module D) and baseline updaters.

    M_t = Update(M_{t-1}, ΔM_t, A_t)

Per-point update rule (per-point closed form of L = L_rec + λ_pres·L_pres from the presentation)
-----------------------------------------------------------------------
Given the position x_obs provided by the current observation (point moved along the view ray to the observed depth) and the previous position x_prev,

    x* = argmin_x  w_o·‖x − x_obs‖²  +  λ_pres·w_m·‖x − x_prev‖²
       = x_prev + α (x_obs − x_prev),     α = w_o / (w_o + λ_pres·w_m)

* w_o = observation confidence, w_m = accumulated memory weight.
* λ_pres = 1 equals standard confidence-weighted fusion, 0 overwrites with the latest observation, larger values preserve existing structure more.
* The preservation term applies only to VALID points. REFINE points (diagnosed as small error) follow the observation without preservation (α = 1).
* Coordinates: world frame, units m. Correspondence: points with the same uid (projective correspondence).

method presets (Baselines B0~B6)
-----------------------------
no_update    B0  no update
full_update  B1  delete all in-view memory and replace with the current observation
fusion       B2  projective-correspondence fusion + insertion of unexplained observations (no deletion)
threshold    B3  delete/insert by unsigned residual threshold (no visibility reasoning, no evidence accumulation)
diagnosis    B4  execute immediately after state diagnosis (no evidence gating)
gated        B5  diagnosis + evidence gating (tentative insertion, accumulated threshold)
scenemend    B6  B5 + preservation-aware update (λ_pres) + duplicate prevention
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from ...constants import INSERT, KEEP, REFINE, REPLACE, STALE, UNCERTAIN, VALID
from ...geometry.camera import invert_pose
from ...geometry.registration import rigid_align, rigid_align_grouped, rotation_angle_deg
from ...geometry.voxel import VoxelIndex, region_ids, voxel_keys
from ..diagnosis.diagnose import ALL_GROUPS, Diagnosis, diagnose_learned, diagnose_rule, _one_hot_soft
from ..diagnosis.evidence import Evidence, compute_evidence
from ..repair.policy import RepairPlan, accumulate_evidence, policy_learned, policy_rule
from .point_memory import PointMemory, prepare_observation

METHODS = ["no_update", "full_update", "fusion", "threshold", "diagnosis", "gated", "scenemend"]
METHOD_LABELS = {
    "no_update": "B0 No Update",
    "full_update": "B1 Naive Full Update",
    "fusion": "B2 Geometric Fusion",
    "threshold": "B3 Threshold Selective",
    "diagnosis": "B4 Diagnosis-Based",
    "gated": "B5 Evidence-Gated Repair",
    "scenemend": "B6 SceneMend (+Preservation)",
}


@dataclass
class StepOutput:
    ev: Evidence | None = None
    diag: Diagnosis | None = None
    plan: RepairPlan | None = None
    obs: dict | None = None
    stats: dict = field(default_factory=dict)
    uid_before: torch.Tensor | None = None     # memory uids at diagnosis time (for visualization)
    xyz_before: torch.Tensor | None = None


class SceneUpdater:
    """Updates the scene memory frame by frame. All baselines and SceneMend share this class."""

    def __init__(
        self,
        cfg,
        method: str = "scenemend",
        diag_net=None,
        policy_net=None,
        feature_groups=ALL_GROUPS,
        evidence_threshold: float | None = None,
        lambda_pres: float | None = None,
        keep_outputs: bool = False,
        coherence: bool | None = None,
        register: bool | None = None,
        rigid_refine: bool | None = None,
        photo=None,
        risk=None,
    ):
        assert method in METHODS, method
        self.cfg = cfg
        self.method = method
        self.diag_net = diag_net
        self.policy_net = policy_net
        self.groups = tuple(feature_groups)
        self.theta = cfg.repair.evidence_threshold if evidence_threshold is None else evidence_threshold
        self.gated = method in ("gated", "scenemend")
        if lambda_pres is None:
            lambda_pres = cfg.update.lambda_pres if method == "scenemend" else 1.0
        self.lambda_pres = float(lambda_pres)
        self.dedup = cfg.update.dedup and method == "scenemend"
        self.keep_outputs = keep_outputs
        self.photo = photo
        self.risk = risk
        sm = method == "scenemend"
        self.register = (cfg.update.register and sm) if register is None else register
        self.rigid_refine = (cfg.update.rigid_refine and sm) if rigid_refine is None else rigid_refine
        self.last_registration = {}
        self.coherence = cfg.diagnosis.coherence if coherence is None else coherence

    @torch.no_grad()
    def step(self, mem: PointMemory, frame: dict, t: float, hook=None) -> StepOutput:
        cfg = self.cfg
        out = StepOutput()
        if self.method == "no_update":
            return out
        obs = prepare_observation(frame, cfg.diagnosis, t)
        pu = getattr(self, "pose_uncertainty", None)
        if pu is not None and 0 <= int(t) - 1 < len(pu):
            obs["pose_cov"], obs["pose_center"] = pu[int(t) - 1]
        ev = compute_evidence(mem, obs, cfg, t)
        if self.register and len(mem):
            if self._register_observation(mem, obs, ev):
                ev = compute_evidence(mem, obs, cfg, t)
        if self.keep_outputs:
            out.uid_before, out.xyz_before = mem.uid.clone(), mem.xyz.clone()

        if self.method == "full_update":
            diag, plan = self._plan_full(ev, mem)
        elif self.method == "fusion":
            diag, plan = self._plan_fusion(ev, mem)
        elif self.method == "threshold":
            diag, plan = self._plan_threshold(ev, mem)
        else:
            if self.diag_net is not None:
                diag = diagnose_learned(self.diag_net, ev, mem, obs, cfg, self.groups)
            else:
                diag = diagnose_rule(ev, mem, cfg, self.groups, self.coherence and self.gated)
            accumulate_evidence(mem, ev, diag, cfg, use_obs_conf="observation" in self.groups, coherence=self.coherence and self.gated)
            if self.risk is not None:
                self.risk.accumulate(mem, ev)
                plan = self.risk.plan(ev, diag, mem, cfg)
            elif self.policy_net is not None:
                plan = policy_learned(self.policy_net, ev, diag, mem, obs, cfg, self.gated, t_norm=0.0, theta=self.theta)
            else:
                plan = policy_rule(ev, diag, mem, cfg, self.gated, self.theta)
        gate_stats = self.photo.gate_plan(mem, ev, plan, frame) if self.photo is not None else {}
        mem.state = diag.state_mem.to(torch.uint8)
        mem.action = plan.action_mem.to(torch.uint8)
        if hook is not None:
            hook(mem, obs, ev, diag, plan, t)
        out.stats = self._apply(mem, obs, ev, diag, plan, t)
        out.stats.update(gate_stats)
        if self.keep_outputs:
            out.ev, out.diag, out.plan, out.obs = ev, diag, plan, obs
        return out

    def _register_observation(self, mem: PointMemory, obs: dict, ev: Evidence) -> bool:
        """Explain away observer (camera pose) error first (Observer-Error Compensation).

        Solve a robust point-to-plane registration using the majority of points that roughly agree with memory (|r_center| ≤ τ_r, not occluded) to correct the frame pose.
        If the correction exceeds the caps (update.register_max_shift / _max_rot_deg), the scene itself may have changed, so it is not applied.
        This prevents a consistent frame-wide residual (pose error) from wrongly accumulating as evidence of memory error.
        """
        u = self.cfg.update
        H, W = ev.hw
        valid_c = obs["valid"].reshape(-1)[ev.pix]
        z_c = obs["depth"].reshape(-1)[ev.pix]
        m = ev.has_obs & valid_c & ((z_c - ev.z_m).abs() <= ev.tau_r) & mem.stable & (ev.conf_o >= 0.3)
        idx = torch.nonzero(m, as_tuple=False)[:, 0]
        self.last_registration = {"applied": False, "n": int(idx.numel())}
        if idx.numel() < 500:
            return False
        if idx.numel() > 40000:
            idx = idx[torch.randperm(idx.numel(), device=idx.device)[:40000]]
        Rwc, twc = obs["T_wc"][:3, :3], obs["T_wc"][:3, 3]
        q = obs["points_cam"].reshape(-1, 3)[ev.pix[idx]] @ Rwc.T + twc
        p = mem.xyz[idx]
        n = mem.normal[idx]
        n_obs = obs["normal_cam"].reshape(-1, 3)[ev.pix[idx]] @ Rwc.T
        n = torch.where(n.norm(dim=-1, keepdim=True) > 0.5, n, n_obs)
        w = ev.conf_o[idx] * (n.norm(dim=-1) > 0.5).float()
        tau = float(self.cfg.diagnosis.tau_valid_min)
        R, tt = rigid_align(q, p, n, w, iters=3, huber=tau)
        # Points still off after the first registration may be memory errors; exclude them and solve once more
        e = (n * ((q @ R.T + tt) - p)).sum(-1).abs()
        inl = e <= tau
        if int(inl.sum()) >= 500:
            R, tt = rigid_align(q[inl], p[inl], n[inl], w[inl], iters=3, huber=tau)
        ratio = float(inl.float().mean())
        self.last_registration["inlier_ratio"] = ratio
        if ratio < u.register_min_inlier:      # if most points are off, the pose is not to blame
            return False
        shift = float(((q @ R.T + tt) - q).norm(dim=-1).median())
        rot = float(rotation_angle_deg(R))
        self.last_registration.update(shift_m=shift, rot_deg=rot)
        if not (shift == shift) or shift > u.register_max_shift or rot > u.register_max_rot_deg or shift < 1e-4:
            return False
        D = torch.eye(4, device=R.device)
        D[:3, :3], D[:3, 3] = R, tt
        obs["T_wc"] = D @ obs["T_wc"]
        obs["T_cw"] = invert_pose(obs["T_wc"])
        self.last_registration["applied"] = True
        return True

    def _empty(self, ev, mem):
        N, P = len(mem), ev.supported.shape[0]
        dev = mem.xyz.device
        return (
            torch.full((N,), UNCERTAIN, dtype=torch.long, device=dev),
            torch.full((P,), VALID, dtype=torch.long, device=dev),
            torch.full((N,), KEEP, dtype=torch.long, device=dev),
            torch.full((P,), KEEP, dtype=torch.long, device=dev),
        )

    def _wrap(self, s_mem, s_obs, a_mem, a_obs, ev):
        one = torch.ones(s_mem.shape[0], device=s_mem.device)
        one_o = torch.ones(s_obs.shape[0], device=s_mem.device)
        diag = Diagnosis(s_mem, _one_hot_soft(s_mem, one), s_obs, _one_hot_soft(s_obs, one_o))
        return diag, RepairPlan(a_mem, a_obs, one, one_o, ev.z_target.clone())

    def _plan_full(self, ev, mem):
        """B1: replace all memory within the camera's view wholesale with the latest observation."""
        s_mem, s_obs, a_mem, a_obs = self._empty(ev, mem)
        hit = ev.in_view & (ev.z_m < self.cfg.data.max_depth)
        s_mem[hit] = STALE
        a_mem[hit] = REPLACE
        s_obs[:] = 1
        a_obs[:] = INSERT
        return self._wrap(s_mem, s_obs, a_mem, a_obs, ev)

    def _plan_fusion(self, ev, mem):
        """B2: fuse corresponding points, insert unexplained observations. Never deletes."""
        s_mem, s_obs, a_mem, a_obs = self._empty(ev, mem)
        s_mem[ev.agree | ev.minor] = VALID
        ins = ~ev.supported
        s_obs[ins] = 1
        a_obs[ins] = INSERT
        return self._wrap(s_mem, s_obs, a_mem, a_obs, ev)

    def _plan_threshold(self, ev, mem):
        """B3: delete if |residual| > τ (no distinction of sign/occlusion), otherwise fuse."""
        s_mem, s_obs, a_mem, a_obs = self._empty(ev, mem)
        s_mem[ev.agree] = VALID
        bad = ev.has_obs & ~ev.agree
        s_mem[bad] = STALE
        a_mem[bad] = REPLACE
        ins = ~ev.supported
        s_obs[ins] = 1
        a_obs[ins] = INSERT
        return self._wrap(s_mem, s_obs, a_mem, a_obs, ev)

    def _rigid_refine(self, mem: PointMemory, obs: dict, ev: Evidence, refine: torch.Tensor, xyz_prev: torch.Tensor) -> int:
        """Move REFINE points back with a per-region (block) rigid transform (Coherent Rigid Refinement).

        Depth correction along the view ray only fixes error perpendicular to the surface. When a whole patch is shifted and rotated
        (as in drift), solve a rigid transform (point-to-plane registration) shared by the REFINE points of the same block to also reduce tangential error.
        Blocks with too few points or a correction beyond τ_refine keep the depth-correction result as is.
        """
        cfg = self.cfg
        valid_c = obs["valid"].reshape(-1)[ev.pix]
        idx = torch.nonzero(refine & valid_c, as_tuple=False)[:, 0]
        if idx.numel() < 12:
            return 0
        Rwc, twc = obs["T_wc"][:3, :3], obs["T_wc"][:3, 3]
        q = obs["points_cam"].reshape(-1, 3)[ev.pix[idx]] @ Rwc.T + twc
        n = obs["normal_cam"].reshape(-1, 3)[ev.pix[idx]] @ Rwc.T
        x = xyz_prev[idx]
        w = ev.conf_o[idx].clamp(min=0.05) * (n.norm(dim=-1) > 0.5).float()
        _, gid = torch.unique(region_ids(x, cfg.update.rigid_cell), return_inverse=True)
        G = int(gid.max()) + 1
        R, t, ok = rigid_align_grouped(x, q, n, w, gid, G, iters=2, huber=float(cfg.diagnosis.tau_refine))
        x_new = (R[gid] @ x[..., None])[..., 0] + t[gid]
        good = ok[gid] & ((x_new - x).norm(dim=-1) <= 1.5 * ev.tau_r[idx]) & torch.isfinite(x_new).all(-1)
        mem.xyz[idx[good]] = x_new[good]
        mem.normal[idx[good]] = (R[gid] @ mem.normal[idx][..., None])[..., 0][good]
        return int(good.sum())

    def _apply(self, mem: PointMemory, obs: dict, ev: Evidence, diag: Diagnosis, plan: RepairPlan, t: float) -> dict:
        cfg = self.cfg
        cam = obs["T_wc"][:3, 3]
        w_o = ev.conf_o.clamp(min=0.05)

        fuse = (diag.state_mem == VALID) & ev.has_obs & (plan.action_mem == KEEP) & ((ev.z_target - ev.z_m).abs() <= ev.tau_v)
        lam = self.lambda_pres
        alpha = torch.zeros_like(w_o)
        if lam == float("inf"):
            pass
        else:
            alpha[fuse] = (w_o / (w_o + lam * mem.weight))[fuse]
        refine = plan.action_mem == REFINE
        alpha[refine] = 1.0
        z_goal = torch.where(refine, plan.z_new, ev.z_target)
        z_new = ev.z_m + alpha * (z_goal - ev.z_m)
        moved = (fuse | refine) & (ev.z_m > 0.05)
        scale = torch.where(moved, z_new / ev.z_m.clamp(min=0.05), torch.ones_like(z_new))
        xyz_prev = mem.xyz
        mem.xyz = cam[None] + (mem.xyz - cam[None]) * scale[:, None]
        n_rigid = 0
        if self.rigid_refine and refine.any():
            n_rigid = self._rigid_refine(mem, obs, ev, refine, xyz_prev)
        col_a = torch.where(fuse | refine, (w_o / (w_o + mem.weight)).clamp(max=0.5), torch.zeros_like(w_o))
        mem.rgb = mem.rgb + col_a[:, None] * (obs["rgb"].reshape(-1, 3)[ev.pix] - mem.rgb)
        seen = fuse | refine
        mem.weight = torch.where(refine, w_o + 1.0, torch.where(fuse, (mem.weight + w_o).clamp(max=cfg.update.max_weight), mem.weight))
        mem.obs_count = mem.obs_count + seen.float()
        mem.last_seen = torch.where(seen, torch.full_like(mem.last_seen, t), mem.last_seen)
        mem.conf = torch.where(seen, (1 - torch.exp(-mem.weight / 2.0)).clamp(0.05, 1.0), mem.conf)
        if refine.any():  # moved points are re-verified at their new position
            mem.ev_violate = torch.where(refine, torch.zeros_like(mem.ev_violate), mem.ev_violate)
            mem.ev_loge = torch.where(refine, torch.zeros_like(mem.ev_loge), mem.ev_loge)

        drop = plan.action_mem == REPLACE
        n_promoted = 0
        if self.gated:
            # Insertion is less risky than deletion, so its threshold is lower
            promote = ~mem.stable & (mem.ev_agree >= min(self.theta, cfg.repair.insert_threshold))
            n_promoted = int(promote.sum())
            mem.stable = mem.stable | promote
            expired = ~mem.stable & ((t - mem.born) > cfg.repair.tentative_ttl)
            drop = drop | expired
        stats = {
            "n_refine": int(refine.sum()),
            "n_rigid_refine": n_rigid,
            "n_replace": int((plan.action_mem == REPLACE).sum()),
            "n_fused": int(fuse.sum()),
            "n_promoted": n_promoted,
        }
        if drop.any():
            mem.keep_(~drop)

        # Re-check against the updated memory to prevent duplicate insertion
        pts = ev.obs_pts
        ins = plan.action_obs == INSERT
        n_ins = 0
        if ins.any():
            xyz = pts["xyz"][ins]
            vs = cfg.memory.voxel_size
            if self.dedup or self.method != "full_update":
                near = VoxelIndex(mem.xyz, vs).contains(xyz, 1 if self.dedup else 0)
                keep = ~near
            else:
                keep = torch.ones(xyz.shape[0], dtype=torch.bool, device=xyz.device)
            sel = torch.nonzero(ins, as_tuple=False)[:, 0][keep]
            if sel.numel():
                keys = voxel_keys(pts["xyz"][sel], vs)
                _, first = _unique_first(keys)
                sel = sel[first]
                c = pts["conf"][sel]
                n_ins = int(sel.numel())
                tentative = self.gated
                mem.append(
                    xyz=pts["xyz"][sel],
                    rgb=pts["rgb"][sel],
                    normal=pts["normal"][sel],
                    origin=pts["origin"][sel],
                    conf=(1 - torch.exp(-c / 2.0)).clamp(0.05, 1.0),
                    weight=c.clamp(min=0.05),
                    obs_count=torch.ones_like(c),
                    last_seen=torch.full_like(c, t),
                    born=torch.full_like(c, t),
                    stable=torch.full_like(c, 0.0 if tentative else 1.0).bool(),
                    ev_agree=c.clone(),
                    state=torch.full_like(c, 1).to(torch.uint8),
                    action=torch.full_like(c, INSERT).to(torch.uint8),
                    gt_xyz=pts["xyz"][sel],
                )
        stats["n_insert"] = n_ins
        stats["n_points"] = len(mem)
        return stats


def _unique_first(keys: torch.Tensor):
    """Sort-based unique: returns the first-occurrence index of each unique key."""
    order = torch.argsort(keys, stable=True)
    sk = keys[order]
    first_mask = torch.ones_like(sk, dtype=torch.bool)
    first_mask[1:] = sk[1:] != sk[:-1]
    return sk[first_mask], order[first_mask]


def finalize_memory(mem: PointMemory) -> PointMemory:
    """Memory used for evaluation after the stream ends: keeps only stable points."""
    return mem.select(mem.stable)
