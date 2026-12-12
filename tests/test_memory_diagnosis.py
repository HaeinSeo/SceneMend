"""Verify point memory, evidence/diagnosis, repair policy, corruption operators, and metrics on a synthetic scene."""
import torch

from scenemend.constants import INSERT, NEW, REPLACE, STALE, UNCERTAIN, VALID
from scenemend.corruption.ops import corrupt, make_views, visibility_counts
from scenemend.evaluation.metrics import ConfusionMeter, geometry_metrics
from scenemend.models.diagnosis.diagnose import diagnose_rule, gt_states
from scenemend.models.diagnosis.evidence import FEATURE_DIM, compute_evidence
from scenemend.models.diagnosis.network import DiagnosisNet, RepairPolicyNet
from scenemend.models.memory.point_memory import PointMemory, prepare_observation
from scenemend.models.memory.update import METHODS, SceneUpdater, finalize_memory
from scenemend.models.repair.policy import accumulate_evidence, policy_rule

SPHERE = [0.0, 0.3, 2.0]


def _surface_dist(xyz: torch.Tensor) -> torch.Tensor:
    """Distance to the analytic surfaces (wall, floor, sphere) of the synthetic scene."""
    wall = (xyz[:, 2] - 3.0).abs()
    floor = (xyz[:, 1] - 1.0).abs()
    sphere = ((xyz - torch.tensor(SPHERE, device=xyz.device)).norm(dim=-1) - 0.4).abs()
    return torch.minimum(torch.minimum(wall, floor), sphere)


def test_fusion_lies_on_surfaces(clean):
    assert len(clean) > 2000
    assert float(_surface_dist(clean.xyz).quantile(0.95)) < 0.03
    assert clean.uid.unique().numel() == len(clean)


def test_memory_io_and_append(clean, tmp_path):
    clean.save(tmp_path / "m.pt")
    m2 = PointMemory.load(tmp_path / "m.pt", clean.device)
    assert torch.equal(m2.xyz, clean.xyz) and m2.next_uid == clean.next_uid
    m2.append(xyz=torch.zeros(5, 3))
    assert len(m2) == len(clean) + 5 and m2.uid.unique().numel() == len(m2)
    m2.save_ply(tmp_path / "m.ply")
    assert (tmp_path / "m.ply").stat().st_size > 1000


def _diag(cfg, mem, frame, device, groups=None):
    obs = prepare_observation(frame.to_torch(device), cfg.diagnosis, 1.0)
    ev = compute_evidence(mem, obs, cfg, 1.0)
    d = diagnose_rule(ev, mem, cfg) if groups is None else diagnose_rule(ev, mem, cfg, groups)
    return obs, ev, d


def test_clean_memory_is_valid(cfg, clean, revisit, device):
    _, ev, d = _diag(cfg, clean, revisit[5], device)
    assert float((d.state_mem[ev.has_obs] == VALID).float().mean()) > 0.9
    assert float((d.state_obs == NEW).float().mean()) < 0.1


def test_ghost_is_stale_but_occluded_is_uncertain(cfg, clean, revisit, device):
    mem = clean.clone()
    ghost = torch.tensor([0.45, -0.2, 1.5], device=device) + 0.05 * torch.randn(200, 3, device=device)    # free space
    hidden = torch.tensor([0.0, 0.3, 2.75], device=device) + 0.03 * torch.randn(200, 3, device=device)   # behind the sphere (occluded)
    n0 = len(mem)
    mem.append(xyz=ghost)
    mem.append(xyz=hidden)
    _, ev, d = _diag(cfg, mem, revisit[6], device)
    g, h = d.state_mem[n0 : n0 + 200], d.state_mem[n0 + 200 :]
    assert float((g == STALE).float().mean()) > 0.8, "points in free space must be STALE"
    assert float((h == STALE).float().mean()) < 0.05, "occluded points must not be judged STALE"
    assert float((h == UNCERTAIN).float().mean()) > 0.8
    # without visibility evidence (geometry only), occluded points are also misjudged STALE -> basis for Ablation A
    _, _, d_geo = _diag(cfg, mem, revisit[6], device, ("geometry",))
    assert float((d_geo.state_mem[n0 + 200 :] == STALE).float().mean()) > 0.5


def test_missing_region_is_new_and_gated_policy(cfg, clean, revisit, device):
    mem = clean.clone()
    c = torch.tensor(SPHERE, device=device)
    mem.keep_((mem.xyz - c).norm(dim=-1) >= 0.5)       # remove the sphere
    _, ev, d = _diag(cfg, mem, revisit[6], device)
    on_sphere = ((ev.obs_pts["xyz"] - c).norm(dim=-1) - 0.4).abs() < 0.02
    reliable = on_sphere & (ev.obs_pts["conf"] >= cfg.repair.insert_min_conf)
    assert float((d.state_obs[reliable] == NEW).float().mean()) > 0.8
    accumulate_evidence(mem, ev, d, cfg)
    plan = policy_rule(ev, d, mem, cfg, gated=True)
    assert float((plan.action_obs[reliable] == INSERT).float().mean()) > 0.8
    assert int((plan.action_mem == REPLACE).sum()) < 0.01 * len(mem), "existing structure must not change when evidence is insufficient"


def test_corruption_types_and_determinism(cfg, clean, revisit, device):
    views = make_views(revisit, device, stride=2)
    for ct in ["drift", "missing", "stale", "incorrect_depth", "spurious", "object_move", "occlusion"]:
        a = corrupt(clean, ct, 2, 7, cfg, views)
        b = corrupt(clean, ct, 2, 7, cfg, views)
        assert torch.equal(a.memory.xyz, b.memory.xyz), ct
        if ct in ("missing", "object_move"):
            assert a.missing_xyz.shape[0] > 0
        if ct in ("drift", "stale", "incorrect_depth", "spurious", "object_move"):
            assert a.meta["n_error"] > 0, ct
        if ct == "occlusion":
            assert a.occluder is not None and a.meta["n_error"] == 0
        assert not (a.memory.gt_error & (a.memory.gt_action == 0)).any(), "erroneous points must have an expected repair action"


def _run(cfg, sample, revisit, device, method):
    mem = sample.memory.clone()
    up = SceneUpdater(cfg, method)
    for t, f in enumerate(revisit):
        up.step(mem, f.to_torch(device), float(t + 1))
    return finalize_memory(mem)


def test_selective_repair_fixes_errors_and_preserves(cfg, clean, revisit, device):
    views = make_views(revisit, device, stride=2)
    sample = corrupt(clean, "stale", 2, 3, cfg, views)
    cor = sample.memory
    ghost_uid, valid_uid = cor.uid[cor.gt_error], cor.uid[~cor.gt_error]
    assert torch.equal(_run(cfg, sample, revisit, device, "no_update").xyz, cor.xyz)
    fin = _run(cfg, sample, revisit, device, "scenemend")
    kept = float(torch.isin(valid_uid, fin.uid).float().mean())
    # repaired = removed (REPLACE) or corrected onto the real surface (REFINE). Only ghosts sufficiently observed in the re-observation are counted.
    seen, n_free, _ = visibility_counts(cor.xyz[cor.gt_error], views)
    observed = (seen + n_free) >= 8
    order = torch.argsort(fin.uid)
    pos = torch.searchsorted(fin.uid[order], ghost_uid).clamp(max=len(fin) - 1)
    alive = fin.uid[order][pos] == ghost_uid
    repaired = ~alive | (_surface_dist(fin.xyz[order][pos]) < 0.05)
    assert observed.sum() > 50
    assert float(repaired[observed].float().mean()) > 0.7, "most observed ghost geometry must be repaired"
    assert kept > 0.97, "healthy geometry must be preserved"
    full = _run(cfg, sample, revisit, device, "full_update")
    assert float(torch.isin(valid_uid, full.uid).float().mean()) < kept
    for m in METHODS:
        assert len(_run(cfg, sample, revisit[:2], device, m)) > 0


def test_missing_geometry_is_reinserted(cfg, clean, revisit, device):
    sample = corrupt(clean, "missing", 2, 5, cfg, make_views(revisit, device, stride=2))
    fin = _run(cfg, sample, revisit, device, "scenemend")
    d = torch.cdist(sample.missing_xyz[:500], fin.xyz).min(1).values
    assert float((d < 0.06).float().mean()) > 0.7


def test_metrics():
    a = torch.rand(500, 3)
    g = geometry_metrics(a, a)
    assert g["chamfer"] < 1e-6 and g["fscore@0.05"] == 1.0
    g2 = geometry_metrics(a + 1.0, a)
    assert g2["chamfer"] > 0.3 and g2["fscore@0.02"] < 0.2
    m = ConfusionMeter()
    m.update(torch.tensor([0, 0, 1, 3]), torch.tensor([0, 1, 1, 3]))
    s = m.summary()
    assert s["confusion"][0][1] == 1 and abs(s["accuracy"] - 0.75) < 1e-6 and 0 < s["macro_f1"] < 1


def test_networks_forward_and_structural_masks(cfg, clean, revisit, device):
    obs, ev, _ = _diag(cfg, clean, revisit[4], device)
    idx = torch.nonzero(ev.in_view)[:, 0]
    feat = torch.cat([ev.feat_mem[idx], ev.feat_obs])
    xyz = torch.cat([clean.xyz[idx], ev.obs_pts["xyz"]])
    n_mem = idx.numel()
    assert feat.shape[1] == FEATURE_DIM
    net = DiagnosisNet(32, 1).to(device)
    out = net(feat, xyz, obs["T_cw"], cfg.memory.region_size)["state"]
    assert out.shape == (feat.shape[0], 4)
    assert (out[:n_mem].argmax(-1) != NEW).all() and (out[n_mem:].argmax(-1) != STALE).all()
    pol = RepairPolicyNet(32, 1).to(device)
    o = pol(feat, torch.softmax(out, -1), xyz, obs["T_cw"], cfg.memory.region_size)
    assert o["action"].shape == (feat.shape[0], 4) and float(o["delta"].abs().max()) <= 1
    assert (o["action"][:n_mem].argmax(-1) != INSERT).all()
    s_mem, s_obs = gt_states(ev, clean, cfg)
    assert s_mem.shape[0] == len(clean) and s_obs.shape[0] == ev.feat_obs.shape[0]
