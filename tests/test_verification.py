import torch

from scenemend.models.repair.verification import ACCEPT, gain_threshold, verify_revision


def _frames(revisit, device):
    return [f.to_torch(device) for f in revisit]


def test_harmful_candidate_is_rejected(cfg, clean, revisit, device):
    cand = clean.clone()
    bad = (cand.xyz - torch.tensor([0.0, 0.3, 2.0], device=device)).norm(dim=-1) < 0.45
    cand.xyz[bad] -= torch.tensor([0.0, 0.0, 0.3], device=device)
    out, ver = verify_revision(clean, cand, _frames(revisit, device), cfg)
    assert (ver.decision[ver.changed] != ACCEPT).all()
    assert torch.allclose(out.xyz[torch.argsort(out.uid)], clean.xyz[torch.argsort(clean.uid)])


def test_justified_candidate_is_accepted(cfg, clean, revisit, device):
    base = clean.clone()
    bad = (base.xyz - torch.tensor([0.0, 0.3, 2.0], device=device)).norm(dim=-1) < 0.45
    base.xyz[bad] -= torch.tensor([0.0, 0.0, 0.3], device=device)
    out, ver = verify_revision(base, clean, _frames(revisit, device), cfg)
    assert (ver.decision[ver.changed] == ACCEPT).float().mean() > 0.5
    moved = out.xyz[torch.isin(out.uid, base.uid[bad])]
    assert (moved[:, 2] > 1.5).float().mean() > 0.5


def test_adaptive_threshold_ignores_scene_wide_gain():
    # all 100 blocks get a gain around 0.10 and only 3 are clearly larger
    torch.manual_seed(0)
    gain = 0.10 + 0.01 * torch.randn(100)
    gain[:3] = 0.6
    score = {"gain": gain, "support": torch.full((100,), 200.0), "changed": torch.ones(100, dtype=torch.bool)}
    assert gain_threshold(score, 0.05, 40, None) == 0.05
    thr = gain_threshold(score, 0.05, 40, 6.0)
    assert int((gain >= thr).sum()) == 3
    # if the gain distribution is near 0, the fixed threshold is used as is
    score["gain"] = 0.001 * torch.randn(100)
    assert gain_threshold(score, 0.05, 40, 6.0) == 0.05
