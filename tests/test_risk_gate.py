import math

import torch

from scenemend.models.memory.update import SceneUpdater
from scenemend.models.repair.risk_gate import RiskGate


def _stream(cfg, mem, revisit, device, gate):
    up = SceneUpdater(cfg, "scenemend", register=False, risk=gate)
    for t, f in enumerate(revisit):
        up.step(mem, f.to_torch(device), float(t + 1))
    return mem


def test_pvalue_and_evalue_are_valid():
    null = torch.rand(5000)
    gate = RiskGate(null)
    p = gate.pvalue(torch.tensor([0.0, 0.5, 2.0]))
    assert p[0] == 1.0 and 0.4 < p[1] < 0.6 and p[2] <= 1.0 / 5000
    e = gate.kappa * gate.pvalue(torch.rand(20000)).pow(gate.kappa - 1.0)
    assert e.mean() < 1.05


def test_clean_memory_is_not_revised(cfg, clean, revisit, device):
    rec = RiskGate()
    _stream(cfg, clean.clone(), revisit, device, rec)
    null = rec.null_scores()
    assert null.numel() > 1000
    before = clean.clone()
    after = _stream(cfg, clean.clone(), revisit, device, RiskGate(null, alpha=0.01))
    kept = torch.isin(before.uid, after.uid)
    assert kept.float().mean() > 0.99


def test_shifted_region_accumulates_evidence(cfg, clean, revisit, device):
    rec = RiskGate()
    _stream(cfg, clean.clone(), revisit, device, rec)
    gate = RiskGate(rec.null_scores(), alpha=0.01)
    mem = clean.clone()
    bad = (mem.xyz - torch.tensor([0.0, 0.3, 2.0], device=device)).norm(dim=-1) < 0.45
    mem.xyz[bad] -= torch.tensor([0.0, 0.0, 0.3], device=device)
    uid_bad = mem.uid[bad].clone()
    up = SceneUpdater(cfg, "scenemend", register=False, risk=gate)
    up.step(mem, revisit[0].to_torch(device), 1.0)
    first = mem.ev_loge[torch.isin(mem.uid, uid_bad)]
    assert first.numel() and first.max() < math.log(1 / gate.alpha)
    for t, f in enumerate(revisit[1:]):
        up.step(mem, f.to_torch(device), float(t + 2))
    assert torch.isin(uid_bad, mem.uid).float().mean() < 0.5
