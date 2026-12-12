"""The inference hook only rejects proposed actions, without GT access."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import torch

spec = importlib.util.spec_from_file_location('online_gate', Path(__file__).resolve().parents[1] / 'scripts/21_online_gate.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_gate_rejects_only_stable_proposals():
    mem = SimpleNamespace(stable=torch.tensor([True, True, False]))
    ev = SimpleNamespace(feat_mem=torch.zeros((3, 23)))
    plan = SimpleNamespace(action_mem=torch.tensor([mod.REFINE, mod.KEEP, mod.REPLACE]))
    model = torch.nn.Linear(24, 1)
    torch.nn.init.zeros_(model.weight)
    torch.nn.init.zeros_(model.bias)
    gate = mod.PlanHook('apply', model, torch.zeros(24), torch.ones(24), .6)
    gate.gate_plan(mem, ev, plan, {})
    assert plan.action_mem.tolist() == [mod.KEEP, mod.KEEP, mod.REPLACE]
    assert gate.total == 1 and gate.rejected == 1


def test_zero_threshold_preserves_proposals():
    mem = SimpleNamespace(stable=torch.tensor([True, True]))
    ev = SimpleNamespace(feat_mem=torch.zeros((2, 23)))
    plan = SimpleNamespace(action_mem=torch.tensor([mod.REFINE, mod.REPLACE]))
    model = torch.nn.Linear(24, 1)
    gate = mod.PlanHook('apply', model, torch.zeros(24), torch.ones(24), 0.)
    gate.gate_plan(mem, ev, plan, {})
    assert plan.action_mem.tolist() == [mod.REFINE, mod.REPLACE]


def test_passthrough_matches_existing_updater(cfg, clean, revisit, device):
    model = mod.Gate(24).to(device).eval()
    gate = mod.PlanHook('apply', model, torch.zeros(24, device=device), torch.ones(24, device=device), 0.)
    first, second = clean.clone(), clean.clone()
    frame = revisit[0].to_torch(device)
    mod.SceneUpdater(cfg, 'scenemend').step(first, frame, 1.)
    mod.SceneUpdater(cfg, 'scenemend', photo=gate).step(second, frame, 1.)
    assert first.data.keys() == second.data.keys()
    for key in first.data:
        assert torch.equal(first.data[key], second.data[key]), key
