from types import SimpleNamespace
import torch
from scenemend.constants import KEEP, REFINE, REPLACE
from scenemend.models.diagnosis.refine_gate import RefineGate


def test_only_refine_is_gated():
    class Zero(torch.nn.Module):
        def forward(self, x):
            return torch.zeros(x.shape[0])
    ev = SimpleNamespace(has_obs=torch.tensor([True, True, True]), pix=torch.tensor([0, 0, 0]),
                         z_m=torch.ones(3))
    plan = SimpleNamespace(action_mem=torch.tensor([REFINE, REPLACE, KEEP]), z_new=torch.ones(3))
    gate = RefineGate(Zero(), 1.)
    gate.gate_plan(None, ev, plan, {'depth': torch.ones(1, 1)})
    assert plan.action_mem.tolist() == [KEEP, REPLACE, KEEP]
    assert gate.proposed == gate.rejected == 1
