import importlib.util
from pathlib import Path
import torch

spec = importlib.util.spec_from_file_location('conflicts', Path(__file__).resolve().parents[1] / 'scripts/22_common_mode_conflicts.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_bias_injection_does_not_mutate_input():
    frame = {'depth': torch.tensor([[1., 0.]]), 'T_wc': torch.eye(4)}
    changed, active = mod.corrupt_frame(frame, 1, 'depth_bias')
    assert active and torch.allclose(changed['depth'], torch.tensor([[1.12, 0.]]))
    assert torch.equal(frame['depth'], torch.tensor([[1., 0.]]))
    moved, active = mod.corrupt_frame(frame, 1, 'pose_bias')
    assert active and torch.allclose(moved['T_wc'][:3, 3], torch.tensor([0., 0., .12]))
    assert torch.equal(frame['T_wc'], torch.eye(4))
    unchanged, active = mod.corrupt_frame(frame, 0, 'pose_bias')
    assert not active and torch.equal(unchanged['T_wc'], frame['T_wc'])
