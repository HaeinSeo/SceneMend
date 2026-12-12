import importlib.util
from pathlib import Path
import torch
spec=importlib.util.spec_from_file_location('ledger',Path(__file__).resolve().parents[1]/'research/conflict_ledger/ledger.py')
module=importlib.util.module_from_spec(spec)
import sys
sys.modules[spec.name]=module
spec.loader.exec_module(module)

def test_duplicate_view_cannot_force_revision():
    state=module.Ledger.create(torch.tensor([1.]),torch.tensor([2.]),3)
    for _ in range(10): state.observe(torch.tensor([2.]),torch.tensor([True]),0,.01)
    assert state.decide().item()==-1
    state.observe(torch.tensor([2.]),torch.tensor([True]),1,.01)
    assert state.decide().item()==1

def test_occlusion_does_not_disprove_hidden_surfaces():
    state=module.Ledger.create(torch.tensor([2.]),torch.tensor([3.]),2)
    for i in range(2): state.observe(torch.tensor([1.]),torch.tensor([True]),i,.01)
    assert state.decide().item()==-1
