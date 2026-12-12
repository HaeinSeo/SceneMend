import torch
from research.conflict_ledger.attribution import AttributionNet


def test_permutation_and_missing_view_invariance():
    torch.manual_seed(5)
    model = AttributionNet().eval()
    x = torch.randn(8, 4, 10)
    x[..., 2:4] = 1
    expected = model(x)[0]
    assert torch.allclose(expected, model(x[:, [3, 1, 0, 2]])[0], atol=1e-6)
    empty = torch.zeros(8, 1, 10)
    assert torch.allclose(expected, model(torch.cat([x, empty], 1))[0], atol=1e-6)


def test_missing_evidence_is_identified():
    model = AttributionNet()
    gain, cause, valid, benefit = model(torch.zeros(3, 4, 10))
    assert not valid.any()
    assert torch.isfinite(gain).all() and torch.isfinite(cause).all()


def test_context_ablation_cannot_read_context():
    model = AttributionNet(use_context=False).eval()
    x = torch.randn(8, 4, 10)
    x[..., 2:4] = 1
    y = x.clone()
    y[..., 4:9] = 100
    assert torch.equal(model(x)[0], model(y)[0])


def test_factorized_nuisance_has_trainable_gradient():
    from research.conflict_ledger.factorized import FactorizedAttributionNet

    model = FactorizedAttributionNet()
    x = torch.randn(8, 4, 10)
    x[..., 2:4] = 1
    gain, causes, valid, benefit = model(x)
    loss = benefit.square().mean() + model.nuisance_loss(x, torch.full((8,), 0.04))
    loss.backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.nuisance.parameters()
    )
