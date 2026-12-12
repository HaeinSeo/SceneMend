import pytest
import torch

from research.conflict_ledger.observer_quotient import (
    ObserverQuotient,
    RobustObserverQuotient,
)


def fixture():
    torch.manual_seed(17)
    a = torch.randn(120, 4, 11) * 0.03
    a[..., 1:3] = 1
    a[..., 3] = 0.002
    a[..., 4:] = torch.randn(120, 4, 7)
    q = a[:20, :, None].expand(-1, -1, 2, -1).clone()
    ag = torch.arange(120) % 6
    qg = ag[:20]
    return a, ag, q, qg


@pytest.mark.parametrize("model_class", [ObserverQuotient, RobustObserverQuotient])
def test_identical_hypotheses_zero_and_swap(model_class):
    m = model_class()
    a, ag, q, qg = fixture()
    assert torch.equal(m(a, ag, q, qg)["score"], torch.zeros(20))
    q[:, :, 1, 0] += 0.03
    assert torch.allclose(
        m(a, ag, q, qg)["score"], -m(a, ag, q.flip(2), qg)["score"], atol=1e-7
    )


def test_excluded_region_cannot_explain_its_own_damage():
    m = ObserverQuotient(learned_weights=False)
    a, ag, q, qg = fixture()
    qg[:] = 0
    before = m.quotient(a, ag, q, qg)[1]
    changed = a.clone()
    changed[ag == 0, :, 0] += 2
    assert torch.allclose(before, m.quotient(changed, ag, q, qg)[1], atol=2e-6)


def test_linear_observer_field_is_removed():
    m = ObserverQuotient(learned_weights=False)
    a, ag, q, qg = fixture()
    beta = torch.randn(4, 7) * 0.03
    a[..., 0] = (a[..., 4:] * beta).sum(-1)
    q[..., 0] = (q[..., 4:] * beta[None, :, None]).sum(-1)
    corrected = m.quotient(a, ag, q, qg)[0]
    assert corrected.abs().max() < 1e-4


@pytest.mark.parametrize("model_class", [ObserverQuotient, RobustObserverQuotient])
def test_missing_views_and_finite_gradients(model_class):
    m = model_class()
    a, ag, q, qg = fixture()
    q[:, :, 1, 0] += 0.02
    out = m(a, ag, q, qg)
    out["score"].square().mean().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
    a2 = torch.cat([a, torch.zeros_like(a[:, :1])], 1)
    q2 = torch.cat([q, torch.zeros_like(q[:, :1])], 1)
    assert torch.allclose(out["score"], m(a2, ag, q2, qg)["score"], atol=1e-7)
    q2[:, :, 1] = q2[:, :, 0]
    out = m(a2, ag, q2, qg)
    assert torch.equal(out["score"], torch.zeros(20))


def test_inference_rejects_queries_without_evidence():
    from research.conflict_ledger.quotient_experiment import infer

    m = RobustObserverQuotient().eval()
    a, ag, q, qg = fixture()
    q[..., 1] = 0
    record = {
        "anchors": a.numpy(),
        "anchor_group": ag.numpy(),
        "query": q.numpy(),
        "query_group": qg.numpy(),
    }
    scores = torch.from_numpy(infer(m, record, torch.device("cpu")))
    assert torch.isneginf(scores).all()


@pytest.mark.parametrize("normalized", [False, True])
def test_observer_orbit_shared_context_symmetry_and_missing_views(normalized):
    from research.conflict_ledger.observer_orbit import (
        NormalizedObserverOrbit,
        ObserverOrbit,
    )

    torch.manual_seed(91)
    model = NormalizedObserverOrbit() if normalized else ObserverOrbit()
    orbit = torch.randn(16, 4, 2, 3, 4) * 0.03
    orbit[..., 1:3] = 1
    context = torch.randn(8, 4, 18) * 0.01
    context[..., [3, 7, 11]] = 1
    record = {"orbit": orbit, "context": context, "query_group": torch.arange(16) % 8}
    if normalized:
        model.fit_normalization([record])
    before = model.forward_record(record)
    swapped = model.forward_record({**record, "orbit": orbit.flip(2)})
    assert torch.allclose(before["score"], -swapped["score"], atol=1e-7)
    assert torch.equal(before["observer_probability"], swapped["observer_probability"])
    same = orbit.clone()
    same[:, :, 1] = same[:, :, 0]
    assert torch.equal(
        model.forward_record({**record, "orbit": same})["score"], torch.zeros(16)
    )
    missing = {
        **record,
        "orbit": torch.cat([orbit, torch.zeros_like(orbit[:, :1])], 1),
        "context": torch.cat([context, torch.zeros_like(context[:, :1])], 1),
    }
    assert torch.allclose(
        before["score"], model.forward_record(missing)["score"], atol=1e-7
    )
    before["risk"].mean().backward()
    assert all(
        p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()
    )


def test_iterated_estimator_keeps_exclusion_and_gradients():
    m = RobustObserverQuotient()
    a, ag, q, qg = fixture()
    qg[:] = 0
    before = m.quotient(a, ag, q, qg)[1]
    changed = a.clone()
    changed[ag == 0, :, 0] += 3
    assert torch.allclose(before, m.quotient(changed, ag, q, qg)[1], atol=1e-7)
    q[:, :, 1, 0] += 0.02
    out = m(a, ag, q, qg)
    out["score"].square().mean().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
