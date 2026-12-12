import numpy as np
import torch

from research.conflict_ledger.paired_risk import (
    ContextualWitness,
    NoiseAwareWitness,
    PairedRisk,
    PairedWitness,
    budget_select,
)


def test_identical_hypotheses_have_zero_advantage():
    model = PairedRisk()
    x = torch.randn(7, 5, 10)
    x[..., 2:4] = 1
    x[..., 1] = x[..., 0]
    score, valid, _, _ = model(x)
    assert valid.all() and torch.equal(score, torch.zeros_like(score))


def test_mean_score_is_antisymmetric():
    model = PairedRisk(robust=False)
    x = torch.randn(7, 5, 10)
    x[..., 2:4] = 1
    y = x.clone()
    y[..., 0] = x[..., 1]
    y[..., 1] = x[..., 0]
    assert torch.allclose(model(x)[0], -model(y)[0], atol=1e-7)


def test_unpaired_evidence_cannot_authorize_repair():
    model = PairedRisk()
    x = torch.randn(7, 5, 10)
    x[..., 2] = 1
    x[..., 3] = 0
    assert not model(x)[1].any()


def test_missing_views_do_not_change_supported_score():
    model = PairedRisk()
    x = torch.randn(7, 5, 10)
    x[..., 2:4] = 1
    missing = torch.randn(7, 2, 10) * 100
    missing[..., 2:4] = 0
    assert torch.allclose(model(x)[0], model(torch.cat([x, missing], 1))[0], atol=1e-7)


def test_identical_pair_at_multiple_input_scales():
    model = PairedRisk()
    for scale in [0.1, 1.0, 10.0]:
        x = torch.randn(7, 5, 10) * scale
        x[..., 2:4] = 1
        x[..., 1] = x[..., 0]
        assert torch.equal(model(x)[0], torch.zeros(7))


def test_budget_counts_actual_eligible_moves():
    score = np.array([9.0, 4.0, 4.0, 1.0, float("nan")])
    eligible = np.array([False, True, True, True, True])
    selected = budget_select(score, eligible, 2)
    assert np.array_equal(selected, [False, True, True, False, False])


def test_occlusion_is_not_free_space_evidence():
    model = PairedWitness()
    x = torch.zeros(7, 4, 10)
    x[..., 2:4] = 1
    x[..., 0] = -0.6  # old surface lies behind foreground observation
    assert torch.equal(model(x)[0], torch.zeros(7))
    x[..., 0] = 0.6  # old surface occupies observed free space
    assert (model(x)[0] > 0).all()


def test_witness_swap_and_identity():
    model = PairedWitness()
    x = torch.randn(7, 5, 10)
    x[..., 2:4] = 1
    y = x.clone()
    y[..., 0] = x[..., 1]
    y[..., 1] = x[..., 0]
    assert torch.allclose(model(x)[0], -model(y)[0], atol=1e-7)
    x[..., 1] = x[..., 0]
    assert torch.equal(model(x)[0], torch.zeros(7))


def test_noise_units_and_pair_swap():
    model = NoiseAwareWitness()
    x = torch.randn(7, 5, 14)
    x[..., 2:4] = 1
    x[..., 10:12] = 0.8
    x[..., 12:14] = 0.1
    scaled = x.clone()
    scaled[..., :2] *= 3
    scaled[..., 4:9] *= 3
    scaled[..., 12:14] *= 3
    assert torch.allclose(model(x)[0], model(scaled)[0], atol=1e-6)
    swapped = x.clone()
    for left, right in [(0, 1), (2, 3), (10, 11), (12, 13)]:
        swapped[..., left] = x[..., right]
        swapped[..., right] = x[..., left]
    assert torch.allclose(model(x)[0], -model(swapped)[0], atol=1e-6)
    x[..., 1] = x[..., 0]
    assert torch.equal(model(x)[0], torch.zeros(7))


def test_context_correction_preserves_identity_and_missing_views():
    torch.manual_seed(19)
    model = ContextualWitness()
    x = torch.randn(7, 5, 14)
    x[..., 2:4] = 1
    x[..., 10:12] = 0.8
    x[..., 12:14] = 0.1
    x[..., 1] = x[..., 0]
    assert torch.equal(model(x)[0], torch.zeros(7))
    x[..., 1] = torch.randn(7, 5)
    missing = torch.randn(7, 2, 14)
    missing[..., 2:4] = 0
    missing[..., 12:14] = 0.1
    assert torch.allclose(model(x)[0], model(torch.cat([x, missing], 1))[0], atol=1e-7)
    swapped = x.clone()
    for left, right in [(0, 1), (2, 3), (10, 11), (12, 13)]:
        swapped[..., left] = x[..., right]
        swapped[..., right] = x[..., left]
    assert torch.allclose(model(x)[0], -model(swapped)[0], atol=1e-6)
