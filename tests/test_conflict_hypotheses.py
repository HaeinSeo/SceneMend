import torch
from scenemend.models.diagnosis.conflict_hypotheses import ConflictHypotheses


def test_missing_evidence_forces_defer():
    net = ConflictHypotheses(2)
    out = net(torch.zeros(3, 4, 2), torch.zeros(3, 4, 2, dtype=torch.bool), torch.zeros(3, 4, 2))
    assert (out['logits'].argmax(-1) == 2).all()
    assert not out['identifiable'].any()


def test_swapping_candidates_swaps_scores():
    torch.manual_seed(1)
    net = ConflictHypotheses(2)
    r = torch.randn(5, 4, 2)
    mask = torch.ones_like(r, dtype=torch.bool)
    context = torch.randn(5, 4, 2)
    a = net(r, mask, context)['logits']
    b = net(r.flip(-1), mask.flip(-1), context)['logits']
    torch.testing.assert_close(a[:, :2].flip(-1), b[:, :2])
    torch.testing.assert_close(a[:, 2], b[:, 2])
