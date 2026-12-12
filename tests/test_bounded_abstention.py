"""Validation-only threshold and explicit abstention checks."""
import importlib.util
from pathlib import Path
import numpy as np

spec = importlib.util.spec_from_file_location('bounded', Path(__file__).resolve().parents[1] / 'scripts/19_bounded_abstention.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_abstains_when_every_candidate_is_harmful():
    n = 10
    threshold = module.select_threshold(np.arange(n), -np.ones(n), np.ones(n, bool),
                                        np.zeros(n, bool), np.ones(n) * .03)
    assert np.isinf(threshold)


def test_validation_preservation_budget_excludes_valid_revision():
    score = np.array([1., 2., 3.])
    gain = np.array([1., 1., 1.])
    eligible = np.ones(3, bool)
    error = np.array([True, True, False])
    displacement = np.ones(3) * .03
    threshold = module.select_threshold(score, gain, eligible, error, displacement, max_urr=0.)
    assert np.isinf(threshold)
