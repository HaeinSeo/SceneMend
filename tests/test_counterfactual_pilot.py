"""Focused checks for ranking semantics in the isolated experiment."""
import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("risk_pilot", Path(__file__).resolve().parents[1] / "scripts/17_counterfactual_risk.py")
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)


def test_curve_uses_highest_scores_and_actual_harm():
    gain, harm = pilot.curve(np.array([0.2, 0.9, 0.1, 0.8]), np.array([-2., 3., 4., -1.]), np.array([.25, .5, 1.]))
    np.testing.assert_allclose(gain, [3., 1., 1.])
    np.testing.assert_allclose(harm, [0., .5, .5])
