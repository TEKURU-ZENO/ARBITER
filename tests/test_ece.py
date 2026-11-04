"""Unit tests for Expected Calibration Error (ECE)."""

import pytest
from arbiter.metrics.ece import compute_ece


def test_ece_perfect_calibration():
    # 100 samples with 0.8 confidence and 80% accuracy
    confidences = [0.8] * 100
    correctness = [1] * 80 + [0] * 20
    res = compute_ece(confidences, correctness, num_bins=10)
    assert res.ece == 0.0
    assert res.mce == 0.0


def test_ece_overconfidence():
    # Model is 100% confident but always wrong
    confidences = [1.0] * 50
    correctness = [0] * 50
    res = compute_ece(confidences, correctness, num_bins=5)
    assert res.ece == 1.0
    assert res.mce == 1.0


def test_ece_realistic_distribution():
    confidences = [0.95, 0.90, 0.85, 0.70, 0.65, 0.60, 0.40, 0.30]
    correctness = [1, 1, 1, 1, 0, 1, 0, 0]
    res = compute_ece(confidences, correctness, num_bins=5)
    assert 0.0 <= res.ece <= 0.3
    assert len(res.bins) == 5
