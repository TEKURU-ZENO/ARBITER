"""Unit tests for Two-Sample Kolmogorov-Smirnov Test and Wasserstein Distance."""

import numpy as np
import pytest

from arbiter.drift.ks import compute_ks_test


def test_ks_identical_samples():
    data = [75.0, 80.0, 82.0, 85.0, 88.0, 90.0, 92.0, 95.0]
    res = compute_ks_test(data, data)

    assert res.statistic == 0.0
    assert res.p_value == 1.0
    assert res.wasserstein_distance == 0.0
    assert res.mean_shift == 0.0
    assert not res.is_drift_detected
    assert res.severity == "LOW"


def test_ks_significant_shift():
    np.random.seed(42)
    baseline = np.random.normal(loc=85.0, scale=4.0, size=200).tolist()
    target = np.random.normal(loc=65.0, scale=4.0, size=200).tolist()

    res = compute_ks_test(baseline, target)
    assert res.statistic > 0.5
    assert res.p_value < 1e-5
    assert res.wasserstein_distance > 15.0
    assert res.mean_shift < -15.0
    assert res.cohen_d < -3.0
    assert res.is_drift_detected
    assert res.severity == "CRITICAL"


def test_ks_empty_raises():
    with pytest.raises(ValueError):
        compute_ks_test([80.0], [])
