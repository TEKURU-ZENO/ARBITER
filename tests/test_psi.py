"""Unit tests for Population Stability Index (PSI) calculation."""

import numpy as np
import pytest

from arbiter.drift.psi import compute_psi


def test_psi_identical_distributions():
    np.random.seed(42)
    baseline = np.random.normal(loc=80.0, scale=5.0, size=500).tolist()
    # Exactly same distribution samples
    target = np.random.normal(loc=80.0, scale=5.0, size=500).tolist()

    res = compute_psi(baseline, target, num_bins=10)
    assert res.psi_score < 0.10
    assert res.severity == "LOW"
    assert not res.is_drift_detected
    assert len(res.bin_contributions) > 0


def test_psi_moderate_drift():
    np.random.seed(42)
    baseline = np.random.normal(loc=80.0, scale=5.0, size=500).tolist()
    # Mild shift in mean (+3.0)
    target = np.random.normal(loc=83.0, scale=5.0, size=500).tolist()

    res = compute_psi(baseline, target, num_bins=10)
    assert res.psi_score >= 0.05
    assert res.baseline_size == 500
    assert res.target_size == 500


def test_psi_critical_drift():
    np.random.seed(42)
    baseline = np.random.normal(loc=85.0, scale=4.0, size=500).tolist()
    # Severe deflation (-20 points)
    target = np.random.normal(loc=65.0, scale=6.0, size=500).tolist()

    res = compute_psi(baseline, target, num_bins=10)
    assert res.psi_score >= 0.25
    assert res.severity == "CRITICAL"
    assert res.is_drift_detected


def test_psi_constant_arrays():
    baseline = [80.0] * 50
    target = [80.0] * 50
    res = compute_psi(baseline, target)
    assert res.psi_score == 0.0
    assert res.severity == "LOW"


def test_psi_empty_arrays_raise():
    with pytest.raises(ValueError):
        compute_psi([], [80.0, 85.0])
