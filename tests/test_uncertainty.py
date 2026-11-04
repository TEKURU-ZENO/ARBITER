"""Unit tests for Bootstrap and Bayesian uncertainty estimation."""

import pytest
from arbiter.evaluation.uncertainty import (
    compute_bayesian_beta_binomial_ci,
    compute_bayesian_normal_ci,
    compute_bootstrap_ci,
)


def test_bootstrap_ci():
    data = [80.0, 85.0, 82.0, 88.0, 90.0, 84.0, 86.0, 89.0]
    ci = compute_bootstrap_ci(data, num_resamples=500, confidence_level=0.95)
    assert ci.estimate == pytest.approx(85.5, abs=0.1)
    assert ci.lower < ci.estimate
    assert ci.upper > ci.estimate
    assert ci.lower >= 80.0
    assert ci.upper <= 90.0


def test_bayesian_beta_binomial_ci():
    # 85 passes out of 100 trials
    ci = compute_bayesian_beta_binomial_ci(successes=85, total=100, credible_level=0.95)
    assert 0.80 <= ci.estimate <= 0.90
    assert ci.lower < ci.estimate < ci.upper


def test_bayesian_normal_ci():
    data = [75.0, 78.0, 82.0, 79.0, 81.0]
    ci = compute_bayesian_normal_ci(data, credible_level=0.95)
    assert ci.lower < ci.estimate < ci.upper
