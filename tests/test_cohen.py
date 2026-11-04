"""Unit tests for Cohen's Kappa."""

import pytest
from arbiter.metrics.cohen import compute_cohen_kappa, cohen_kappa_details


def test_cohen_kappa_perfect_agreement():
    r1 = [1, 2, 3, 1, 2, 3]
    r2 = [1, 2, 3, 1, 2, 3]
    kappa = compute_cohen_kappa(r1, r2)
    assert kappa == 1.0


def test_cohen_kappa_chance_agreement():
    # Symmetric disagreement
    r1 = [1, 0, 1, 0]
    r2 = [0, 1, 0, 1]
    kappa = compute_cohen_kappa(r1, r2)
    assert kappa < 0.0


def test_cohen_kappa_weighted():
    r1 = [1, 2, 3, 4]
    r2 = [1, 2, 3, 3]
    linear_k = compute_cohen_kappa(r1, r2, weights="linear")
    quad_k = compute_cohen_kappa(r1, r2, weights="quadratic")
    assert linear_k > 0.75
    assert quad_k > 0.8



def test_cohen_kappa_details():
    r1 = ["pass", "pass", "fail", "pass"]
    r2 = ["pass", "pass", "pass", "pass"]
    kappa, po, pe = cohen_kappa_details(r1, r2)
    assert po == 0.75
    assert 0.0 <= pe <= 1.0
    assert -1.0 <= kappa <= 1.0
