"""Unit tests for Fleiss' Kappa."""

import numpy as np
import pytest
from arbiter.metrics.fleiss import compute_fleiss_kappa


def test_fleiss_kappa_perfect_agreement():
    # 5 items evaluated by 3 judges, all agreeing
    matrix = [
        ["pass", "pass", "pass"],
        ["fail", "fail", "fail"],
        ["pass", "pass", "pass"],
        ["pass", "pass", "pass"],
        ["fail", "fail", "fail"],
    ]
    kappa = compute_fleiss_kappa(matrix)
    assert kappa == 1.0


def test_fleiss_kappa_classic_example():
    # Classic Fleiss dataset: 10 subjects, 14 raters, 5 categories (contingency counts)
    table = np.array([
        [0, 0, 0, 0, 14],
        [0, 2, 6, 4, 2],
        [0, 0, 3, 5, 6],
        [0, 3, 9, 2, 0],
        [2, 2, 8, 1, 1],
        [7, 7, 0, 0, 0],
        [3, 2, 6, 3, 0],
        [2, 5, 3, 2, 2],
        [6, 5, 2, 1, 0],
        [0, 2, 2, 3, 7]
    ])
    kappa = compute_fleiss_kappa(table)
    # Expected kappa for this standard textbook table is approx 0.210
    assert 0.20 <= kappa <= 0.22


def test_fleiss_kappa_raw_numbers():
    matrix = [
        [1, 1, 1, 1],
        [2, 2, 2, 2],
        [1, 1, 2, 1],
        [3, 3, 3, 3],
    ]
    kappa = compute_fleiss_kappa(matrix)
    assert kappa > 0.6
