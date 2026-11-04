"""Unit tests for Score Variance and Variance Decomposition."""

import pytest
from arbiter.metrics.variance import (
    compute_score_variance,
    compute_intra_judge_variance,
    decompose_variance,
)


def test_score_variance_summary():
    scores = [80.0, 85.0, 90.0, 75.0, 95.0]
    res = compute_score_variance(scores)
    assert res.mean == 85.0
    assert res.variance == 62.5
    assert res.min == 75.0
    assert res.max == 95.0
    assert res.median == 85.0


def test_intra_judge_variance():
    # Repeated trials on 3 items
    reps = [
        [80.0, 82.0, 81.0],  # var ~ 1.0
        [90.0, 90.0, 90.0],  # var = 0.0
        [70.0, 72.0, 71.0],  # var ~ 1.0
    ]
    intra_var = compute_intra_judge_variance(reps)
    assert 0.0 < intra_var < 2.0


def test_variance_decomposition():
    test_scores = [80.0, 85.0, 88.0, 92.0]
    reps = [[80.0, 81.0], [85.0, 84.0]]
    cal_scores = [78.0, 82.0, 85.0]
    dec = decompose_variance(test_scores, reps, cal_scores)
    assert dec.sigma2_test > 0.0
    assert dec.combined_se > 0.0
    assert dec.total_variance > 0.0
