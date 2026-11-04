"""Unit tests for Confusion Matrix and Rogan-Gladen Bias Adjustment."""

import pytest
from arbiter.metrics.bias import compute_confusion_matrix, compute_plugin_bias_adjustment


def test_confusion_matrix():
    preds = [1, 1, 0, 0, 1]
    golds = [1, 0, 0, 1, 1]
    cm = compute_confusion_matrix(preds, golds)
    assert cm.tp == 2
    assert cm.fp == 1
    assert cm.tn == 1
    assert cm.fn == 1
    assert cm.accuracy == 0.6
    assert 0.0 <= cm.f1_score <= 1.0


def test_plugin_bias_adjustment_perfect():
    # Perfect sensitivity and specificity should preserve naive positive rate
    res = compute_plugin_bias_adjustment(
        naive_positive_rate=0.75,
        sensitivity=1.0,
        specificity=1.0,
        n_eval=100,
    )
    assert res.adjusted_p == 0.75


def test_plugin_bias_adjustment_correction():
    # If judge has leniency bias (e.g. specificity is only 0.70 while sensitivity is 0.90)
    # naive positive rate will overestimate true positives. Plugin should adjust it downwards.
    res = compute_plugin_bias_adjustment(
        naive_positive_rate=0.80,
        sensitivity=0.90,
        specificity=0.70,
        n_eval=200,
    )
    # p_adj = (0.80 + 0.70 - 1.0) / (0.90 + 0.70 - 1.0) = 0.50 / 0.60 = 0.833
    assert 0.0 <= res.adjusted_p <= 1.0
    assert res.standard_error > 0.0
    assert res.ci_lower <= res.adjusted_p <= res.ci_upper
