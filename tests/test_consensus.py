"""Unit tests for consensus mechanisms and divergence detection."""

import pytest
from arbiter.debate.consensus import (
    compute_majority_consensus,
    compute_weighted_consensus,
    check_divergence,
)
from arbiter.judges.base import EvaluationVerdict


def _make_verdicts():
    v1 = EvaluationVerdict(
        judge_name="j1",
        judge_type="correctness",
        score=90.0,
        confidence=0.95,
        passed=True,
        explanation="Accurate",
    )
    v2 = EvaluationVerdict(
        judge_name="j2",
        judge_type="reasoning",
        score=85.0,
        confidence=0.90,
        passed=True,
        explanation="Sound logic",
    )
    v3 = EvaluationVerdict(
        judge_name="j3",
        judge_type="style",
        score=65.0,
        confidence=0.70,
        passed=False,
        explanation="Weak styling",
    )
    return [v1, v2, v3]


def test_divergence_detection():
    verdicts = _make_verdicts()
    # Spread is 90 - 65 = 25 >= 10.0 -> divergent
    is_div, spread, var = check_divergence(verdicts, spread_threshold=10.0)
    assert is_div is True
    assert spread == 25.0
    assert var > 0.0

    # Narrow spread
    narrow_v = [verdicts[0], verdicts[1]]
    is_div_narrow, spread_narrow, _ = check_divergence(narrow_v, spread_threshold=10.0)
    assert is_div_narrow is False
    assert spread_narrow == 5.0


def test_majority_consensus():
    verdicts = _make_verdicts()
    res = compute_majority_consensus(verdicts)
    assert res.consensus_score == pytest.approx(80.0, abs=0.1)
    assert res.passed is True  # 2 of 3 passed
    assert res.method == "majority_voting"
    assert res.is_divergent is True


def test_weighted_consensus():
    verdicts = _make_verdicts()
    # j1 has 0.95 conf, j2 has 0.90 conf, j3 has 0.70 conf
    res = compute_weighted_consensus(verdicts)
    # Higher confidence judges (j1, j2) should pull score up towards ~82-85
    assert res.consensus_score > 80.0
    assert "j1" in res.weights_applied
    assert res.weights_applied["j1"] > res.weights_applied["j3"]
